"""Tests for harmonies_tok_v2 (compact hex-sparse token encoder + type_pool + symmetry + ONNX fp16)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

import dinoboard_engine as eng
from training.model import (
    convert_onnx_fp16,
    create_model_from_config,
    export_onnx,
)
from training.symmetry import SymmetryAugmenter


NET_CFG_TINY = {
    "type": "token_transformer",
    "d_model": 64,
    "num_layers": 2,
    "num_heads": 4,
    "ffn_dim": 128,
    "attention": "fused",
    "relative_position_radius": 6,
    "anchor_embedding": False,
    "value_pool": "type_pool",
}


def _make_net(meta: dict):
    return create_model_from_config(
        NET_CFG_TINY,
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    ).eval()


def _collect_states(game_id: str, seed: int = 42, plies: int = 40):
    rng = np.random.default_rng(seed)
    session = eng.GameSession(game_id, seed)
    states = []
    for _ in range(plies):
        if session.is_terminal:
            break
        cur = session.current_player
        feats = np.asarray(session._encode(cur)["features"], dtype=np.float32)
        legal = list(session.get_legal_actions())
        meta = json.loads(session.get_state_dict()["encoder_layout"])
        states.append((cur, feats, legal, meta))
        act = int(rng.choice(legal))
        session.apply_action(act)
    return states


def test_layout_and_token_reduction():
    meta_v1 = eng.game_metadata("harmonies_tok")
    meta_v2 = eng.game_metadata("harmonies_tok_v2")
    tl1 = meta_v1["token_layout"]
    tl2 = meta_v2["token_layout"]

    assert meta_v2["action_space"] == 988
    assert meta_v2["num_players"] == 2
    assert meta_v2["score_breakdown_categories"] == 6
    assert tl2["variable_tokens"] is True
    assert tl2["token_positions"] is True
    assert tl2["num_token_types"] == 6
    assert tl2["token_dim"] == 92
    assert tl2["relation_key_column"] == 83
    assert tl2["relation_link_column"] == 84
    assert tl2["relation_link_count"] == 8
    assert tl2["relation_max_id"] == 64
    assert tl2["graph_sparse_mask"] is True
    assert tl2["global_token_types"] == 3
    assert tl2["graph_sparse_hex_radius"] == 2

    # Same seed midgame state: v2 drops all 25 OppCell tokens vs v1.
    s1 = eng.GameSession("harmonies_tok", 101)
    s2 = eng.GameSession("harmonies_tok_v2", 101)
    rng = np.random.default_rng(101)
    for _ in range(25):
        if s1.is_terminal:
            break
        act = int(rng.choice(s1.get_legal_actions()))
        s1.apply_action(act)
        s2.apply_action(act)
    p = s1.current_player
    f1 = np.asarray(s1._encode(p)["features"], dtype=np.float32).reshape(-1, tl1["token_dim"])
    f2 = np.asarray(s2._encode(p)["features"], dtype=np.float32).reshape(-1, tl2["token_dim"])
    assert f1.shape[0] - f2.shape[0] == 25, f"expected 25 fewer tokens, got v1={f1.shape[0]} v2={f2.shape[0]}"
    assert f2.shape[0] < 55

    # Check relation keys & links are valid ids in [0, relation_max_id].
    keys = f2[:, tl2["relation_key_column"]]
    links = f2[:, tl2["relation_link_column"]:tl2["relation_link_column"] + tl2["relation_link_count"]]
    assert (keys >= 0).all() and (keys <= tl2["relation_max_id"]).all()
    assert (links >= 0).all() and (links <= tl2["relation_max_id"]).all()
    cell_keys = sorted(int(k) for k in keys[f2[:, 3] == 4])
    assert cell_keys == list(range(1, 26))
    # Cards should have non-zero relation links to cells once tokens are placed on board.
    card_links = links[f2[:, 3] == 3]
    assert (card_links > 0).any(), "expected Card->Cell relation links in midgame"


def test_symmetry_equivariance_and_invariance():
    """Every board symmetry g must give identical value and equivariant policy logits on v2."""
    torch.manual_seed(7)
    meta = eng.game_metadata("harmonies_tok_v2")
    tl = meta["token_layout"]
    syms = eng.encoder_symmetries("harmonies_tok_v2")
    assert len(syms) >= 2

    net = _make_net(meta)
    aug = SymmetryAugmenter(
        syms, feature_dim=0, action_space=meta["action_space"], token_layout=tl
    )
    states = _collect_states("harmonies_tok_v2", seed=2026, plies=35)
    for idx in (0, 5, 12, 20, 30):
        if idx >= len(states):
            continue
        _, feats, _, _ = states[idx]
        x0 = feats.reshape(1, -1)
        with torch.no_grad():
            pol0, val0 = net(torch.from_numpy(x0))
        for g_idx in range(aug.count):
            xg = aug.features(x0, np.array([g_idx], dtype=np.int64))
            with torch.no_grad():
                pol_g, val_g = net(torch.from_numpy(xg))
            assert torch.allclose(val0, val_g, atol=1e-4, rtol=1e-4), (
                f"value mismatch at ply={idx} sym={g_idx}: max_diff={(val0 - val_g).abs().max().item()}"
            )
            pol0_mapped = torch.from_numpy(
                aug.actions(pol0.numpy(), np.array([g_idx], dtype=np.int64))
            )
            assert torch.allclose(pol0_mapped, pol_g, atol=1e-4, rtol=1e-4), (
                f"policy mismatch at ply={idx} sym={g_idx}: max_diff={(pol0_mapped - pol_g).abs().max().item()}"
            )


def test_onnx_fp32_and_fp16_parity(tmp_path: Path):
    torch.manual_seed(13)
    meta = eng.game_metadata("harmonies_tok_v2")
    net = _make_net(meta)

    fp32_path = tmp_path / "harm_v2_fp32.onnx"
    fp16_path = tmp_path / "harm_v2_fp16.onnx"
    export_onnx(net, fp32_path, input_dim=0)
    convert_onnx_fp16(fp32_path, fp16_path)

    sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])

    states = _collect_states("harmonies_tok_v2", seed=99, plies=25)
    for idx in (0, 8, 18):
        _, feats, _, _ = states[idx]
        x = feats.reshape(1, -1)
        with torch.no_grad():
            pt_pol, pt_val = net(torch.from_numpy(x))
        o32_pol, o32_val = sess32.run(None, {"features": x})
        o16_pol, o16_val = sess16.run(None, {"features": x})
        assert np.allclose(pt_pol.numpy(), o32_pol, atol=1e-4)
        assert np.allclose(pt_val.numpy(), o32_val, atol=1e-4)
        assert np.allclose(pt_pol.numpy(), o16_pol, atol=2e-2)
        assert np.allclose(pt_val.numpy(), o16_val, atol=2e-2)


def test_selfplay_with_fpu_and_td_lambda_rejected(tmp_path: Path):
    torch.manual_seed(21)
    meta = eng.game_metadata("harmonies_tok_v2")
    net = _make_net(meta)
    onnx_path = tmp_path / "harm_v2.onnx"
    export_onnx(net, onnx_path, input_dim=0)

    res = eng.run_concurrent_selfplay_step(
        game_id="harmonies_tok_v2",
        seeds=[777, 778],
        latest_model_path=str(onnx_path),
        num_self_threads=2,
        simulations=16,
        c_puct=1.4,
        world_cap=8,
        fpu_reduction=0.25,
        leaf_batch_size=4,
        max_game_plies=320,
        batch_size=16,
        batch_timeout_us=50,
        max_queue_size=256,
        intra_op_num_threads=1,
        num_inference_threads=1,
        providers=["cpu"],
        search={"algorithm": "puct"},
    )
    assert len(res["episodes"]) == 2
    for ep in res["episodes"]:
        term_z = ep["terminal_z_values"]
        assert len(ep["samples"]) > 10
        for s in ep["samples"]:
            assert np.allclose(s["z_values"], term_z, atol=1e-6)

    with pytest.raises((ValueError, RuntimeError), match="value_target_td_lambda"):
        eng.run_concurrent_selfplay_step(
            game_id="harmonies_tok_v2",
            seeds=[777],
            latest_model_path=str(onnx_path),
            num_self_threads=1,
            simulations=8,
            max_game_plies=320,
            batch_size=8,
            max_queue_size=64,
            providers=["cpu"],
            search={"algorithm": "puct", "value_target_td_lambda": 0.85},
        )
