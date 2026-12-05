"""Tests for harmonies_tok_v2 (multi-board 2D dense token encoder + market spatial fits + type_pool + symmetry + ONNX fp16)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

import dinoboard_engine as eng
from training.model import (
    RelativePositionBias,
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


def test_layout_and_multiboard_positions():
    meta_v1 = eng.game_metadata("harmonies_tok")
    meta_v2 = eng.game_metadata("harmonies_tok_v2")
    tl1 = meta_v1["token_layout"]
    tl2 = meta_v2["token_layout"]

    assert meta_v2["action_space"] == 988
    assert meta_v2["num_players"] == 2
    assert meta_v2["score_breakdown_categories"] == 6
    assert tl2["variable_tokens"] is True
    assert tl2["token_positions"] is True
    assert tl2["num_token_types"] == 7
    assert tl2["graph_sparse_mask"] is False
    assert tl2["relation_key_column"] == -1

    # Same seed midgame state: v2 keeps all 25 OppCell tokens (same token count as v1).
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
    assert f1.shape[0] == f2.shape[0]

    # Verify board-group ids in header col 4: Cell(4) & Cube(6) = 1, OppCell(5) = 2, others = 0.
    types = f2[:, 3].astype(int)
    grps = f2[:, 4]
    cell_mask = types == 4
    opp_mask = types == 5
    cube_mask = types == 6
    other_mask = ~(cell_mask | opp_mask | cube_mask)
    assert cell_mask.sum() == 25
    assert opp_mask.sum() == 25
    assert np.all(grps[cell_mask] == 1.0)
    assert np.all(grps[opp_mask] == 2.0)
    if cube_mask.any():
        assert np.all(grps[cube_mask] == 1.0)
    assert np.all(grps[other_mask] == 0.0)

    # Verify RelativePositionBias isolates board group 1 from board group 2 while
    # sharing the exact 2D hex offset buckets within each board.
    rpb = RelativePositionBias(rel_radius=6, num_heads=4)
    idx = rpb.relative_index(torch.from_numpy(f2).unsqueeze(0))[0].numpy()  # [S+1, S+1]
    cell_idx = np.where(cell_mask)[0] + 1
    opp_idx = np.where(opp_mask)[0] + 1
    my_my = idx[np.ix_(cell_idx, cell_idx)]
    opp_opp = idx[np.ix_(opp_idx, opp_idx)]
    my_opp = idx[np.ix_(cell_idx, opp_idx)]
    opp_my = idx[np.ix_(opp_idx, cell_idx)]
    assert np.all(my_my > 0)
    assert np.array_equal(my_my, opp_opp), "OppCell 2D relative offsets must match Cell 2D offsets"
    assert np.all(my_opp == 0) and np.all(opp_my == 0), "cross-board pairs must map to bucket 0"


def test_market_card_spatial_fits():
    meta_v2 = eng.game_metadata("harmonies_tok_v2")
    tl2 = meta_v2["token_layout"]
    states = _collect_states("harmonies_tok_v2", seed=303, plies=40)
    assert len(states) > 20
    _, feats, _, layout = states[-1]
    tok = feats.reshape(-1, tl2["token_dim"])
    header = layout["header"]

    card_desc = {f[0]: f[1] for t in layout["types"] if t["name"] == "card" for f in t["features"]}
    cell_desc = {f[0]: f[1] for t in layout["types"] if t["name"] == "cell" for f in t["features"]}

    cards = tok[tok[:, 3] == 3]
    mkt_cards = cards[cards[:, header + card_desc["market"]] > 0.5]
    assert len(mkt_cards) > 0
    # Market cards are sorted by entity (card_id) and carry one-hot mkt_rank[m].
    cids = [int(c[1]) for c in mkt_cards]
    assert cids == sorted(cids)
    for m, row in enumerate(mkt_cards):
        ranks = row[header + card_desc["mkt_rank"]:header + card_desc["mkt_rank"] + 5]
        expected = np.zeros(5, dtype=np.float32)
        expected[m] = 1.0
        assert np.allclose(ranks, expected)

    # Cell mkt_ready[m] sum across 25 cells must match market card's ready * 25.
    cells = tok[tok[:, 3] == 4]
    assert len(cells) == 25
    any_spatial = False
    for m, row in enumerate(mkt_cards):
        card_ready = row[header + card_desc["ready"]] * 25.0
        cell_ready_sum = cells[:, header + cell_desc["mkt_ready"] + m].sum()
        assert cell_ready_sum == pytest.approx(card_ready, abs=1e-4)
        if cells[:, header + cell_desc["mkt_part"] + m].sum() > 0 or cells[:, header + cell_desc["mkt_missing"] + m].sum() > 0:
            any_spatial = True
    assert any_spatial, "expected non-zero market card spatial fits on midgame cells"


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
            # Verify OppCell (group 2) coordinates also transformed under non-identity symmetry.
            if g_idx > 0:
                t0 = x0.reshape(-1, tl["token_dim"])
                tg = xg.reshape(-1, tl["token_dim"])
                opp = t0[:, 3] == 5
                assert np.all(tg[opp, 4] == 2.0)
                assert not np.array_equal(t0[opp, 5:7], tg[opp, 5:7])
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
    # Use non-zero relative position bias so multi-board isolation is exercised in ONNX too.
    with torch.no_grad():
        for b in net.bias_builder.builders.values():
            if isinstance(b, RelativePositionBias):
                b.rel_bias.normal_(mean=0.0, std=0.2)

    fp32_path = tmp_path / "harm_v2_fp32.onnx"
    fp16_path = tmp_path / "harm_v2_fp16.onnx"
    export_onnx(net, fp32_path, input_dim=0)
    convert_onnx_fp16(fp32_path, fp16_path)

    sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])

    states = _collect_states("harmonies_tok_v2", seed=99, plies=25)
    xs = [states[idx][1] for idx in (0, 8, 18)]
    for x_flat in xs:
        x = x_flat.reshape(1, -1)
        with torch.no_grad():
            pt_pol, pt_val = net(torch.from_numpy(x))
        o32_pol, o32_val = sess32.run(None, {"features": x})
        o16_pol, o16_val = sess16.run(None, {"features": x})
        assert np.allclose(pt_pol.numpy(), o32_pol, atol=1e-4)
        assert np.allclose(pt_val.numpy(), o32_val, atol=1e-4)
        assert np.allclose(pt_pol.numpy(), o16_pol, atol=2e-2)
        assert np.allclose(pt_val.numpy(), o16_val, atol=2e-2)

    # Padded multi-sample batch parity in ONNX.
    max_len = max(len(x_flat) for x_flat in xs)
    bx = np.zeros((len(xs), max_len), dtype=np.float32)
    for i, x_flat in enumerate(xs):
        bx[i, :len(x_flat)] = x_flat
    b32_pol, b32_val = sess32.run(None, {"features": bx})
    for i, x_flat in enumerate(xs):
        s_pol, s_val = sess32.run(None, {"features": x_flat.reshape(1, -1)})
        assert np.allclose(b32_pol[i], s_pol[0], atol=1e-4)
        assert np.allclose(b32_val[i], s_val[0], atol=1e-4)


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
