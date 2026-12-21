"""Phase 4B verification suite for WingspanBeliefTracker & AutoregressiveTransformerBeliefNet."""
from __future__ import annotations

import random

from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

import dinoboard_engine as engine
from conftest import assert_api_belief_matches_selfplay, get_test_model
from training.belief_train import _train_belief_step_sequence
from training.model import (
    BELIEF_SEQUENCE_LOSS,
    AutoregressiveTransformerBeliefNet,
    convert_onnx_fp16,
    create_belief_model_from_config,
    export_belief_onnx,
    validate_belief_config,
)

BELIEF_CFG = {
    "type": "autoregressive",
    "backbone": "token_transformer",
    "token_dim": 64,
    "d_model": 128,
    "num_layers": 2,
    "num_heads": 4,
    "ffn_dim": 256,
    "head": [128, 128],
    "activation": "relu",
    "training": {"loss": BELIEF_SEQUENCE_LOSS},
}


def test_wingspan_belief_metadata_and_transformer_config() -> None:
    for gid in ("wingspan", "wingspan_bga", "wingspan_full180"):
        meta = engine.game_metadata(gid)
        assert meta["has_belief_extractor"] is True
        assert meta["belief_feature_dim"] == 32 * 64 == 2048
        assert meta["belief_logit_count"] == 26
        assert meta["belief_sequence_layout"] == {"classes": 26, "segments": 1, "prefix_dim": 53}

    validate_belief_config(BELIEF_CFG)
    with pytest.raises(ValueError, match="divisible"):
        validate_belief_config({**BELIEF_CFG, "num_heads": 5})

    layout = {"classes": 26, "segments": 1, "prefix_dim": 53}
    net = create_belief_model_from_config(
        BELIEF_CFG, input_dim=2048, output_dim=26, sequence_layout=layout
    )
    assert isinstance(net, AutoregressiveTransformerBeliefNet)
    assert net.num_tokens == 32 and net.token_dim == 64
    # Untrained model must output exact 0.0 residual logits (= exact uniform deal).
    feats = torch.randn(3, 2048)
    prefix = torch.randn(5, 53)
    pos = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
    out = net(feats, prefix, pos)
    assert out.shape == (5, 26)
    assert torch.all(out == 0.0)


def test_transformer_belief_onnx_fp32_fp16_and_sequence_nll_training(tmp_path: Path) -> None:
    layout = {"classes": 26, "segments": 1, "prefix_dim": 53}
    torch.manual_seed(17)
    net = create_belief_model_from_config(
        BELIEF_CFG, input_dim=2048, output_dim=26, sequence_layout=layout
    )
    # Harvest real belief samples from Wingspan selfplay.
    pv_path = get_test_model("wingspan")
    buffer: deque = deque()
    for seed in range(6):
        ep = engine.run_selfplay_episode(
            game_id="wingspan", seed=100 + seed, model_path=pv_path, simulations=6, max_game_plies=90
        )
        for bs in ep["belief_samples"]:
            hc = np.asarray(bs["hand_counts"], dtype=np.int32)
            if hc.sum() > 0:
                buffer.append((
                    np.asarray(bs["features"], dtype=np.float32),
                    hc,
                    np.asarray(bs["remaining"], dtype=np.int32),
                    None,
                ))
    assert len(buffer) >= 80

    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3)
    loss0, unif0 = _train_belief_step_sequence(
        net, opt, buffer, layout=layout, batch_size=64, batches_per_step=1, grad_clip=1.0
    )
    assert loss0 == pytest.approx(unif0, abs=1e-4)

    loss_trained, unif_trained = _train_belief_step_sequence(
        net, opt, buffer, layout=layout, batch_size=64, batches_per_step=40, grad_clip=1.0
    )
    assert np.isfinite(loss_trained) and loss_trained < unif_trained - 0.05

    fp32_path = tmp_path / "wingspan_belief_fp32.onnx"
    fp16_path = tmp_path / "wingspan_belief_fp16.onnx"
    export_belief_onnx(net, fp32_path, 2048)
    convert_onnx_fp16(fp32_path, fp16_path)

    sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    assert {i.name: i.shape[1] for i in sess32.get_inputs()} == {"features": 2048, "prefix": 53}

    net.eval()
    feats = torch.from_numpy(np.stack([buffer[0][0], buffer[1][0]]))
    for rows in (1, 4, 11):
        pref = torch.randn(rows, 53)
        for p_idx in (0, 1):
            want = net(feats, pref, torch.full((rows,), p_idx, dtype=torch.long)).detach().numpy()
            f_np = feats[p_idx : p_idx + 1].numpy()
            got32 = sess32.run(None, {"features": f_np, "prefix": pref.numpy()})[0]
            got16 = sess16.run(None, {"features": f_np, "prefix": pref.numpy()})[0]
            assert np.allclose(got32, want, atol=1e-4)
            assert np.allclose(got16, want, atol=2e-2)


def _assert_zero_card_duplication(state: dict) -> None:
    """Verify exact 0-duplicate conservation of all bird and bonus cards in a sampled world."""
    p0, p1 = state["players"][0], state["players"][1]
    inc_lang = int(state.get("include_lang_bonuses", 1))
    pow_mode = int(state.get("powerful_birds_mode", 2))
    inc_swift = int(state.get("include_swift_start", 1))

    expected_bonuses = (
        list(range(26)) if inc_lang != 0 else [b for b in range(26) if b not in (0, 5, 12, 18)]
    )
    banned_birds: set[int] = set()
    if pow_mode >= 1:
        banned_birds.update({53, 62, 76, 96})
    if pow_mode >= 2:
        banned_birds.add(163)
    if inc_swift == 0:
        banned_birds.update(range(170, 180))
    expected_deck_total = 180 - len(banned_birds)

    # 1. Bonus cards: all enabled bonus cards must appear exactly once.
    all_bonuses = (
        list(p0["bonuses"])
        + list(p1["bonuses"])
        + list(p0["setup_dealt_bonuses"])
        + list(p1["setup_dealt_bonuses"])
        + list(p0["pending_bonus_choices"])
        + list(p1["pending_bonus_choices"])
        + list(state["_test_bonus_deck"])
        + list(state["_test_bonus_discard"])
    )
    assert len(all_bonuses) == len(expected_bonuses), (
        f"bonus count {len(all_bonuses)} != {len(expected_bonuses)}"
    )
    assert sorted(all_bonuses) == expected_bonuses, (
        f"duplicate/missing bonus: {sorted(all_bonuses)} vs {expected_bonuses}"
    )

    # 2. Bird cards: zero duplicates across hands, setup, board, tray, display, pending, deck, discard.
    board_and_pending = set(p0["board_birds"]) | set(p1["board_birds"])
    if state["pending_bird"] >= 0:
        board_and_pending.add(state["pending_bird"])
    tray = [b for b in state["tray_birds"] if b >= 0]
    disp = [b for b in state["display_birds"] if b >= 0]

    non_board_zones = (
        list(p0["hand"])
        + list(p1["hand"])
        + list(p0["setup_dealt_birds"])
        + list(p1["setup_dealt_birds"])
        + tray
        + disp
        + list(state["_test_bird_deck"])
        + list(state["_test_bird_discard"])
    )
    assert not ((board_and_pending | set(non_board_zones)) & banned_birds), "disabled bird appeared!"
    assert len(non_board_zones) == len(set(non_board_zones)), "duplicate bird in non-board zones!"
    assert not (board_and_pending & set(non_board_zones)), "board/pending bird duplicated in hand/deck/discard!"
    total_accounted = len(board_and_pending) + len(non_board_zones) + p0["tucked_total"] + p1["tucked_total"]
    assert total_accounted == expected_deck_total, (
        f"bird conservation mismatch: {total_accounted} != {expected_deck_total}"
    )


def test_zero_card_duplication_across_240_simulated_worlds() -> None:
    worlds_checked = 0
    phases_seen: set[int] = set()
    for seed in range(1, 21):
        for plies in (0, 2, 5, 6, 18, 45, 90, 140):
            r = engine.test_belief_tracker("wingspan", seed=seed, plies=plies, randomize_trials=3)
            orig = r["original_state"]
            if orig["is_terminal"]:
                continue
            phases_seen.add(orig["phase"])
            for ts in r["trial_states"]:
                _assert_zero_card_duplication(ts)
                worlds_checked += 1
    assert worlds_checked >= 200
    assert 0 in phases_seen and 1 in phases_seen


def test_ismcts_search_with_transformer_belief_across_setup_and_midgame(tmp_path: Path) -> None:
    layout = {"classes": 26, "segments": 1, "prefix_dim": 53}
    torch.manual_seed(99)
    net = create_belief_model_from_config(
        BELIEF_CFG, input_dim=2048, output_dim=26, sequence_layout=layout
    ).eval()
    torch.nn.init.normal_(net.head[-1].weight, std=0.35)
    b_path = tmp_path / "wingspan_belief_tilted.onnx"
    export_belief_onnx(net, b_path, 2048)
    pv_path = get_test_model("wingspan")

    # 1. Search across all 6 simultaneous setup plies and mid-game plies with neural belief net.
    gs = engine.GameSession("wingspan", seed=77, model_path=pv_path, belief_model_path=str(b_path))
    for ply in range(28):
        if gs.is_terminal:
            break
        legal = gs.get_legal_actions()
        if len(legal) > 1 and ply in (0, 1, 2, 3, 4, 5, 6, 12, 20, 27):
            res = gs.get_ai_action(simulations=16, temperature=0.0)
            assert res["action"] in legal
        else:
            res = {"action": legal[0]}
        gs.apply_action(res["action"])
        st = gs.get_state_dict()
        snap = gs.get_belief_snapshot()
        assert set(snap["known_hand_p0"]) <= set(st["players"][0]["hand"])
        assert set(snap["known_hand_p1"]) <= set(st["players"][1]["hand"])

    # 2. Deterministic full selfplay episode parity with belief_model_path + API observation match.
    kw = dict(
        game_id="wingspan",
        seed=51,
        model_path=pv_path,
        belief_model_path=str(b_path),
        simulations=8,
        max_game_plies=220,
        dirichlet_alpha=0.0,
        dirichlet_epsilon=0.0,
    )
    ep_a = engine.run_selfplay_episode(**kw)
    ep_b = engine.run_selfplay_episode(**kw)
    assert ep_a["total_plies"] >= 100
    assert [s["action_id"] for s in ep_a["samples"]] == [s["action_id"] for s in ep_b["samples"]]

    assert_api_belief_matches_selfplay(
        "wingspan",
        ["phase", "round", "public_vp", "cubes_left", "hand_counts", "bonus_counts", "tray_birds"],
        perspective=0,
        seed_gt=42,
        seed_ai=9999,
        plies=80,
        simulations=10,
    )


def test_64d_belief_tray_passup_tracking_and_zero_hidden_leakage() -> None:
    found_passup = False
    for sd in range(700, 740):
        sess = engine.GameSession("wingspan", seed=sd)
        rng = random.Random(sd)
        while not sess.is_terminal:
            cur = sess.current_player
            leg = sess.get_legal_actions()
            # Action 280 = kActDrawDeck, 180..182 = tray draw
            draw_acts = [a for a in leg if a == 280 or 180 <= a < 183]
            tray_birds = [sess._read_field("tray_birds", [i]) for i in range(3)]
            if draw_acts and sum(1 for tb in tray_birds if tb >= 0) >= 2:
                obs = 1 - cur
                bf_before = np.asarray(sess.belief_features(obs), dtype=np.float32).reshape(32, 64)
                act = 280 if 280 in draw_acts else draw_acts[0]
                sess.apply_action(act)
                bf_after = np.asarray(sess.belief_features(obs), dtype=np.float32).reshape(32, 64)
                # Candidate bonus tokens 6..31 cols 44..63 carry tray pass-up / hypergeom / behavioral signals
                if not np.allclose(bf_before[6:, 44:55], bf_after[6:, 44:55]):
                    # Mutate opponent hidden bonuses & hidden deck order -> belief_features must not leak!
                    opp_bns = [b for b in range(26) if sess._read_field("bonus_has_card", [cur, b]) == 1]
                    obs_bns = {b for b in range(26) if sess._read_field("bonus_has_card", [obs, b]) == 1}
                    if opp_bns:
                        old_b = opp_bns[0]
                        new_b = next(b for b in range(25, -1, -1) if b not in obs_bns and b not in opp_bns)
                        sess._force_write_field("bonus_has_card", [cur, old_b], 0)
                        sess._force_write_field("bonus_has_card", [cur, new_b], 1)
                    sess._force_write_field("bird_deck", [0], 111)
                    bf_mut = np.asarray(sess.belief_features(obs), dtype=np.float32).reshape(32, 64)
                    assert np.array_equal(bf_after, bf_mut), "Hidden info leaked into 64d belief features!"
                    found_passup = True
                    break
            else:
                sess.apply_action(rng.choice(leg))
        if found_passup:
            break
    assert found_passup, "Expected tray pass-up signal change in 64d belief features!"
