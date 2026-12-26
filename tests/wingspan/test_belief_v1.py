"""Phase 4B verification suite for WingspanBeliefTracker & AutoregressiveTransformerBeliefNet."""
from __future__ import annotations

import json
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
    TokenTransformerAutoregressiveBeliefNet,
    convert_onnx_fp16,
    create_belief_model_from_config,
    export_belief_onnx,
    validate_belief_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BELIEF_CFG = {
    "type": "autoregressive",
    "backbone": "token_transformer",
    "card_tokens": 206,
    "num_tokens": 230,
    "token_dim": 64,
    "d_model": 64,
    "num_layers": 1,
    "num_heads": 4,
    "ffn_dim": 128,
    "head": [64, 64],
    "activation": "relu",
    "training": {"loss": BELIEF_SEQUENCE_LOSS},
}


def test_wingspan_belief_metadata_and_transformer_config() -> None:
    prod_cfg = json.loads((PROJECT_ROOT / "games/wingspan/config/belief.json").read_text())
    validate_belief_config(prod_cfg)
    with pytest.raises(ValueError, match="divisible"):
        validate_belief_config({**prod_cfg, "num_heads": 5})

    expected_groups = [0] * 26 + [1] * 180
    for gid in ("wingspan", "wingspan_bga", "wingspan_full180"):
        meta = engine.game_metadata(gid)
        assert meta["has_belief_extractor"] is True
        assert meta["belief_feature_dim"] == 230 * 64 == 14720
        assert meta["belief_logit_count"] == 206
        assert meta["belief_sequence_layout"] == {
            "classes": 206,
            "segments": 2,
            "prefix_dim": 620,
            "class_groups": expected_groups,
        }

    layout = engine.game_metadata("wingspan")["belief_sequence_layout"]
    net = create_belief_model_from_config(
        prod_cfg, input_dim=14720, output_dim=206, sequence_layout=layout
    )
    assert isinstance(net, TokenTransformerAutoregressiveBeliefNet)
    assert net.num_tokens == 230 and net.card_tokens == 206 and net.token_dim == 64
    # Untrained model must output exact 0.0 residual logits (= exact uniform deal).
    feats = torch.randn(3, 14720)
    prefix = torch.randn(5, 620)
    pos = torch.tensor([0, 0, 1, 2, 2], dtype=torch.long)
    out = net(feats, prefix, pos)
    assert out.shape == (5, 206)
    assert torch.all(out == 0.0)


def test_transformer_belief_onnx_fp32_fp16_and_sequence_nll_training(tmp_path: Path) -> None:
    layout = engine.game_metadata("wingspan")["belief_sequence_layout"]
    torch.manual_seed(17)
    net = create_belief_model_from_config(
        BELIEF_CFG, input_dim=14720, output_dim=206, sequence_layout=layout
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
    # Verify both segments (0..25 bonuses and 26..205 birds) are populated in selfplay samples.
    assert any(s[1][:, :26].sum() > 0 and s[1][:, 26:].sum() > 0 for s in buffer)

    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3)
    loss0, unif0 = _train_belief_step_sequence(
        net, opt, buffer, layout=layout, batch_size=64, batches_per_step=1, grad_clip=1.0
    )
    assert loss0 == pytest.approx(unif0, abs=1e-4)

    loss_trained, unif_trained = _train_belief_step_sequence(
        net, opt, buffer, layout=layout, batch_size=64, batches_per_step=30, grad_clip=1.0
    )
    assert np.isfinite(loss_trained) and loss_trained < unif_trained - 0.05

    fp32_path = tmp_path / "wingspan_belief_fp32.onnx"
    fp16_path = tmp_path / "wingspan_belief_fp16.onnx"
    export_belief_onnx(net, fp32_path, 14720)
    convert_onnx_fp16(fp32_path, fp16_path)

    sess32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"])
    assert {i.name: i.shape[1] for i in sess32.get_inputs()} == {"features": 14720, "prefix": 620}

    net.eval()
    feats = torch.from_numpy(np.stack([buffer[0][0], buffer[1][0]]))
    for rows in (1, 4, 11):
        pref = torch.randn(rows, 620)
        for p_idx in (0, 1):
            want = net(feats, pref, torch.full((rows,), p_idx, dtype=torch.long)).detach().numpy()
            f_np = feats[p_idx : p_idx + 1].numpy()
            got32 = sess32.run(None, {"features": f_np, "prefix": pref.numpy()})[0]
            got16 = sess16.run(None, {"features": f_np, "prefix": pref.numpy()})[0]
            assert np.allclose(got32, want, atol=1e-4)
            assert np.allclose(got16, want, rtol=5e-3, atol=3e-2)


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
    layout = engine.game_metadata("wingspan")["belief_sequence_layout"]
    torch.manual_seed(99)
    net = create_belief_model_from_config(
        BELIEF_CFG, input_dim=14720, output_dim=206, sequence_layout=layout
    ).eval()
    torch.nn.init.normal_(net.head[-1].weight, std=0.35)
    torch.nn.init.normal_(net.card_bias.weight, std=0.25)
    b_path = tmp_path / "wingspan_belief_tilted.onnx"
    export_belief_onnx(net, b_path, 14720)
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
                bf_before = np.asarray(sess.belief_features(obs), dtype=np.float32).reshape(230, 64)
                act = 280 if 280 in draw_acts else draw_acts[0]
                sess.apply_action(act)
                bf_after = np.asarray(sess.belief_features(obs), dtype=np.float32).reshape(230, 64)
                # Candidate bonus tokens 0..25 cols 51..53 carry tray pass-up / pick behavioral signals
                if not np.allclose(bf_before[:26, 51:54], bf_after[:26, 51:54]):
                    # Mutate opponent hidden bonuses & hidden deck order -> belief_features must not leak!
                    opp_bns = [b for b in range(26) if sess._read_field("bonus_has_card", [cur, b]) == 1]
                    obs_bns = {b for b in range(26) if sess._read_field("bonus_has_card", [obs, b]) == 1}
                    if opp_bns:
                        old_b = opp_bns[0]
                        new_b = next(b for b in range(25, -1, -1) if b not in obs_bns and b not in opp_bns)
                        sess._force_write_field("bonus_has_card", [cur, old_b], 0)
                        sess._force_write_field("bonus_has_card", [cur, new_b], 1)
                    sess._force_write_field("bird_deck", [0], 111)
                    bf_mut = np.asarray(sess.belief_features(obs), dtype=np.float32).reshape(230, 64)
                    assert np.array_equal(bf_after, bf_mut), "Hidden info leaked into 230x64 belief features!"
                    found_passup = True
                    break
            else:
                sess.apply_action(rng.choice(leg))
        if found_passup:
            break
    assert found_passup, "Expected tray pass-up signal change in 230x64 belief features!"


def _advance_past_setup(sess: engine.GameSession, rng: random.Random) -> None:
    while not sess.is_terminal and sess._read_field("phase", []) == 0:
        sess.apply_action(rng.choice(sess.get_legal_actions()))


def test_hidden_tuck_known_to_maybe_survival_and_hand_before_one() -> None:
    # 1. hand_before == 2: tucking a hidden card degrades hand_known_public -> hand_maybe_public (0.5 survival).
    sess = engine.GameSession("wingspan", seed=321)
    rng = random.Random(321)
    _advance_past_setup(sess, rng)

    st0 = sess.get_state_dict()
    p1_hand = list(st0['players'][1]['hand'])
    if not p1_hand:
        cand = next(
            b for b in range(180)
            if b not in st0['players'][0]['hand']
            and b not in st0['tray_birds'] and b not in st0['players'][0]['board_birds']
            and b not in st0['players'][1]['board_birds']
        )
        sess._force_write_field('hand_has_bird', [1, cand], 1)
        p1_hand.append(cand)
    # Trim to 1 private card in seat 1 hand, then draw b_pub from tray so ai_views_ & tracker observe it.
    for extra in p1_hand[1:]:
        sess._force_write_field('hand_has_bird', [1, extra], 0)
    b_priv = p1_hand[0]
    sess._force_write_field('hand_count', [1], 1)
    tray_slot = next(idx for idx, b in enumerate(st0['tray_birds']) if b >= 0)
    b_pub = st0['tray_birds'][tray_slot]
    sess._force_write_field('phase', [], 10)  # kPhaseDrawCards
    sess._force_write_field('current_player', [], 1)
    sess._force_write_field('turn_owner', [], 1)
    sess._force_write_field('pending_count', [], 1)
    sess._force_write_field('resume_point', [], 0)
    sess.apply_action(180 + tray_slot)

    bf_known = np.asarray(sess.belief_features(0), dtype=np.float32).reshape(230, 64)
    assert bf_known[26 + b_pub, 42] == 1.0  # in_known_opp
    assert bf_known[26 + b_pub, 43] == 0.0  # not yet in_maybe_opp

    # Put seat 1 into kPhasePowerTuckFromHand (18) and tuck b_priv.
    if sess._read_field("hab_count", [1, 0]) == 0:
        board_b = next(
            b for b in range(180)
            if b not in (b_pub, b_priv) and b not in st0["players"][0]["hand"]
            and b not in st0["tray_birds"]
        )
        sess._force_write_field("hab_count", [1, 0], 1)
        sess._force_write_field("slot_bird", [1, 0, 0], board_b)
    sess._force_write_field("phase", [], 18)
    sess._force_write_field("current_player", [], 1)
    sess._force_write_field("turn_owner", [], 1)
    sess._force_write_field("active_habitat", [], 0)
    sess._force_write_field("active_slot", [], 0)
    sess._force_write_field("brown_col", [], 0)
    sess._force_write_field("resume_point", [], 0)
    sess.apply_action(b_priv)

    st_after = sess.get_state_dict()
    assert b_pub not in st_after["players"][1]["hand_known_public"]
    assert b_pub in st_after["players"][1]["hand_maybe_public"]
    bf_maybe = np.asarray(sess.belief_features(0), dtype=np.float32).reshape(230, 64)
    assert bf_maybe[26 + b_pub, 42] == 0.0
    assert bf_maybe[26 + b_pub, 43] == 1.0
    assert bf_maybe[26 + b_pub, 44] == pytest.approx(0.5, abs=1e-5)
    assert bf_maybe[26 + b_pub, 45] == pytest.approx(0.25, abs=1e-5)

    # 2. hand_before == 1: tucking the sole remaining card proves b_pub was tucked!
    sess._force_write_field("phase", [], 18)
    sess._force_write_field("current_player", [], 1)
    sess._force_write_field("turn_owner", [], 1)
    sess._force_write_field("active_habitat", [], 0)
    sess._force_write_field("active_slot", [], 0)
    sess._force_write_field("brown_col", [], 0)
    sess._force_write_field("resume_point", [], 0)
    sess._force_write_field("hand_known_public", [1, b_pub], 1)
    sess._force_write_field("hand_maybe_public", [1, b_pub], 0)
    sess.apply_action(b_pub)

    st_empty = sess.get_state_dict()
    assert st_empty["players"][1]["hand_count"] == 0
    assert b_pub in st_empty["bird_known_tucked"]
    assert st_empty["players"][1]["hand_known_public"] == []
    assert st_empty["players"][1]["hand_maybe_public"] == []
    bf_empty = np.asarray(sess.belief_features(0), dtype=np.float32).reshape(230, 64)
    assert bf_empty[26 + b_pub, 41] == 0.0  # excluded from unseen
    assert bf_empty[26 + b_pub, 51] == 1.0  # bird_known_tucked


def test_opponent_bonus_discard_exclusion_sets_rejected_flag() -> None:
    sess = engine.GameSession("wingspan", seed=654)
    rng = random.Random(654)
    _advance_past_setup(sess, rng)

    st = sess.get_state_dict()
    bf0 = np.asarray(sess.belief_features(0), dtype=np.float32).reshape(230, 64)
    used_bns = set(st["players"][0]["bonuses"]) | set(st["players"][1]["bonuses"])
    avail = [b for b in range(26) if b not in used_bns and bf0[b, 42] == 0.0]
    bn_keep, bn_rej = avail[0], avail[1]

    sess._force_write_field("phase", [], 21)  # kPhasePowerChooseBonus
    sess._force_write_field("current_player", [], 1)
    sess._force_write_field("turn_owner", [], 1)
    sess._force_write_field("resume_point", [], 0)
    sess._force_write_field("pending_bonus_choices", [1, 0], bn_keep)
    sess._force_write_field("pending_bonus_choices", [1, 1], bn_rej)
    sess.apply_action(221 + bn_keep)

    bf = np.asarray(sess.belief_features(0), dtype=np.float32).reshape(230, 64)
    assert bf[bn_rej, 42] == 1.0   # explicit rejection flag set on discarded bonus
    assert bf[bn_keep, 42] == 0.0  # kept bonus not marked rejected
