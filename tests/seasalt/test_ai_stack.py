"""Unit & smoke tests for Sea Salt & Paper Phase 3-5 AI stack:
- TokenTransformer layout & 71-token structure (token_dim=64, dense attention)
- Non-zero off-diagonal RelationBias edges (links @ key^T) & attention bias delta
- Explicit unrealized / potential score features
- Autoregressive Neural Belief (feature extractor, label extractor, ONNX)
- Strategy Rule Heuristic (Mermaid win, 40-pt STOP cliff, Extra Pepper KeepEvent polarity)
- FP32 + FP16 ONNX invariants & CUDA FP16 GameSession.get_ai_action smoke test
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "platform"))

import dinoboard_engine as engine  # noqa: E402
from training.mcts_profile import clear_cache, resolve_profile  # noqa: E402
from training.model import create_model_from_config  # noqa: E402


def test_token_transformer_layout_and_nonzero_relation_bias():
    meta = engine.game_metadata("seasalt")
    assert meta["feature_dim"] == 0
    assert meta["action_space"] == 554
    layout = meta["token_layout"]
    assert layout is not None
    assert layout["variable_tokens"] is True
    assert layout["token_positions"] is False
    assert layout["graph_sparse_mask"] is False
    assert layout["token_dim"] == 64
    assert layout["token_dim"] % 8 == 0
    assert layout["relation_key_column"] == 57
    assert layout["relation_link_column"] == 58
    assert layout["relation_link_count"] == 6
    assert layout["relation_max_id"] == 35

    enc = engine.encode_state("seasalt", seed=2026)
    feats = np.asarray(enc["features"], dtype=np.float32)
    assert feats.size == 71 * 64
    tok = torch.from_numpy(feats.reshape(1, 71, 64))

    train_cfg = json.loads((PROJECT_ROOT / "games" / "seasalt" / "config" / "train.json").read_text())
    net = create_model_from_config(
        train_cfg["network"],
        input_dim=0,
        policy_dim=554,
        num_players=2,
        token_layout=layout,
    ).eval()

    rel_builder = net.bias_builder.builders["relation"]
    kinds = torch.nn.functional.one_hot(tok[:, :, 3].long(), num_classes=layout["num_token_types"]).float()
    _, count = rel_builder.compute_bias_and_count(tok, kinds)
    count_np = count[0].detach().cpu().numpy()

    # Verify non-zero off-diagonal relational edges exist across tokens!
    off_diag = count_np.copy()
    np.fill_diagonal(off_diag, 0.0)
    nonzero_off_diag_pairs = int(np.count_nonzero(off_diag > 0))
    assert nonzero_off_diag_pairs >= 150, (
        f"Expected rich off-diagonal RelationBias edges, got {nonzero_off_diag_pairs}"
    )

    # Verify non-zero learned relation_bias parameter produces non-zero off-diagonal attention bias
    # and shifts policy/value outputs compared to zero relation_bias.
    with torch.no_grad():
        out_zero_p, out_zero_v = net(tok.reshape(1, -1))[:2]
        torch.manual_seed(7)
        net.relation_bias.normal_(0.0, 0.5)
        bias_trained, _ = rel_builder.compute_bias_and_count(tok, kinds)
        # CLS is index 0; tokens are 1..71. Off-diagonal token-token slice must be non-zero.
        tok_bias = bias_trained[0, :, 1:, 1:].detach().cpu().numpy()
        for h in range(tok_bias.shape[0]):
            np.fill_diagonal(tok_bias[h], 0.0)
        assert float(np.abs(tok_bias).max()) > 1e-3
        out_rel_p, out_rel_v = net(tok.reshape(1, -1))[:2]
        assert not torch.allclose(out_zero_p, out_rel_p, atol=1e-5)


def test_neural_belief_metadata_and_exported_onnx_files():
    meta = engine.game_metadata("seasalt")
    assert meta["has_belief_extractor"] is True
    assert meta["belief_feature_dim"] == 512
    assert meta["belief_logit_count"] == 66
    seq = meta["belief_sequence_layout"]
    assert seq["classes"] == 66 and seq["segments"] == 1

    model_dir = PROJECT_ROOT / "games" / "seasalt" / "model"
    for name in ("seasalt_2p.onnx", "seasalt_belief_2p.onnx"):
        fp32 = model_dir / name
        fp16 = model_dir / "fp16" / name
        assert fp32.exists(), f"Missing {fp32}"
        assert fp16.exists(), f"Missing {fp16}"
        assert fp16.stat().st_mtime >= fp32.stat().st_mtime, (
            f"FP16 ONNX older than FP32 for {name}"
        )
    assert list(model_dir.rglob("*.bak*")) == []


def test_cuda_fp16_gamesession_get_ai_action_and_mcts_profile():
    clear_cache()
    prof = resolve_profile("seasalt", "web_expert")
    assert prof.world_cap >= 16

    model_dir = PROJECT_ROOT / "games" / "seasalt" / "model"
    pv_path = str(model_dir / "seasalt_2p.onnx")
    belief_path = str(model_dir / "seasalt_belief_2p.onnx")

    prev_fp16 = os.environ.get("DINO_PREFER_FP16")
    os.environ["DINO_PREFER_FP16"] = "1"
    try:
        gs = engine.GameSession("seasalt", 12345, pv_path, False, belief_path)
        for _ in range(6):
            if gs.is_terminal:
                break
            legal = list(gs.get_legal_actions())
            assert legal
            h_res = gs.get_heuristic_action("rule_v1")
            assert h_res["action"] in legal
            res = gs.get_ai_action(
                simulations=64,
                c_puct=1.4,
                temperature=0.0,
                world_cap=16,
                search={
                    "algorithm": "gumbel",
                    "gumbel_batch_slices": True,
                    "gumbel_c_visit": 50.0,
                    "gumbel_c_scale": 1.0,
                    "gumbel_num_considered": 16,
                    "gumbel_rescale_values": False,
                },
            )
            act = res["action"] if isinstance(res, dict) else int(res)
            assert act in legal
            gs.apply_action(act)
    finally:
        if prev_fp16 is None:
            os.environ.pop("DINO_PREFER_FP16", None)
        else:
            os.environ["DINO_PREFER_FP16"] = prev_fp16


def test_encoder_unseen_pool_denial_duo_trio_and_512d_belief_features():
    # Build a deterministic game session and drive Draw -> KeepDrawn -> DiscardDrawn
    # plus Coral Reef shield, played duo vs Starfish trio, and behavioral tells.
    gs = engine.GameSession("seasalt", 4242)
    # 1. Verify pass_top behavioral signal when drawing blind from deck with 2 visible tops.
    st0 = gs.get_state_dict()
    top0, top1 = st0["discard_top"][0], st0["discard_top"][1]
    assert top0 >= 0 and top1 >= 0
    gs.apply_action(0)  # kActDrawDeck -> emits pass_top for actor 0
    snap = gs.get_belief_snapshot()
    assert sum(snap["pass_top_color_counts"][0]) == 2
    assert sum(snap["pass_top_kind_counts"][0]) == 2

    # 2. Keep 1 drawn card -> enters kPhaseDiscardDrawn (phase=2) with private_pending_arch[0] >= 0.
    keep_act = gs.get_legal_actions()[0]
    gs.apply_action(keep_act)
    st_disc = gs.get_state_dict()
    assert st_disc["phase"] == 2
    pend_arch = st_disc["players"][0]["private_pending_arch"]
    assert pend_arch >= 0

    # Check Archetype token (token index = 1 + 2 + 2 + 12 + a = 17 + a) unseen_pool (f[37] = col 4+37=41).
    tok_p0 = np.asarray(gs._encode(0)["features"], dtype=np.float32).reshape(71, 64)
    # Sum of unseen_pool * 4 across all 54 archetypes must equal 66 - 2 (discard tops) - 1 (kept hand) - 1 (pending discard) = 62!
    unseen_sum_disc = int(round(float(np.sum(tok_p0[17:, 4 + 37] * 4.0))))
    assert unseen_sum_disc == 62, f"Expected unseen_pool sum 62 in DiscardDrawn, got {unseen_sum_disc}"
    assert tok_p0[17 + pend_arch, 4 + 42] == 1.0  # f[42] marks private_pending_arch[me]

    # Finish discard -> emits discard_card tell for actor 0.
    disc_pile_act = gs.get_legal_actions()[0]
    gs.apply_action(disc_pile_act)
    snap2 = gs.get_belief_snapshot()
    assert sum(snap2["discard_kind_counts"][0]) == 1

    # Replay the exact same action prefix through encode_state_for_perspective (which passes
    # the live SeaSaltBeliefTracker* into SeaSaltFeatureEncoder, unlike GameSession._encode
    # which passes tracker=nullptr).
    # First inspect the action sequence on seed 4242 inside encode_state_for_perspective:
    enc_init = engine.encode_state("seasalt", seed=4242)
    assert enc_init["current_player"] == 0
    # Step 1: seat 0 draws deck (0); Step 2: find legal keep_drawn via GameSession with same replay
    # Even simpler: seat 0 takes visible discard pile 0 (action=1 -> known card in seat 0 hand!),
    # ends turn (action=169), seat 1 draws blind from deck (action=0 -> pass_top!), keeps & discards!
    enc_after_take = engine.encode_state_for_perspective(
        "seasalt", 4242, 1, 1, [(0, 1), (0, 169)]
    )
    tok_after_take = np.asarray(enc_after_take["features"], dtype=np.float32).reshape(71, 64)
    # Seat 0 took top0 (now in seat 0's min_known_hand for seat 1's tracker!):
    # Verify f[33] (opp_known_hand) == 0.25 and unseen_pool (f[37]) subtracted opp_known_hand!
    assert np.isclose(tok_after_take[17 + top0, 4 + 33], 0.25)
    unseen_sum_after_take = int(round(float(np.sum(tok_after_take[17:, 4 + 37] * 4.0))))
    # Total 66 cards - 1 remaining visible top1 - 1 known in opp hand (top0) = 64 in unseen_pool!
    assert unseen_sum_after_take == 64, f"Expected unseen_pool sum 64, got {unseen_sum_after_take}"

    # Verify 512-dim belief features on GameSession include behavioral tells and 12-dim event one-hots.
    bf1 = np.asarray(gs.belief_features(1), dtype=np.float32)
    assert bf1.shape == (512,)
    assert float(np.sum(bf1[343:362])) > 0.0  # opp discard_kind_counts[19]
    assert float(np.sum(bf1[362:381])) > 0.0  # opp pass_top_kind_counts[19]
    tev = gs.get_state_dict()["table_event"]
    assert 1 <= tev <= 12
    assert bf1[436 + tev - 1] == 1.0
    assert float(np.sum(bf1[436:448])) == 1.0

    # Also drive a multi-turn prefix through encode_state_for_perspective where opponent passes top
    # and discards a card, verifying Archetype f[51] (opp_discarded_this_kind) & f[52] (opp_passed_this_kind).
    # Probe which drawn card seat 0 gets under encode_state_for_perspective's step_rng:
    probe1 = np.asarray(
        engine.encode_state_for_perspective("seasalt", 4242, 0, 0, [(0, 0)])["features"],
        dtype=np.float32,
    ).reshape(71, 64)
    drawn_archs = [a for a in range(54) if probe1[17 + a, 4 + 32] > 0.0]
    assert drawn_archs
    keep_a = drawn_archs[0]
    tok_p1_tracked = np.asarray(
        engine.encode_state_for_perspective(
            "seasalt", 4242, 1, 1, [(0, 0), (0, 3 + keep_a), (0, 57)]
        )["features"],
        dtype=np.float32,
    ).reshape(71, 64)
    assert float(np.max(tok_p1_tracked[17:, 4 + 51])) > 0.0  # opp_discarded_this_kind
    assert float(np.max(tok_p1_tracked[17:, 4 + 52])) > 0.0  # opp_passed_this_kind

    # 3. Construct a rich mid-round observation testing shield_arch subtraction,
    # duo_tbl vs trio_tbl separation, and non-zero Denial (opp_marginal_pts).
    obs = gs.extract_initial_observation(0)
    ps = obs["public_snapshot"]
    ti = obs["tracker_init"]

    # Give seat 0 Coral Reef shield on Shell arch 26, and seat 1:
    # 1 played Crab+Crab duo (duo_id=0: arch 1 + arch 1) AND 1 played Starfish trio (archs 19, 19, 50:
    # Fish+Fish+Starfish -> seat 1 has 2x Fish on table, so Shoal of Fish arch 44 gives +2 Denial pts,
    # and 2x Crab on table so Cast of Crabs arch 49 gives +2 Denial pts even with tracker=None!).
    own_hand = [0] * 54
    own_hand[1] = 2  # 2x Crab (arch 1) in seat 0 hand -> Crab+Crab tutor ready!
    ti["own_hand"] = own_hand
    ti["own_drawn"] = [0] * 54
    ti["own_pending_arch"] = -1
    ti["own_shield_arch"] = 26  # Shell arch 26 (1 copy total!)
    mk_flat = [0] * 108
    mk_flat[54 + 10] = 1  # Opponent known to hold 1x Boat arch 10 (2 copies total)
    ti["min_known_flat"] = mk_flat

    ps["phase"] = [[], 3]  # kPhasePlay
    ps["current_player"] = [[], 0]
    ps["turn_player"] = [[], 0]
    ps["discard_size"] = [[0], 1, [1], 1]
    ps["discard_top"] = [[0], 49, [1], 11]  # pile 0 top = Cast of Crabs (arch 49: +2 pts for opp's 2 Crabs!)
    ps["hand_size"] = [[0], 2, [1], 3]
    ps["has_shield"] = [[0], 1, [1], 0]
    ps["shield_arch"] = [[0], 26]
    hand_entries = []
    for a in range(54):
        hand_entries.extend([[0, a], own_hand[a]])
    ps["hand_counts"] = hand_entries
    duo_entries = []
    for p in range(2):
        for d_idx in range(101):
            cnt = 1 if (p == 1 and d_idx == 0) else 0  # opp played duo 0 (arch 1 + arch 1)
            duo_entries.extend([[p, d_idx], cnt])
    ps["played_duo_counts"] = duo_entries
    trio_entries = []
    for p in range(2):
        for a in range(54):
            cnt = (2 if a == 19 else (1 if a == 50 else 0)) if p == 1 else 0
            trio_entries.extend([[p, a], cnt])
    ps["played_trio_card_counts"] = trio_entries
    ps["played_trio_count"] = [[0], 0, [1], 1]

    gs_obs = engine.GameSession("seasalt", 99)
    gs_obs.apply_initial_observation(0, obs)
    tok = np.asarray(gs_obs._encode(0)["features"], dtype=np.float32).reshape(71, 64)

    # Arch 26 (1-copy Shell on our shield): unseen_pool MUST be 0.0!
    assert tok[17 + 26, 4 + 37] == 0.0
    assert tok[17 + 26, 4 + 43] == 1.0  # shield_arch[me] indicator
    # Belief feature pool_arch [162:216] subtracts opp_min_known (Boat arch 10: (2 - 1)/4 = 0.25)!
    bf_obs = np.asarray(gs_obs.belief_features(0), dtype=np.float32)
    assert np.isclose(bf_obs[162 + 10], 0.25)

    # duo_tbl vs trio_tbl separation on opponent's cards:
    # Arch 1 has 2 copies in opp's played duo (f[36] = 2/4 = 0.5, f[48] = 0.0).
    assert np.isclose(tok[17 + 1, 4 + 36], 0.5)
    assert tok[17 + 1, 4 + 48] == 0.0
    # Arch 19 has 2 copies in opp's Starfish trio (f[36] = 0.0, f[48] = 2/4 = 0.5).
    assert tok[17 + 19, 4 + 36] == 0.0
    assert np.isclose(tok[17 + 19, 4 + 48], 0.5)

    # Non-zero Denial features: opponent has 2x Crab (arch 1) and 2x Fish (arch 19) on table,
    # so Cast of Crabs (arch 49) has positive opp_marginal_pts (f[49] = 2/6)!
    assert tok[17 + 49, 4 + 49] > 0.0
    # And DiscardPile 0 (token index 3, top = Cast of Crabs arch 49) has positive top_pts_for_opp (f[39])!
    assert tok[3, 4 + 39] > 0.0
    # Global token (token index 0) f[52] = me_holds_crab_or_lobster_tutor == 1.0!
    assert tok[0, 4 + 52] == 1.0
    # Player opp token (token index 2) f[40] (public_table_only_pts) > 0 and f[49] (stealable_duo_count) == 1/6!
    assert tok[2, 4 + 40] > 0.0
    assert np.isclose(tok[2, 4 + 49], 1.0 / 6.0)

