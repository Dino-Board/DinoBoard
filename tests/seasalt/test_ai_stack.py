"""Unit & smoke tests for Sea Salt & Paper V2 AI stack:
- V2 TokenTransformer layout (87x64 tokens: Color [71..81], Belief [82..86], card->color RelationBias)
- V1 backward compatibility ("seasalt_v1": 71x64 tokens, 512-dim belief, shipped V1 ONNX FP32/FP16)
- V2 Autoregressive TokenTransformer Neural Belief (96x64 = 6144-dim features, labels, ONNX)
- V2 P0 deductions: singleton buried Crab collapse, LIFO second_from_top, Water Rodeo & Shark peeked_opp_hand
- score_breakdown_categories == 6 sum identity & score_breakdown_head training smoke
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
from training.model import create_model_from_config, export_onnx  # noqa: E402

_V2_VARIANTS = ("seasalt", "seasalt_base", "seasalt_salt", "seasalt_pepper", "seasalt_full")


def test_token_transformer_layout_and_nonzero_relation_bias():
    train_cfg = json.loads((PROJECT_ROOT / "games" / "seasalt" / "config" / "train.json").read_text())
    for gid in _V2_VARIANTS:
        meta = engine.game_metadata(gid)
        assert meta["feature_dim"] == 0
        assert meta["action_space"] == 554
        assert meta["score_breakdown_categories"] == 6
        layout = meta["token_layout"]
        assert layout is not None
        assert layout["variable_tokens"] is True
        assert layout["token_positions"] is False
        assert layout["graph_sparse_mask"] is False
        assert layout["token_dim"] == 64
        assert layout["num_token_types"] == 7
        assert layout["num_entity_ids"] == 87
        assert layout["relation_key_column"] == 57
        assert layout["relation_link_column"] == 58
        assert layout["relation_link_count"] == 6
        assert layout["relation_max_id"] == 46
        enc = engine.encode_state(gid, seed=2026)
        feats = np.asarray(enc["features"], dtype=np.float32)
        assert feats.size == 87 * 64
        tok_np = feats.reshape(87, 64)
        assert np.all(tok_np[71:82, 3] == 5.0)  # kTokColor
        assert np.all(tok_np[82:87, 3] == 6.0)  # kTokBelief

    v1_meta = engine.game_metadata("seasalt_v1")
    assert v1_meta["token_layout"]["num_entity_ids"] == 71
    assert v1_meta["token_layout"]["num_token_types"] == 5
    assert v1_meta["token_layout"]["relation_max_id"] == 35
    assert np.asarray(engine.encode_state("seasalt_v1", seed=2026)["features"], dtype=np.float32).size == 71 * 64

    meta = engine.game_metadata("seasalt_full")
    layout = meta["token_layout"]
    tok = torch.from_numpy(
        np.asarray(engine.encode_state("seasalt_full", seed=2026)["features"], dtype=np.float32).reshape(1, 87, 64)
    )
    net = create_model_from_config(
        train_cfg["network"], input_dim=0, policy_dim=554, num_players=2, token_layout=layout,
    ).eval()

    rel_builder = net.bias_builder.builders["relation"]
    kinds = torch.nn.functional.one_hot(tok[:, :, 3].long(), num_classes=layout["num_token_types"]).float()
    _, count = rel_builder.compute_bias_and_count(tok, kinds)
    count_np = count[0].detach().cpu().numpy()

    off_diag = count_np.copy()
    np.fill_diagonal(off_diag, 0.0)
    assert int(np.count_nonzero(off_diag > 0)) >= 200
    # Verify non-zero card -> color RelationBias edges (count_np has no CLS: Arch=[17..70], Color=[71..81]).
    card_to_color_edges = int(np.count_nonzero(count_np[17:71, 71:82] > 0))
    assert card_to_color_edges >= 50

    with torch.no_grad():
        out_zero_p, _ = net(tok.reshape(1, -1))[:2]
        torch.manual_seed(7)
        net.relation_bias.normal_(0.0, 0.5)
        bias_trained, _ = rel_builder.compute_bias_and_count(tok, kinds)
        tok_bias = bias_trained[0, :, 1:, 1:].detach().cpu().numpy()
        for h in range(tok_bias.shape[0]):
            np.fill_diagonal(tok_bias[h], 0.0)
        assert float(np.abs(tok_bias).max()) > 1e-3
        out_rel_p, _ = net(tok.reshape(1, -1))[:2]
        assert not torch.allclose(out_zero_p, out_rel_p, atol=1e-5)


def test_neural_belief_metadata_and_exported_onnx_files():
    for gid in _V2_VARIANTS:
        meta = engine.game_metadata(gid)
        assert meta["has_belief_extractor"] is True
        assert meta["belief_feature_dim"] == 6144
        assert meta["belief_logit_count"] == 66
        seq = meta["belief_sequence_layout"]
        assert seq["classes"] == 66 and seq["segments"] == 1

    v1_meta = engine.game_metadata("seasalt_v1")
    assert v1_meta["has_belief_extractor"] is True
    assert v1_meta["belief_feature_dim"] == 512
    assert v1_meta["belief_logit_count"] == 66

    model_dir = PROJECT_ROOT / "games" / "seasalt" / "model"
    if model_dir.exists():
        assert list(model_dir.rglob("*.bak*")) == []
    if not (model_dir / "seasalt_2p.onnx").is_file():
        pytest.skip("seasalt_2p.onnx not deployed yet")
    for name in ("seasalt_2p.onnx", "seasalt_belief_2p.onnx"):
        fp32 = model_dir / name
        fp16 = model_dir / "fp16" / name
        assert fp32.exists(), f"Missing {fp32}"
        assert fp16.exists(), f"Missing {fp16}"
        assert fp16.stat().st_mtime >= fp32.stat().st_mtime


def test_cuda_fp16_v1_shipped_onnx_and_four_mode_observation():
    clear_cache()
    prof = resolve_profile("seasalt", "web_expert")
    assert prof.world_cap >= 16

    model_dir = PROJECT_ROOT / "games" / "seasalt" / "model"
    if not (model_dir / "seasalt_2p.onnx").is_file():
        pytest.skip("seasalt_2p.onnx not deployed yet")
    pv_path = str(model_dir / "seasalt_2p.onnx")
    belief_path = str(model_dir / "seasalt_belief_2p.onnx")

    prev_fp16 = os.environ.get("DINO_PREFER_FP16")
    os.environ["DINO_PREFER_FP16"] = "1"
    try:
        for mode_gid in ("seasalt_base", "seasalt_salt", "seasalt_pepper", "seasalt_full"):
            gt = engine.GameSession(mode_gid, 12345)
            obs = gt.extract_initial_observation(0)
            gs = engine.GameSession("seasalt_v1", 12345, pv_path, False, belief_path)
            gs.apply_initial_observation(0, obs)
            assert np.asarray(gs._encode(0)["features"], dtype=np.float32).size == 71 * 64
            assert np.asarray(gs.belief_features(0), dtype=np.float32).shape == (512,)
            legal = list(gs.get_legal_actions())
            res = gs.get_ai_action(
                simulations=16, c_puct=1.4, temperature=0.0, world_cap=8,
                search={"algorithm": "gumbel", "gumbel_batch_slices": True, "gumbel_c_visit": 50.0,
                        "gumbel_c_scale": 1.0, "gumbel_num_considered": 8},
            )
            assert (res["action"] if isinstance(res, dict) else int(res)) in legal

        gs_play = engine.GameSession("seasalt_v1", 12345, pv_path, False, belief_path)
        for _ in range(4):
            if gs_play.is_terminal:
                break
            legal = list(gs_play.get_legal_actions())
            assert gs_play.get_heuristic_action("rule_v1")["action"] in legal
            res = gs_play.get_ai_action(simulations=16, c_puct=1.4, temperature=0.0, world_cap=8)
            act = res["action"] if isinstance(res, dict) else int(res)
            assert act in legal
            gs_play.apply_action(act)
    finally:
        if prev_fp16 is None:
            os.environ.pop("DINO_PREFER_FP16", None)
        else:
            os.environ["DINO_PREFER_FP16"] = prev_fp16


def test_encoder_unseen_pool_denial_duo_trio_and_6144d_belief_features():
    # Build a deterministic game session and drive Draw -> KeepDrawn -> DiscardDrawn
    # plus Coral Reef shield, played duo vs Starfish trio, and behavioral tells.
    gs = engine.GameSession("seasalt_full", 4242)
    st0 = gs.get_state_dict()
    top0, top1 = st0["discard_top"][0], st0["discard_top"][1]
    assert top0 >= 0 and top1 >= 0
    gs.apply_action(0)  # kActDrawDeck -> emits pass_top for actor 0
    snap = gs.get_belief_snapshot()
    assert sum(snap["pass_top_color_counts"][0]) == 2
    assert sum(snap["pass_top_kind_counts"][0]) == 2

    keep_act = gs.get_legal_actions()[0]
    gs.apply_action(keep_act)
    st_disc = gs.get_state_dict()
    assert st_disc["phase"] == 2
    pend_arch = st_disc["players"][0]["private_pending_arch"]
    assert pend_arch >= 0

    tok_p0 = np.asarray(gs._encode(0)["features"], dtype=np.float32).reshape(87, 64)
    unseen_sum_disc = int(round(float(np.sum(tok_p0[17:71, 4 + 37] * 4.0))))
    assert unseen_sum_disc == 62, f"Expected unseen_pool sum 62 in DiscardDrawn, got {unseen_sum_disc}"
    assert tok_p0[17 + pend_arch, 4 + 42] == 1.0  # f[42] marks private_pending_arch[me]

    disc_pile_act = gs.get_legal_actions()[0]
    gs.apply_action(disc_pile_act)
    snap2 = gs.get_belief_snapshot()
    assert sum(snap2["discard_kind_counts"][0]) == 1

    enc_init = engine.encode_state("seasalt_full", seed=4242)
    assert enc_init["current_player"] == 0
    enc_after_take = engine.encode_state_for_perspective(
        "seasalt_full", 4242, 1, 1, [(0, 1), (0, 169)]
    )
    tok_after_take = np.asarray(enc_after_take["features"], dtype=np.float32).reshape(87, 64)
    assert np.isclose(tok_after_take[17 + top0, 4 + 33], 0.25)
    unseen_sum_after_take = int(round(float(np.sum(tok_after_take[17:71, 4 + 37] * 4.0))))
    assert unseen_sum_after_take == 64, f"Expected unseen_pool sum 64, got {unseen_sum_after_take}"

    # Verify 6144-dim (96 x 64) V2 belief features include behavioral tells and 12-dim event one-hots.
    bf1 = np.asarray(gs.belief_features(1), dtype=np.float32).reshape(96, 64)
    assert bf1.size == 6144
    assert float(np.sum(bf1[:66, 53])) > 0.0  # opp discard_kind_counts
    assert float(np.sum(bf1[:66, 54])) > 0.0  # opp pass_top_kind_counts
    tev = gs.get_state_dict()["table_event"]
    assert 1 <= tev <= 12
    assert bf1[66, 42 + tev - 1] == 1.0
    assert float(np.sum(bf1[66, 42:54])) == 1.0

    probe1 = np.asarray(
        engine.encode_state_for_perspective("seasalt_full", 4242, 0, 0, [(0, 0)])["features"],
        dtype=np.float32,
    ).reshape(87, 64)
    drawn_archs = [a for a in range(54) if probe1[17 + a, 4 + 32] > 0.0]
    assert drawn_archs
    keep_a = drawn_archs[0]
    tok_p1_tracked = np.asarray(
        engine.encode_state_for_perspective(
            "seasalt_full", 4242, 1, 1, [(0, 0), (0, 3 + keep_a), (0, 57)]
        )["features"],
        dtype=np.float32,
    ).reshape(87, 64)
    assert float(np.max(tok_p1_tracked[17:71, 4 + 51])) > 0.0  # opp_discarded_this_kind
    assert float(np.max(tok_p1_tracked[17:71, 4 + 52])) > 0.0  # opp_passed_this_kind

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
    tok = np.asarray(gs_obs._encode(0)["features"], dtype=np.float32).reshape(87, 64)

    # Arch 26 (1-copy Shell on our shield): unseen_pool MUST be 0.0!
    assert tok[17 + 26, 4 + 37] == 0.0
    assert tok[17 + 26, 4 + 43] == 1.0  # shield_arch[me] indicator
    # V2 belief card token 19 (Boat arch 10) t[42] = rem_unseen_pool/4 subtracts opp_min_known: (2 - 1)/4 = 0.25!
    bf_obs = np.asarray(gs_obs.belief_features(0), dtype=np.float32).reshape(96, 64)
    assert np.isclose(bf_obs[19, 42], 0.25)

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


_VARIANT_MODES = [
    ("seasalt_base", 0, 0),
    ("seasalt_salt", 1, 0),
    ("seasalt_pepper", 0, 1),
    ("seasalt_full", 1, 1),
]


def test_mixed_reset_and_fixed_variants_pinning():
    from collections import Counter

    counts: Counter[tuple[int, int]] = Counter()
    for seed in range(1, 201):
        st = engine.GameSession("seasalt", seed).get_state_dict()
        mode = (int(st["extra_salt"]), int(st["extra_pepper"]))
        assert mode in {(0, 0), (1, 0), (0, 1), (1, 1)}
        counts[mode] += 1
        exp_deck = 64 if mode[0] else 56
        assert st["deck_size"] == exp_deck
        assert st["discard_size"] == [1, 1]
        if mode[1] == 0:
            assert st["table_event"] == 0 and st["event_deck_size"] == 0
        else:
            assert 1 <= st["table_event"] <= 12 and st["event_deck_size"] == 11

    assert len(counts) == 4
    for mode in ((0, 0), (1, 0), (0, 1), (1, 1)):
        assert counts[mode] >= 30, f"Mode {mode} under-sampled across 200 seeds: {counts}"

    for gid, exp_salt, exp_pepper in _VARIANT_MODES:
        exp_deck = 64 if exp_salt else 56
        for seed in (1, 2, 3, 17, 99):
            gs = engine.GameSession(gid, seed)
            st0 = gs.get_state_dict()
            assert (st0["extra_salt"], st0["extra_pepper"]) == (exp_salt, exp_pepper)
            assert st0["deck_size"] == exp_deck
            assert st0["discard_size"] == [1, 1]
            if exp_pepper == 0:
                assert st0["table_event"] == 0 and st0["event_deck_size"] == 0
            else:
                assert 1 <= st0["table_event"] <= 12 and st0["event_deck_size"] == 11

        # Drive a multi-round game and verify mode stays pinned across round transitions.
        reached_round2 = False
        for seed in (11, 22, 33, 44, 55):
            gs = engine.GameSession(gid, seed)
            for _ in range(320):
                if gs.is_terminal:
                    break
                st = gs.get_state_dict()
                assert (st["extra_salt"], st["extra_pepper"]) == (exp_salt, exp_pepper)
                if exp_pepper == 0:
                    assert st["table_event"] == 0 and st["event_deck_size"] == 0
                if st["round"] >= 2:
                    reached_round2 = True
                    break
                gs.apply_action(gs.get_heuristic_action("rule_v1")["action"])
            if reached_round2:
                break
        assert reached_round2, f"{gid} did not reach round >= 2 across test seeds"


def _export_v2_pv(out_path: Path) -> str:
    meta = engine.game_metadata("seasalt")
    train_cfg = json.loads((PROJECT_ROOT / "games" / "seasalt" / "config" / "train.json").read_text())
    net_cfg = {**train_cfg["network"], "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128}
    net = create_model_from_config(
        net_cfg, input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    ).eval()
    export_onnx(net, out_path, 0)
    return str(out_path)


def test_four_mode_encoder_belief_and_initial_observation_invariants(tmp_path: Path):
    pv_path = _export_v2_pv(tmp_path / "v2_pv.onnx")
    seed_by_mode: dict[tuple[int, int], int] = {}
    for s in range(1, 50):
        st = engine.GameSession("seasalt", s).get_state_dict()
        m = (int(st["extra_salt"]), int(st["extra_pepper"]))
        seed_by_mode.setdefault(m, s)
        if len(seed_by_mode) == 4:
            break
    assert len(seed_by_mode) == 4

    for gid, exp_salt, exp_pepper in _VARIANT_MODES:
        gs = engine.GameSession(gid, 4242)
        plies_played = 0
        for ply in range(18):
            if gs.is_terminal:
                break
            legal = list(gs.get_legal_actions())
            assert legal
            act = gs.get_heuristic_action("rule_v1")["action"]
            assert act in legal
            gs.apply_action(act)
            plies_played += 1

            if gs.is_terminal:
                break
            persp = gs.current_player
            tok = np.asarray(gs._encode(persp)["features"], dtype=np.float32).reshape(87, 64)
            assert np.all(np.isfinite(tok))
            assert np.all(tok[3:5, 51] == float(exp_salt))
            assert np.all(tok[3:5, 52] == float(exp_pepper))
            assert np.all(tok[5:17, 27] == float(exp_pepper))
            assert np.all(tok[5:17, 28] == float(exp_salt))
            assert np.all(tok[71:82, 3] == 5.0)
            assert np.all(tok[82:87, 3] == 6.0)

            if exp_pepper == 0:
                assert np.all(tok[5:17, 4:27] == 0.0)
                assert np.all(tok[5:17, 58:64] == 0.0)
            if exp_salt == 0:
                assert np.all(tok[63:71, 4:57] == 0.0)
                assert np.all(tok[63:71, 58:64] == 0.0)
                assert np.any(tok[59:63, 58:64] > 0.0)

            bf = np.asarray(gs.belief_features(persp), dtype=np.float32)
            assert bf.shape == (6144,) and np.all(np.isfinite(bf))

        assert plies_played >= 15

        ep = engine.run_selfplay_episode(
            game_id=gid, seed=100, model_path=pv_path, simulations=4, max_game_plies=30,
        )
        assert ep["belief_samples"]
        for bs in ep["belief_samples"]:
            bf_ep = np.asarray(bs["features"], dtype=np.float32)
            rem = np.asarray(bs["remaining"], dtype=np.int32)
            assert bf_ep.shape == (6144,) and np.all(np.isfinite(bf_ep))
            assert rem.shape == (66,)
            if exp_salt == 0:
                assert np.all(rem[58:66] == 0)

        obs = engine.GameSession(gid, 123).extract_initial_observation(0)
        for init_mode, mix_seed in seed_by_mode.items():
            gs_mix = engine.GameSession("seasalt", mix_seed)
            gs_mix.apply_initial_observation(0, obs)
            st_mix = gs_mix.get_state_dict()
            assert (st_mix["extra_salt"], st_mix["extra_pepper"]) == (exp_salt, exp_pepper), (
                f"{gid}: apply_initial_observation failed to override initial mode {init_mode}"
            )
            tok_mix = np.asarray(gs_mix._encode(0)["features"], dtype=np.float32).reshape(87, 64)
            assert np.all(tok_mix[3:5, 51] == float(exp_salt))
            assert np.all(tok_mix[3:5, 52] == float(exp_pepper))
            assert np.all(tok_mix[5:17, 27] == float(exp_pepper))
            assert np.all(tok_mix[5:17, 28] == float(exp_salt))


def test_mixed_seasalt_klent_and_belief_training_smoke(tmp_path: Path, caplog):
    import logging
    import re

    from training.cli import (
        find_belief_config,
        find_game_config,
        find_heuristic_config,
        find_train_config,
    )
    from training.pipeline import run_training_loop

    game_cfg = find_game_config("seasalt")
    game_cfg["max_game_plies"] = 40
    train_cfg, _ = find_train_config("seasalt")
    train_cfg["heuristic"], _ = find_heuristic_config("seasalt")
    train_cfg["belief"], _ = find_belief_config("seasalt")

    train_cfg["network"] = {
        **train_cfg["network"],
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 128,
    }
    train_cfg["belief"] = {
        **train_cfg["belief"],
        "backbone": "token_transformer",
        "num_tokens": 96,
        "card_tokens": 66,
        "token_dim": 64,
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 128,
        "head": [64, 64],
    }
    train_cfg["training"] = {
        **{k: v for k, v in train_cfg["training"].items() if k != "score_breakdown_head"},
        "klent": {
            **train_cfg["training"]["klent"],
            "minibatch_size": 2048,
            "cpo": {**train_cfg["training"]["klent"]["cpo"], "num_followers": 1},
        },
        "train_batches_per_step": 1,
        "replay_buffer_size": 4096,
        "inference_precision": "fp32",
        "opening_exploration": {**train_cfg["training"]["opening_exploration"], "episode_ratio": 0.0},
        "midgame_start": {**train_cfg["training"]["midgame_start"], "episode_ratio": 0.0},
        "selfplay_concurrency": {
            **train_cfg["training"]["selfplay_concurrency"],
            "evaluator": {
                **train_cfg["training"]["selfplay_concurrency"]["evaluator"],
                "batch_size": 64,
                "num_inference_threads": 2,
            },
        },
    }
    train_cfg["mcts"] = {
        **train_cfg["mcts"],
        "selfplay": {**train_cfg["mcts"]["selfplay"], "simulations": 8, "world_cap": 2},
    }

    with caplog.at_level(logging.INFO, logger="training.pipeline"):
        run_training_loop(
            game_id="seasalt",
            game_config=game_cfg,
            train_config=train_cfg,
            output_dir=tmp_path,
            steps=2,
            episodes_per_step=16,
            eval_every=0,
            eval_games=0,
            eval_benchmarks=[],
            max_workers=4,
            batch_size=256,
            learning_rate=5e-4,
            seed=2026,
            save_every=0,
        )

    step_msgs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Step ")]
    assert len(step_msgs) == 2
    for msg in step_msgs:
        for key in ("p_loss", "v_loss", "b_loss"):
            m = re.search(rf"{key}=([0-9eE.+-]+)", msg)
            assert m is not None, f"Missing {key} in {msg}"
            assert np.isfinite(float(m.group(1))), f"Non-finite {key} in {msg}"
        for key in ("extra_salt", "extra_pepper"):
            m = re.search(rf"{key}=([0-9eE.+-]+)", msg)
            assert m is not None, f"Missing {key} in {msg}"
            val = float(m.group(1))
            assert 0.0 < val < 1.0, f"Expected mixed {key} in (0, 1), got {val} in {msg}"

    pv_out = tmp_path / "models" / "model_latest.onnx"
    belief_out = tmp_path / "models" / "belief_latest.onnx"
    assert pv_out.exists() and belief_out.exists()

    gs_v2 = engine.GameSession("seasalt", 7, str(pv_out), False, str(belief_out))
    res_v2 = gs_v2.get_ai_action(simulations=8, c_puct=1.4, temperature=0.0, world_cap=4)
    assert (res_v2["action"] if isinstance(res_v2, dict) else int(res_v2)) in gs_v2.get_legal_actions()

    ep = engine.run_selfplay_episode(
        game_id="seasalt",
        seed=7,
        model_path=str(pv_out),
        simulations=4,
        max_game_plies=40,
        belief_model_path=str(belief_out),
    )
    assert ep["samples"] and ep["belief_samples"]
    assert len(ep["belief_samples"][0]["features"]) == 6144


def _build_setup_v2(
    prefix_archs: list[int],
    extra_salt: int = 0,
    extra_pepper: int = 0,
    events: list[int] | None = None,
    bga_rules: int = 0,
) -> str:
    base = (
        [0] * 4 + [1] * 2 + [2] * 2 + [3] + [4] * 2 + [5] + [6]
        + [7] * 2 + [8] * 2 + [9] * 2 + [10] * 2 + [11] * 2 + [12] + [13] * 2 + [14] + [15]
        + list(range(16, 46))
    )
    if extra_salt:
        base += list(range(46, 54))
    rem = list(base)
    for a in prefix_archs:
        rem.remove(a)
    deck = prefix_archs + rem
    ev_list = (events or list(range(1, 13))) if extra_pepper else []
    cmd = "setup_bga" if bga_rules else "setup_v2"
    return " ".join([cmd, str(extra_salt), str(extra_pepper), "0"] + [str(x) for x in deck + ev_list])


def test_singleton_buried_crab_collapse_and_lifo_stack_order(tmp_path: Path):
    # Prefix: top0=26, top1=27; p0 draw(28,29); p1 draw(1,30); p0 draw(31,32); p1 draw(1,33)
    gt = engine.GameSession("seasalt_base", 101)
    gt.load_external_state(_build_setup_v2([26, 27, 28, 29, 1, 30, 31, 32, 1, 33]))
    obs_sess = engine.GameSession("seasalt_base", 202, _export_v2_pv(tmp_path / "v2_pv.onnx"))
    obs_sess.apply_initial_observation(0, gt.extract_initial_observation(0))

    def step(act: int):
        tr = gt.apply_action_with_trace(act, 0)
        obs_sess.apply_observation(tr["action"], tr["events"], tr["public_snapshot"])

    for act in (0, 3 + 28, 57, 169, 0, 3 + 1, 58, 169, 0, 3 + 31, 58, 169, 0, 3 + 1, 58):
        step(act)

    # Pile 1 has [27, 30, 32, 33] (size 4 >= 3): verify LIFO stack order and second_from_top == 32 (cid=44).
    snap_pre = obs_sess.get_belief_snapshot()
    assert snap_pre["pile_stack"][1] == [27, 30, 32, 33]
    bf_pre = np.asarray(obs_sess.belief_features(0), dtype=np.float32).reshape(96, 64)
    assert bf_pre[44, 46] == 1.0  # card cid 44 (arch 32) is second_from_top on pile 1

    # Seat 1 plays Crab+Crab (59), selects pile 0 (274), takes singleton buried arch 26 (276+26=302); top 29 stays!
    for act in (59, 274, 302):
        step(act)

    snap_post = obs_sess.get_belief_snapshot()
    assert snap_post["pile_stack"][0] == [29]
    assert snap_post["min_known_hand"][1][26] == 1  # 100% collapsed to opponent's hand
    bf_post = np.asarray(obs_sess.belief_features(0), dtype=np.float32).reshape(96, 64)
    assert bf_post[38, 37] == 1.0 and bf_post[38, 47] == 0.0 and bf_post[38, 49] == 0.0  # cid 38 == arch 26
    # Tamper hidden slots to wrong state; randomize_unseen must restore singleton collapse cleanly.
    obs_sess._force_write_field("hand_counts", [1, 26], 0)
    obs_sess._force_write_field("discard_buried_counts", [0, 26], 1)
    step(169)
    res = obs_sess.get_ai_action(simulations=16, c_puct=1.4, temperature=0.0, world_cap=8)
    assert res["action"] in obs_sess.get_legal_actions()


def test_water_rodeo_and_swimmer_shark_peeked_opp_hand_retention():
    # Setup with table_event=3 (Water Rodeo): p0 collects Swimmer+Swimmer (16,17) + extra (28);
    # p1 collects Swimmer+Shark (18,21) + extra (34).
    events = [3, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    prefix = [26, 27, 16, 29, 18, 30, 17, 31, 21, 32, 28, 33, 34, 35]
    gt = engine.GameSession("seasalt_full", 303)
    gt.load_external_state(_build_setup_v2(prefix, extra_salt=1, extra_pepper=1, events=events))
    assert gt.get_state_dict()["table_event"] == 3

    for act in (0, 3 + 16, 57, 169, 0, 3 + 18, 57, 169, 0, 3 + 17, 57, 169, 0, 3 + 21, 57, 169, 0, 3 + 28, 57):
        gt.apply_action(act)

    # Seat 0 plays Swimmer+Swimmer (105), takes opp arch 34 (Wait: p1 didn't keep 34 yet -> take 18!), gives 28!
    gt.apply_action(105)
    gt.apply_action(331 + 18)  # kActSwapTakeArchBase + 18
    gt.apply_action(385 + 28)  # kActSwapGiveArchBase + 28

    pub0 = gt.get_public_state_dict(0)
    pub1 = gt.get_public_state_dict(1)
    assert pub0["players"][0]["peeked_opp_hand"][28] == 1
    assert pub0["players"][0]["peeked_opp_hand"][21] == 1
    assert all(v is None for v in pub1["players"][0]["peeked_opp_hand"])  # opponent cannot read seat 0's peeked_opp_hand
    assert pub1["players"][1]["peeked_opp_hand"][18] == 1  # opp knows the card seat 0 took from them

    # Seat 0 ends turn (169); Seat 1 draws & keeps 34, then plays Swimmer+Shark (109) with 18+21? No, 18 was taken!
    # Give Seat 1 Swimmer 16? Seat 0 played 16+17 to table, so let's instead verify Seat 0 plays Swimmer+Shark!
    # Wait: test Seat 1 stealing via Swimmer+Shark by having Seat 0 take 21 (Shark) and keep 18? Even simpler:
    # Check Seat 0's peeked_opp_hand after Seat 0 takes 28 back? No, let's test Swimmer+Shark steal directly:
    gt2 = engine.GameSession("seasalt_full", 404)
    gt2.load_external_state(_build_setup_v2([26, 27, 28, 29, 16, 30, 31, 32, 21, 33], 1, 1, events))
    for act in (0, 3 + 28, 57, 169, 0, 3 + 16, 57, 169, 0, 3 + 31, 57, 169, 0, 3 + 21, 57):
        gt2.apply_action(act)
    # Seat 1 plays Swimmer+Shark (109), stealing 1 card from Seat 0!
    gt2.apply_action(109)
    pub0_after = gt2.get_public_state_dict(0)
    truth = gt2.get_state_dict()
    stolen_total = sum(pub0_after["players"][0]["peeked_opp_hand"])
    assert stolen_total == 1
    # Stolen card locked in peeked_opp_hand[0] must actually be in Seat 1's truth hand!
    for a, cnt in enumerate(pub0_after["players"][0]["peeked_opp_hand"]):
        if cnt > 0:
            assert truth["players"][1]["hand_counts"][a] >= cnt


def test_score_breakdown_six_categories_exact_sum_identity():
    for gid, _, _ in _VARIANT_MODES:
        reached_multi_round = False
        for seed in (7, 13, 29, 41):
            gs = engine.GameSession(gid, seed)
            prev_round = 1
            for _ in range(360):
                if gs.is_terminal:
                    break
                gs.apply_action(gs.get_heuristic_action("rule_v1")["action"])
                st = gs.get_state_dict()
                if st["round"] > prev_round or gs.is_terminal:
                    if st["round"] > prev_round:
                        reached_multi_round = True
                    prev_round = st["round"]
                    for p in (0, 1):
                        assert len(st["cum_score_breakdown"][p]) == 6
                        assert sum(st["cum_score_breakdown"][p]) == st["scores"][p]
            if reached_multi_round:
                break
        assert reached_multi_round, f"{gid}: never crossed a round boundary"


def test_mixed_seasalt_alphazero_score_breakdown_head_smoke(tmp_path: Path, caplog):
    import logging
    import re

    from training.cli import find_belief_config, find_game_config, find_heuristic_config, find_train_config
    from training.pipeline import run_training_loop

    game_cfg = find_game_config("seasalt")
    game_cfg["max_game_plies"] = 40
    train_cfg, _ = find_train_config("seasalt")
    train_cfg["heuristic"], _ = find_heuristic_config("seasalt")
    train_cfg["belief"] = {
        **find_belief_config("seasalt")[0],
        "backbone": "token_transformer",
        "num_tokens": 96,
        "card_tokens": 66,
        "token_dim": 64,
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 128,
        "head": [64, 64],
    }
    train_cfg["network"] = {**train_cfg["network"], "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128}
    t_blk = {
        k: v
        for k, v in train_cfg["training"].items()
        if k != "klent" and not k.startswith("opponent_pool_")
    }
    t_blk.update({
        "algorithm": "alphazero",
        "score_breakdown_head": {"loss_weight": 0.25, "scale": 30.0},
        "train_batches_per_step": 1,
        "replay_buffer_size": 4096,
        "inference_precision": "fp32",
        "opponent_pool_enabled": False,
        "opening_exploration": {**t_blk["opening_exploration"], "episode_ratio": 0.0},
        "midgame_start": {**t_blk["midgame_start"], "episode_ratio": 0.0},
        "selfplay_concurrency": {
            **t_blk["selfplay_concurrency"],
            "evaluator": {**t_blk["selfplay_concurrency"]["evaluator"], "batch_size": 64, "num_inference_threads": 2},
        },
    })
    train_cfg["training"] = t_blk
    train_cfg["mcts"] = {**train_cfg["mcts"], "selfplay": {**train_cfg["mcts"]["selfplay"], "simulations": 8, "world_cap": 2}}

    with caplog.at_level(logging.INFO, logger="training.pipeline"):
        run_training_loop(
            game_id="seasalt", game_config=game_cfg, train_config=train_cfg, output_dir=tmp_path,
            steps=1, episodes_per_step=16, eval_every=0, eval_games=0, eval_benchmarks=[],
            max_workers=4, batch_size=256, learning_rate=5e-4, seed=2027, save_every=0,
        )

    step_msgs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Step ")]
    assert len(step_msgs) == 1
    for key in ("p_loss", "v_loss", "b_loss"):
        m = re.search(rf"{key}=([0-9eE.+-]+)", step_msgs[0])
        assert m is not None and np.isfinite(float(m.group(1))), f"Missing/non-finite {key}: {step_msgs[0]}"
    gs_v2 = engine.GameSession("seasalt", 7, str(tmp_path / "models" / "model_latest.onnx"), False, str(tmp_path / "models" / "belief_latest.onnx"))
    res_v2 = gs_v2.get_ai_action(simulations=8, c_puct=1.4, temperature=0.0, world_cap=4)
    assert res_v2["action"] in gs_v2.get_legal_actions()





def test_type_pool_greedy_budget_additivity_and_no_value_hacking():
    model_dir = PROJECT_ROOT / "games" / "seasalt" / "model"
    pv_path = str(model_dir / "seasalt_2p.onnx")
    bel_path = str(model_dir / "seasalt_belief_2p.onnx")

    def _find_duo_id(sess, a1: int, a2: int) -> int:
        target = sorted([a1, a2])
        for aid in range(59, 160):
            info = sess.get_action_info(aid)
            if sorted([info.get("arch1", -1), info.get("arch2", -1)]) == target:
                return aid - 59
        raise AssertionError(f"No duo id for {a1}, {a2}")

    duo_boat = _find_duo_id(engine.GameSession("seasalt_full", 42), 7, 7)

    def _build_obs(
        *,
        scores=(0, 0),
        phase=3,
        ann=0,
        caller=-1,
        cp=0,
        tp=0,
        stun=(0, 0),
        hand0=None,
        hand1=None,
        drawn0=None,
        played_duos0=None,
        trio_cnt0=0,
        trio_cards0=None,
        disc_top=(29, 30),
        disc_sz=(1, 1),
        bga_rules=1,
    ):
        gt = engine.GameSession("seasalt_full", 42)
        obs = gt.extract_initial_observation(0)
        ps = obs["public_snapshot"]
        ps["bga_rules"] = [[], bga_rules]
        ti = obs["tracker_init"]
        h0 = hand0 or {}
        h1 = hand1 or {1: 2, 11: 2, 13: 2}
        d0 = drawn0 or {}
        own = [h0.get(a, 0) for a in range(54)]
        own_d = [d0.get(a, 0) for a in range(54)]
        ti["own_hand"] = own
        ti["own_drawn"] = own_d
        ti["own_pending_arch"] = -1
        ti["own_shield_arch"] = -1
        mk = [0] * 108
        for a, c in h1.items():
            mk[54 + a] = c
        ti["min_known_flat"] = mk

        pd0 = played_duos0 or {}
        tc0 = trio_cards0 or {}
        used = sum(own) + sum(h1.values()) + sum(disc_sz) + 2 * sum(pd0.values()) + sum(tc0.values()) + sum(own_d)
        ps["scores"] = [[0], scores[0], [1], scores[1]]
        ps["phase"] = [[], phase]
        ps["announcement"] = [[], ann]
        ps["caller"] = [[], caller]
        ps["current_player"] = [[], cp]
        ps["turn_player"] = [[], tp]
        ps["stunned"] = [[0], stun[0], [1], stun[1]]
        ps["deck_size"] = [[], 66 - used]
        ps["hand_counts"] = [x for p in range(2) for a in range(54) for x in ([p, a], own[a] if p == 0 else h1.get(a, 0))]
        ps["hand_size"] = [[0], sum(own), [1], sum(h1.values())]
        ps["drawn_counts"] = [x for a in range(54) for x in ([0, a], own_d[a])]
        ps["discard_size"] = [[0], disc_sz[0], [1], disc_sz[1]]
        ps["discard_top"] = [[0], disc_top[0], [1], disc_top[1]]
        ps["played_duo_counts"] = [x for p in range(2) for i in range(101) for x in ([p, i], pd0.get(i, 0) if p == 0 else 0)]
        ps["played_trio_count"] = [[0], trio_cnt0, [1], 0]
        ps["played_trio_card_counts"] = [x for p in range(2) for a in range(54) for x in ([p, a], tc0.get(a, 0) if p == 0 else 0)]
        return obs

    def _encode_v2(**kw) -> np.ndarray:
        gs = engine.GameSession("seasalt", 42)
        gs.apply_initial_observation(0, _build_obs(**kw))
        return np.asarray(gs._encode(0)["features"], dtype=np.float32).reshape(87, 64)

    def _eval_v1(**kw) -> tuple[float, np.ndarray]:
        gs = engine.GameSession("seasalt_v1", 42, pv_path, False, bel_path)
        gs.apply_initial_observation(0, _build_obs(**kw))
        tok = np.asarray(gs._encode(0)["features"], dtype=np.float32).reshape(71, 64)
        res = gs.get_ai_action(simulations=1, c_puct=1.4, temperature=0.0, world_cap=1)
        return float(res["stats"]["root_values"][0]), tok

    # --- 4.1 Encoder-level type_pool additivity ---
    # (i) 1 Duo + 1 vs 2 vs 3 Starfish, 0 Duos + 3 Starfish, and stunned in Last Chance.
    tok_0d_3s = _encode_v2(hand0={50: 1, 51: 1, 52: 1})
    assert tok_0d_3s[1, 4 + 16] == 0.0
    assert tok_0d_3s[84, 4 + 32] == 0.0
    assert tok_0d_3s[84, 4 + 33] == 0.0
    assert np.isclose(tok_0d_3s[84, 4 + 34] * 3.0, 3.0)
    assert float(np.sum(tok_0d_3s[17 + 50:17 + 53, 4 + 45:4 + 47])) == 0.0

    for n_sf, hand_sf in ((1, {7: 2, 50: 1}), (2, {7: 2, 50: 1, 51: 1}), (3, {7: 2, 50: 1, 51: 1, 52: 1})):
        tok_sf_bga = _encode_v2(hand0=hand_sf, bga_rules=1)
        assert np.isclose(tok_sf_bga[1, 4 + 10] * 10.0, 3.0)
        assert tok_sf_bga[1, 4 + 16] == 0.0
        assert np.isclose(tok_sf_bga[84, 4 + 32] * 3.0, 1.0)
        assert tok_sf_bga[84, 4 + 33] == 0.0
        assert np.isclose(tok_sf_bga[84, 4 + 34] * 3.0, float(n_sf - 1))
        assert float(np.sum(tok_sf_bga[17 + 50:17 + 53, 4 + 45:4 + 47])) == 0.0

        tok_sf_hq = _encode_v2(hand0=hand_sf, bga_rules=0)
        assert np.isclose(tok_sf_hq[1, 4 + 10] * 10.0, 1.0)
        assert np.isclose(tok_sf_hq[1, 4 + 16] * 6.0, 2.0)
        assert np.isclose(tok_sf_hq[84, 4 + 32] * 3.0, 1.0)
        assert np.isclose(tok_sf_hq[84, 4 + 33] * 6.0, 2.0)
        assert np.isclose(tok_sf_hq[84, 4 + 34] * 3.0, float(n_sf - 1))
        assert np.isclose(float(np.sum(tok_sf_hq[17 + 50:17 + 53, 4 + 45:4 + 47])), 0.4)

    # Also verify setup_v2 sets bga_rules=0 and caps unplayed_trio_bonus at 1 trio (+2).
    gt_hq_setup = engine.GameSession("seasalt_full", 42)
    gt_hq_setup.load_external_state(_build_setup_v2([29, 30, 7, 32, 33, 34, 7, 35, 50, 36, 51, 37], 1, 1, bga_rules=0))
    for act in (0, 3 + 7, 57, 169, 0, 3 + 33, 58, 169, 0, 3 + 7, 57, 169, 0, 3 + 35, 58, 169, 0, 3 + 50, 57, 169, 0, 3 + 36, 58, 169, 0, 3 + 51, 57):
        gt_hq_setup.apply_action(act)
    assert gt_hq_setup.get_state_dict()["bga_rules"] == 0
    gs_hq_enc = engine.GameSession("seasalt", 42)
    gs_hq_enc.apply_initial_observation(0, gt_hq_setup.extract_initial_observation(0))
    tok_hq_setup = np.asarray(gs_hq_enc._encode(0)["features"], dtype=np.float32).reshape(87, 64)
    assert np.isclose(tok_hq_setup[1, 4 + 16] * 6.0, 2.0)
    assert np.isclose(tok_hq_setup[84, 4 + 32] * 3.0, 1.0)
    assert np.isclose(tok_hq_setup[84, 4 + 33] * 6.0, 2.0)
    assert np.isclose(tok_hq_setup[84, 4 + 34] * 3.0, 1.0)

    tok_lc_stun_hq = _encode_v2(phase=0, ann=2, caller=1, stun=(1, 0), hand0={7: 2, 50: 1, 51: 1, 52: 1}, bga_rules=0)
    assert tok_lc_stun_hq[1, 4 + 16] == 0.0
    assert tok_lc_stun_hq[84, 4 + 32] == 0.0
    assert tok_lc_stun_hq[84, 4 + 33] == 0.0
    assert float(np.sum(tok_lc_stun_hq[17 + 50:17 + 53, 4 + 45:4 + 47])) == 0.0

    tok_lc_stun_bga = _encode_v2(phase=0, ann=2, caller=1, stun=(1, 0), hand0={7: 2, 50: 1, 51: 1, 52: 1}, bga_rules=1)
    assert np.isclose(tok_lc_stun_bga[1, 4 + 10] * 10.0, 3.0)
    assert tok_lc_stun_bga[1, 4 + 16] == 0.0
    assert np.isclose(tok_lc_stun_bga[84, 4 + 32] * 3.0, 1.0)
    assert tok_lc_stun_bga[84, 4 + 33] == 0.0
    assert float(np.sum(tok_lc_stun_bga[17 + 50:17 + 53, 4 + 45:4 + 47])) == 0.0

    # (ii) Last Chance caller and kPhasePlay 0-draw defender have zeroed acquisition/jump/color flags.
    for kw_zero in (
        dict(phase=3, ann=2, caller=0, hand0={40: 1, 32: 1, 26: 1}),
        dict(phase=3, ann=2, caller=1, hand0={40: 1, 32: 1, 26: 1}),
    ):
        tok_z = _encode_v2(**kw_zero)
        assert float(np.sum(tok_z[17:71, 4 + 45])) == 0.0
        assert float(np.sum(tok_z[17:71, 4 + 46])) == 0.0
        assert tok_z[1, 4 + 17] == 0.0
        assert float(np.sum(tok_z[71:82, 4 + 31])) == 0.0
        assert float(np.sum(tok_z[71:82, 4 + 32])) == 0.0

    # (iii) 1 Swimmer with max_acq_left == 1 facing multiple Sharks/Jellyfish + multi-way color tie.
    tok_sw = _encode_v2(phase=0, ann=2, caller=1, hand0={16: 1, 2: 1, 13: 1})
    # Swimmer(16) + 7 predators(21..25,46,47) and Crab(2)/Fish(13) each have delta_pts == 1, so sum(f45)*6 == sum(w_acq).
    assert float(np.sum(tok_sw[17:71, 4 + 45]) * 6.0) <= 1.0 + 1e-5
    assert float(np.sum(tok_sw[71:82, 4 + 31])) <= 1.0 + 1e-5
    assert float(np.sum(tok_sw[71:82, 4 + 32])) <= 1.0 + 1e-5
    assert np.isclose(float(np.sum(tok_sw[71:82, 4 + 31])), 1.0)

    # (iv) kPhaseKeepDrawn (keep_budget = 1) lights up f[45] > 0 on at most 1 drawn archetype.
    tok_kd = _encode_v2(phase=1, ann=2, caller=1, hand0={1: 1, 26: 1}, drawn0={1: 1, 41: 1})
    lit_kd = [a for a in range(54) if tok_kd[17 + a, 4 + 45] > 0.0]
    assert len(lit_kd) <= 1 and lit_kd == [1]

    # --- 4.2 Model-level non-inversion on shipped seasalt_2p.onnx ("seasalt_v1") ---
    if not (model_dir / "seasalt_2p.onnx").is_file():
        pytest.skip("seasalt_2p.onnx (seasalt_v1) not deployed yet")
    # Dead Starfish in 1Duo+1Star vs 1Duo+3Star does not inflate Value, nor 0-draw Last Chance bait.
    v_1d1s, _ = _eval_v1(phase=3, ann=2, caller=1, hand0={7: 2, 50: 1, 40: 1, 26: 1, 27: 1, 32: 1}, bga_rules=0)
    v_1d3s, _ = _eval_v1(phase=3, ann=2, caller=1, hand0={7: 2, 50: 1, 51: 1, 52: 1, 26: 1, 27: 1}, bga_rules=0)
    assert v_1d3s <= v_1d1s + 1e-5

    v_0d3s, tok_0d3s_v1 = _eval_v1(phase=3, ann=2, caller=1, hand0={40: 1, 50: 1, 51: 1, 52: 1}, bga_rules=0)
    assert tok_0d3s_v1[1, 4 + 16] == 0.0
    assert float(np.sum(tok_0d3s_v1[17:71, 4 + 45])) == 0.0
    assert v_0d3s <= v_1d1s + 3e-3

    v_4a, tok_4a = _eval_v1(phase=3, ann=2, caller=1, hand0={40: 1, 26: 1, 27: 1, 32: 1, 33: 1, 34: 1, 35: 1}, disc_top=(41, 36), bga_rules=0)
    v_4b, tok_4b = _eval_v1(phase=3, ann=2, caller=1, hand0={40: 1, 26: 1, 27: 1, 32: 1, 33: 1, 34: 1, 35: 1}, disc_top=(28, 29), bga_rules=0)
    assert float(np.sum(tok_4a[17:71, 4 + 45])) == 0.0
    assert float(np.sum(tok_4b[17:71, 4 + 45])) == 0.0
    assert v_4a <= v_4b + 1e-5

    # Playing Starfish + Duo Trio onto table (+2 true pts) increases 1-sim Value without inversion.
    for sc in ((0, 0), (33, 35)):
        v_before, _ = _eval_v1(scores=sc, phase=3, ann=2, caller=1, hand0={7: 2, 50: 1, 40: 1, 41: 1, 26: 1, 32: 1}, bga_rules=0)
        v_after, _ = _eval_v1(scores=sc, phase=3, ann=2, caller=1, hand0={40: 1, 41: 1, 26: 1, 32: 1}, played_duos0={duo_boat: 1}, trio_cnt0=1, trio_cards0={50: 1}, bga_rules=0)
        assert v_after > v_before, f"Expected Trio play Value non-inversion at scores={sc}: {v_after} <= {v_before}"


def test_bga_rules_d1_to_d4_exact_parity():
    def _find_duo_id(sess, a1: int, a2: int) -> int:
        target = sorted([a1, a2])
        for aid in range(59, 160):
            info = sess.get_action_info(aid)
            if sorted([info.get("arch1", -1), info.get("arch2", -1)]) == target:
                return aid - 59
        raise AssertionError(f"No duo id for {a1}, {a2}")

    def _encode_bd_pairs(sess) -> float:
        gs = engine.GameSession("seasalt", 42)
        gs.apply_initial_observation(0, sess.extract_initial_observation(0))
        tok = np.asarray(gs._encode(0)["features"], dtype=np.float32).reshape(87, 64)
        return float(tok[1, 4 + 10] * 10.0)

    # D1: Angelfish triggers kPhaseAngelfish (kEndBgaResumePlay -> kPhasePlay) immediately after
    # kPhaseDiscardDrawn and kActTakeDiscard0/1 exposing matching tops, and NOT at kActEndTurn.
    ev_angelfish = [10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]
    # Part 1: after kPhaseDiscardDrawn.
    gt_d1a = engine.GameSession("seasalt_full", 1)
    gt_d1a.load_external_state(_build_setup_v2([1, 28, 29, 7], 1, 1, ev_angelfish, bga_rules=1))
    gt_d1a.apply_action(0)       # draw (29, 7)
    gt_d1a.apply_action(3 + 29)  # keep 29 (shell_yellow), discard 7 (boat_dark_blue, col=1)
    gt_d1a.apply_action(58)      # kActDiscardPile1 -> tops now (1, 7) both color 1
    st_d1a = gt_d1a.get_state_dict()
    assert st_d1a["phase"] == 10 and st_d1a["pending_end_action"] == 4
    assert gt_d1a.get_legal_actions() == [540, 541]
    gt_d1a.apply_action(540)     # take pile 0 -> resume kPhasePlay
    st_d1a_res = gt_d1a.get_state_dict()
    assert st_d1a_res["phase"] == 3 and st_d1a_res["pending_end_action"] == 0 and st_d1a_res["turn_player"] == 0

    # Part 2: after kActTakeDiscard0 exposing matching tops, and NOT at kActEndTurn.
    gt_d1b = engine.GameSession("seasalt_full", 2)
    # pile0=[28(col3)], pile1=[18(col3)]; P0 draw(1(col1),29)->disc 1 on pile0; P1 draw(9(col3),32)->disc 9 on pile1.
    gt_d1b.load_external_state(_build_setup_v2([28, 18, 1, 29, 9, 32], 1, 1, ev_angelfish, bga_rules=1))
    for act in (0, 3 + 29, 57, 169, 0, 3 + 32, 58, 169):
        gt_d1b.apply_action(act)
    gt_d1b.apply_action(1)       # P0 kActTakeDiscard0 (takes 1, exposes 28(col3) matching 9(col3))
    st_d1b = gt_d1b.get_state_dict()
    assert st_d1b["phase"] == 10 and st_d1b["pending_end_action"] == 4 and st_d1b["turn_player"] == 0
    gt_d1b.apply_action(541)     # takes 9, exposes 18(col3) -> tops (28, 18) STILL match color 3!
    st_d1b_play = gt_d1b.get_state_dict()
    assert st_d1b_play["phase"] == 3 and st_d1b_play["turn_player"] == 0
    gt_d1b.apply_action(169)     # kActEndTurn must NOT trigger Angelfish under bga_rules=1
    st_d1b_next = gt_d1b.get_state_dict()
    assert st_d1b_next["phase"] == 0 and st_d1b_next["turn_player"] == 1

    # D2: Unplayed non-Rodeo Duo + Starfish in hand scores 3 pts (4 + 3 = 7 -> CallStop legal).
    prefix_d2 = [29, 30, 26, 32, 33, 34, 27, 35, 36, 37, 28, 38, 39, 40, 7, 41, 42, 43, 7, 44, 45, 46, 50, 47]
    for br, expect_stop in ((1, True), (0, False)):
        gt_d2 = engine.GameSession("seasalt_full", 3)
        gt_d2.load_external_state(_build_setup_v2(prefix_d2, 1, 1, bga_rules=br))
        # P0 keeps 26,27,28 (3 Shells = 4 pts) + 7,7,50 (unplayed Boat Duo + Starfish); P1 keeps filler.
        for keep_p0, keep_p1, disc0, disc1 in (
            (26, 33, 32, 34), (27, 36, 35, 37), (28, 39, 38, 40), (7, 42, 41, 43), (7, 45, 44, 46)
        ):
            for act in (0, 3 + keep_p0, 57, 169, 0, 3 + keep_p1, 58, 169):
                gt_d2.apply_action(act)
        gt_d2.apply_action(0)
        gt_d2.apply_action(3 + 50)
        gt_d2.apply_action(57)
        assert (170 in gt_d2.get_legal_actions()) is expect_stop

    # D3: Unplayed Water Rodeo (Swimmer+Swimmer / Shark+Shark, even with Starfish) scores 0 in hand,
    # and +1 (or +3 trio) once played.
    ev_rodeo = [3, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    # Swimmer+Swimmer + Starfish: 0 in hand -> +1 when played as duo.
    gt_d3a = engine.GameSession("seasalt_full", 4)
    gt_d3a.load_external_state(_build_setup_v2([29, 30, 16, 32, 33, 34, 17, 35, 50, 36], 1, 1, ev_rodeo, bga_rules=1))
    duo_sw = _find_duo_id(gt_d3a, 16, 17)
    for keep_p0, keep_p1 in ((16, 33), (17, 35)):
        for act in (0, 3 + keep_p0, 57, 169, 0, 3 + keep_p1, 58, 169):
            gt_d3a.apply_action(act)
    gt_d3a.apply_action(0)
    gt_d3a.apply_action(3 + 50)
    gt_d3a.apply_action(57)
    assert np.isclose(_encode_bd_pairs(gt_d3a), 0.0)
    gt_d3a.apply_action(59 + duo_sw)
    gt_d3a.apply_action(330)       # kActSwapPass
    assert np.isclose(_encode_bd_pairs(gt_d3a), 1.0)

    # Shark+Shark + Starfish: 0 in hand -> +3 when played as trio.
    gt_d3b = engine.GameSession("seasalt_full", 6)
    gt_d3b.load_external_state(_build_setup_v2([29, 30, 22, 32, 33, 34, 23, 35, 50, 36], 1, 1, ev_rodeo, bga_rules=1))
    duo_sh = _find_duo_id(gt_d3b, 22, 23)
    for keep_p0, keep_p1 in ((22, 33), (23, 35)):
        for act in (0, 3 + keep_p0, 57, 169, 0, 3 + keep_p1, 58, 169):
            gt_d3b.apply_action(act)
    gt_d3b.apply_action(0)
    gt_d3b.apply_action(3 + 50)
    gt_d3b.apply_action(57)
    assert np.isclose(_encode_bd_pairs(gt_d3b), 0.0)
    gt_d3b.apply_action(160)       # start trio with Starfish 50
    gt_d3b.apply_action(173 + duo_sh)
    assert np.isclose(_encode_bd_pairs(gt_d3b), 3.0)

    # D4: Hermit Crab with both discard piles non-empty skips kPhaseCrabPile -> kPhaseCrabCard (pile 0, mask 2 -> pile 1).
    ev_hermit = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    gt_d4 = engine.GameSession("seasalt_full", 5)
    gt_d4.load_external_state(_build_setup_v2([29, 30, 1, 32, 33, 34, 1, 35], 1, 1, ev_hermit, bga_rules=1))
    duo_crab = _find_duo_id(gt_d4, 1, 1)
    for act in (0, 3 + 1, 57, 169, 0, 3 + 33, 58, 169, 0, 3 + 1, 57):
        gt_d4.apply_action(act)
    gt_d4.apply_action(59 + duo_crab)
    st_d4 = gt_d4.get_state_dict()
    assert st_d4["phase"] == 6 and st_d4["pending_pile"] == 0 and st_d4["pending_piles_mask"] == 2
    gt_d4.apply_action(276 + st_d4["discard_top"][0])
    st_d4_next = gt_d4.get_state_dict()
    assert st_d4_next["phase"] == 6 and st_d4_next["pending_pile"] == 1 and st_d4_next["pending_piles_mask"] == 0
    gt_d4.apply_action(276 + st_d4_next["discard_top"][1])
    st_d4_done = gt_d4.get_state_dict()
    assert st_d4_done["phase"] == 3 and st_d4_done["pending_pile"] == -1 and st_d4_done["pending_piles_mask"] == 0


def _encode_v2_obs(
    *,
    phase=3,
    ann=2,
    caller=1,
    cp=0,
    tp=0,
    hand0=None,
    hand1=None,
    drawn0=None,
    disc_top=(29, 30),
    disc_sz=(1, 1),
    table_event=0,
    player_event=(0, 0),
    bga_rules=1,
) -> np.ndarray:
    gt = engine.GameSession("seasalt_full", 42)
    obs = gt.extract_initial_observation(0)
    ps, ti = obs["public_snapshot"], obs["tracker_init"]
    h0, h1, d0 = hand0 or {}, hand1 or {1: 2, 11: 2, 13: 2}, drawn0 or {}
    own = [h0.get(a, 0) for a in range(54)]
    own_d = [d0.get(a, 0) for a in range(54)]
    ti["own_hand"], ti["own_drawn"] = own, own_d
    ti["own_pending_arch"], ti["own_shield_arch"] = -1, -1
    mk = [0] * 108
    for a, c in h1.items():
        mk[54 + a] = c
    ti["min_known_flat"] = mk
    used = sum(own) + sum(h1.values()) + sum(disc_sz) + sum(own_d)
    ps["bga_rules"] = [[], bga_rules]
    ps["phase"] = [[], phase]
    ps["announcement"] = [[], ann]
    ps["caller"] = [[], caller]
    ps["current_player"] = [[], cp]
    ps["turn_player"] = [[], tp]
    ps["table_event"] = [[], table_event]
    ps["player_event"] = [[0], player_event[0], [1], player_event[1]]
    ps["deck_size"] = [[], 66 - used]
    ps["hand_counts"] = [x for p in range(2) for a in range(54) for x in ([p, a], own[a] if p == 0 else h1.get(a, 0))]
    ps["hand_size"] = [[0], sum(own), [1], sum(h1.values())]
    ps["drawn_counts"] = [x for a in range(54) for x in ([0, a], own_d[a])]
    ps["discard_size"] = [[0], disc_sz[0], [1], disc_sz[1]]
    ps["discard_top"] = [[0], disc_top[0], [1], disc_top[1]]
    gs = engine.GameSession("seasalt", 42)
    gs.apply_initial_observation(0, obs)
    return np.asarray(gs._encode(0)["features"], dtype=np.float32).reshape(87, 64)


def test_tier3_per_card_facts_and_order_invariance():
    # Case A: kPhaseKeepDrawn (keep_budget = 1) with 2 high-synergy drawn cards A=41 (Sailor +5) and B=27 (Shell +2).
    tok_a = _encode_v2_obs(phase=1, ann=2, caller=1, hand0={40: 1, 26: 1}, drawn0={41: 1, 27: 1})
    for a in (41, 27):
        row = tok_a[17 + a]
        assert row[4 + 34] == 1.0 and row[4 + 44] == 1.0
        assert row[57] > 0.0 and np.any(row[58:64] > 0.0)
    assert tok_a[17 + 41, 4 + 51] == 1.0 and tok_a[17 + 41, 4 + 45] > 0.0
    assert tok_a[17 + 27, 4 + 51] == 0.0 and tok_a[17 + 27, 4 + 45] == 0.0

    # Case B: kPhasePlay in Last Chance final turn — 2 Sharks (21,22) vs 1 Swimmer (16),
    # 2 Starfish (50,51) vs 1 Duo, 2 Shells (26,27) vs 1 Coral Reef shield slot.
    tok_sh = _encode_v2_obs(hand0={16: 1, 21: 1, 22: 1})
    assert tok_sh[17 + 21, 4 + 34] == 1.0 and tok_sh[17 + 22, 4 + 34] == 1.0
    assert tok_sh[17 + 21, 4 + 44] == 1.0 and tok_sh[17 + 22, 4 + 44] == 1.0
    assert float(tok_sh[17 + 21, 4 + 51] + tok_sh[17 + 22, 4 + 51]) == 1.0

    tok_sf = _encode_v2_obs(hand0={7: 2, 50: 1, 51: 1}, bga_rules=0)
    assert tok_sf[17 + 50, 4 + 34] == 1.0 and tok_sf[17 + 51, 4 + 34] == 1.0
    assert tok_sf[17 + 50, 4 + 44] == 1.0 and tok_sf[17 + 51, 4 + 44] == 1.0
    assert float(tok_sf[17 + 50, 4 + 51] + tok_sf[17 + 51, 4 + 51]) == 1.0

    tok_cr = _encode_v2_obs(hand0={26: 1, 27: 1}, table_event=12)
    assert tok_cr[17 + 26, 4 + 34] == 1.0 and tok_cr[17 + 27, 4 + 34] == 1.0
    assert tok_cr[17 + 26, 4 + 44] == 1.0 and tok_cr[17 + 27, 4 + 44] == 1.0
    assert float(tok_cr[17 + 26, 4 + 51] + tok_cr[17 + 27, 4 + 51]) == 1.0

    # Case C: Order invariance — taking A then B vs B then A via setup_bga yields identical Tier 1/2/3 features.
    def _play_take_order(a: int, b: int) -> np.ndarray:
        gt = engine.GameSession("seasalt_full", 99)
        gt.load_external_state(_build_setup_v2([29, 30, a, 32, 33, 34, b, 35, 16, 36], 1, 1, bga_rules=1))
        for keep0, disc0, keep1, disc1 in ((a, 32, 33, 34), (b, 35, 16, 36)):
            for act in (0, 3 + keep0, 57, 169, 0, 3 + keep1, 58, 169):
                gt.apply_action(act)
        gs = engine.GameSession("seasalt", 99)
        gs.apply_initial_observation(0, gt.extract_initial_observation(0))
        return np.asarray(gs._encode(0)["features"], dtype=np.float32).reshape(87, 64)

    tok_ab, tok_ba = _play_take_order(21, 22), _play_take_order(22, 21)
    assert np.allclose(tok_ab[17:71, 4 + 34], tok_ba[17:71, 4 + 34])
    assert np.allclose(tok_ab[17:71, 4 + 44], tok_ba[17:71, 4 + 44])
    assert np.allclose(tok_ab[17:71, 4 + 51], tok_ba[17:71, 4 + 51])
    assert np.isclose(float(np.sum(tok_ab[17:71, 4 + 45])), float(np.sum(tok_ba[17:71, 4 + 45])))


def test_tier3_competing_hoard_budget_cap_ablation():
    # 1) 1 vs 2 vs 4 Sharks (21..24) competing for 1 Swimmer (16) in Last Chance final turn.
    for n in (1, 2, 4):
        tok = _encode_v2_obs(hand0={16: 1, **{a: 1 for a in range(21, 21 + n)}})
        assert float(np.sum(tok[17 + 21:17 + 25, 4 + 34])) == float(n)
        assert float(np.sum(tok[17 + 21:17 + 25, 4 + 51])) == 1.0
        assert float(np.sum(tok[17 + 21:17 + 25, 4 + 45])) == 0.0

    # 2) 1 vs 2 vs 3 Starfish (50..52) competing for 1 Duo under bga_rules=0 and bga_rules=1.
    for br in (0, 1):
        for n in (1, 2, 3):
            tok = _encode_v2_obs(hand0={7: 2, **{a: 1 for a in range(50, 50 + n)}}, bga_rules=br)
            assert float(np.sum(tok[17 + 50:17 + 53, 4 + 34])) == float(n)
            assert float(np.sum(tok[17 + 50:17 + 53, 4 + 51])) == 1.0
            assert np.isclose(float(np.sum(tok[17 + 50:17 + 53, 4 + 45])), 0.4 if br == 0 else 0.0)

    # 3) 1 vs 2 vs 4 Shells (26..29) competing for 1 Coral Reef shield slot.
    for n in (1, 2, 4):
        tok = _encode_v2_obs(hand0={a: 1 for a in range(26, 26 + n)}, table_event=12)
        assert float(np.sum(tok[17 + 26:17 + 30, 4 + 34])) == float(n)
        assert float(np.sum(tok[17 + 26:17 + 30, 4 + 51])) == 1.0
        assert float(np.sum(tok[17 + 26:17 + 30, 4 + 45])) == 0.0

    # 4) 1 vs 2 vs 4 tied top-rank colors on kTokColor [71..81] with max_acq_left=1 vs max_acq_left=0.
    for n_tied, hand_c in ((1, {32: 1}), (2, {32: 1, 37: 1}), (4, {32: 1, 37: 1, 40: 1, 45: 1})):
        tok_acq1 = _encode_v2_obs(phase=0, hand0=hand_c)
        assert float(np.sum(tok_acq1[71:82, 4 + 43])) == float(n_tied)
        assert float(np.sum(tok_acq1[71:82, 4 + 45])) == 1.0
        assert float(np.sum(tok_acq1[71:82, 4 + 31])) == 1.0

        tok_acq0 = _encode_v2_obs(phase=3, hand0=hand_c)
        assert float(np.sum(tok_acq0[71:82, 4 + 43])) == float(n_tied)
        assert float(np.sum(tok_acq0[71:82, 4 + 45])) == 0.0
        assert float(np.sum(tok_acq0[71:82, 4 + 31])) == 0.0
