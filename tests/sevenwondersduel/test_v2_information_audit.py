"""M5 V2 information audit, RelationBias graph, invariance, belief class_groups, and Stage 0->1 smoke tests."""
from __future__ import annotations

import json, re, sys
from pathlib import Path

import numpy as np
import pytest

import dinoboard_engine as eng
from training import cli as train_cli
from training.model import create_belief_model_from_config, create_model_from_config, export_belief_onnx, export_onnx

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("sevenwondersduel_base", "sevenwondersduel_pantheon", "sevenwondersduel_agora", "sevenwondersduel_pa")
SMALL_NET = {
    "type": "token_transformer", "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128,
    "attention": "fused", "value_pool": "type_pool", "relative_position_radius": 6, "anchor_embedding": False,
}


def _export_tiny_models(tmp_path: Path, game_id: str = "sevenwondersduel_pa") -> tuple[Path, Path]:
    meta = eng.game_metadata(game_id)
    b_cfg = json.loads((ROOT / "games/sevenwondersduel/config/belief.json").read_text())
    b_small = {**b_cfg, "d_model": 64, "num_layers": 1, "num_heads": 4, "ffn_dim": 128, "head": [64, 64]}
    pv = create_model_from_config(SMALL_NET, input_dim=0, policy_dim=meta["action_space"],
                                 num_players=meta["num_players"], token_layout=meta["token_layout"]).eval()
    bn = create_belief_model_from_config(b_small, input_dim=meta["belief_feature_dim"], output_dim=meta["belief_logit_count"],
                                        sequence_layout=meta["belief_sequence_layout"]).eval()
    mp, bp = tmp_path / "tiny_pv.onnx", tmp_path / "tiny_belief.onnx"
    export_onnx(pv, mp, 0)
    export_belief_onnx(bn, bp, meta["belief_feature_dim"])
    return mp, bp


def test_conspire_topdeck_no_truth_leak_and_causal_tell(tmp_path: Path) -> None:
    mp, bp = _export_tiny_models(tmp_path, "sevenwondersduel_agora")
    truth = eng.GameSession("sevenwondersduel_agora", seed=1, model_path="", use_filter=False)
    obs = [eng.GameSession("sevenwondersduel_agora", seed=9001 + i, model_path=str(mp), belief_model_path=str(bp), use_filter=False) for i in range(2)]
    init0 = truth.extract_initial_observation(0)
    for o in obs:
        o.apply_initial_observation(0, init0)

    rng = np.random.default_rng(1)
    p0_rem_top = p1_drew_top = False
    for _ in range(180):
        if truth.is_terminal:
            break
        cp, legal = truth.current_player, truth.get_legal_actions()
        if cp == 0 and not p0_rem_top and 539 in legal:
            act = 539
        elif cp == 0 and 530 in legal:
            act, p0_rem_top = 530, True
        elif p0_rem_top and cp == 1 and 539 in legal:
            act, p1_drew_top = 539, True
        else:
            cands = [a for a in legal if (458 <= a <= 463) or a == 539 or (365 <= a <= 455)]
            act = int(cands[0]) if cands else int(legal[int(rng.integers(0, len(legal)))])
        tr = truth.apply_action_with_trace(act, 0)
        for o in obs:
            o.apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])
        if p1_drew_top and truth.current_player == 0:
            break

    assert p0_rem_top and p1_drew_top
    snap_a, snap_b = obs[0].get_belief_snapshot(), obs[1].get_belief_snapshot()
    assert snap_a == snap_b and snap_a["remnant_top_counts"][0] >= 1 and snap_a["drew_opp_topdeck_counts"][1] >= 1

    f_t = np.asarray(truth._encode(0)["features"], dtype=np.float32)
    f_o = [np.asarray(o._encode(0)["features"], dtype=np.float32) for o in obs]
    b_t = np.asarray(truth.belief_features(0), dtype=np.float32)
    b_o = [np.asarray(o.belief_features(0), dtype=np.float32) for o in obs]
    assert np.array_equal(f_t, f_o[0]) and np.array_equal(f_o[0], f_o[1])
    assert np.array_equal(b_t, b_o[0]) and np.array_equal(b_o[0], b_o[1])

    for i, o in enumerate(obs):
        res = o.get_ai_action(simulations=4, world_cap=4, temperature=0.0, opponent_selection="prior")
        assert res["action"] in o.get_legal_actions()
        assert np.array_equal(f_o[i], np.asarray(o._encode(0)["features"], dtype=np.float32))
        assert np.array_equal(b_o[i], np.asarray(o.belief_features(0), dtype=np.float32))


def test_pyramid_cover_and_building_relation_bias_nonzero_4modes() -> None:
    for variant in VARIANTS:
        sess = eng.GameSession(variant, seed=17, model_path="", use_filter=False)
        rng = np.random.default_rng(17)
        cover_edges = bld_edges = 0
        for _ in range(40):
            if sess.is_terminal:
                break
            toks = np.asarray(sess._encode(sess.current_player)["features"], dtype=np.float32).reshape(-1, 112)
            key, links = np.round(toks[:, 107]).astype(np.int32), np.round(toks[:, 108:112]).astype(np.int32)
            assert np.all((key >= 0) & (key <= 140)) and np.all((links >= 0) & (links <= 140))
            adj = ((links[:, :, None] > 0) & (links[:, :, None] == key[None, None, :])).any(axis=1)
            undir = adj | adj.T
            tt = np.round(toks[:, 3]).astype(np.int32)
            exposed = (tt == 5) & (toks[:, 7] > 0.5) & (toks[:, 19] > 0.5)
            hidden_slot = (tt == 5) & (key >= 116) & (key <= 140)
            cover_edges += int(undir[np.ix_(exposed, hidden_slot)].sum())
            bld_rel = ((key >= 1) & (key <= 91)) | ((key >= 103) & (key <= 107))
            bld_edges += int((undir & np.outer(bld_rel, bld_rel)).sum())
            legal = sess.get_legal_actions()
            sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))
        assert cover_edges > 0 and bld_edges > 0, f"{variant}: cover={cover_edges}, bld={bld_edges}"


def test_p0_p1_feature_channels_and_world_invariance() -> None:
    saw_sole_unlock = saw_unbuilt_wonder = False
    saw_global_p1 = saw_player_p1 = saw_cone1 = saw_cone2 = saw_wonder_p1 = False
    for variant in VARIANTS:
        truths = [eng.GameSession(variant, seed=23, model_path="", use_filter=False) for _ in (0, 1)]
        obs = [eng.GameSession(variant, seed=100 + p, model_path="", use_filter=False) for p in (0, 1)]
        for p in (0, 1):
            obs[p].apply_initial_observation(p, truths[p].extract_initial_observation(p))
        rng = np.random.default_rng(23)
        for ply in range(65):
            if truths[0].is_terminal:
                break
            if ply % 5 == 0:
                for p in (0, 1):
                    tf = np.asarray(truths[p]._encode(p)["features"], dtype=np.float32)
                    of = np.asarray(obs[p]._encode(p)["features"], dtype=np.float32)
                    assert tf.size % 112 == 0 and np.all(np.isfinite(tf)) and np.array_equal(tf, of)
                    if variant != "sevenwondersduel_base":
                        tb, ob = np.asarray(truths[p].belief_features(p), dtype=np.float32), np.asarray(obs[p].belief_features(p), dtype=np.float32)
                        assert tb.shape == (2240,) and np.all(np.isfinite(tb)) and np.array_equal(tb, ob)
                    toks = tf.reshape(-1, 112)
                    tt = np.round(toks[:, 3]).astype(np.int32)
                    gl = toks[tt == 0]
                    assert len(gl) == 1
                    saw_global_p1 = saw_global_p1 or bool(np.any(gl[0, 85:99] != 0.0))
                    pl = toks[tt == 2]
                    assert len(pl) == 2
                    saw_player_p1 = saw_player_p1 or bool(np.any(pl[:, 85:99] != 0.0))
                    dc = toks[tt == 5]
                    if len(dc) > 0:
                        exp_m, cov1_m = dc[:, 19] > 0.5, np.isclose(dc[:, 20], 0.5)
                        assert np.all(dc[exp_m, 20] == 0.0) and np.all(dc[cov1_m, 19] == 0.0)
                        assert np.all(dc[exp_m, 85:88] == 0.0)
                        cov_m = dc[:, 20] > 0.0
                        if np.any(cov_m):
                            assert np.all(dc[cov_m, 85] > 0.0)
                        saw_cone1 = saw_cone1 or bool(np.any(dc[:, 86] == 1.0))
                        saw_cone2 = saw_cone2 or bool(np.any(dc[:, 87] == 1.0))
                        saw_sole_unlock = saw_sole_unlock or (bool(np.any(dc[exp_m, 73] >= 0.5)) and bool(np.any(cov1_m)))
                    wn = toks[(tt == 6) & (toks[:, 8] > 0.5) & (toks[:, 10] < 0.5)]
                    if len(wn) > 0:
                        assert np.all(wn[:, 24:28] >= 0.0) and np.all((wn[:, 25] == 0.0) | (wn[:, 25] == 1.0)) and np.all((wn[:, 27] == 0.0) | (wn[:, 27] == 1.0))
                        assert np.all(wn[:, 31:35] >= 0.0)
                        assert np.all((wn[:, 33] == 0.0) | (wn[:, 33] == 1.0)) and np.all((wn[:, 34] == 0.0) | (wn[:, 34] == 1.0))
                        saw_wonder_p1 = saw_wonder_p1 or bool(np.any(wn[:, 31] > 0.0) and np.any(wn[:, 33:35] > 0.0))
                        saw_unbuilt_wonder = True
            legal = truths[0].get_legal_actions()
            act = int(legal[int(rng.integers(0, len(legal)))])
            for p in (0, 1):
                tr = truths[p].apply_action_with_trace(act, p)
                obs[p].apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])
        if variant != "sevenwondersduel_base":
            res = eng.test_belief_tracker(variant, seed=23, plies=40, randomize_trials=4)
            assert all(h == res["original_hash"] for h in res["trial_hashes"])
    assert saw_sole_unlock and saw_unbuilt_wonder
    assert saw_global_p1 and saw_player_p1 and saw_cone1 and saw_cone2 and saw_wonder_p1


def test_belief_disjoint_class_groups_training_prior(tmp_path: Path) -> None:
    sl = eng.game_metadata("sevenwondersduel_pa")["belief_sequence_layout"]
    groups = sl["class_groups"]
    assert sl["classes"] == 31 and sl["segments"] == 7 and groups == [i // 3 for i in range(15)] + [5] * 16

    mp, bp = _export_tiny_models(tmp_path, "sevenwondersduel_pa")
    saw_pan = saw_consp = False
    for seed in (31, 32):
        ep = eng.run_selfplay_episode("sevenwondersduel_pa", seed=seed, model_path=str(mp), belief_model_path=str(bp),
                                      simulations=4, world_cap=2, temperature=1.0, max_game_plies=150)
        for bs in ep["belief_samples"]:
            rem, hands = np.asarray(bs["remaining"], dtype=np.int32), np.asarray(bs["hand_counts"], dtype=np.int32)
            if int(hands[:6].sum()) == 0 and int(hands[6].sum()) == 0:
                continue
            rows = eng.belief_sequence_training_rows(31, 7, rem[None, :], hands[None, :, :], class_groups=groups)
            for tgt, lp in zip(rows["target"], rows["log_prior"]):
                t = int(tgt)
                assert np.isfinite(lp[t]) and float(lp[t]) > -10.0
                if t < 15:
                    saw_pan = True
                    illegal = [c for c in range(31) if groups[c] != groups[t]]
                    assert len(illegal) == 28 and np.all(lp[illegal] == -np.inf)
                else:
                    saw_consp = True
                    assert np.all(lp[:15] == -np.inf)
    assert saw_pan and saw_consp


def test_three_stage_pipeline_smoke_with_breakdown_and_belief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="training.pipeline")
    b_cfg = json.loads((ROOT / "games/sevenwondersduel/config/belief.json").read_text())
    b_path = tmp_path / "belief_small.json"
    b_path.write_text(json.dumps({**b_cfg, "d_model": 64, "num_layers": 1, "num_heads": 4, "ffn_dim": 128, "head": [64, 64]}))

    s0 = train_cli.deep_merge(json.loads((ROOT / "games/sevenwondersduel/config/train_puct_warmstart_mix.json").read_text()), {
        "network": SMALL_NET, "heuristic_guidance": {"initial_ratio": 0.0, "hold_steps": 0, "steps": 0},
        "training": {
            "steps": 1, "episodes_per_step": 4, "batch_size": 32, "alphazero_microbatch_size": 32, "alphazero_amp": "none",
            "target_replay_ratio": 1.0, "belief_target_replay_ratio": 1.0, "inference_precision": "fp32", "checkpoint_every": 1,
            "playout_cap": {"full_simulations": 6, "fast_simulations": 2, "full_search_prob": 0.5},
            "mcts_selfplay_overrides": {"simulations": 6, "world_cap": 2},
            "selfplay_concurrency": {"enabled": True, "leaf_batch_size": 4, "evaluator": {"batch_size": 32, "num_inference_threads": 1, "providers": []}},
        }, "runtime": {"workers": 2, "eval_every": 0, "eval_games": 0, "save_every": 1},
    })
    s1 = train_cli.deep_merge(json.loads((ROOT / "games/sevenwondersduel/config/train_cpo_klent_mix.json").read_text()), {
        "network": SMALL_NET,
        "training": {
            "steps": 1, "episodes_per_step": 6, "batch_size": 32, "on_policy_microbatch_size": 32, "on_policy_amp": "none",
            "async_selfplay": False, "belief_target_replay_ratio": 1.0, "inference_precision": "fp32", "checkpoint_every": 1,
            "klent": {"minibatch_size": 32, "cpo": {"num_followers": 2, "follower_alpha_scales": [0.5, 2.0]}},
            "selfplay_concurrency": {"enabled": True, "leaf_batch_size": 1, "evaluator": {"batch_size": 32, "num_inference_threads": 1, "providers": []}},
        }, "runtime": {"workers": 2, "eval_every": 0, "eval_games": 0, "save_every": 1},
    })
    s0_path, s1_path = tmp_path / "stage0.json", tmp_path / "stage1.json"
    s0_path.write_text(json.dumps(s0))
    s1_path.write_text(json.dumps(s1))

    d0, d1 = tmp_path / "run_s0", tmp_path / "run_s1"
    monkeypatch.setattr(sys, "argv", ["training.cli", "--game", "sevenwondersduel_mix", "--train-config", str(s0_path), "--belief-config", str(b_path), "--output", str(d0)])
    assert train_cli.main() == 0
    monkeypatch.setattr(sys, "argv", ["training.cli", "--game", "sevenwondersduel_mix", "--train-config", str(s1_path), "--belief-config", str(b_path), "--init-from", str(d0 / "checkpoint.pt"), "--output", str(d1)])
    assert train_cli.main() == 0

    for d in (d0, d1):
        assert (d / "checkpoint.pt").exists() and (d / "belief_checkpoint.pt").exists()
        assert (d / "models/model_latest.onnx").exists() and (d / "models/belief_latest.onnx").exists()
    assert (d1 / "models/model_cpo_fused_selfplay.onnx").exists()
    for tag in ("p_loss", "v_loss", "s_loss", "sb_loss", "q_loss", "f_loss", "b_loss"):
        vals = [float(m.group(1)) for m in re.finditer(rf"{tag}=([-+0-9.eE]+|nan|inf|-inf)", caplog.text, re.I)]
        assert vals and all(np.isfinite(vals)), f"Expected finite {tag}, got {vals}"


def _encode_swd_snapshot(
    *,
    age: int = 3,
    actor: int = 0,
    coins: tuple[int, int] = (0, 0),
    wonders: list[tuple[int, int, int, int]] | None = None,
    board_cards: list[tuple[int, int]] | None = None,
    pantheon_slots: list[tuple[int, int]] | None = None,
    conspiracies: list[tuple[int, int, int, int, bool]] | None = None,
) -> np.ndarray:
    """Construct a masked PA snapshot directly via public_snapshot + private_mat and encode perspective 0.

    wonders: [(m_idx, owner, pos, flags)]  (m_idx in 0..15, flags: 2=kConstructed)
    board_cards: [(m_idx, pos)]            (m_idx in 16..106, pos e.g. 3706/3708/3607)
    pantheon_slots: [(m_idx, space)]       (m_idx in 122..137, space in 1..6)
    conspiracies: [(m_idx, owner, pos, flags, private_to_p0)]  (m_idx in 138..153, flags: 4=kPrepared)
    """
    sess = eng.GameSession("sevenwondersduel_pa", seed=1, model_path="", use_filter=False)
    init0 = sess.extract_initial_observation(0)

    # Material placements: default all 183 to kBox (zone=0, pos=0, owner=-1, flags=0), known_to=3.
    pub_mats: dict[int, tuple[int, int, int, int]] = {m: (0, 0, -1, 0) for m in range(183)}
    priv_mat = [[0] * 183, [0] * 183]
    anon_slots: list[tuple[int, int, int, int, int, int, int]] = []

    for m, owner, pos, flags in (wonders or []):
        pub_mats[m] = (6, pos, owner, flags)  # Zone::kPlayerArea = 6
    for m, pos in (board_cards or []):
        pub_mats[m] = (4, pos, -1, 1)  # Zone::kDraftPool = 4, kFaceUp = 1
    for m, space in (pantheon_slots or []):
        pub_mats[m] = (9, space, -1, 1)  # Zone::kPantheon = 9, kFaceUp = 1
    for m, owner, pos, flags, priv_p0 in (conspiracies or []):
        if priv_p0:
            pub_mats.pop(m, None)
            v = 1 | ((6 & 0xF) << 1) | (((owner + 1) & 0x3) << 5) | ((flags & 0x3F) << 7) | (((pos + 32768) & 0xFFFF) << 13)
            priv_mat[0][m] = v - (1 << 32) if v >= (1 << 31) else v
            anon_slots.append((4, 0, 6, pos, owner, flags & 0x2F, 1))  # MaterialKind::kConspiracy=4
        else:
            pub_mats[m] = (6, pos, owner, flags)

    pub_vec: list[int] = [
        0x7D04, 3,          # kPackVersion, kExpBoth
        6, actor, 0,        # NodeKind::kPlayerTurn=6, actor, kNoNodeSource=0
        0,                  # pending_count=0
        coins[0], 0, 12, 0, 0, 0, 0, 0, 0,  # p0 coins, astarte, senate_reserve, influence[6]
        coins[1], 0, 12, 0, 0, 0, 0, 0, 0,  # p1
        age, 0, 0, 0, -99, 0, 0, 0, 0,      # age, game_start=0, age_start=0, conflict=0, minerva=None, mil[4]
        0, -1,              # TerminalReason::kNone=0, winner=-1
        0, -1, 0,           # has_pending_turn=0
        0, 0,               # may_trigger_prepared_conspiracy=0, pending_opp_bt=0
        0, 0,               # prefix_len=0, ev_len=0
        len(pub_mats),
    ]
    for m in sorted(pub_mats):
        z, pos, own, flg = pub_mats[m]
        pub_vec.extend([m, z, pos, own, flg])
    pub_vec.append(len(anon_slots))
    for s in sorted(anon_slots):
        pub_vec.extend(s)

    init0["public_snapshot"]["public"] = [init0["public_snapshot"]["public"][0], pub_vec]
    init0["public_snapshot"]["private"] = [x for m in range(183) for x in ([0, m], priv_mat[0][m])]
    sess.apply_initial_observation(0, init0)
    feats = np.asarray(sess._encode(0)["features"], dtype=np.float32).reshape(-1, 112)
    assert np.all(np.isfinite(feats))
    return feats


def _tok_by_entity(toks: np.ndarray, tok_type: int) -> dict[int, np.ndarray]:
    sub = toks[np.round(toks[:, 3]).astype(np.int32) == tok_type]
    return {int(np.round(r[1])): r for r in sub if int(np.round(r[1])) > 0}


def test_three_layer_facts_preserved_and_order_invariance() -> None:
    # Case A: 2 independently affordable wonders (m=0, m=1, coin_cost=8 each) compete for
    # (A1) the last 7th global wonder slot (6 wonders already constructed) or (A2) single-wonder cash (8 coins).
    built_6 = [(4 + i, 1, i, 2) for i in range(4)] + [(8 + i, 0, i, 2) for i in range(2)]
    for extra_built, coins in ((built_6, (20, 0)), (built_6[:4], (8, 0))):
        toks_a = _encode_swd_snapshot(
            age=3, actor=0, coins=coins,
            wonders=extra_built + [(0, 0, 0, 0), (1, 0, 1, 0)],
            board_cards=[(77, 3706), (78, 3708)],
        )
        toks_b = _encode_swd_snapshot(
            age=3, actor=0, coins=coins,
            wonders=extra_built + [(0, 0, 1, 0), (1, 0, 0, 0)],  # swapped slot positions
            board_cards=[(77, 3706), (78, 3708)],
        )
        wm_a, wm_b = _tok_by_entity(toks_a, 6), _tok_by_entity(toks_b, 6)
        for eid in (1, 2):
            assert wm_a[eid][25] == 1.0 and wm_a[eid][33] == 1.0  # Layer 1 affordable preserved on BOTH
            assert np.array_equal(wm_a[eid], wm_b[eid])
        plans = [wm_a[1][37], wm_a[2][37]]
        assert sum(plans) <= 1.0 and sum(plans) == 1.0
        for eid in (1, 2):
            if wm_a[eid][37] == 0.0:
                assert wm_a[eid][38] == 0.0  # Layer 3 zeroed for losing candidate
        assert np.array_equal(toks_a[toks_a[:, 3] == 2], toks_b[toks_b[:, 3] == 2])
        assert np.array_equal(toks_a[toks_a[:, 3] == 0], toks_b[toks_b[:, 3] == 0])

    # Case B: 2 prepared valid-target Conspiracies (m=142,145 -> ids 5,8) AND 2 affordable exposed DraftCards
    # (m=77,78 -> ids 62,63, cost=8 each) competing for last Age III pick / 8 coins.
    base_consp = [(142, 0, 0, 4, True), (145, 0, 1, 4, True)]
    swap_consp = [(142, 0, 1, 4, True), (145, 0, 0, 4, True)]
    toks_1 = _encode_swd_snapshot(
        age=3, actor=0, coins=(8, 0),
        board_cards=[(77, 3706), (78, 3708)],
        conspiracies=base_consp,
    )
    toks_2 = _encode_swd_snapshot(
        age=3, actor=0, coins=(8, 0),
        board_cards=[(77, 3706), (78, 3708)],
        conspiracies=swap_consp,
    )
    cm_1, cm_2 = _tok_by_entity(toks_1, 9), _tok_by_entity(toks_2, 9)
    for eid in (143, 146):
        assert cm_1[eid][32] == 1.0  # Layer 1 valid_tgt preserved on BOTH
        assert np.array_equal(cm_1[eid], cm_2[eid])
    assert cm_1[143][38] + cm_1[146][38] <= 1.0
    for eid in (143, 146):
        if cm_1[eid][38] == 0.0:
            assert cm_1[eid][33] == 0.0 and cm_1[eid][39] == 0.0  # Layer 3 zeroed

    dm_1 = _tok_by_entity(toks_1, 5)
    for eid in (78, 79):
        assert dm_1[eid][63] == 1.0  # Layer 1 affordable preserved on BOTH exposed cards
    assert dm_1[78][99] + dm_1[79][99] <= 1.0
    for eid in (78, 79):
        if dm_1[eid][99] == 0.0 and dm_1[eid][100] == 0.0:
            assert dm_1[eid][94] == 0.0 and dm_1[eid][95] == 0.0 and dm_1[eid][96] == 0.0

    # Strict order invariance across all emitted token types aligned by (tok_type, entity_id)
    for tt in (0, 2, 5, 6, 9):
        a = toks_1[np.round(toks_1[:, 3]).astype(np.int32) == tt]
        b = toks_2[np.round(toks_2[:, 3]).astype(np.int32) == tt]
        assert a.shape == b.shape
        for ra, rb in zip(sorted(a, key=lambda r: int(round(r[1]))), sorted(b, key=lambda r: int(round(r[1])))):
            assert np.array_equal(ra, rb)


def test_endgame_hoarding_budget_cap_ablation() -> None:
    def _player_stats(toks: np.ndarray) -> tuple[float, float, float, float]:
        p0 = toks[(np.round(toks[:, 3]).astype(np.int32) == 2) & (toks[:, 7] > 0.5)][0]
        # (wonder_vp, aux_vp, proj_vp, stalls)
        return float(p0[67]), float(p0[79]), float(p0[80]), float(p0[85])

    # 1) Conspiracies (1 vs 2 vs 4): Age III last 1 card / 1 turn, no extra turn
    # 1a) Unprepared conspiracies cannot be prepared+triggered in 1 turn -> strictly 0 regardless of count (1->2->4)
    unprep_ids = [142, 145, 146, 152]  # conspiracies 5, 8, 9, 15 (all valid_tgt=True, vp_eq=4.0)
    for k in (1, 2, 4):
        toks = _encode_swd_snapshot(
            age=3, actor=0, coins=(0, 0),
            board_cards=[(77, 3706)],
            conspiracies=[(cid, 0, i, 0, True) for i, cid in enumerate(unprep_ids[:k])],
        )
        cm = _tok_by_entity(toks, 9)
        assert sum(float(r[38]) for r in cm.values()) == 0.0
        assert sum(float(r[39]) for r in cm.values()) == 0.0
        _, aux_vp, proj_vp, stalls = _player_stats(toks)
        assert aux_vp == 0.0 and proj_vp == 0.0 and stalls == 0.0

    # 1b) Prepared conspiracies in 1-turn endgame (1 vs 2 vs 4) -> strictly capped at 1
    prep_ref = None
    for k in (1, 2, 4):
        toks = _encode_swd_snapshot(
            age=3, actor=0, coins=(0, 0),
            board_cards=[(77, 3706)],
            conspiracies=[(cid, 0, i, 4, True) for i, cid in enumerate(unprep_ids[:k])],
        )
        cm = _tok_by_entity(toks, 9)
        in_plan_sum = sum(float(r[38]) for r in cm.values())
        l3_sum = sum(float(r[39]) for r in cm.values())
        stats = _player_stats(toks)
        if prep_ref is None:
            prep_ref = (in_plan_sum, l3_sum, stats)
            assert in_plan_sum == 1.0 and l3_sum > 0.0 and stats[3] == 0.25
        else:
            assert (in_plan_sum, l3_sum, stats) == prep_ref

    # 2) Unbuilt affordable wonders (1 vs 2 vs 3) competing for last 7th global wonder slot (or 8-coin cash)
    built_6 = [(4 + i, 1, i, 2) for i in range(4)] + [(8 + i, 0, i, 2) for i in range(2)]
    wonder_cands = [0, 1, 2]  # all cost 8 coins, no extra turn; m=0 has highest vp=9 so always selected first
    for extra_built, coins in ((built_6, (30, 0)), (built_6[:4], (8, 0))):
        w_ref = None
        for k in (1, 2, 3):
            toks = _encode_swd_snapshot(
                age=3, actor=0, coins=coins,
                wonders=extra_built + [(m, 0, i, 0) for i, m in enumerate(wonder_cands[:k])],
                board_cards=[(77, 3706)],
            )
            wm = _tok_by_entity(toks, 6)
            unbuilt = [wm[m + 1] for m in wonder_cands[:k]]
            in_plan_sum = sum(float(r[37]) for r in unbuilt)
            l3_sum = sum(float(r[38]) for r in unbuilt)
            stats = _player_stats(toks)
            if w_ref is None:
                w_ref = (in_plan_sum, l3_sum, stats)
                assert in_plan_sum == 1.0 and l3_sum > 0.0 and stats[0] > 0.0
            else:
                assert (in_plan_sum, l3_sum, stats) == w_ref

    # 3) Fixed 5 coins facing 1 vs 2 vs 3 Pantheon slots (spaces 4,5,6 -> costs 5,4,3; any 2 >= 7 > 5)
    #    and fixed 8 coins facing 1 vs 2 vs 3 exposed 8-coin DraftCards (m=77,78,80)
    god_cands = [(122, 4), (125, 5), (129, 6)]  # Divinities 1, 4, 8 (identical vp_equiv=1.0)
    g_ref = None
    for k in (1, 2, 3):
        toks = _encode_swd_snapshot(
            age=3, actor=0, coins=(5, 0),
            board_cards=[(77, 3706)],
            pantheon_slots=god_cands[:k],
        )
        slots = toks[np.round(toks[:, 3]).astype(np.int32) == 4]
        divs = _tok_by_entity(toks, 8)
        slot_plan_sum = float(slots[:, 43].sum())
        div_plan_sum = sum(float(r[34]) for r in divs.values())
        div_l3_sum = sum(float(r[36]) for r in divs.values())
        stats = _player_stats(toks)
        if g_ref is None:
            g_ref = (slot_plan_sum, div_plan_sum, div_l3_sum, stats)
            assert slot_plan_sum == 1.0 and div_plan_sum == 1.0 and div_l3_sum > 0.0 and stats[3] == 0.25
        else:
            assert (slot_plan_sum, div_plan_sum, div_l3_sum, stats) == g_ref

    draft_cands = [(102, 3605), (103, 3607), (104, 3609)]  # Grand Temples (cost=10 each, est=5, all row-6 exposed)
    d_ref = None
    for k in (1, 2, 3):
        toks = _encode_swd_snapshot(
            age=3, actor=0, coins=(10, 0),
            board_cards=draft_cands[:k],
        )
        dm = _tok_by_entity(toks, 5)
        in_plan_sum = sum(float(r[99]) for r in dm.values())
        l3_sum = sum(float(r[94]) for r in dm.values())
        gt_l3_sum = sum(float(r[78]) for r in dm.values())
        p0 = toks[(np.round(toks[:, 3]).astype(np.int32) == 2) & (toks[:, 7] > 0.5)][0]
        gt_vp, proj_vp = float(p0[68]), float(p0[80])
        if d_ref is None:
            d_ref = (in_plan_sum, l3_sum, gt_l3_sum, gt_vp, proj_vp)
            assert in_plan_sum == 1.0 and l3_sum > 0.0 and gt_l3_sum > 0.0 and gt_vp > 0.0 and proj_vp > 0.0
        else:
            assert (in_plan_sum, l3_sum, gt_l3_sum, gt_vp, proj_vp) == d_ref

