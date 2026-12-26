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
            toks = np.asarray(sess._encode(sess.current_player)["features"], dtype=np.float32).reshape(-1, 104)
            key, links = np.round(toks[:, 99]).astype(np.int32), np.round(toks[:, 100:104]).astype(np.int32)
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
                    assert tf.size % 104 == 0 and np.all(np.isfinite(tf)) and np.array_equal(tf, of)
                    if variant != "sevenwondersduel_base":
                        tb, ob = np.asarray(truths[p].belief_features(p), dtype=np.float32), np.asarray(obs[p].belief_features(p), dtype=np.float32)
                        assert tb.shape == (2240,) and np.all(np.isfinite(tb)) and np.array_equal(tb, ob)
                    toks = tf.reshape(-1, 104)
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
