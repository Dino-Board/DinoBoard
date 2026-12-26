"""Slice 4B tests: Forest Shuffle 4-mode isolation, mix subseed, V1/V2 cross-encoder benchmark & configs."""

import json
from pathlib import Path

import dinoboard_engine as eng
import numpy as np
import pytest

from scripts.arena_utils import infer_compatible_encoder_variant
from tests.forestshuffle.test_rules_and_scoring import bga_reference_score
from training.model import create_model_from_config, export_onnx
from training.mcts_profile import profile_as_dict, resolve_profile
from training.selfplay_eval import run_eval_batch, run_selfplay_batch

ROOT = Path(__file__).resolve().parents[2]
V1_MODEL = "games/forestshuffle/model/forestshuffle_2p.onnx"
BELIEF_MODEL = "games/forestshuffle/model/forestshuffle_belief_2p.onnx"

FIXED_MODES = [
    ("forestshuffle_base", 0, False, False, 119, 30, 158),
    ("forestshuffle_alpine", 1, True, False, 130, 55, 194),
    ("forestshuffle_woodland", 2, False, True, 130, 55, 194),
    ("forestshuffle_both", 3, True, True, 131, 90, 230),
]


def _assert_no_disabled_cards(st: dict, has_alpine: bool, has_woodland: bool) -> None:
    cids = list(st["p0_hand"]) + list(st["p1_hand"]) + list(st["clearing"])
    for p in (0, 1):
        for tr in st[f"p{p}_trees"]:
            if tr["faceup_card"] >= 0:
                cids.append(tr["faceup_card"])
            cids.extend(tr["top"] + tr["bot"] + tr["left"] + tr["right"])
    for cid in cids:
        assert has_alpine or not (161 <= cid <= 196), f"Alpine card {cid} leaked!"
        assert has_woodland or not (197 <= cid <= 232), f"Woodland card {cid} leaked!"


def _assert_belief_mask_isolated(belief_samples: list[dict], has_alpine: bool, has_woodland: bool) -> None:
    assert len(belief_samples) > 0
    for bs in belief_samples:
        rem = np.asarray(bs["remaining"], dtype=np.int32)
        hands = np.asarray(bs["hand_counts"], dtype=np.int32).reshape(-1, 233)
        assert rem.shape == (233,)
        if not has_alpine:
            assert not rem[161:197].any() and not hands[:, 161:197].any()
        if not has_woodland:
            assert not rem[197:233].any() and not hands[:, 197:233].any()


def _export_v2_cand(out_path: Path) -> str:
    meta = eng.game_metadata("forestshuffle")
    cfg = json.loads((ROOT / "games/forestshuffle/config/train_puct_warmstart_mix.json").read_text())
    net_cfg = {**cfg["network"], "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128}
    net = create_model_from_config(
        net_cfg, input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    ).eval()
    export_onnx(net, out_path, 0)
    return str(out_path)


def test_four_fixed_modes_setup_isolation_and_bga_scoring(tmp_path: Path):
    v2_onnx = _export_v2_cand(tmp_path / "v2_isolation.onnx")
    for gid, exp_mask, has_alp, has_wood, deck_sz, rem_setup, pool_sz in FIXED_MODES:
        s0 = eng.GameSession(gid, seed=101)
        st0 = s0.get_state_dict()
        assert st0["deck_size"] == deck_sz
        assert st0["hand_counts"] == [6, 6]
        assert st0["expansion_mask"] == exp_mask
        assert st0["has_alpine"] is has_alp and st0["has_woodland"] is has_wood
        toks = np.asarray(s0._encode(0)["features"], dtype=np.float32).reshape(-1, 72)
        g = toks[toks[:, 3] == 0][0, 4:66]  # Global token f[0..61]
        expected = np.array([
            float(has_alp), float(has_wood),
            float(exp_mask == 0), float(exp_mask == 1), float(exp_mask == 2), float(exp_mask == 3),
            rem_setup / 90.0, (pool_sz - rem_setup) / float(pool_sz),
        ], dtype=np.float32)
        assert np.allclose(g[54:62], expected, atol=1e-5)

        for g_idx in range(25):
            sess = eng.GameSession(gid, seed=2000 + g_idx)
            ply = 0
            while not sess.is_terminal and ply < 800:
                _assert_no_disabled_cards(sess.get_state_dict(), has_alp, has_wood)
                sess.apply_action(sess.get_heuristic_action("rule_v1", 0.05)["action"])
                ply += 1
            assert sess.is_terminal
            ser = sess.get_state_dict()
            _assert_no_disabled_cards(ser, has_alp, has_wood)
            ref = bga_reference_score(ser)
            for p in range(2):
                assert (ser["score_tree"][p], ser["score_top_bot"][p], ser["score_left_right"][p],
                        ser["score_cave"][p], ser["scores"][p]) == ref[p]

        ep = eng.run_selfplay_episode(
            gid, seed=3001, model_path=v2_onnx, simulations=1, world_cap=1,
            max_game_plies=60, heuristic_guidance_ratio=1.0, heuristic_selector="rule_v1",
        )
        _assert_belief_mask_isolated(ep["belief_samples"], has_alp, has_wood)


def test_mix_mode_subseed_isolation_and_selfplay(tmp_path: Path):
    counts = [0, 0, 0, 0]
    sample_seed = {}
    for seed in range(1, 301):
        st = eng.GameSession("forestshuffle_mix", seed=seed).get_state_dict()
        m = st["expansion_mask"]
        counts[m] += 1
        sample_seed.setdefault(m, (seed, st))
    assert all(45 <= c <= 105 for c in counts), f"Skewed mix counts: {counts}"

    fixed_names = ["forestshuffle_base", "forestshuffle_alpine", "forestshuffle_woodland", "forestshuffle_both"]
    for m, gid in enumerate(fixed_names):
        seed, mix_st = sample_seed[m]
        fix_st = eng.GameSession(gid, seed=seed).get_state_dict()
        assert mix_st["p0_hand"] == fix_st["p0_hand"]
        assert mix_st["p1_hand"] == fix_st["p1_hand"]
        assert mix_st["deck_size"] == fix_st["deck_size"]

    v2_onnx = _export_v2_cand(tmp_path / "v2_mix_sp.onnx")
    sp_cfg = profile_as_dict(resolve_profile("forestshuffle_mix", "selfplay"))
    sp_cfg.update({
        "simulations": 2, "world_cap": 2, "max_game_plies": 50,
        "heuristic_guidance_ratio": 1.0, "heuristic_selector": "rule_v1",
        "heuristic_temperature": 0.0, "training_filter_ratio": 0.0,
        "belief_model_path": "", "safe_mode": False,
        "selfplay_concurrency": {"enabled": False},
    })
    episodes, _ = run_selfplay_batch(
        "forestshuffle_mix", v2_onnx, num_episodes=4, base_seed=500, train_cfg=sp_cfg, max_workers=1,
    )
    assert len(episodes) == 4
    for ep in episodes:
        cs = ep["custom_stats"]
        assert {"expansion_mask", "has_alpine", "has_woodland"} <= set(cs.keys())
        _assert_belief_mask_isolated(ep["belief_samples"], bool(cs["has_alpine"]), bool(cs["has_woodland"]))


def test_current_network_compatibility_and_cross_encoder_benchmark(tmp_path: Path):
    for gid in ("forestshuffle_v1", "forestshuffle_v1_base", "forestshuffle_v1_alpine",
                "forestshuffle_v1_woodland", "forestshuffle_v1_mix"):
        sess = eng.GameSession(gid, seed=7, model_path=V1_MODEL, belief_model_path=BELIEF_MODEL)
        act = sess.get_ai_action(simulations=4, world_cap=2)["action"]
        assert act in sess.get_legal_actions()
        sess.apply_action(act)

    v2_cand = _export_v2_cand(tmp_path / "v2_mix_cand.onnx")
    assert infer_compatible_encoder_variant("forestshuffle_both", V1_MODEL) == "forestshuffle_v1"
    assert infer_compatible_encoder_variant("forestshuffle_mix", V1_MODEL) == "forestshuffle_v1"
    assert infer_compatible_encoder_variant("forestshuffle_both", v2_cand) == ""

    ev_h = eng.run_concurrent_eval_vs_heuristic_batch(
        game_id="forestshuffle_both",
        model_path=v2_cand,
        heuristic_selector="v1_teacher_mcts",
        tasks=[{"seed": 11, "model_is_player": 0}, {"seed": 12, "model_is_player": 1}],
        num_threads=2, simulations=16, world_cap=4, max_game_plies=160,
        belief_model_path=BELIEF_MODEL, batch_size=16, batch_timeout_us=50,
        max_queue_size=64, intra_op_num_threads=1, num_inference_threads=1, leaf_batch_size=4,
    )
    assert len(ev_h["results"]) == 2

    ccfg = {
        "num_threads": 2, "leaf_batch_size": 4, "batch_size": 16, "batch_timeout_us": 50,
        "max_queue_size": 64, "intra_op_num_threads": 1, "num_inference_threads": 1,
        "providers": [], "devices": [],
    }
    for eval_gid in ("forestshuffle_both", "forestshuffle_mix"):
        res = run_eval_batch(
            eval_gid, v2_cand, V1_MODEL, num_games=2, base_seed=42,
            sims_candidate=16, sims_opponent=16, world_cap_candidate=4, world_cap_opponent=4,
            max_workers=2, max_plies=160, c_puct=1.4, temperature=0.0,
            opponent_selection="puct", tail_solve_enabled=False, tail_solve_depth_limit=5,
            tail_solve_node_budget=100000, tail_solve_auxiliary_weight=0.0,
            belief_model_path=BELIEF_MODEL, concurrent_cfg=ccfg,
        )
        assert res["wins"] + res["losses"] + res["draws"] == 2


def test_mix_training_configs_valid():
    cfg_dir = ROOT / "games/forestshuffle/config"
    warm = json.loads((cfg_dir / "train_puct_warmstart_mix.json").read_text())
    klent = json.loads((cfg_dir / "train_cpo_klent_mix.json").read_text())
    fine = json.loads((cfg_dir / "train_puct800_finetune_mix.json").read_text())

    for name, cfg in (("warmstart", warm), ("klent", klent), ("finetune", fine)):
        tr = cfg["training"]
        assert cfg["network"]["type"] == "token_transformer"
        assert tr["eval_game"] == "forestshuffle_both", name
        assert tr["optimizer"]["type"] == "muon", name
        assert tr["mcts_eval_overrides"]["c_puct"] == pytest.approx(1.4)

    for cfg in (warm, fine):
        assert cfg["training"]["algorithm"] == "alphazero"
        assert cfg["training"]["mcts_selfplay_overrides"]["c_puct"] == pytest.approx(1.4)

    ktr = klent["training"]
    assert ktr["algorithm"] == "klent"
    assert "cpo" in ktr["klent"] and ktr["klent"]["cpo"]["num_followers"] >= 1
    assert any(isinstance(b, dict) and b.get("variant") == "forestshuffle_v1" for b in ktr["eval_benchmarks"])
