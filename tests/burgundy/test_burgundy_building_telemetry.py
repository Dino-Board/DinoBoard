"""End-to-end tests for Burgundy Building Selection Probability & Terminal Building Telemetry."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest

from training.burgundy_telemetry import (
    BUILDING_NAMES,
    extract_building_action_masks,
    should_log_burgundy_telemetry,
)
from training.cli import find_game_config, find_heuristic_config
from training.pipeline import run_training_loop


def _tiny_burgundy_train_cfg(*, warmstart: bool) -> dict:
    klent_block = {
        "alpha": 0.05,
        "beta": 1.0,
        "epochs": 1,
        "minibatch_size": 128,
        "q_loss_weight": 1.0,
        "value_loss_weight": 0.5,
        "zero_init_q": True,
        "cpo": {
            "num_followers": 3,
            "kl_to_leader": 0.5,
            "leader_episode_ratio": 0.25,
            "matchup_mode": "vs_leader",
            "follower_self_ratio": 0.0,
            "off_policy_weight": 1.0,
            "is_clip": 2.0,
            "follower_loss_weight": 1.0,
            "follower_on_leader_weight": 0.25,
            "follower_alpha_min_scale": 0.5,
            "follower_alpha_max_scale": 2.0,
            "diversity_coef": 0.02,
            "init_noise_std": 0.02,
        },
    }
    return {
        "network": {
            "type": "token_transformer",
            "d_model": 32,
            "num_layers": 1,
            "num_heads": 2,
            "ffn_dim": 64,
            "attention": "fused",
            "value_pool": "type_pool",
            "anchor_embedding": False,
            "relative_position_radius": 6,
        },
        "training": {
            "algorithm": "klent",
            "klent": klent_block,
            "steps": 1,
            "episodes_per_step": 4,
            "batch_size": 32,
            "learning_rate": 1e-3,
            "train_batches_per_step": 1,
            "replay_buffer_size": 2048,
            "opponent_pool_enabled": False,
            "opponent_pool_self_ratio": 1.0,
            "inference_precision": "fp32",
            "selfplay_concurrency": {
                "enabled": True,
                "leaf_batch_size": 1,
                "opponent_pool_max_distinct": 1,
                "evaluator": {
                    "batch_size": 16,
                    "batch_timeout_us": 50,
                    "max_queue_size": 128,
                    "intra_op_num_threads": 1,
                    "num_inference_threads": 1,
                    "providers": ["cpu"],
                },
            },
        },
        "mcts": {
            "selfplay": {"simulations": 2, "world_cap": 1, "temperature": 1.0, "search": {}},
            "eval": {"simulations": 2, "world_cap": 1, "search": {}},
        },
        "heuristic_guidance": {
            "name": "rule_v1",
            "initial_ratio": 1.0 if warmstart else 0.0,
            "hold_steps": 1 if warmstart else 0,
            "steps": 2 if warmstart else 0,
            "temperature": 0.0,
        },
        "heuristic": find_heuristic_config("burgundy")[0],
        "runtime": {"workers": 2, "eval_every": 0, "eval_games": 0, "save_every": 10, "seed": 20261216},
    }


def _assert_valid_role_probs(entry: dict, *, require_plies: bool) -> None:
    if require_plies:
        assert entry["n_plies"] > 0
        assert entry["n_avail"] > 0
    for key in ("uncond_chosen_rate", "cond_avail_rate", "cond_chosen_rate", "cond_policy_prob", "cond_policy_prob_shared"):
        assert 0.0 <= entry[key] <= 1.0 + 1e-6
    assert set(entry["subtype_chosen_share"].keys()) == set(BUILDING_NAMES)
    assert set(entry["subtype_policy_prob"].keys()) == set(BUILDING_NAMES)
    assert all(0.0 <= v <= 1.0 + 1e-6 for v in entry["subtype_policy_prob"].values())
    assert sum(entry["subtype_policy_prob"].values()) == pytest.approx(entry["cond_policy_prob"], abs=1e-5)
    ch_sum = sum(entry["subtype_chosen_share"].values())
    assert ch_sum == pytest.approx(1.0, abs=1e-5) or ch_sum == pytest.approx(0.0, abs=1e-5)


def test_trigger_schedule_and_action_masks():
    assert BUILDING_NAMES == (
        "market", "carpenter", "church", "warehouse",
        "boarding_house", "bank", "town_hall", "watchtower",
    )
    assert should_log_burgundy_telemetry(1, 100, False, False, 25)
    assert not should_log_burgundy_telemetry(2, 100, False, False, 25)
    assert should_log_burgundy_telemetry(25, 100, False, False, 25)
    assert should_log_burgundy_telemetry(41, 100, True, False, 25)
    assert not should_log_burgundy_telemetry(42, 100, True, True, 25)
    assert should_log_burgundy_telemetry(100, 100, True, True, 25)

    feats = np.zeros((2, 105, 80), dtype=np.float32)
    mask = np.zeros((2, 135), dtype=np.uint8)
    # State 0: Depot slot 0 holds Market (0), Storage slot 2 holds Watchtower (7)
    feats[0, 9, 9] = 1.0
    feats[0, 9, 15 + 0] = 1.0
    feats[0, 27, 9] = 1.0
    feats[0, 27, 15 + 7] = 1.0
    mask[0, [0, 12, 36, 40, 134]] = 1
    bldg_m, sub_m = extract_building_action_masks(feats, mask)
    assert set(np.flatnonzero(bldg_m[0]).tolist()) == {0, 12, 40}
    assert set(np.flatnonzero(sub_m[0, :, 0]).tolist()) == {0, 12}
    assert set(np.flatnonzero(sub_m[0, :, 7]).tolist()) == {40}
    assert not bldg_m[1].any()


def test_burgundy_warmstart_and_klent_cpo_telemetry(tmp_path: Path, caplog):
    game_cfg = find_game_config("burgundy")

    # 1. 1-step rule_v1 warmstart mini-run
    ws_dir = tmp_path / "warmstart_run"
    caplog.set_level(logging.INFO)
    caplog.clear()
    run_training_loop(
        game_id="burgundy", game_config=game_cfg, train_config=_tiny_burgundy_train_cfg(warmstart=True),
        output_dir=ws_dir, steps=1, episodes_per_step=4, eval_every=0, eval_games=0,
        eval_benchmarks=[], max_workers=2, batch_size=32, learning_rate=1e-3, seed=101, save_every=10,
    )
    ws_lines = (ws_dir / "building_telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(ws_lines) == 1
    ws_rec = json.loads(ws_lines[0])
    assert ws_rec["step"] == 1 and ws_rec["mode"] == "warmstart"
    _assert_valid_role_probs(ws_rec["selection"]["warmstart"], require_plies=True)
    for role in ("L", "F0", "F1", "F2", "F_all"):
        _assert_valid_role_probs(ws_rec["selection"][role], require_plies=False)
    for grp in ("all_seats", "warmstart"):
        tb = ws_rec["terminal_buildings"][grp]
        assert sum(tb["per_type"].values()) == pytest.approx(tb["mean_total"], abs=1e-6)
    assert ws_rec["terminal_buildings"]["all_seats"]["mean_total"] == pytest.approx(ws_rec["bldg_placed_mean"], abs=1e-6)
    assert any("bldg_prob[step=1]:" in m for m in caplog.messages)
    assert any("end_bldg[step=1]:" in m for m in caplog.messages)

    # 2. 1-step KLENT + CPO single-wave mini-run (Leader + F0..F2)
    cpo_dir = tmp_path / "klent_cpo_run"
    caplog.clear()
    run_training_loop(
        game_id="burgundy", game_config=game_cfg, train_config=_tiny_burgundy_train_cfg(warmstart=False),
        output_dir=cpo_dir, steps=1, episodes_per_step=4, eval_every=0, eval_games=0,
        eval_benchmarks=[], max_workers=2, batch_size=32, learning_rate=1e-3, seed=202, save_every=10,
    )
    cpo_lines = (cpo_dir / "building_telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(cpo_lines) == 1
    cpo_rec = json.loads(cpo_lines[0])
    assert cpo_rec["step"] == 1 and cpo_rec["mode"] == "klent_cpo"
    for role in ("L", "F0", "F1", "F2", "F_all"):
        _assert_valid_role_probs(cpo_rec["selection"][role], require_plies=True)
        tb = cpo_rec["terminal_buildings"][role]
        assert tb["n_seats"] >= 1
        assert sum(tb["per_type"].values()) == pytest.approx(tb["mean_total"], abs=1e-6)
    all_tb = cpo_rec["terminal_buildings"]["all_seats"]
    assert all_tb["n_seats"] == 8 and all_tb["mean_total"] > 0.0
    assert all_tb["mean_total"] == pytest.approx(cpo_rec["bldg_placed_mean"], abs=1e-6)
    assert any("bldg_prob[step=1]:" in m and "F0:pi=" in m and "F2:pi=" in m for m in caplog.messages)
    assert any("end_bldg[step=1]:" in m and "watchtower=" in m and "F_all=" in m for m in caplog.messages)
