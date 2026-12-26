"""Tests for Stage-0 MCTS Root Completed-Q guidance (`klent_q_warmstart`)."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import dinoboard_engine as engine
import numpy as np
import pytest
import torch

from conftest import get_test_model
from training import pipeline
from training.cli import find_game_config, find_heuristic_config
from training.config import parse_klent_q_warmstart
from training.replay_io import REPLAY_BUFFER_FILENAME, load_replay_buffer, save_replay_buffer

_CONCURRENCY = {
    "enabled": True, "leaf_batch_size": 1, "eval_leaf_batch_size": 4,
    "evaluator": {"batch_size": 16, "batch_timeout_us": 50, "max_queue_size": 64, "intra_op_num_threads": 1, "num_inference_threads": 1},
}
_NET_TOK = {"type": "token_transformer", "d_model": 32, "num_layers": 1, "num_heads": 4, "ffn_dim": 64}
_MUON = {"type": "muon", "momentum": 0.95, "ns_steps": 5}


def test_parse_klent_q_warmstart_validation():
    assert parse_klent_q_warmstart({"algorithm": "alphazero"}) is None
    assert parse_klent_q_warmstart({"algorithm": "alphazero", "klent_q_warmstart": False}) is None
    assert parse_klent_q_warmstart({"algorithm": "alphazero", "klent_q_warmstart": {"enabled": False}}) is None
    assert parse_klent_q_warmstart({"algorithm": "alphazero", "klent_q_warmstart": True}) == {"loss_weight": 1.0, "zero_init_q": True}
    assert parse_klent_q_warmstart({"algorithm": "alphazero", "klent_q_warmstart": {"loss_weight": 0.5, "zero_init_q": False}}) == {"loss_weight": 0.5, "zero_init_q": False}
    for algo in ("klent", "ppo"):
        with pytest.raises(ValueError, match="alphazero"):
            parse_klent_q_warmstart({"algorithm": algo, "klent_q_warmstart": True})
        with pytest.raises(ValueError, match="alphazero"):
            parse_klent_q_warmstart({"algorithm": algo, "klent_q_warmstart": {"loss_weight": 1.0}})
    for bad in ({"unknown": 1}, {"loss_weight": 0.0}, {"loss_weight": -1.0}, {"loss_weight": True}, {"zero_init_q": "yes"}):
        with pytest.raises(ValueError):
            parse_klent_q_warmstart({"algorithm": "alphazero", "klent_q_warmstart": bad})


def test_cpp_completed_q_student_mcts_mcts_pv_and_rule():
    ep_stu = engine.run_selfplay_episode(
        game_id="splendor_tok_v2", seed=7, model_path=get_test_model("splendor_tok_v2"),
        simulations=4, max_game_plies=6, dirichlet_alpha=0.0, dirichlet_epsilon=0.0,
    )
    saw_fpu_split = False
    for s in ep_stu["samples"]:
        q = np.asarray(s["policy_action_q_values"], dtype=np.float64)
        visits = np.asarray(s["policy_action_visits"], dtype=np.int64)
        assert len(q) == len(s["policy_action_ids"]) > 0
        assert np.all(np.isfinite(q)) and np.all((q >= -1.0) & (q <= 1.0))
        vis, unvis = q[visits > 0], q[visits == 0]
        if vis.size > 0 and unvis.size > 0:
            saw_fpu_split = True
            assert np.allclose(unvis, unvis[0], atol=1e-6) and unvis.max() < vis.max()
    assert saw_fpu_split

    ep_pv = engine.run_selfplay_episode(
        game_id="splendor", seed=3, model_path=get_test_model("splendor"),
        simulations=4, max_game_plies=2, heuristic_guidance_ratio=1.0,
        heuristic_temperature=0.0, heuristic_selector="pv_512x4", training_filter_ratio=0.0,
    )
    assert ep_pv["samples"]
    for s in ep_pv["samples"]:
        q = np.asarray(s["policy_action_q_values"], dtype=np.float64)
        assert len(q) == len(s["policy_action_ids"]) > 0
        assert np.all(np.isfinite(q)) and np.all((q >= -1.0) & (q <= 1.0))

    ep_rule = engine.run_selfplay_episode(
        game_id="splendor_tok_v2", seed=5, model_path=get_test_model("splendor_tok_v2"),
        simulations=4, max_game_plies=4, heuristic_guidance_ratio=1.0,
        heuristic_temperature=0.0, heuristic_selector="rule_v1", training_filter_ratio=0.0,
    )
    assert ep_rule["samples"] and all(len(s["policy_action_q_values"]) == 0 for s in ep_rule["samples"])


@pytest.mark.parametrize("compact", [True, False])
def test_replay_io_completed_q_roundtrip_and_schema_guard(tmp_path: Path, compact: bool):
    compact_dtype = np.dtype(np.float16) if compact else None
    action_space, feature_dim, num_players = 12, 8, 2
    buf = deque(maxlen=32)
    rng = np.random.default_rng(17)
    for i in range(5):
        raw_feat = rng.standard_normal(feature_dim).astype(np.float16 if compact else np.float32)
        feat = raw_feat if compact else raw_feat.tolist()
        pol = (np.array([0, 3], dtype=np.int64), np.array([0.6, 0.4], dtype=np.float32)) if compact else [0.6 if a == 0 else (0.4 if a == 3 else 0.0) for a in range(action_space)]
        mask = (rng.random(action_space) > 0.3).astype(np.uint8)
        q_pair = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)) if i == 2 else (
            np.array([0, 3, 7], dtype=np.int64), np.array([0.25, -0.5, -0.8], dtype=np.float32)
        )
        buf.append((feat, pol, [1.0, -1.0], mask if compact else mask.astype(np.float32).tolist(), None, None, q_pair))

    path = tmp_path / REPLAY_BUFFER_FILENAME
    common = dict(
        step=3, game_id="testq", feature_dim=feature_dim, variable_token_dim=0,
        action_space=action_space, num_players=num_players, compact_dtype=compact_dtype,
        has_score_target=False, has_breakdown_target=False, breakdown_categories=0,
    )
    assert save_replay_buffer(path, buf, atomic_write=pipeline.atomic_write, has_q_target=True, **common) == 5
    load_kw = {k: v for k, v in common.items() if k != "step"}
    loaded = load_replay_buffer(path, maxlen=32, expected_step=3, has_q_target=True, **load_kw)
    assert len(loaded) == 5
    for orig, rec in zip(buf, loaded):
        np.testing.assert_array_equal(rec[6][0], orig[6][0])
        np.testing.assert_allclose(rec[6][1], orig[6][1], rtol=0, atol=1e-6)
    assert load_replay_buffer(path, maxlen=32, expected_step=3, has_q_target=False, **load_kw) == []


def test_stage0_warmstart_to_stage1_klent_cpo_resume_and_init_from(tmp_path: Path, monkeypatch):
    game_cfg = find_game_config("splendor_tok_v2")
    heur_cfg, _ = find_heuristic_config("splendor_tok_v2")
    no_guide = {"name": "rule_v1", "hold_steps": 0, "steps": 0, "initial_ratio": 0.0, "temperature": 0.0}
    stage0_dir = tmp_path / "stage0"
    stage0_cfg = {
        "network": _NET_TOK,
        "heuristic": heur_cfg,
        "heuristic_guidance": no_guide,
        "training": {
            "algorithm": "alphazero",
            "optimizer": _MUON,
            "ema": {"decay": 0.9},
            "klent_q_warmstart": {"loss_weight": 1.0, "zero_init_q": True},
            "target_replay_ratio": 1.0,
            "replay_buffer_size": 2000,
            "mcts_selfplay_overrides": {"simulations": 8},
            "selfplay_concurrency": _CONCURRENCY,
        },
    }
    pipeline.run_training_loop(
        game_id="splendor_tok_v2", game_config=game_cfg, train_config=stage0_cfg,
        output_dir=stage0_dir, steps=2, episodes_per_step=4, eval_every=0, eval_games=0,
        max_workers=2, batch_size=16, learning_rate=3e-4, seed=41, save_every=1,
    )
    ckpt0 = torch.load(stage0_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt0["step"] == 2
    assert any(v.abs().max().item() > 0.0 for v in ckpt0["klent_q_head_state_dict"].values())
    assert any(v.abs().max().item() > 0.0 for v in ckpt0["ema_klent_q_head_state_dict"].values())

    stage1_cfg = {
        "network": _NET_TOK,
        "heuristic": heur_cfg,
        "heuristic_guidance": no_guide,
        "training": {
            "algorithm": "klent",
            "optimizer": _MUON,
            "ema": {"decay": 0.9},
            "klent": {
                "alpha": 0.04, "beta": 1.0, "epochs": 1, "minibatch_size": 16,
                "q_loss_weight": 1.0, "value_loss_weight": 0.5, "zero_init_q": True,
                "cpo": {
                    "num_followers": 2, "kl_to_leader": 0.08, "leader_episode_ratio": 0.5,
                    "matchup_mode": "vs_leader", "follower_self_ratio": 0.0,
                    "off_policy_weight": 0.75, "is_clip": 2.0, "follower_loss_weight": 1.0,
                    "follower_on_leader_weight": 0.25, "follower_alpha_min_scale": 0.5,
                    "follower_alpha_max_scale": 2.0, "diversity_coef": 0.02, "init_noise_std": 0.02,
                },
            },
            "selfplay_concurrency": _CONCURRENCY,
        },
    }
    captured_inits: list[int] = []
    real_cpo_cls = pipeline.CpoFollowerHeads

    def spy_cpo(*args, **kwargs):
        obj = real_cpo_cls(*args, **kwargs)
        l_qh = kwargs["leader_q_head"]
        assert torch.equal(l_qh.pointer_head.weight.cpu(), ckpt0["klent_q_head_state_dict"]["pointer_head.weight"])
        assert torch.equal(l_qh.global_head.weight.cpu(), ckpt0["klent_q_head_state_dict"]["global_head.weight"])
        for i in range(2):
            assert torch.equal(obj.q_pointer_heads[i].weight.cpu(), l_qh.pointer_head.weight.cpu())
            assert torch.equal(obj.q_global_heads[i].weight.cpu(), l_qh.global_head.weight.cpu())
            assert obj.q_pointer_heads[i].weight.abs().max().item() > 0.0
        captured_inits.append(len(captured_inits) + 1)
        return obj

    monkeypatch.setattr(pipeline, "CpoFollowerHeads", spy_cpo)

    # Verify --init-from into Stage 1 KLENT+CPO first (leaves stage0 checkpoint.pt untouched).
    init_dir = tmp_path / "stage1_init"
    pipeline.run_training_loop(
        game_id="splendor_tok_v2", game_config=game_cfg, train_config=stage1_cfg,
        output_dir=init_dir, steps=1, episodes_per_step=4, eval_every=0, eval_games=0,
        max_workers=2, batch_size=16, learning_rate=3e-4, seed=42, save_every=1,
        init_from=str(stage0_dir / "checkpoint.pt"),
    )
    # Verify --resume from Stage 0 into Stage 1 KLENT+CPO through Step 3.
    pipeline.run_training_loop(
        game_id="splendor_tok_v2", game_config=game_cfg, train_config=stage1_cfg,
        output_dir=stage0_dir, steps=3, episodes_per_step=4, eval_every=0, eval_games=0,
        max_workers=2, batch_size=16, learning_rate=3e-4, seed=42, save_every=1,
        resume_from=str(stage0_dir),
    )
    assert captured_inits == [1, 2]
    ckpt3 = torch.load(stage0_dir / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt3["step"] == 3 and "cpo_heads_state_dict" in ckpt3 and "ema_cpo_heads_state_dict" in ckpt3


def test_klent_guided_prefix_trains_completed_q_then_on_policy(tmp_path: Path, caplog):
    caplog.set_level("INFO", logger="training.pipeline")
    cfg = {
        "network": _NET_TOK,
        "heuristic": find_heuristic_config("splendor_tok_v2")[0],
        "heuristic_guidance": {"name": "rule_v1", "hold_steps": 1, "steps": 2, "initial_ratio": 0.5, "temperature": 0.0},
        "training": {
            "algorithm": "klent", "target_replay_ratio": 1.0, "replay_buffer_size": 2000,
            "klent": {"alpha": 0.04, "beta": 1.0, "epochs": 1, "minibatch_size": 16, "q_loss_weight": 1.0, "value_loss_weight": 0.5, "zero_init_q": True},
            "mcts_selfplay_overrides": {"simulations": 8}, "selfplay_concurrency": _CONCURRENCY,
        },
    }
    pipeline.run_training_loop(
        game_id="splendor_tok_v2", game_config=find_game_config("splendor_tok_v2"), train_config=cfg,
        output_dir=tmp_path, steps=2, episodes_per_step=4, eval_every=0, eval_games=0,
        max_workers=2, batch_size=16, learning_rate=3e-4, seed=55, save_every=1,
    )
    assert torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)["step"] == 2
    assert "q_loss=" in caplog.text and "klent: q_loss=" in caplog.text
