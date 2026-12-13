"""Tests covering the architecture refactoring across:
- shared `on_policy_runtime` + KLENT variable-token bucketing & ONNX export
- centralized `training.config.parse_algorithm` & `training.pipeline` re-exports
- `MctsProfile.search` validation, merging, seat-config forwarding, and GameSession execution
- `scripts/arena_utils.py` statistical primitives
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

import dinoboard_engine
from training import belief_train, config, mcts_profile, on_policy_runtime, optimizer, pipeline, selfplay_eval
from training.klent import KlentConfig, KlentQHead, KlentSelfplayWrapper, KlentTrainer
from training.model import create_model_from_config, export_onnx


def _load_arena_utils():
    path = Path(__file__).resolve().parents[2] / "scripts" / "arena_utils.py"
    spec = importlib.util.spec_from_file_location("arena_utils", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_algorithm_and_pipeline_reexports():
    assert config.parse_algorithm({}) == "alphazero"
    assert config.parse_algorithm({"algorithm": "ppo"}) == "ppo"
    assert config.parse_algorithm({"algorithm": "klent"}) == "klent"
    with pytest.raises(ValueError, match="training.algorithm"):
        config.parse_algorithm({"algorithm": "unknown_algo"})

    # Backwards-compatible re-exports on training.pipeline
    assert pipeline.parse_algorithm is config.parse_algorithm
    assert pipeline.build_pv_optimizer is optimizer.build_pv_optimizer
    assert pipeline._train_belief_step is belief_train._train_belief_step
    assert pipeline.run_selfplay_batch is selfplay_eval.run_selfplay_batch
    assert pipeline.run_eval_batch is selfplay_eval.run_eval_batch


def test_on_policy_runtime_lpt_bucketing():
    rng = np.random.default_rng(42)
    lengths = rng.integers(2, 17, size=16, dtype=np.int32) * 8
    idx = np.arange(16, dtype=np.int64)
    per_gpu = on_policy_runtime.plan_microbatches(
        idx, lengths, num_devices=2, microbatch_cap=4, variable_token_dim=8
    )
    assert len(per_gpu) == 2
    flat = np.sort(np.concatenate([np.concatenate(chunks) for chunks in per_gpu]))
    assert np.array_equal(flat, idx)
    for chunks in per_gpu:
        for c in chunks:
            assert len(c) <= 4


def test_klent_variable_token_bucketing_exact_gradient_equivalence(tmp_path):
    """KLENT with variable-token length bucketing (microbatch_cap=2) produces
    identical gradients/weights to unsplit minibatch (microbatch_cap=64) AND
    exports a working dynamic-width ONNX selfplay model."""
    meta = dinoboard_engine.game_metadata("carcassonne_rtok")
    layout = meta["token_layout"]
    td = layout["token_dim"]
    action_space = meta["action_space"]

    torch.manual_seed(7)
    net_cfg = {
        "type": "token_transformer",
        "d_model": 32,
        "num_heads": 4,
        "num_layers": 1,
        "ffn_dim": 64,
        "relative_position_radius": 4,
    }
    net_a = create_model_from_config(
        net_cfg, input_dim=meta["feature_dim"], policy_dim=action_space,
        num_players=2, token_layout=layout,
    )
    q_a = KlentQHead(net_a, action_space, zero_init=False)
    net_b = copy.deepcopy(net_a)
    q_b = copy.deepcopy(q_a)

    rng = np.random.default_rng(123)
    episodes = []
    for ep_i in range(2):
        samples = []
        for ply, n_tok in enumerate((3, 5, 8, 12)):
            feat = np.zeros(n_tok * td, dtype=np.float32)
            feat[2::td] = rng.uniform(0.0, 1.0, size=n_tok)
            mask = np.zeros(action_space, dtype=np.bool_)
            mask[:5] = True
            samples.append({
                "features": feat,
                "legal_mask": mask,
                "action_id": ply % 5,
                "player": ply % 2,
                "policy_sampled": True,
                "opening_exploration": False,
                "midgame_start": False,
            })
        episodes.append({
            "samples": samples,
            "terminal_z_values": [1.0, -1.0] if ep_i == 0 else [-1.0, 1.0],
            "latest_seat": None,
        })

    cfg = KlentConfig(
        alpha=0.05, beta=0.3, tau=8.0, epochs=1, minibatch_size=8,
        q_loss_weight=1.0, value_loss_weight=0.5, zero_init_q=False,
    )

    tr_a = KlentTrainer(
        cfg, num_players=2, action_space=action_space, device=torch.device("cpu"),
        features_to_tensor=lambda rows: torch.from_numpy(pipeline.pad_token_rows(rows, td)),
        score_head=None, score_loss_weight=0.0, score_targets=None,
        variable_token_dim=td, amp_mode="fp32", microbatch_cap=64,
    )
    tr_b = KlentTrainer(
        cfg, num_players=2, action_space=action_space, device=torch.device("cpu"),
        features_to_tensor=lambda rows: torch.from_numpy(pipeline.pad_token_rows(rows, td)),
        score_head=None, score_loss_weight=0.0, score_targets=None,
        variable_token_dim=td, amp_mode="fp32", microbatch_cap=2,
    )

    opt_a = torch.optim.SGD(list(net_a.parameters()) + list(q_a.parameters()), lr=1e-2)
    opt_b = torch.optim.SGD(list(net_b.parameters()) + list(q_b.parameters()), lr=1e-2)

    torch.manual_seed(999)
    m_a = tr_a.update(net_a, q_a, opt_a, episodes, step=1, grad_clip_norm=0.0)
    torch.manual_seed(999)
    m_b = tr_b.update(net_b, q_b, opt_b, episodes, step=1, grad_clip_norm=0.0)

    assert m_a["policy_loss"] == pytest.approx(m_b["policy_loss"], rel=1e-4, abs=1e-5)
    assert m_a["q_loss"] == pytest.approx(m_b["q_loss"], rel=1e-4, abs=1e-5)
    for pa, pb in zip(net_a.parameters(), net_b.parameters()):
        assert torch.allclose(pa, pb, atol=1e-5, rtol=1e-4)

    wrap = KlentSelfplayWrapper(net_b.eval(), q_b.eval(), cfg.alpha, cfg.beta).eval()
    assert wrap.variable_tokens is True
    assert wrap.token_dim == td
    onnx_path = tmp_path / "klent_var.onnx"
    export_onnx(wrap, onnx_path, meta["feature_dim"])
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for n_tok in (4, 12):
        x = np.zeros((2, n_tok * td), dtype=np.float32)
        out_ort = sess.run(None, {"features": x})
        with torch.no_grad():
            out_pt = wrap(torch.from_numpy(x))
        assert np.allclose(out_ort[0], out_pt[0].numpy(), atol=1e-4)
        assert np.allclose(out_ort[1], out_pt[1].numpy(), atol=1e-4)


def test_mcts_profile_search_block_and_game_session(tmp_path):
    base = mcts_profile.resolve_profile("tictactoe", "eval")
    assert base.search == {}

    gumbel_prof = mcts_profile.apply_profile_overrides(
        "tictactoe",
        base,
        {"search": {"algorithm": "gumbel", "gumbel_num_considered": 4, "gumbel_c_scale": 0.5, "gumbel_rescale_values": False}},
    )
    assert gumbel_prof.search["algorithm"] == "gumbel"
    assert gumbel_prof.search["gumbel_num_considered"] == 4
    assert gumbel_prof.search["gumbel_rescale_values"] is False

    seat = mcts_profile.profile_to_seat_config(gumbel_prof, model_path="dummy.onnx")
    assert seat["algorithm"] == "gumbel"
    assert seat["gumbel_num_considered"] == 4
    assert seat["gumbel_c_scale"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="search.algorithm"):
        mcts_profile.apply_profile_overrides("tictactoe", base, {"search": {"algorithm": "bogus"}})
    with pytest.raises(ValueError, match="unknown key"):
        mcts_profile.apply_profile_overrides("tictactoe", base, {"search": {"not_a_key": 1}})
    with pytest.raises(ValueError, match="must be bool"):
        mcts_profile.apply_profile_overrides("tictactoe", base, {"search": {"gumbel_rescale_values": 1}})

    meta = dinoboard_engine.game_metadata("tictactoe")
    net = create_model_from_config(
        {"type": "mlp", "hidden_size": 16, "num_layers": 1},
        input_dim=meta["feature_dim"], policy_dim=meta["action_space"], num_players=2,
    )
    onnx_path = tmp_path / "ttt.onnx"
    export_onnx(net, onnx_path, meta["feature_dim"])
    gs = dinoboard_engine.GameSession("tictactoe", seed=1, model_path=str(onnx_path))
    res = gs.get_ai_action(simulations=16, temperature=0.0, search=gumbel_prof.search)
    assert res["action"] in gs.get_legal_actions()


def test_arena_utils_stats_and_bradley_terry(tmp_path):
    au = _load_arena_utils()
    mean_s, ci95, w, l, d = au.paired_score_stats([1.0, 1.0, 1.0, 0.0, 0.5, 0.5])
    assert w == 3 and l == 1 and d == 2
    assert mean_s == pytest.approx(4.0 / 6.0)
    assert ci95 > 0.0

    results = [(0, 1, 0.0)] * 75 + [(0, 1, 1.0)] * 25
    elo, lo, hi = au.bootstrap_bradley_terry(["A", "B"], results, seed=7, n_boot=100)
    assert elo[0] == pytest.approx(0.0)
    assert 150.0 < elo[1] < 230.0
    assert lo[1] < elo[1] < hi[1]

    out = tmp_path / "res.json"
    au.atomic_write_json(out, {"ok": True})
    assert out.exists()
    assert not out.with_suffix(".json.tmp").exists()


def _load_search_arena():
    path = Path(__file__).resolve().parents[2] / "scripts" / "search_arena.py"
    spec = importlib.util.spec_from_file_location("search_arena", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_arena_resolve_max_plies_and_abba_calibration(monkeypatch):
    au = _load_arena_utils()
    assert au.resolve_max_plies("burgundy", 0) > 160
    assert au.resolve_max_plies("burgundy", None) > 160
    assert au.resolve_max_plies("burgundy", 123) == 123

    call_log = []

    def fake_run_arena_tasks(game, tasks, **kwargs):
        seat = tasks[0]["seat_configs"][0]
        call_log.append((seat["tag"], tasks[0]["seed"], kwargs["max_plies"]))
        if seat["tag"] == "A":
            return [{"ply_stats": [{"simulations_done": 1000, "network_evaluations": 990, "search_ms": 50.0}]}]
        return [{"ply_stats": [{"simulations_done": 1000, "network_evaluations": 950, "search_ms": 100.0}]}]

    monkeypatch.setattr(au, "run_arena_tasks", fake_run_arena_tasks)
    stats = au.calibrate_agents_abba(
        "burgundy",
        {"A": {"tag": "A"}, "B": {"tag": "B"}},
        games=4,
        seed=100,
        abba=True,
    )
    assert [(tag, s) for tag, s, _ in call_log] == [
        ("A", 100), ("B", 100),
        ("B", 101), ("A", 101),
        ("A", 102), ("B", 102),
        ("B", 103), ("A", 103),
    ]
    assert all(mp > 160 for _, _, mp in call_log)
    assert stats["A"]["sims_per_sec"] == pytest.approx(20000.0)
    assert stats["A"]["exp_per_sim"] == pytest.approx(0.99)
    assert stats["A"]["eff_leaf_per_sec"] == pytest.approx(19800.0)
    assert stats["A"]["sims_3s"] == pytest.approx(60000.0)
    assert stats["B"]["sims_per_sec"] == pytest.approx(10000.0)
    assert stats["B"]["exp_per_sim"] == pytest.approx(0.95)


def test_search_arena_anchor_and_futility_stop(tmp_path, monkeypatch):
    sa = _load_search_arena()
    agents_file = tmp_path / "agents.json"
    agents_file.write_text(
        json.dumps({
            "base": {"id": "base"},
            "weak": {"id": "weak"},
            "strong": {"id": "strong"},
        }),
        encoding="utf-8",
    )
    out_file = tmp_path / "match.json"
    seen_pairs = []

    def fake_run_tasks(tasks, args, threads, max_plies):
        assert max_plies > 160
        out = []
        for t in tasks:
            s0, s1 = t["seat_configs"][0]["id"], t["seat_configs"][1]["id"]
            seen_pairs.append((s0, s1))
            # weak always loses to base; strong always beats base.
            if "weak" in (s0, s1):
                z = [1.0, -1.0] if s0 == "base" else [-1.0, 1.0]
            else:
                z = [-1.0, 1.0] if s0 == "base" else [1.0, -1.0]
            out.append({"terminal_z_values": z})
        return out

    monkeypatch.setattr(sa, "run_tasks", fake_run_tasks)
    sa.main([
        "match",
        "--game", "burgundy",
        "--agents", str(agents_file),
        "--anchor", "base",
        "--names", "weak", "strong",
        "--games-per-pair", "200",
        "--chunk-games", "100",
        "--futility-games", "80",
        "--futility-wr", "0.40",
        "--threads", "4",
        "--bootstrap", "10",
        "--out", str(out_file),
    ])

    data = json.loads(out_file.read_text(encoding="utf-8"))
    # Star mode: only base vs weak and base vs strong (never weak vs strong).
    assert set(data["pair_scores"].keys()) == {"base__vs__weak", "base__vs__strong"}
    assert not any(set(p) == {"weak", "strong"} for p in seen_pairs)
    # Weak candidate stops early right at 80 games (even though chunk-games=100).
    assert len(data["pair_scores"]["base__vs__weak"]) == 80
    assert "base__vs__weak" in data["early_stopped"]
    # Strong candidate is NOT stopped early in anchor mode: finishes all 200 games.
    assert len(data["pair_scores"]["base__vs__strong"]) == 200
    assert "base__vs__strong" not in data["early_stopped"]
    assert data["names"][0] == "base"
    assert data["elo"][0] == pytest.approx(0.0)

    # Resuming with the same out file should run 0 additional tasks.
    seen_pairs.clear()
    sa.main([
        "match",
        "--game", "burgundy",
        "--agents", str(agents_file),
        "--anchor", "base",
        "--names", "weak", "strong",
        "--games-per-pair", "200",
        "--futility-games", "80",
        "--futility-wr", "0.40",
        "--bootstrap", "10",
        "--out", str(out_file),
    ])
    assert seen_pairs == []
