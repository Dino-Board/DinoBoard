"""Unit tests for Python-side training logic."""
import torch
import pytest

from conftest import FRAMEWORK_GAMES, load_game_config

from training.pipeline import normalize_policy, compute_schedule_ratio
from training.model import PVNet, create_model_from_config


# ---------------------------------------------------------------------------
# normalize_policy
# ---------------------------------------------------------------------------

def test_normalize_policy_valid_distribution():
    result = normalize_policy([0, 1, 2], [100, 200, 700], 5)
    assert len(result) == 5
    assert abs(sum(result) - 1.0) < 1e-6
    assert abs(result[0] - 0.1) < 1e-6
    assert abs(result[1] - 0.2) < 1e-6
    assert abs(result[2] - 0.7) < 1e-6
    assert result[3] == 0.0
    assert result[4] == 0.0


def test_normalize_policy_empty_visits():
    result = normalize_policy([], [], 5)
    assert result == [0.0] * 5


def test_normalize_policy_all_zero_visits():
    result = normalize_policy([0, 1], [0, 0], 5)
    assert result == [0.0] * 5


def test_normalize_policy_negative_visits_clamped():
    result = normalize_policy([0, 1], [-10, 100], 5)
    assert abs(result[0]) < 1e-9
    assert abs(result[1] - 1.0) < 1e-6


def test_normalize_policy_out_of_range_ids():
    # action_space=5 means valid range [0,5). -1 and 5 are out of range.
    # total = sum of ALL visits (300), but only action 2 is in-range.
    # So action 2 gets 100/300 = 0.333. Policy won't sum to 1.0.
    # (In practice MCTS never produces out-of-range ids.)
    result = normalize_policy([-1, 5, 2], [100, 100, 100], 5)
    assert len(result) == 5
    assert abs(result[2] - 1.0 / 3.0) < 1e-6
    assert result[0] == 0.0
    assert result[4] == 0.0


# ---------------------------------------------------------------------------
# compute_schedule_ratio
# ---------------------------------------------------------------------------

def test_compute_schedule_ratio_at_zero():
    assert compute_schedule_ratio(0, 100, 0.8) == 0.8


def test_compute_schedule_ratio_at_total():
    assert compute_schedule_ratio(100, 100, 0.8) == 0.0


def test_compute_schedule_ratio_linear():
    assert abs(compute_schedule_ratio(50, 100, 1.0) - 0.5) < 1e-9


def test_compute_schedule_ratio_past_total():
    assert compute_schedule_ratio(200, 100, 0.8) == 0.0


# ---------------------------------------------------------------------------
# Model creation and shapes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("game_id", FRAMEWORK_GAMES)
def test_create_model_output_shapes(game_id):
    import dinoboard_engine
    meta = dinoboard_engine.game_metadata(game_id)
    cfg = dict(load_game_config(game_id))
    cfg["num_players"] = meta["num_players"]
    cfg["action_space"] = meta["action_space"]
    cfg["feature_dim"] = meta["feature_dim"]
    net = create_model_from_config(cfg)
    feature_dim = cfg["feature_dim"]
    action_space = cfg["action_space"]
    num_players = cfg["num_players"]

    dummy = torch.zeros(1, feature_dim)
    net.eval()
    with torch.no_grad():
        outputs = net(dummy)

    policy, value = outputs
    assert policy.shape == (1, action_space), f"policy shape: {policy.shape}"
    assert value.shape == (1, num_players), f"value shape: {value.shape}"


# ---------------------------------------------------------------------------
# Replay-ratio scheduling (parse_replay_schedule / schedule_replay_batches)
# ---------------------------------------------------------------------------

def test_parse_replay_schedule_validation():
    from training.config import parse_replay_schedule

    pv, bel, static = parse_replay_schedule({"target_replay_ratio": 0.8})
    assert (pv, bel, static) == (0.8, 0.8, None)

    pv, bel, static = parse_replay_schedule(
        {"target_replay_ratio": 0.8, "belief_target_replay_ratio": 1.2, "train_batches_per_step": 10},
        require_belief=True,
    )
    assert (pv, bel, static) == (0.8, 1.2, 10)

    with pytest.raises(KeyError):
        parse_replay_schedule({}, require_pv=True)
    with pytest.raises(KeyError):
        parse_replay_schedule({}, require_pv=False, require_belief=True)
    for bad in (0, -0.5, True, "0.8", float("nan"), float("inf")):
        with pytest.raises(ValueError):
            parse_replay_schedule({"target_replay_ratio": bad})


def test_schedule_replay_batches_error_diffusion():
    from training.config import schedule_replay_batches

    # Simulate playout_cap (full_search_prob=0.25 -> ~1500 full-search samples/step)
    # while belief records all ~6000 plies/step, batch_size=1024, ratio=0.8.
    pv_debt = 0.0
    bel_debt = 0.0
    pv_drawn = 0
    bel_drawn = 0
    pv_buf = 0
    bel_buf = 0
    for _ in range(40):
        pv_new, bel_new = 1500, 6000
        pv_buf = min(100_000, pv_buf + pv_new)
        bel_buf = min(100_000, bel_buf + bel_new)
        pv_b, pv_debt = schedule_replay_batches(pv_new, pv_buf, 1024, 0.8, None, pv_debt)
        bel_b, bel_debt = schedule_replay_batches(bel_new, bel_buf, 1024, 0.8, None, bel_debt)
        pv_drawn += pv_b * min(1024, pv_buf)
        bel_drawn += bel_b * min(1024, bel_buf)

    assert abs(pv_drawn - 40 * 1500 * 0.8) <= 512
    assert abs(bel_drawn - 40 * 6000 * 0.8) <= 512


def test_target_replay_ratio_playout_cap_and_resume_e2e(tmp_path, caplog):
    import re
    from training.cli import find_game_config, find_heuristic_config, find_train_config
    from training.pipeline import run_training_loop

    caplog.set_level("INFO", logger="training.pipeline")
    train_cfg, _ = find_train_config("tictactoe")
    train_cfg["heuristic"], _ = find_heuristic_config("tictactoe")
    train_cfg["network"] = {"type": "mlp", "hidden_layers": [32, 32]}
    tr = dict(train_cfg["training"])
    tr.pop("train_batches_per_step", None)
    tr["target_replay_ratio"] = 0.8
    tr["selfplay_concurrency"] = {
        "enabled": True,
        "leaf_batch_size": 1,
        "evaluator": {
            "batch_size": 16,
            "batch_timeout_us": 500,
            "max_queue_size": 64,
            "num_inference_threads": 1,
            "intra_op_num_threads": 1,
        },
    }
    tr["playout_cap"] = {"full_simulations": 16, "fast_simulations": 4, "full_search_prob": 0.25}
    train_cfg["training"] = tr

    run_training_loop(
        game_id="tictactoe",
        game_config=find_game_config("tictactoe"),
        train_config=train_cfg,
        output_dir=tmp_path,
        steps=2,
        episodes_per_step=24,
        eval_every=0,
        eval_games=2,
        max_workers=2,
        batch_size=16,
        learning_rate=0.001,
        seed=7,
    )
    ckpt = torch.load(str(tmp_path / "checkpoint.pt"), map_location="cpu", weights_only=False)
    assert "pv_replay_debt" in ckpt

    # Resume for step 3 and verify cumulative draws stay locked to 0.8x total step_samples.
    run_training_loop(
        game_id="tictactoe",
        game_config=find_game_config("tictactoe"),
        train_config=train_cfg,
        output_dir=tmp_path,
        steps=3,
        episodes_per_step=24,
        eval_every=0,
        eval_games=2,
        max_workers=2,
        batch_size=16,
        learning_rate=0.001,
        seed=7,
        resume_from=str(tmp_path),
    )
    step_lines = [r.getMessage() for r in caplog.records if re.match(r"Step \d+/3:", r.getMessage()) or re.match(r"Step [12]/2:", r.getMessage())]
    assert len(step_lines) == 3
    total_new = 0
    total_drawn = 0
    buf_n = 0
    for line in step_lines:
        new_s = int(re.search(r"step_samples=(\d+)", line).group(1))
        batches = int(re.search(r"batches=(\d+)", line).group(1))
        buf_n = int(re.search(r"samples=(\d+)", line).group(1))
        assert re.search(r"reuse=[\d.]+", line)
        total_new += new_s
        total_drawn += batches * min(16, buf_n)
    assert abs(total_drawn - total_new * 0.8) <= 8


def test_static_batches_playout_cap_warns_on_high_reuse(tmp_path, caplog):
    from training.cli import find_game_config, find_heuristic_config, find_train_config
    from training.pipeline import run_training_loop

    caplog.set_level("WARNING", logger="training.pipeline")
    train_cfg, _ = find_train_config("tictactoe")
    train_cfg["heuristic"], _ = find_heuristic_config("tictactoe")
    train_cfg["network"] = {"type": "mlp", "hidden_layers": [32, 32]}
    train_cfg["training"] = {
        **train_cfg["training"],
        "train_batches_per_step": 10,
        "selfplay_concurrency": {
            "enabled": True,
            "leaf_batch_size": 1,
            "evaluator": {
                "batch_size": 16,
                "batch_timeout_us": 500,
                "max_queue_size": 64,
                "num_inference_threads": 1,
                "intra_op_num_threads": 1,
            },
        },
        "playout_cap": {"full_simulations": 16, "fast_simulations": 4, "full_search_prob": 0.25},
    }
    run_training_loop(
        game_id="tictactoe",
        game_config=find_game_config("tictactoe"),
        train_config=train_cfg,
        output_dir=tmp_path,
        steps=1,
        episodes_per_step=12,
        eval_every=0,
        eval_games=2,
        max_workers=2,
        batch_size=16,
        learning_rate=0.001,
        seed=11,
    )
    warnings = [r.getMessage() for r in caplog.records if "value-overfit risk" in r.getMessage()]
    assert len(warnings) == 1
