"""Graceful-stop replay buffer & belief buffer persistence and `--resume` reload.

Verifies:
1. Normal steps do NOT write `replay_buffer.npz` (zero steady-state overhead).
2. Graceful stop (SIGTERM) writes `replay_buffer.npz` atomically at the end of
   the step.
3. `--resume` reloads the saved buffer by default (`resume_buffer=True`),
   preserving sample counts across restart.
4. `--no-resume-buffer` (`resume_buffer=False`) skips the saved buffer and
   starts with an empty buffer.
5. Stale buffers (saved at an earlier step) and schema-incompatible buffers
   (changed compact_dtype / feature_dim / aux heads) are safely ignored.
6. Compact replay (fp16 + sparse policy + bit-packed legal mask), variable
   token features, auxiliary targets (`score_head` + `score_breakdown_head`),
   buffer trimming on smaller `maxlen`, and `belief_buffer.npz` round-trip
   losslessly.
"""
from __future__ import annotations

import os
import signal
from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch

from training import cli, pipeline
from training.cli import find_game_config, find_heuristic_config, find_train_config
from training.replay_io import (
    BELIEF_BUFFER_FILENAME,
    REPLAY_BUFFER_FILENAME,
    load_belief_buffer,
    load_replay_buffer,
    save_belief_buffer,
    save_replay_buffer,
)

CONCURRENCY = {
    "enabled": True,
    "leaf_batch_size": 1,
    "evaluator": {
        "batch_size": 8,
        "batch_timeout_us": 50,
        "max_queue_size": 64,
        "intra_op_num_threads": 1,
        "num_inference_threads": 1,
    },
}


def _train_tictactoe(
    out: Path,
    steps: int,
    *,
    resume: bool = False,
    resume_buffer: bool = True,
    compact: bool = True,
):
    train_cfg, _ = find_train_config("tictactoe")
    train_cfg["heuristic"], _ = find_heuristic_config("tictactoe")
    train_cfg["network"] = {"type": "mlp", "hidden_layers": [32, 32]}
    tr = {
        **train_cfg["training"],
        "train_batches_per_step": 1,
        "replay_buffer_size": 5000,
        "selfplay_concurrency": CONCURRENCY,
        "playout_cap": {"full_simulations": 16, "fast_simulations": 4, "full_search_prob": 0.5},
    }
    if compact:
        tr["compact_replay"] = {"features_dtype": "float16"}
    else:
        tr.pop("compact_replay", None)
    train_cfg["training"] = tr

    pipeline.run_training_loop(
        game_id="tictactoe",
        game_config=find_game_config("tictactoe"),
        train_config=train_cfg,
        output_dir=out,
        steps=steps,
        episodes_per_step=4,
        eval_every=0,
        eval_games=2,
        eval_benchmarks=[],
        max_workers=1,
        batch_size=16,
        learning_rate=0.001,
        seed=11,
        save_every=1,
        resume_from=str(out) if resume else None,
        resume_buffer=resume_buffer,
    )


def test_normal_completion_does_not_write_replay_buffer(tmp_path):
    _train_tictactoe(tmp_path, steps=1)
    assert (tmp_path / "checkpoint.pt").exists()
    assert not (tmp_path / REPLAY_BUFFER_FILENAME).exists()


@pytest.mark.parametrize("compact", [True, False])
def test_graceful_stop_saves_buffer_and_resume_toggles_reuse(tmp_path, monkeypatch, compact):
    # Send SIGTERM during step 1's checkpoint write so step 1 finishes and triggers graceful stop.
    real_save = torch.save
    sent = {"done": False}

    def save_and_sigterm(obj, f, *args, **kwargs):
        out = real_save(obj, f, *args, **kwargs)
        if not sent["done"] and isinstance(obj, dict) and "optimizer_state_dict" in obj:
            sent["done"] = True
            os.kill(os.getpid(), signal.SIGTERM)
        return out

    monkeypatch.setattr(torch, "save", save_and_sigterm)
    _train_tictactoe(tmp_path, steps=3, compact=compact)
    monkeypatch.setattr(torch, "save", real_save)

    ckpt = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 1
    buf_path = tmp_path / REPLAY_BUFFER_FILENAME
    assert buf_path.exists() and buf_path.stat().st_size > 0
    assert not list(tmp_path.rglob("*.tmp"))

    with np.load(buf_path, allow_pickle=False) as d:
        import json
        meta = json.loads(d["meta_json"].tobytes().decode("utf-8"))
        saved_count = int(meta["count"])
        assert meta["step"] == 1
        assert saved_count > 0

    # Spy on load_replay_buffer return value.
    seen_loaded: list[int] = []
    real_load = pipeline.load_replay_buffer

    def spy_load(*args, **kwargs):
        rows = real_load(*args, **kwargs)
        seen_loaded.append(len(rows))
        return rows

    monkeypatch.setattr(pipeline, "load_replay_buffer", spy_load)

    # 1) Resume WITH --no-resume-buffer: load_replay_buffer must NOT be called.
    _train_tictactoe(tmp_path, steps=2, resume=True, resume_buffer=False, compact=compact)
    assert seen_loaded == []

    # Reset checkpoint step back to 1 (reusing the same saved step-1 buffer) and resume WITH reuse.
    ckpt["step"] = 1
    torch.save(ckpt, tmp_path / "checkpoint.pt")
    _train_tictactoe(tmp_path, steps=2, resume=True, resume_buffer=True, compact=compact)
    assert seen_loaded == [saved_count]
    ckpt2 = torch.load(tmp_path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt2["step"] == 2


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("var_tok_dim", [0, 4])
def test_replay_io_roundtrip_and_guards(tmp_path, compact, var_tok_dim):
    compact_dtype = np.dtype(np.float16) if compact else None
    action_space = 13
    feature_dim = 8
    num_players = 2
    breakdown_categories = 3

    buf = deque(maxlen=100)
    rng = np.random.default_rng(42)
    for i in range(6):
        flen = (i % 3 + 1) * var_tok_dim if var_tok_dim else feature_dim
        raw_feat = rng.standard_normal(flen).astype(np.float16 if compact else np.float32)
        feat = raw_feat if compact else raw_feat.tolist()
        if compact:
            ids = np.array([i % action_space, (i + 3) % action_space], dtype=np.int64)
            probs = np.array([0.75, 0.25], dtype=np.float32)
            pol = (ids, probs)
        else:
            pol = [0.0] * action_space
            pol[i % action_space] = 0.75
            pol[(i + 3) % action_space] = 0.25
        z = [1.0, -1.0] if i % 2 == 0 else [-1.0, 1.0]
        mask_arr = (rng.random(action_space) > 0.4).astype(np.uint8)
        mask = mask_arr if compact else mask_arr.astype(np.float32).tolist()
        score_t = [0.2 * i, -0.2 * i]
        break_t = [0.1 * k for k in range(num_players * breakdown_categories)]
        buf.append((feat, pol, z, mask, score_t, break_t))

    path = tmp_path / REPLAY_BUFFER_FILENAME
    written = save_replay_buffer(
        path,
        buf,
        atomic_write=pipeline.atomic_write,
        step=7,
        game_id="testgame",
        feature_dim=feature_dim,
        variable_token_dim=var_tok_dim,
        action_space=action_space,
        num_players=num_players,
        compact_dtype=compact_dtype,
        has_score_target=True,
        has_breakdown_target=True,
        breakdown_categories=breakdown_categories,
    )
    assert written == 6

    common = dict(
        expected_step=7,
        game_id="testgame",
        feature_dim=feature_dim,
        variable_token_dim=var_tok_dim,
        action_space=action_space,
        num_players=num_players,
        compact_dtype=compact_dtype,
        has_score_target=True,
        has_breakdown_target=True,
        breakdown_categories=breakdown_categories,
    )

    loaded = load_replay_buffer(path, maxlen=100, **common)
    assert len(loaded) == 6
    for orig, rec in zip(buf, loaded):
        np.testing.assert_allclose(np.asarray(rec[0]), np.asarray(orig[0]), rtol=0, atol=1e-6)
        if compact:
            np.testing.assert_array_equal(rec[1][0], orig[1][0])
            np.testing.assert_allclose(rec[1][1], orig[1][1], rtol=0, atol=1e-6)
        else:
            np.testing.assert_allclose(rec[1], orig[1], rtol=0, atol=1e-6)
        np.testing.assert_allclose(rec[2], orig[2], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(rec[3], dtype=np.uint8), np.asarray(orig[3], dtype=np.uint8))
        np.testing.assert_allclose(rec[4], orig[4], rtol=0, atol=1e-6)
        np.testing.assert_allclose(rec[5], orig[5], rtol=0, atol=1e-6)

    # Shrinking maxlen keeps the newest rows.
    trimmed = load_replay_buffer(path, maxlen=2, **common)
    assert len(trimmed) == 2
    np.testing.assert_allclose(np.asarray(trimmed[0][0]), np.asarray(buf[-2][0]), rtol=0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(trimmed[1][0]), np.asarray(buf[-1][0]), rtol=0, atol=1e-6)

    # Stale step is rejected cleanly.
    assert load_replay_buffer(path, maxlen=100, **{**common, "expected_step": 8}) == []
    # Schema mismatch is rejected cleanly.
    assert load_replay_buffer(path, maxlen=100, **{**common, "feature_dim": feature_dim + 1}) == []
    assert load_replay_buffer(path, maxlen=100, **{**common, "has_score_target": False}) == []


def test_belief_buffer_roundtrip_and_guards(tmp_path):
    buf = deque(maxlen=50)
    for i in range(4):
        buf.append((
            np.full(10, float(i), dtype=np.float32),
            [[1, 0, 1, 0, 0]],
            [2, 3, 2, 3, 3],
            [2],
        ))
    path = tmp_path / BELIEF_BUFFER_FILENAME
    assert save_belief_buffer(
        path,
        buf,
        atomic_write=pipeline.atomic_write,
        step=5,
        game_id="coup",
        belief_in=10,
        belief_out=20,
        num_players=2,
    ) == 4

    loaded = load_belief_buffer(
        path, maxlen=50, expected_step=5, game_id="coup", belief_in=10, belief_out=20, num_players=2
    )
    assert len(loaded) == 4
    np.testing.assert_allclose(loaded[2][0], buf[2][0])
    assert loaded[2][1] == buf[2][1]
    assert loaded[2][2] == buf[2][2]
    assert loaded[2][3] == buf[2][3]

    # Stale step / schema mismatch rejected.
    assert load_belief_buffer(
        path, maxlen=50, expected_step=6, game_id="coup", belief_in=10, belief_out=20, num_players=2
    ) == []
    assert load_belief_buffer(
        path, maxlen=50, expected_step=5, game_id="coup", belief_in=12, belief_out=20, num_players=2
    ) == []


def test_cli_resume_buffer_flag_parsing(monkeypatch):
    captured = {}

    def fake_run_training_loop(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(cli, "run_training_loop", fake_run_training_loop)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        # Default is True
        monkeypatch.setattr("sys.argv", ["cli", "--game", "tictactoe", "--output", d, "--resume", d])
        cli.main()
        assert captured["resume_buffer"] is True

        # --no-resume-buffer disables reuse
        captured.clear()
        monkeypatch.setattr(
            "sys.argv",
            ["cli", "--game", "tictactoe", "--output", d, "--resume", d, "--no-resume-buffer"],
        )
        cli.main()
        assert captured["resume_buffer"] is False
