"""Fast pure-Python unit tests for pinned specialist pools and dual-perspective seat ingest."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from training.opponent_pool import (
    OpponentPool,
    PinnedModel,
    PoolConfig,
    SeatIngestConfig,
    format_pool_step,
    parse_pool_config,
    parse_seat_ingest_config,
)
from training.pipeline import (
    _forward_az_losses,
    atomic_write,
    ingest_pv_episodes,
    resolve_buffer_load_path,
    resolve_buffer_save_path,
)
from training.replay_io import (
    BELIEF_BUFFER_FILENAME,
    REPLAY_BUFFER_FILENAME,
    load_replay_buffer,
    save_replay_buffer,
)


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"mock-onnx")
    return path


def _make_ep(
    *,
    latest_seat: int | None,
    pool_opponent: str | None,
    z_values: list[float],
    final_scores: list[float] | None = None,
    final_breakdown: list[float] | None = None,
    samples: list[dict] | None = None,
) -> dict:
    if samples is None:
        samples = [
            {
                "player": p,
                "full_search": True,
                "features": [float(p + 1), 0.5, -0.25, 1.0],
                "policy_action_ids": [0, 2],
                "policy_action_visits": [3, 1] if p == 0 else [1, 3],
                "policy_action_q_values": [0.4, -0.1],
                "z_values": list(z_values),
                "legal_mask": np.array([1, 0, 1, 1], dtype=np.uint8),
            }
            for p in range(len(z_values))
        ]
    ep: dict = {
        "latest_seat": latest_seat,
        "pool_opponent": pool_opponent,
        "terminal_z_values": list(z_values),
        "samples": samples,
    }
    if final_scores is not None:
        ep["final_scores"] = list(final_scores)
    if final_breakdown is not None:
        ep["final_score_breakdown"] = list(final_breakdown)
    return ep


class _TinyPVNet(nn.Module):
    def __init__(self, in_dim: int = 4, hidden: int = 8, action_space: int = 4):
        super().__init__()
        self.backbone = nn.Linear(in_dim, hidden)
        self.policy_head = nn.Linear(hidden, action_space)
        self.value_head = nn.Linear(hidden, 2)

    def forward_with_embedding(self, x: torch.Tensor):
        emb = torch.tanh(self.backbone(x))
        return self.policy_head(emb), torch.tanh(self.value_head(emb)), emb

    def forward(self, x: torch.Tensor):
        logits, val, _ = self.forward_with_embedding(x)
        return logits, val


# ---------------------------------------------------------------------------
# 1. Config parsing & validation
# ---------------------------------------------------------------------------


def test_parse_pinned_models_and_validation():
    cfg = parse_pool_config(
        {
            "opponent_pool_enabled": True,
            "opponent_pool_pinned_models": [
                {"model": "spec_bat_canopy.onnx", "belief": "belief_latest.onnx", "prob": 0.30},
                {"model": "spec_cave_vulture.onnx", "prob": 0.30},
            ],
        },
        max_distinct=3,
    )
    assert cfg.pinned_models == (
        PinnedModel(model="spec_bat_canopy.onnx", prob=0.30, belief="belief_latest.onnx"),
        PinnedModel(model="spec_cave_vulture.onnx", prob=0.30, belief=None),
    )

    bad_cfgs = [
        {"opponent_pool_pinned_models": [{"model": "a.onnx", "prob": 0.2}]},  # pool disabled
        {"opponent_pool_enabled": True, "opponent_pool_pinned_models": "not_a_list"},
        {"opponent_pool_enabled": True, "opponent_pool_pinned_models": [{"prob": 0.2}]},
        {"opponent_pool_enabled": True, "opponent_pool_pinned_models": [{"model": "", "prob": 0.2}]},
        {"opponent_pool_enabled": True, "opponent_pool_pinned_models": [{"model": "a.onnx"}]},
        {"opponent_pool_enabled": True, "opponent_pool_pinned_models": [{"model": "a.onnx", "prob": 0.0}]},
        {"opponent_pool_enabled": True, "opponent_pool_pinned_models": [{"model": "a.onnx", "prob": 1.1}]},
        {"opponent_pool_enabled": True, "opponent_pool_pinned_models": [{"model": "a.onnx", "prob": True}]},
        {
            "opponent_pool_enabled": True,
            "opponent_pool_pinned_models": [
                {"model": "a.onnx", "prob": 0.6},
                {"model": "b.onnx", "prob": 0.5},
            ],
        },
        {
            "opponent_pool_enabled": True,
            "opponent_pool_pinned_models": [{"model": "a.onnx", "prob": 0.2, "belief": 123}],
        },
    ]
    for bad in bad_cfgs:
        with pytest.raises(ValueError):
            parse_pool_config(bad, max_distinct=3)


def test_parse_seat_ingest_config_variants():
    pinned = (
        PinnedModel("dir/spec_bat_canopy.onnx", 0.30),
        PinnedModel("spec_cave_vulture.onnx", 0.30),
    )

    # Default none
    assert parse_seat_ingest_config({}, pinned) == SeatIngestConfig(mode="none", patterns=(), win_margin=0.0)

    # String shorthand inherits stems of pinned models
    si_str = parse_seat_ingest_config({"opponent_pool_seat_ingest": "win_policy_all_value"}, pinned)
    assert si_str == SeatIngestConfig(
        mode="win_policy_all_value",
        patterns=("spec_bat_canopy", "spec_cave_vulture"),
        win_margin=0.0,
    )

    # String shorthand with empty pinned_models fails
    with pytest.raises(ValueError):
        parse_seat_ingest_config({"opponent_pool_seat_ingest": "full_pv"}, ())

    # Dict config
    si_dict = parse_seat_ingest_config(
        {
            "opponent_pool_seat_ingest": {
                "mode": "win_policy_all_value",
                "patterns": ["spec_"],
                "win_margin": 0.25,
            }
        },
        (),
    )
    assert si_dict == SeatIngestConfig(
        mode="win_policy_all_value", patterns=("spec_",), win_margin=0.25
    )

    # Legacy alias
    si_legacy = parse_seat_ingest_config(
        {"opponent_pool_value_only_patterns": ["spec_a", "spec_b"]},
        (),
    )
    assert si_legacy == SeatIngestConfig(
        mode="value_only", patterns=("spec_a", "spec_b"), win_margin=0.0
    )

    # Requires opponent_pool_enabled via parse_pool_config
    with pytest.raises(ValueError, match="opponent_pool_enabled"):
        parse_pool_config({"opponent_pool_seat_ingest": "full_pv"}, 3)


# ---------------------------------------------------------------------------
# 2. Path resolution, non-eviction, sampling weights, and update()
# ---------------------------------------------------------------------------


def test_pinned_path_resolution_and_non_eviction(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    spec1 = _touch(models_dir / "spec_bat_canopy.onnx")
    b_init = _touch(models_dir / "belief_init.onnx")
    b_latest = _touch(models_dir / "belief_latest.onnx")
    cwd_dir = tmp_path / "cwd_specs"
    spec2 = _touch(cwd_dir / "spec_ext.onnx")
    monkeypatch.chdir(tmp_path)

    cfg = parse_pool_config(
        {
            "opponent_pool_enabled": True,
            "opponent_pool_size": 2,
            "opponent_pool_pinned_models": [
                {"model": "spec_bat_canopy.onnx", "prob": 0.30},
                {"model": "cwd_specs/spec_ext.onnx", "belief": "belief_init.onnx", "prob": 0.30},
            ],
        },
        max_distinct=3,
    )
    pool = OpponentPool(cfg, models_dir=models_dir, belief_enabled=True)
    resolved = pool.resolve_pinned_models()
    assert resolved == [
        (str(spec1), str(b_latest), 0.30),
        (str(spec2), str(b_init), 0.30),
    ]

    # When belief_latest is removed, omitted belief falls back to belief_init
    b_latest.unlink()
    assert pool.resolve_pinned_models()[0] == (str(spec1), str(b_init), 0.30)

    # Dynamic checkpoints are capped by max_size=2, while pinned are never evicted
    hist = [
        (str(_touch(models_dir / f"model_step_{s:05d}.onnx")), "")
        for s in (100, 200, 300, 400)
    ]
    cands = pool.candidates(hist, step=401)
    assert [Path(p).name for p, _ in cands] == ["model_step_00300.onnx", "model_step_00400.onnx"]

    sel = pool.select(hist, step=401, rng=np.random.default_rng(123))
    assert len(sel.paths) <= 3
    assert sel.pool_size == 2
    assert {Path(p).name for p, _ in sel.paths}.issubset(
        {"model_step_00300.onnx", "model_step_00400.onnx", "spec_bat_canopy.onnx", "spec_ext.onnx"}
    )


@pytest.mark.parametrize("sampling", ["quality", "uniform"])
def test_pinned_sampling_proportions_and_empty_dynamic_fallback(tmp_path, sampling):
    models_dir = tmp_path / "models"
    s1 = _touch(models_dir / "spec_a.onnx")
    s2 = _touch(models_dir / "spec_b.onnx")
    hist = [
        (str(_touch(models_dir / f"model_step_{s:05d}.onnx")), "")
        for s in (100, 200, 300, 400, 500)
    ]
    cfg = parse_pool_config(
        {
            "opponent_pool_enabled": True,
            "opponent_pool_sampling": sampling,
            "opponent_pool_pinned_models": [
                {"model": "spec_a.onnx", "prob": 0.30},
                {"model": "spec_b.onnx", "prob": 0.30},
            ],
        },
        max_distinct=3,
    )
    pool = OpponentPool(cfg, models_dir=models_dir)
    rng = np.random.default_rng(42)

    # Empty dynamic pool: normalize across pinned models (50/50)
    counts_empty: dict[str, int] = {"spec_a.onnx": 0, "spec_b.onnx": 0}
    for step in range(1, 201):
        sel = pool.select([], step=step, rng=rng)
        assert sel.pool_size == 0
        assert 1 <= len(sel.paths) <= 3
        for pv, _ in sel.paths:
            counts_empty[Path(pv).name] += 1
    assert counts_empty["spec_a.onnx"] == counts_empty["spec_b.onnx"] == 200

    # Non-empty dynamic pool: empirical share matches 0.30 / 0.30 / 0.40
    shares = {"spec_a.onnx": 0.0, "spec_b.onnx": 0.0, "hist": 0.0}
    n_steps = 1500
    for step in range(501, 501 + n_steps):
        sel = pool.select(hist, step=step, rng=rng)
        assert 1 <= len(sel.paths) <= 3
        w = 1.0 / len(sel.paths)
        for pv, _ in sel.paths:
            name = Path(pv).name
            if name in shares:
                shares[name] += w
            else:
                shares["hist"] += w
    assert shares["spec_a.onnx"] / n_steps == pytest.approx(0.30, abs=0.035)
    assert shares["spec_b.onnx"] / n_steps == pytest.approx(0.30, abs=0.035)
    assert shares["hist"] / n_steps == pytest.approx(0.40, abs=0.035)

    # High single-pinned prob (> 1 / max_distinct) exact check: prob=0.60
    cfg_hi = parse_pool_config(
        {
            "opponent_pool_enabled": True,
            "opponent_pool_pinned_models": [{"model": "spec_a.onnx", "prob": 0.60}],
        },
        max_distinct=3,
    )
    pool_hi = OpponentPool(cfg_hi, models_dir=models_dir)
    hi_share = 0.0
    for step in range(501, 501 + n_steps):
        sel = pool_hi.select(hist, step=step, rng=rng)
        assert 1 <= len(sel.paths) <= 3
        w = 1.0 / len(sel.paths)
        for pv, _ in sel.paths:
            if Path(pv).name == "spec_a.onnx":
                hi_share += w
    assert hi_share / n_steps == pytest.approx(0.60, abs=0.035)

    # OpponentPool.update ignores pinned scores and formats cleanly
    sel = pool.select(hist, step=600, rng=rng)
    eps = [
        _make_ep(latest_seat=0, pool_opponent=str(s1), z_values=[-1.0, 1.0]),
        _make_ep(latest_seat=1, pool_opponent=str(s2), z_values=[-1.0, 1.0]),
    ]
    res = pool.update(sel, eps)
    assert res == {"spec_a.onnx": (1, 0.0), "spec_b.onnx": (1, 1.0)}
    assert "spec_a.onnx" not in pool.scores
    assert "spec_a 0/1" in format_pool_step(sel, res)


# ---------------------------------------------------------------------------
# 3. Seat ingestion logic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compact", [False, True])
def test_seat_ingest_modes(compact):
    # Specialist sits at seat 1 (latest_seat = 0)
    win_ep = _make_ep(
        latest_seat=0,
        pool_opponent="/m/spec_bat_canopy.onnx",
        z_values=[-1.0, 1.0],  # specialist (seat 1) won!
        final_scores=[40.0, 55.0],
        final_breakdown=[20.0, 20.0, 30.0, 25.0],
    )
    draw_ep = _make_ep(
        latest_seat=0,
        pool_opponent="/m/spec_bat_canopy.onnx",
        z_values=[0.0, 0.0],
        final_scores=[50.0, 50.0],
        final_breakdown=[25.0, 25.0, 25.0, 25.0],
    )
    loss_ep = _make_ep(
        latest_seat=0,
        pool_opponent="/m/spec_bat_canopy.onnx",
        z_values=[1.0, -1.0],  # specialist (seat 1) lost!
        final_scores=[60.0, 42.0],
        final_breakdown=[35.0, 25.0, 22.0, 20.0],
    )
    other_ep = _make_ep(
        latest_seat=0,
        pool_opponent="/m/model_step_00100.onnx",
        z_values=[-1.0, 1.0],
        final_scores=[40.0, 55.0],
        final_breakdown=[20.0, 20.0, 30.0, 25.0],
    )

    def _run(mode: str, win_margin: float = 0.0):
        buf = deque(maxlen=100)
        cfg = SeatIngestConfig(mode=mode, patterns=("spec_bat_canopy",), win_margin=win_margin)
        step_smp, pv_smp, vo_smp, trained = ingest_pv_episodes(
            [win_ep, draw_ep, loss_ep, other_ep],
            buf,
            step=1,
            num_players=2,
            feature_dim=4,
            variable_token_dim=0,
            action_space=4,
            compact_dtype=np.dtype(np.float16) if compact else None,
            has_score_head=True,
            score_scale=10.0,
            team_2v2=False,
            has_breakdown_head=True,
            breakdown_categories=2,
            breakdown_scale=10.0,
            has_klent_q_head=True,
            seat_ingest=cfg,
        )
        return list(buf), step_smp, pv_smp, vo_smp, trained

    def _pol_sum(row) -> float:
        pol = row[1]
        return float(pol[1].sum()) if compact else float(np.asarray(pol).sum())

    def _q_len(row) -> int:
        return int(len(row[6][0]))

    # win_policy_all_value:
    # - other_ep: only seat 0 (1 sample)
    # - win_ep / draw_ep / loss_ep: both seats (3 * 2 = 6 samples) -> total 7 samples
    # - specialist seat keeps policy ONLY on win_ep (pv_smp=1), zeros on draw+loss (vo_smp=2)
    rows, step_smp, pv_smp, vo_smp, trained = _run("win_policy_all_value")
    assert (step_smp, pv_smp, vo_smp, len(trained)) == (7, 1, 2, 4)
    # Row layout: [win_s0, win_s1, draw_s0, draw_s1, loss_s0, loss_s1, other_s0]
    assert _pol_sum(rows[1]) == pytest.approx(1.0) and _q_len(rows[1]) == 2  # specialist win
    assert _pol_sum(rows[3]) == 0.0 and _q_len(rows[3]) == 0  # specialist draw -> 0 policy
    assert _pol_sum(rows[5]) == 0.0 and _q_len(rows[5]) == 0  # specialist loss -> 0 policy
    # Value, Score, Breakdown targets remain exact on zero-policy specialist rows
    assert rows[3][2] == pytest.approx([0.0, 0.0])
    assert rows[5][2] == pytest.approx([-1.0, 1.0])
    assert rows[5][4] == pytest.approx([-1.8, 1.8])
    assert rows[5][5] == pytest.approx([2.2, 2.0, 3.5, 2.5])

    # full_pv: all 3 specialist seats keep policy
    rows_full, step_smp, pv_smp, vo_smp, _ = _run("full_pv")
    assert (step_smp, pv_smp, vo_smp) == (7, 3, 0)
    assert all(_pol_sum(rows_full[i]) == pytest.approx(1.0) for i in (1, 3, 5))

    # value_only: all 3 specialist seats zero policy, still keep V/Score/Breakdown
    rows_vo, step_smp, pv_smp, vo_smp, _ = _run("value_only")
    assert (step_smp, pv_smp, vo_smp) == (7, 0, 3)
    assert all(_pol_sum(rows_vo[i]) == 0.0 and _q_len(rows_vo[i]) == 0 for i in (1, 3, 5))
    assert rows_vo[1][2] == pytest.approx([1.0, -1.0])

    # none: ignores all specialist opponent seats
    rows_none, step_smp, pv_smp, vo_smp, trained = _run("none")
    assert (step_smp, pv_smp, vo_smp, len(trained)) == (4, 0, 0, 4)
    assert len(rows_none) == 4

    # win_margin: z_opp must strictly exceed win_margin
    mid_ep = _make_ep(
        latest_seat=0,
        pool_opponent="/m/spec_bat_canopy.onnx",
        z_values=[-0.4, 0.4],
        final_scores=[45.0, 50.0],
        final_breakdown=[25.0, 20.0, 25.0, 25.0],
    )
    high_ep = _make_ep(
        latest_seat=0,
        pool_opponent="/m/spec_bat_canopy.onnx",
        z_values=[-0.6, 0.6],
        final_scores=[40.0, 55.0],
        final_breakdown=[20.0, 20.0, 30.0, 25.0],
    )
    buf_m = deque(maxlen=16)
    _, pv_m, vo_m, _ = ingest_pv_episodes(
        [mid_ep, high_ep],
        buf_m,
        step=1,
        num_players=2,
        feature_dim=4,
        variable_token_dim=0,
        action_space=4,
        compact_dtype=np.dtype(np.float16) if compact else None,
        has_score_head=True,
        score_scale=10.0,
        team_2v2=False,
        has_breakdown_head=True,
        breakdown_categories=2,
        breakdown_scale=10.0,
        has_klent_q_head=True,
        seat_ingest=SeatIngestConfig(mode="win_policy_all_value", patterns=("spec_bat_canopy",), win_margin=0.5),
    )
    assert (pv_m, vo_m) == (1, 1)
    assert _pol_sum(list(buf_m)[1]) == 0.0
    assert _pol_sum(list(buf_m)[3]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Masked policy_loss gradient check, replay_io round-trip, DINO_BUFFER_DIR
# ---------------------------------------------------------------------------


def test_masked_policy_loss_zero_policy_gradients():
    torch.manual_seed(0)
    net = _TinyPVNet(in_dim=4, hidden=8, action_space=4)
    score_head = nn.Linear(8, 2)
    breakdown_head = nn.Linear(8, 4)

    feats = torch.tensor(
        [[1.0, 0.2, -0.3, 0.4], [-0.5, 0.8, 0.1, -0.2]], dtype=torch.float32
    )
    zero_policy = torch.zeros((2, 4), dtype=torch.float32)
    val_targets = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32)
    score_targets = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
    bd_targets = torch.tensor([[1.0, 1.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]], dtype=torch.float32)
    mask = torch.ones((2, 4), dtype=torch.float32)

    net.zero_grad()
    score_head.zero_grad()
    breakdown_head.zero_grad()
    loss, p_loss, v_loss, s_loss, bd_loss, _ = _forward_az_losses(
        net,
        feats,
        zero_policy,
        val_targets,
        mask,
        score_head=score_head,
        score_targets=score_targets,
        score_loss_weight=0.5,
        breakdown_head=breakdown_head,
        breakdown_targets=bd_targets,
        breakdown_loss_weight=0.25,
        use_amp=False,
    )
    loss.backward()

    assert p_loss.item() == 0.0
    assert torch.all(net.policy_head.weight.grad == 0.0)
    assert torch.all(net.policy_head.bias.grad == 0.0)
    assert net.value_head.weight.grad.abs().sum().item() > 0.0
    assert score_head.weight.grad.abs().sum().item() > 0.0
    assert breakdown_head.weight.grad.abs().sum().item() > 0.0

    # Mixed batch: 1 real policy row + 1 zero-policy row -> CE computed only over row 0
    net.zero_grad()
    mixed_policy = torch.tensor([[0.75, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    loss_mix, p_loss_mix, _, _, _, _ = _forward_az_losses(
        net,
        feats,
        mixed_policy,
        val_targets,
        mask,
        score_head=None,
        score_targets=None,
        score_loss_weight=0.0,
        breakdown_head=None,
        breakdown_targets=None,
        breakdown_loss_weight=0.0,
        use_amp=False,
    )
    with torch.no_grad():
        logits0, _ = net(feats[:1])
        expected_ce = -(mixed_policy[:1] * torch.log_softmax(logits0, dim=-1)).sum().item()
    assert p_loss_mix.item() == pytest.approx(expected_ce, abs=1e-6)
    loss_mix.backward()
    assert net.policy_head.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("compact", [False, True])
def test_replay_io_roundtrip_with_zero_policy_rows(tmp_path, compact):
    buf = deque(maxlen=16)
    compact_dtype = np.dtype(np.float16) if compact else None
    ep = _make_ep(
        latest_seat=0,
        pool_opponent="/m/spec_bat.onnx",
        z_values=[1.0, -1.0],
        final_scores=[50.0, 40.0],
        final_breakdown=[25.0, 25.0, 20.0, 20.0],
    )
    ingest_pv_episodes(
        [ep],
        buf,
        step=5,
        num_players=2,
        feature_dim=4,
        variable_token_dim=0,
        action_space=4,
        compact_dtype=compact_dtype,
        has_score_head=True,
        score_scale=10.0,
        team_2v2=False,
        has_breakdown_head=True,
        breakdown_categories=2,
        breakdown_scale=10.0,
        has_klent_q_head=True,
        seat_ingest=SeatIngestConfig(mode="value_only", patterns=("spec_bat",)),
    )
    assert len(buf) == 2

    out = tmp_path / REPLAY_BUFFER_FILENAME
    written = save_replay_buffer(
        out,
        buf,
        atomic_write=atomic_write,
        step=5,
        game_id="test_game",
        feature_dim=4,
        variable_token_dim=0,
        action_space=4,
        num_players=2,
        compact_dtype=compact_dtype,
        has_score_target=True,
        has_breakdown_target=True,
        breakdown_categories=2,
        has_q_target=True,
    )
    assert written == 2

    loaded = load_replay_buffer(
        out,
        maxlen=16,
        expected_step=5,
        game_id="test_game",
        feature_dim=4,
        variable_token_dim=0,
        action_space=4,
        num_players=2,
        compact_dtype=compact_dtype,
        has_score_target=True,
        has_breakdown_target=True,
        breakdown_categories=2,
        has_q_target=True,
    )
    assert len(loaded) == 2
    if compact:
        assert len(loaded[1][1][0]) == 0 and len(loaded[1][1][1]) == 0
        assert len(loaded[1][6][0]) == 0
    else:
        assert loaded[1][1] == [0.0, 0.0, 0.0, 0.0]
        assert len(loaded[1][6][0]) == 0


def test_dino_buffer_dir_load_and_save_resolution(tmp_path, monkeypatch):
    resume_dir = tmp_path / "run_dir"
    resume_dir.mkdir()
    buf_dir = tmp_path / "nested" / "shm_buf"

    monkeypatch.delenv("DINO_BUFFER_DIR", raising=False)
    assert resolve_buffer_load_path(resume_dir, REPLAY_BUFFER_FILENAME) == resume_dir / REPLAY_BUFFER_FILENAME
    assert resolve_buffer_save_path(resume_dir, BELIEF_BUFFER_FILENAME, mkdir=True) == resume_dir / BELIEF_BUFFER_FILENAME

    monkeypatch.setenv("DINO_BUFFER_DIR", str(buf_dir))
    # Save auto-creates DINO_BUFFER_DIR
    save_pv = resolve_buffer_save_path(resume_dir, REPLAY_BUFFER_FILENAME, mkdir=True)
    save_bel = resolve_buffer_save_path(resume_dir, BELIEF_BUFFER_FILENAME, mkdir=True)
    assert buf_dir.is_dir()
    assert save_pv == buf_dir / REPLAY_BUFFER_FILENAME
    assert save_bel == buf_dir / BELIEF_BUFFER_FILENAME

    # Load falls back to resume_dir if file isn't in DINO_BUFFER_DIR yet
    assert resolve_buffer_load_path(resume_dir, REPLAY_BUFFER_FILENAME) == resume_dir / REPLAY_BUFFER_FILENAME

    # Load prefers DINO_BUFFER_DIR once present
    save_pv.write_bytes(b"pv")
    save_bel.write_bytes(b"bel")
    assert resolve_buffer_load_path(resume_dir, REPLAY_BUFFER_FILENAME) == save_pv
    assert resolve_buffer_load_path(resume_dir, BELIEF_BUFFER_FILENAME) == save_bel
