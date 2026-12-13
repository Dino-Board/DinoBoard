"""Shared evaluation & arena primitives for benchmark scripts.

Provides reusable helpers for:
- Loading and normalizing agent seat configs (`load_agents`)
- Running batched concurrent arena tasks (`run_arena_tasks`)
- Single-game per-move time/budget calibration (`calibrate_agent`)
- Paired seed-swapped win-rate & 95% CI summaries (`paired_score_stats`)
- Bradley-Terry Elo ratings with bootstrap 95% intervals (`bradley_terry`, `bootstrap_bradley_terry`)
- Crash-safe atomic JSON checkpoint writes (`atomic_write_json`)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def resolve_max_plies(
    game: str,
    max_plies: int | None = None,
    *,
    fallback: int = 512,
) -> int:
    """Resolve per-game max plies: explicit positive value > game.json > fallback."""
    if max_plies is not None and int(max_plies) > 0:
        return int(max_plies)
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from training.mcts_profile import max_game_plies

        return int(max_game_plies(game))
    except Exception:
        return int(fallback)


def load_agents(path: str | Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Load named agent seat configs from a JSON file, defaulting temperature=0.0."""
    with open(path, encoding="utf-8") as f:
        agents = json.load(f)
    missing = [n for n in names if n not in agents]
    if missing:
        raise KeyError(f"agents not in {path}: {missing}")
    out: dict[str, dict[str, Any]] = {}
    for n in names:
        seat = dict(agents[n])
        seat.setdefault("temperature", 0.0)
        out[n] = seat
    return out


def run_arena_tasks(
    game: str,
    tasks: list[dict[str, Any]],
    *,
    threads: int,
    max_plies: int,
    batch_size: int = 2048,
    batch_timeout_us: int = 50,
    max_queue_size: int = 1 << 17,
    intra_op_threads: int = 1,
    inference_threads: int = 2,
    providers: Sequence[str] = ("cuda", "cpu"),
    devices: Sequence[int] = (),
    safe_mode: bool = False,
) -> list[dict[str, Any]]:
    """Run a batch of concurrent arena matches via dinoboard_engine."""
    import dinoboard_engine

    return dinoboard_engine.run_concurrent_arena_batch(
        game,
        tasks,
        int(threads),
        int(max_plies),
        int(batch_size),
        int(batch_timeout_us),
        int(max_queue_size),
        int(intra_op_threads),
        int(inference_threads),
        list(providers),
        list(devices),
        bool(safe_mode),
    )["results"]


def _summarize_calibration(
    ms: Sequence[float],
    sims: Sequence[float],
    evals: Sequence[float],
    elapsed_s: float,
) -> dict[str, float]:
    """Summarize per-move timing, throughput, and unique leaf expansion stats."""
    if not ms:
        return {
            "moves": 0,
            "elapsed_s": float(elapsed_s),
            "search_ms_median": 0.0,
            "search_ms_p10": 0.0,
            "search_ms_p90": 0.0,
            "sims_median": 0.0,
            "evals_median": 0.0,
            "evals_per_sec": 0.0,
            "sims_per_sec": 0.0,
            "exp_per_sim": 0.0,
            "eff_leaf_per_sec": 0.0,
            "sims_3s": 0.0,
        }
    ms_med = float(statistics.median(ms))
    sims_med = float(statistics.median(sims))
    ev_med = float(statistics.median(evals))
    sims_per_sec = sims_med / max(1e-9, ms_med) * 1000.0
    evals_per_sec = ev_med / max(1e-9, ms_med) * 1000.0
    total_sims = float(sum(sims))
    exp_per_sim = float(sum(evals)) / max(1e-9, total_sims) if total_sims > 0.0 else 0.0
    return {
        "moves": len(ms),
        "elapsed_s": float(elapsed_s),
        "search_ms_median": ms_med,
        "search_ms_p10": float(np.percentile(ms, 10)),
        "search_ms_p90": float(np.percentile(ms, 90)),
        "sims_median": sims_med,
        "evals_median": ev_med,
        "evals_per_sec": evals_per_sec,
        "sims_per_sec": sims_per_sec,
        "exp_per_sim": exp_per_sim,
        "eff_leaf_per_sec": sims_per_sec * exp_per_sim,
        "sims_3s": sims_per_sec * 3.0,
    }


def calibrate_agent(
    game: str,
    seat: dict[str, Any],
    *,
    games: int = 4,
    seed: int = 777000,
    max_plies: int | None = None,
    batch_size: int = 2048,
    batch_timeout_us: int = 50,
    max_queue_size: int = 1 << 17,
    inference_threads: int = 2,
    providers: Sequence[str] = ("cuda", "cpu"),
    devices: Sequence[int] = (),
) -> dict[str, float]:
    """Play `games` single-threaded mirror games and report per-move timing/budget stats."""
    resolved_plies = resolve_max_plies(game, max_plies)
    ms: list[float] = []
    sims: list[float] = []
    evals: list[float] = []
    t0 = time.time()
    for g in range(games):
        (r,) = run_arena_tasks(
            game,
            [{"seed": seed + g, "seat_configs": [seat, seat]}],
            threads=1,
            max_plies=resolved_plies,
            batch_size=batch_size,
            batch_timeout_us=batch_timeout_us,
            max_queue_size=max_queue_size,
            inference_threads=inference_threads,
            providers=providers,
            devices=devices,
        )
        for ps in r["ply_stats"]:
            if ps["simulations_done"] == 0:
                continue
            ms.append(float(ps["search_ms"]))
            sims.append(float(ps["simulations_done"]))
            evals.append(float(ps["network_evaluations"]))
    return _summarize_calibration(ms, sims, evals, time.time() - t0)


def calibrate_agents_abba(
    game: str,
    agents: dict[str, dict[str, Any]],
    *,
    games: int = 4,
    seed: int = 777000,
    max_plies: int | None = None,
    batch_size: int = 2048,
    batch_timeout_us: int = 50,
    max_queue_size: int = 1 << 17,
    inference_threads: int = 2,
    providers: Sequence[str] = ("cuda", "cpu"),
    devices: Sequence[int] = (),
    abba: bool = True,
) -> dict[str, dict[str, float]]:
    """Calibrate multiple agents using symmetric A-B-B-A round interleaving.

    Even rounds run agents in forward order and odd rounds run them in reverse
    order (with identical seeds per round) to cancel GPU thermal drift, cold
    start, and background jitter.
    """
    resolved_plies = resolve_max_plies(game, max_plies)
    names = list(agents)
    ms_by: dict[str, list[float]] = {n: [] for n in names}
    sims_by: dict[str, list[float]] = {n: [] for n in names}
    evals_by: dict[str, list[float]] = {n: [] for n in names}
    elapsed_by: dict[str, float] = {n: 0.0 for n in names}

    if abba and len(names) >= 2:
        schedule: list[tuple[str, int]] = []
        for g in range(games):
            order = names if (g % 2 == 0) else list(reversed(names))
            for nm in order:
                schedule.append((nm, seed + g))
    else:
        schedule = [(nm, seed + g) for nm in names for g in range(games)]

    for nm, g_seed in schedule:
        seat = agents[nm]
        t0 = time.time()
        (r,) = run_arena_tasks(
            game,
            [{"seed": g_seed, "seat_configs": [seat, seat]}],
            threads=1,
            max_plies=resolved_plies,
            batch_size=batch_size,
            batch_timeout_us=batch_timeout_us,
            max_queue_size=max_queue_size,
            inference_threads=inference_threads,
            providers=providers,
            devices=devices,
        )
        elapsed_by[nm] += time.time() - t0
        for ps in r["ply_stats"]:
            if ps["simulations_done"] == 0:
                continue
            ms_by[nm].append(float(ps["search_ms"]))
            sims_by[nm].append(float(ps["simulations_done"]))
            evals_by[nm].append(float(ps["network_evaluations"]))

    return {
        nm: _summarize_calibration(ms_by[nm], sims_by[nm], evals_by[nm], elapsed_by[nm])
        for nm in names
    }


def paired_score_stats(scores: Sequence[float]) -> tuple[float, float, int, int, int]:
    """Compute paired-seed mean score, 95% CI half-width, and (wins, losses, draws)."""
    n = len(scores)
    if n == 0:
        return 0.5, 0.0, 0, 0, 0
    wins = sum(1 for s in scores if s > 0.75)
    losses = sum(1 for s in scores if s < 0.25)
    draws = n - wins - losses
    n_pairs = n // 2
    if n_pairs >= 1:
        pair_means = [(scores[2 * k] + scores[2 * k + 1]) / 2.0 for k in range(n_pairs)]
        mean_s = float(np.mean(pair_means))
        ci95 = (
            float(1.96 * np.std(pair_means, ddof=1) / np.sqrt(n_pairs))
            if n_pairs > 1 else 0.0
        )
    else:
        mean_s = float(np.mean(scores))
        ci95 = 0.0
    return mean_s, ci95, wins, losses, draws


def bradley_terry(
    names: Sequence[str],
    results: Sequence[tuple[int, int, float]],
    iters: int = 2000,
) -> np.ndarray:
    """Bradley-Terry Elo ratings from pairwise game results [(i, j, score_i)],
    anchored at `names[0] = 0.0`."""
    n = len(names)
    wins = np.zeros((n, n), dtype=np.float64)
    for i, j, s in results:
        wins[i, j] += s
        wins[j, i] += 1.0 - s
    games = wins + wins.T
    r = np.ones(n, dtype=np.float64)
    for _ in range(iters):
        new = np.empty(n, dtype=np.float64)
        for i in range(n):
            denom = sum(
                games[i, j] / (r[i] + r[j])
                for j in range(n) if j != i and games[i, j] > 0
            )
            new[i] = (wins[i].sum() + 0.5) / max(denom, 1e-12)
        new /= new[0]
        if np.max(np.abs(new - r)) < 1e-10:
            r = new
            break
        r = new
    return 400.0 * np.log10(r)


def bootstrap_bradley_terry(
    names: Sequence[str],
    results: Sequence[tuple[int, int, float]],
    *,
    seed: int = 0,
    n_boot: int = 200,
    iters: int = 500,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(elo, elo_lo_95, elo_hi_95)` via non-parametric game bootstrap."""
    elo = bradley_terry(names, results)
    if not results or n_boot <= 0:
        return elo, elo.copy(), elo.copy()
    rng = np.random.default_rng(seed)
    n_res = len(results)
    boot = []
    for _ in range(n_boot):
        sample = [results[int(k)] for k in rng.integers(0, n_res, n_res)]
        boot.append(bradley_terry(names, sample, iters=iters))
    boot_arr = np.asarray(boot)
    return elo, np.percentile(boot_arr, 2.5, axis=0), np.percentile(boot_arr, 97.5, axis=0)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via temp file + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)
