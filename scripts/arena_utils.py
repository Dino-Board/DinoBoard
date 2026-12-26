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

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.selfplay_eval import infer_compatible_encoder_variant  # noqa: E402


def _coerce_spec_scalar(val: str) -> Any:
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "none":
        return None
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


class PlayerSpec:
    """Parsed `--player` CLI specification for arena benchmarking."""

    def __init__(
        self,
        name: str,
        model_path: str,
        belief_model_path: str = "",
        encoder_variant: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.model_path = model_path
        self.belief_model_path = belief_model_path
        self.encoder_variant = encoder_variant
        self.extra: dict[str, Any] = dict(extra) if extra else {}

    def __repr__(self) -> str:
        return (
            f"PlayerSpec(name={self.name!r}, model_path={self.model_path!r}, "
            f"belief_model_path={self.belief_model_path!r}, "
            f"encoder_variant={self.encoder_variant!r}, extra={self.extra!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PlayerSpec):
            return NotImplemented
        return (
            self.name == other.name
            and self.model_path == other.model_path
            and self.belief_model_path == other.belief_model_path
            and self.encoder_variant == other.encoder_variant
            and self.extra == other.extra
        )

    def to_seat_config(self, game: str = "") -> dict[str, Any]:
        seat: dict[str, Any] = {"model_path": self.model_path, "temperature": 0.0}
        if self.belief_model_path:
            seat["belief_model_path"] = self.belief_model_path
        if self.encoder_variant:
            seat["encoder_variant"] = self.encoder_variant
        seat.update(self.extra)
        return normalize_seat_config(game, seat)


def parse_player_spec(
    spec: str,
    *,
    game: str = "",
    default_name: str = "",
) -> PlayerSpec:
    """Parse `--player` spec string into a `PlayerSpec`.

    Accepts either a bare ONNX path (`path/to/model.onnx`) or comma-separated
    `key=value` tokens (first positional token without `=` is treated as
    `model_path`). Recognizes `name=`, `model=`/`model_path=`,
    `belief=`/`belief_model_path=`, `variant=`/`encoder_variant=`, `sims=`/`simulations=`,
    and forwards any remaining MCTS/search parameters into `extra`.
    """
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("empty player spec")

    name = ""
    model_path = ""
    belief_path = ""
    enc_variant = ""
    extra: dict[str, Any] = {}

    for idx, tok in enumerate(parts):
        if "=" not in tok:
            if idx == 0 and not model_path:
                model_path = tok
                continue
            raise ValueError(f"invalid token {tok!r} in player spec {spec!r} (expected key=value)")
        k, v = (x.strip() for x in tok.split("=", 1))
        if k == "name":
            name = v
        elif k in ("model", "model_path"):
            model_path = v
        elif k in ("belief", "belief_model_path"):
            belief_path = v
        elif k in ("variant", "encoder_variant"):
            if enc_variant and v and enc_variant != v:
                raise ValueError(
                    f"conflicting variant/encoder_variant ({enc_variant!r} vs {v!r}) in {spec!r}"
                )
            enc_variant = v
        elif k in ("sims", "simulations"):
            extra["simulations"] = int(v)
        elif k == "wcap":
            extra["world_cap"] = int(v)
        else:
            extra[k] = _coerce_spec_scalar(v)

    if not model_path:
        raise ValueError(f"player spec {spec!r} missing model_path (use model=<path> or leading path)")
    if not enc_variant and game:
        enc_variant = infer_compatible_encoder_variant(game, model_path)
    if not name:
        name = default_name or Path(model_path).stem
    return PlayerSpec(
        name=name,
        model_path=model_path,
        belief_model_path=belief_path,
        encoder_variant=enc_variant,
        extra=extra,
    )


def normalize_seat_config(game: str, seat: dict[str, Any]) -> dict[str, Any]:
    """Normalize `variant`/`encoder_variant` and auto-infer legacy V1 encoder compatibility."""
    out = dict(seat)
    raw_ev = out.get("encoder_variant")
    raw_v = out.get("variant")
    ev = "" if raw_ev is None else str(raw_ev)
    v = "" if raw_v is None else str(raw_v)
    if ev and v and ev != v:
        raise ValueError(
            f"conflicting seat encoder_variant={ev!r} and variant={v!r}"
        )
    out.pop("variant", None)
    eff_variant = ev or v
    if not eff_variant and game and out.get("model_path"):
        eff_variant = infer_compatible_encoder_variant(game, str(out["model_path"]))
    if eff_variant:
        out["encoder_variant"] = eff_variant
    elif "encoder_variant" in out and not ev:
        out.pop("encoder_variant", None)
    return out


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


def load_agents(
    path: str | Path,
    names: Sequence[str] | None = None,
    *,
    game: str = "",
) -> dict[str, dict[str, Any]]:
    """Load named agent seat configs from a JSON file, defaulting temperature=0.0."""
    with open(path, encoding="utf-8") as f:
        agents = json.load(f)
    sel_names = list(agents.keys()) if names is None else list(names)
    missing = [n for n in sel_names if n not in agents]
    if missing:
        raise KeyError(f"agents not in {path}: {missing}")
    out: dict[str, dict[str, Any]] = {}
    for n in sel_names:
        seat = normalize_seat_config(game, dict(agents[n]))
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

    norm_tasks: list[dict[str, Any]] = []
    for t in tasks:
        if "seat_configs" in t:
            nt = dict(t)
            nt["seat_configs"] = [normalize_seat_config(game, sc) for sc in t["seat_configs"]]
            norm_tasks.append(nt)
        else:
            norm_tasks.append(t)

    return dinoboard_engine.run_concurrent_arena_batch(
        game,
        norm_tasks,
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
