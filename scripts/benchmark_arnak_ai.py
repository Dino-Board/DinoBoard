"""Paired seat-swapped benchmark: DinoBoard (MCTS or heuristic) vs Arnak-AI."""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BRIDGE_ROOT = Path(os.environ.get("ARNAK_BRIDGE_ROOT", "/mnt/d/cursor/bga-dinoboard"))
for _p in (str(_BRIDGE_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _resolve_path(path: str) -> str:
    if not path:
        return ""
    for cand in (Path(path), _REPO_ROOT / path):
        if cand.is_file():
            return str(cand)
    raise FileNotFoundError(f"File not found: {path!r}")


def _compute_elo(win_rate: float, games: int) -> float:
    eps = 0.5 / max(games + 1, 2)
    wr = min(max(win_rate, eps), 1.0 - eps)
    return 400.0 * math.log10(wr / (1.0 - wr))


def _play_single_game(task: tuple[Any, ...]) -> dict[str, Any]:
    pair_idx, variant, seed, db_seat, model_path, belief_path, heuristic, level, simulations, c_puct, world_cap, gpu_id = task
    if gpu_id is not None and gpu_id >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    for _p in (str(_BRIDGE_ROOT), str(_REPO_ROOT)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import dinoboard_engine as eng
    from bridge import arnak_ai_adapter

    providers = ["cuda", "cpu"] if (model_path and gpu_id is not None and gpu_id >= 0) else []
    lb = 16 if (providers and int(simulations) >= 32) else 1
    gs = eng.GameSession(variant, int(seed), model_path, False, belief_path, providers)
    ai_moves = ai_fallbacks = ply = 0
    while not gs.is_terminal and ply < 600:
        cur = int(gs.current_player)
        if cur == db_seat:
            legal = gs.get_legal_actions()
            if len(legal) == 1:
                aid = int(legal[0])
            elif model_path:
                aid = int(gs.get_ai_action(
                    simulations=max(1, int(simulations)),
                    temperature=0.0,
                    c_puct=float(c_puct),
                    world_cap=int(world_cap),
                    opponent_selection="puct",
                    fpu_reduction=0.2,
                    leaf_batch_size=lb,
                )["action"])
            else:
                aid = int(gs.get_heuristic_action(heuristic or "rule_v1", 0.0)["action"])
        else:
            res = arnak_ai_adapter.decide_from_session(gs, cur, level=int(level), seed=int(seed) * 1009 + ply)
            aid = int(res["action_id"])
            ai_moves += 1
            if res.get("fallback_used"):
                ai_fallbacks += 1
        gs.apply_action(aid)
        ply += 1

    players = gs.get_state_dict()["players"]
    db_vp = float(players[db_seat]["total_vp"])
    ai_vp = float(players[1 - db_seat]["total_vp"])
    winner = int(gs.winner) if gs.is_terminal else -1
    outcome = 1 if winner == db_seat else (0 if winner < 0 else -1)
    return {
        "pair_idx": pair_idx, "variant": variant, "seed": seed, "db_seat": db_seat,
        "outcome": outcome, "db_vp": db_vp, "ai_vp": ai_vp,
        "ai_moves": ai_moves, "ai_fallbacks": ai_fallbacks, "plies": ply,
    }


def _aggregate_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "games": 0, "wins": 0, "draws": 0, "losses": 0, "win_rate": 0.0,
            "dinoboard_mean_vp": 0.0, "arnak_ai_mean_vp": 0.0,
            "vp_diff_mean": 0.0, "vp_diff_se": 0.0, "elo_diff": 0.0, "fallback_rate": 0.0,
        }
    wins = sum(1 for r in rows if r["outcome"] > 0)
    draws = sum(1 for r in rows if r["outcome"] == 0)
    losses = sum(1 for r in rows if r["outcome"] < 0)
    win_rate = (wins + 0.5 * draws) / n
    db_mean_vp = sum(r["db_vp"] for r in rows) / n
    ai_mean_vp = sum(r["ai_vp"] for r in rows) / n

    by_pair: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_pair[int(r["pair_idx"])].append(r)
    pair_diffs = [sum(g["db_vp"] - g["ai_vp"] for g in grp) / len(grp) for grp in by_pair.values()]
    vp_diff_se = 0.0
    if len(pair_diffs) >= 2:
        mean_p = sum(pair_diffs) / len(pair_diffs)
        var_p = sum((d - mean_p) ** 2 for d in pair_diffs) / (len(pair_diffs) - 1)
        vp_diff_se = math.sqrt(var_p / len(pair_diffs))

    ai_moves = sum(int(r["ai_moves"]) for r in rows)
    ai_fallbacks = sum(int(r["ai_fallbacks"]) for r in rows)
    return {
        "games": n, "wins": wins, "draws": draws, "losses": losses, "win_rate": win_rate,
        "dinoboard_mean_vp": db_mean_vp, "arnak_ai_mean_vp": ai_mean_vp,
        "vp_diff_mean": db_mean_vp - ai_mean_vp, "vp_diff_se": vp_diff_se,
        "elo_diff": _compute_elo(win_rate, n),
        "fallback_rate": (ai_fallbacks / ai_moves) if ai_moves > 0 else 0.0,
    }


def run_arnak_ai_benchmark(
    *,
    model_path: str = "",
    belief_path: str = "",
    heuristic: str = "",
    level: int = 0,
    games: int = 40,
    simulations: int = 400,
    c_puct: float = 1.4,
    world_cap: int = 64,
    temple: str = "both",
    seed_base: int = 10000,
    workers: int = 1,
) -> dict[str, Any]:
    """Run paired seat-swapped Arnak games: DinoBoard vs Arnak-AI."""
    if games < 2 or games % 2 != 0:
        raise ValueError(f"games must be an even integer >= 2, got {games}")
    temple_norm = str(temple or "both").strip().lower()
    if temple_norm not in ("both", "bird", "snake"):
        raise ValueError(f"temple must be 'both', 'bird', or 'snake', got {temple!r}")

    resolved_model = _resolve_path(model_path) if model_path else ""
    resolved_belief = _resolve_path(belief_path) if belief_path else ""
    h_name = heuristic or ("rule_v1" if not resolved_model else "")

    num_gpus = 0
    if resolved_model and int(workers) > 1:
        try:
            import torch
            if torch.cuda.is_available():
                num_gpus = int(torch.cuda.device_count())
        except Exception:
            num_gpus = 0

    tasks: list[tuple[Any, ...]] = []
    for pair_idx in range(games // 2):
        variant = ("arnak_bird" if (pair_idx % 2 == 0) else "arnak_snake") if temple_norm == "both" else f"arnak_{temple_norm}"
        seed = int(seed_base) + pair_idx
        for db_seat in (0, 1):
            t_idx = len(tasks)
            gpu_id = (t_idx % num_gpus) if num_gpus > 0 else -1
            tasks.append((
                pair_idx, variant, seed, db_seat, resolved_model, resolved_belief,
                h_name, int(level), int(simulations), float(c_puct), int(world_cap), gpu_id,
            ))

    t0 = time.monotonic()
    if int(workers) > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(int(workers), len(tasks)), mp_context=ctx) as ex:
            rows = list(ex.map(_play_single_game, tasks))
    else:
        rows = [_play_single_game(t) for t in tasks]
    elapsed = time.monotonic() - t0

    return {
        **_aggregate_results(rows),
        "by_temple": {t: _aggregate_results([r for r in rows if r["variant"] == f"arnak_{t}"]) for t in ("bird", "snake")},
        "level": int(level),
        "simulations": int(simulations),
        "temple": temple_norm,
        "elapsed_s": round(elapsed, 2),
    }


def format_benchmark_table(res: dict[str, Any], opponent_label: str) -> str:
    header = (
        f"{'Split':<10} {'Games':>5} {'W/D/L':>11} {'WinRate':>8} "
        f"{'DB_VP':>7} {'AI_VP':>7} {'VP_Diff':>13} {'Elo':>7} {'Fallback':>9}"
    )
    sep = "-" * len(header)
    lines = [f"DinoBoard vs {opponent_label} (elapsed={res.get('elapsed_s', 0.0):.1f}s)", sep, header, sep]
    splits: list[tuple[str, dict[str, Any]]] = [("overall", res)]
    for t in ("bird", "snake"):
        sub = (res.get("by_temple") or {}).get(t) or {}
        if sub.get("games", 0) > 0:
            splits.append((t, sub))
    for name, s in splits:
        wdl = f"{s['wins']}/{s['draws']}/{s['losses']}"
        diff_s = f"{s['vp_diff_mean']:+.2f}±{s['vp_diff_se']:.2f}"
        lines.append(
            f"{name:<10} {s['games']:>5d} {wdl:>11} {s['win_rate']:>7.1%} "
            f"{s['dinoboard_mean_vp']:>7.1f} {s['arnak_ai_mean_vp']:>7.1f} "
            f"{diff_s:>13} {s['elo_diff']:>+7.0f} {s['fallback_rate']:>8.2%}"
        )
    lines.append(sep)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark DinoBoard vs Arnak-AI")
    ap.add_argument("--model", default="", help="DinoBoard ONNX model path")
    ap.add_argument("--belief", default="", help="DinoBoard belief ONNX model path")
    ap.add_argument("--heuristic", default="", help="DinoBoard heuristic selector (e.g. rule_v1)")
    ap.add_argument("--level", type=int, default=0, help="Arnak-AI level (0/1/2)")
    ap.add_argument("--games", type=int, default=40, help="Even number of paired games")
    ap.add_argument("--simulations", type=int, default=400, help="MCTS simulations per move")
    ap.add_argument("--c-puct", type=float, default=1.4, help="PUCT exploration constant")
    ap.add_argument("--world-cap", type=int, default=64, help="IS-MCTS world cap")
    ap.add_argument("--temple", default="both", choices=("both", "bird", "snake"))
    ap.add_argument("--seed-base", type=int, default=10000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--json", action="store_true", help="Print JSON result")
    args = ap.parse_args()

    res = run_arnak_ai_benchmark(
        model_path=args.model, belief_path=args.belief, heuristic=args.heuristic,
        level=args.level, games=args.games, simulations=args.simulations,
        c_puct=args.c_puct, world_cap=args.world_cap, temple=args.temple,
        seed_base=args.seed_base, workers=args.workers,
    )
    print(json.dumps(res, indent=2) if args.json else format_benchmark_table(res, f"arnak_ai_l{args.level}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
