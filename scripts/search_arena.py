"""Search-algorithm arena: calibrate per-move budgets and run round-robins.

Agents are named seat configs in a JSON file:

    {"puct_5s":    {"model_path": "m.onnx", "algorithm": "puct", "simulations": 9000,
                    "c_puct": 1.6, "fpu_reduction": 0.2, "leaf_batch_size": 32},
     "gumbel_5s":  {"model_path": "m.onnx", "algorithm": "gumbel", "simulations": 6000,
                    "gumbel_num_considered": 16, "leaf_batch_size": 32},
     "rollout_5s": {"model_path": "m.onnx", "algorithm": "rollout", "rollout_depth": 8,
                    "rollout_rollouts_per_action": 64, "leaf_batch_size": 2048}}

Any run_concurrent_arena_batch seat key is accepted (temperature defaults to 0).

calibrate: plays games one at a time (nothing else on the GPU, as in
deployment) and reports per-move search time, simulations / rollouts and
network evaluations, so each agent's fixed budget can be set to the median
time a real per-move limit allows.

    python scripts/search_arena.py calibrate --agents agents.json --names puct_5s --games 3

match: round-robin over the named agents; every seed is played twice with the
seats swapped. Prints the score matrix and Bradley-Terry Elo (anchor = first
name) with bootstrap 95% intervals, and writes everything to --out.

    python scripts/search_arena.py match --agents agents.json --names a b c \
        --games-per-pair 200 --threads 64 --out results.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from arena_utils import (  # noqa: E402
    atomic_write_json,
    bootstrap_bradley_terry,
    bradley_terry,
    calibrate_agent,
    load_agents,
    paired_score_stats,
    run_arena_tasks,
)

GAME = "splendor_tok"


def run_tasks(tasks, args, threads):
    return run_arena_tasks(
        args.game,
        tasks,
        threads=threads,
        max_plies=args.max_plies,
        batch_size=args.batch_size,
        batch_timeout_us=args.batch_timeout_us,
        max_queue_size=args.max_queue_size,
        inference_threads=args.inference_threads,
        providers=args.providers.split(","),
    )


def calibrate(args):
    try:
        agents = load_agents(args.agents, args.names)
    except KeyError as exc:
        raise SystemExit(str(exc))
    for name, seat in agents.items():
        st = calibrate_agent(
            args.game,
            seat,
            games=args.games,
            seed=args.seed,
            max_plies=args.max_plies,
            batch_size=args.batch_size,
            batch_timeout_us=args.batch_timeout_us,
            max_queue_size=args.max_queue_size,
            inference_threads=args.inference_threads,
            providers=args.providers.split(","),
        )
        print(
            f"{name}: {st['moves']} searched moves in {st['elapsed_s']:.0f}s | search_ms median "
            f"{st['search_ms_median']:.0f} p10 {st['search_ms_p10']:.0f} p90 {st['search_ms_p90']:.0f} | "
            f"sims median {st['sims_median']:.0f} | evals median {st['evals_median']:.0f} "
            f"({st['evals_per_sec']:.0f}/s)",
            flush=True,
        )


def match(args):
    try:
        agents = load_agents(args.agents, args.names)
    except KeyError as exc:
        raise SystemExit(str(exc))
    names = list(agents)
    n = len(names)
    out_path = Path(args.out) if args.out else None

    pair_records: dict[str, list[float]] = {}
    if out_path and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("names") == names and prev.get("games_per_pair") == args.games_per_pair:
                pair_records = dict(prev.get("pair_scores") or {})
        except Exception:
            pair_records = {}

    combos = list(itertools.combinations(enumerate(names), 2))
    t0 = time.time()
    chunk_games = args.chunk_games if args.chunk_games > 0 else args.games_per_pair
    total_games_all = len(combos) * args.games_per_pair
    session_games_done = 0
    for idx, ((ia, a), (ib, b)) in enumerate(combos, 1):
        key = f"{a}__vs__{b}"
        s_list = list(pair_records.get(key, []))
        if len(s_list) % 2 != 0:
            s_list = s_list[: len(s_list) - 1]
        if len(s_list) >= args.games_per_pair:
            s_list = s_list[: args.games_per_pair]
            pair_records[key] = s_list
            print(
                f"[{idx}/{len(combos)}] {a} vs {b}: (cached {len(s_list)}g) "
                f"score {sum(s_list) / len(s_list):.3f}",
                flush=True,
            )
            continue
        tp = time.time()
        while len(s_list) < args.games_per_pair:
            done_pairs = len(s_list) // 2
            rem_games = args.games_per_pair - len(s_list)
            this_games = min(chunk_games, rem_games)
            this_pairs = this_games // 2
            tasks, meta = [], []
            for g in range(done_pairs, done_pairs + this_pairs):
                seed = args.seed + g
                tasks.append({"seed": seed, "seat_configs": [agents[a], agents[b]]})
                meta.append(0)
                tasks.append({"seed": seed, "seat_configs": [agents[b], agents[a]]})
                meta.append(1)
            tc = time.time()
            results = run_tasks(tasks, args, min(args.threads, len(tasks)))
            dc = time.time() - tc
            for a_seat, r in zip(meta, results):
                z = r["terminal_z_values"]
                s_a = (z[a_seat] + 1.0) / 2.0 if z else 0.5
                s_list.append(s_a)
            pair_records[key] = s_list
            session_games_done += this_games

            mean_s, ci95, w, l, d = paired_score_stats(s_list)
            total_done_all = sum(
                len(pair_records.get(f"{ca}__vs__{cb}", []))
                for (_, ca), (_, cb) in combos
            )
            sec_per_game = (time.time() - t0) / max(1, session_games_done)
            eta_min = sec_per_game * (total_games_all - total_done_all) / 60.0
            ts = time.strftime("%F %T")
            print(
                f"{ts} [{idx}/{len(combos)}] {a} vs {b} [{len(s_list)}/{args.games_per_pair}]: "
                f"score {mean_s:.3f} ± {ci95:.3f} (W{w} L{l} D{d}) | "
                f"chunk {dc / 60:.1f}m | pair {(time.time() - tp) / 60:.1f}m | "
                f"total {total_done_all}/{total_games_all} ETA {eta_min / 60:.1f}h",
                flush=True,
            )
            if out_path:
                atomic_write_json(out_path, {
                    "names": names, "agents": agents, "games_per_pair": args.games_per_pair,
                    "pair_scores": pair_records, "partial": True,
                    "games_done": total_done_all, "games_total": total_games_all,
                    "eta_minutes": round(eta_min, 1),
                    "seconds": time.time() - t0,
                })

    elapsed = time.time() - t0
    pairs = []
    score = np.zeros((n, n))
    count = np.zeros((n, n))
    for (ia, a), (ib, b) in combos:
        key = f"{a}__vs__{b}"
        for s_a in pair_records[key]:
            pairs.append((ia, ib, s_a))
            score[ia, ib] += s_a
            score[ib, ia] += 1.0 - s_a
            count[ia, ib] += 1
            count[ib, ia] += 1
    elo, lo, hi = bootstrap_bradley_terry(
        names, pairs, seed=args.seed, n_boot=args.bootstrap, iters=500
    )

    width = max(len(nm) for nm in names)
    print(f"{len(pairs)} games in {elapsed:.0f}s", flush=True)
    print(" " * (width + 2) + "  ".join(f"{nm[:8]:>8}" for nm in names), flush=True)
    for i, nm in enumerate(names):
        cells = [
            f"{score[i, j] / count[i, j]:8.3f}" if count[i, j] else " " * 8
            for j in range(len(names))
        ]
        print(f"{nm:<{width}}  " + "  ".join(cells), flush=True)
    for i in np.argsort(-elo):
        print(f"  {names[i]:<{width}}  Elo {elo[i]:+7.1f}  [{lo[i]:+7.1f}, {hi[i]:+7.1f}]", flush=True)
    if out_path:
        atomic_write_json(out_path, {
            "names": names, "agents": agents, "games_per_pair": args.games_per_pair,
            "score": score.tolist(), "count": count.tolist(),
            "elo": elo.tolist(), "elo_lo": lo.tolist(), "elo_hi": hi.tolist(),
            "pair_scores": pair_records, "partial": False,
            "seconds": elapsed,
        })


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["calibrate", "match"])
    p.add_argument("--agents", required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--game", default=GAME)
    p.add_argument("--games", type=int, default=3, help="calibrate: games per agent")
    p.add_argument("--games-per-pair", type=int, default=200, help="match: games per pair (even)")
    p.add_argument("--chunk-games", type=int, default=100, help="match: flush/checkpoint every N games (even, 0=all at once)")
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--seed", type=int, default=777000)
    p.add_argument("--max-plies", type=int, default=160)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--providers", default="cuda,cpu")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--batch-timeout-us", type=int, default=50)
    p.add_argument("--max-queue-size", type=int, default=1 << 17)
    p.add_argument("--inference-threads", type=int, default=2)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    if args.mode == "match" and args.games_per_pair % 2:
        raise SystemExit("--games-per-pair must be even (seats are swapped per seed)")
    if args.mode == "match" and args.chunk_games > 0 and args.chunk_games % 2:
        raise SystemExit("--chunk-games must be even (seats are swapped per seed)")
    calibrate(args) if args.mode == "calibrate" else match(args)


if __name__ == "__main__":
    sys.exit(main())
