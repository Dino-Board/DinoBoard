#!/usr/bin/env python3
import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict

os.chdir("/home/administrator/DinoBoard")
sys.path.insert(0, "/home/administrator/DinoBoard")
import dinoboard_engine as eng


def percentile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_records(records, time_limit_label="3s"):
    n = len(records)
    if n == 0:
        return {}
    elapsed = sorted(r["elapsed_ms"] for r in records)
    nodes = [r["nodes_searched"] for r in records]
    leaves = [r["leaves_evaluated"] for r in records]
    completed = sum(1 for r in records if r["completed"])
    eligible = sum(1 for r in records if r["eligible"])
    tot_leaves = sum(leaves)
    tot_ms = sum(elapsed)
    m_leaves_s = (tot_leaves / (tot_ms * 1000.0)) if tot_ms > 0 else 0.0
    return {
        "n_positions": n,
        "eligible_cnt": eligible,
        "avg_legal_actions": sum(r["legal_actions"] for r in records) / n,
        "avg_meeples_rem_sum": sum(r["meeples_rem_sum"] for r in records) / n,
        "bag_distinct_avg": sum(r["bag_distinct"] for r in records) / n,
        f"completed_{time_limit_label}_pct": 100.0 * completed / n,
        "completed_cnt": completed,
        "p50_ms": percentile(elapsed, 0.50),
        "p90_ms": percentile(elapsed, 0.90),
        "max_ms": elapsed[-1],
        "mean_ms": sum(elapsed) / n,
        "avg_nodes": sum(nodes) / n,
        "avg_leaves": sum(leaves) / n,
        "M_leaves_per_sec": m_leaves_s,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-games", type=int, default=30)
    parser.add_argument("--subset-games", type=int, default=10)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--seed-base", type=int, default=20260401)
    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/administrator/DinoBoard-service/games/carcassonne/model/carcassonne_rtok_v2_2p.onnx",
    )
    parser.add_argument("--json-out", type=str, default="/tmp/bench_carc_endgame.json")
    args = parser.parse_args()

    print(f"Loaded dinoboard_engine from: {eng.__file__}", flush=True)
    assert "/home/administrator/DinoBoard/dinoboard_engine" in eng.__file__, (
        f"Unexpected engine binary: {eng.__file__}"
    )

    main_3s = defaultdict(list)       # key: (total_tiles_left, dc, stage) -> list of records
    sub_3s_bin = defaultdict(list)    # first subset_games, dc <= 3, tie_as_draw=False
    sub_3s_tern = defaultdict(list)   # first subset_games, dc <= 3, tie_as_draw=True
    sub_10s = defaultdict(list)       # first subset_games, dc in (4, 5), time_limit_ms=10000.0
    sub_3s_for10 = defaultdict(list)  # first subset_games, dc in (4, 5), time_limit_ms=3000.0

    t_start = time.time()
    game_summaries = []

    for g in range(args.num_games):
        g_t0 = time.time()
        seed = args.seed_base + g * 9973
        sess = eng.GameSession(
            "carcassonne_rtok_v2",
            seed=seed,
            model_path=args.model_path,
            providers=["cuda", "cpu"],
        )

        ply = 0
        while not sess.is_terminal:
            d = sess.get_state_dict()
            dc = int(d["deck_count"])
            st = int(d["stage"])

            if dc in (5, 4, 3, 2, 1, 0) and st in (0, 1):
                legal_cnt = len(sess.get_legal_actions())
                meeples_rem = d["meeples_remaining"]
                meeples_sum = int(sum(meeples_rem))
                rem_counts = d["remaining_tile_counts"]
                bag_distinct = int(sum(1 for c in rem_counts if c > 0))

                if g < args.subset_games and dc <= 3:
                    if g % 2 == 1:
                        res_tern = sess.solve_endgame(
                            max_bag_tiles=6, time_limit_ms=3000.0, tie_as_draw=True
                        )
                        res3 = sess.solve_endgame(
                            max_bag_tiles=6, time_limit_ms=3000.0, tie_as_draw=False
                        )
                    else:
                        res3 = sess.solve_endgame(
                            max_bag_tiles=6, time_limit_ms=3000.0, tie_as_draw=False
                        )
                        res_tern = sess.solve_endgame(
                            max_bag_tiles=6, time_limit_ms=3000.0, tie_as_draw=True
                        )
                else:
                    res_tern = None
                    res3 = sess.solve_endgame(
                        max_bag_tiles=6, time_limit_ms=3000.0, tie_as_draw=False
                    )

                ttl = int(res3.get("total_tiles_left", dc + (1 if st == 0 else 0)))
                key = (ttl, dc, st)
                base_meta = {
                    "game_idx": g,
                    "seed": seed,
                    "total_tiles_left": ttl,
                    "deck_count": dc,
                    "stage": st,
                    "legal_actions": legal_cnt,
                    "meeples_rem_sum": meeples_sum,
                    "meeples_rem": list(meeples_rem),
                    "bag_distinct": bag_distinct,
                    "scores": list(d["scores"]),
                }
                rec3 = {
                    **base_meta,
                    "eligible": bool(res3["eligible"]),
                    "completed": bool(res3["completed"]),
                    "timed_out": bool(res3["timed_out"]),
                    "elapsed_ms": float(res3["elapsed_ms"]),
                    "nodes_searched": int(res3["nodes_searched"]),
                    "leaves_evaluated": int(res3["leaves_evaluated"]),
                    "best_win_rate": float(res3.get("best_win_rate", 0.0)),
                    "best_value": float(res3.get("best_value", 0.0)),
                }
                main_3s[key].append(rec3)

                if res_tern is not None:
                    sub_3s_bin[key].append(rec3)
                    rec_tern = {
                        **base_meta,
                        "eligible": bool(res_tern["eligible"]),
                        "completed": bool(res_tern["completed"]),
                        "timed_out": bool(res_tern["timed_out"]),
                        "elapsed_ms": float(res_tern["elapsed_ms"]),
                        "nodes_searched": int(res_tern["nodes_searched"]),
                        "leaves_evaluated": int(res_tern["leaves_evaluated"]),
                        "best_win_rate": float(res_tern.get("best_win_rate", 0.0)),
                        "best_value": float(res_tern.get("best_value", 0.0)),
                    }
                    sub_3s_tern[key].append(rec_tern)

                if g < args.subset_games and dc in (4, 5):
                    sub_3s_for10[key].append(rec3)
                    res10 = sess.solve_endgame(
                        max_bag_tiles=6, time_limit_ms=10000.0, tie_as_draw=False
                    )
                    rec10 = {
                        **base_meta,
                        "eligible": bool(res10["eligible"]),
                        "completed": bool(res10["completed"]),
                        "timed_out": bool(res10["timed_out"]),
                        "elapsed_ms": float(res10["elapsed_ms"]),
                        "nodes_searched": int(res10["nodes_searched"]),
                        "leaves_evaluated": int(res10["leaves_evaluated"]),
                        "best_win_rate": float(res10.get("best_win_rate", 0.0)),
                        "best_value": float(res10.get("best_value", 0.0)),
                    }
                    sub_10s[key].append(rec10)

            temp = 0.15 if ply < 12 else 0.0
            sess.apply_ai_action(simulations=args.simulations, temperature=temp)
            ply += 1

        fin = sess.get_state_dict()
        g_dt = time.time() - g_t0
        game_summaries.append({
            "game_idx": g,
            "seed": seed,
            "plies": ply,
            "final_scores": list(fin["scores"]),
            "winner": int(fin["winner"]),
            "elapsed_s": g_dt,
        })
        print(
            f"[Game {g+1:02d}/{args.num_games}] seed={seed} plies={ply} "
            f"scores={fin['scores']} dt={g_dt:.1f}s total={time.time()-t_start:.1f}s",
            flush=True,
        )

    # Sort keys: descending deck_count (5 -> 0), stage 0 then stage 1
    def sort_key(k):
        ttl, dc, st = k
        return (-dc, st)

    sorted_keys = sorted(main_3s.keys(), key=sort_key)

    summary_main = {}
    print("\n=== MAIN TABLE: 30 Games, time_limit_ms=3000.0, tie_as_draw=False, max_bag_tiles=6 ===")
    header = (
        f"{'ttl':>3} | {'dc':>2} | {'st':>2} | {'n':>3} | {'legal':>5} | {'meep':>4} | "
        f"{'bag_d':>5} | {'done3s%':>7} | {'p50_ms':>8} | {'p90_ms':>8} | {'max_ms':>8} | "
        f"{'avg_nodes':>10} | {'avg_leaves':>10} | {'M_leaf/s':>8}"
    )
    print(header)
    print("-" * len(header))
    for k in sorted_keys:
        ttl, dc, st = k
        s = summarize_records(main_3s[k], "3s")
        summary_main[f"ttl{ttl}_dc{dc}_st{st}"] = {"ttl": ttl, "dc": dc, "stage": st, **s}
        print(
            f"{ttl:3d} | {dc:2d} | {st:2d} | {s['n_positions']:3d} | "
            f"{s['avg_legal_actions']:5.1f} | {s['avg_meeples_rem_sum']:4.2f} | "
            f"{s['bag_distinct_avg']:5.2f} | {s['completed_3s_pct']:6.1f}% | "
            f"{s['p50_ms']:8.2f} | {s['p90_ms']:8.2f} | {s['max_ms']:8.2f} | "
            f"{s['avg_nodes']:10.0f} | {s['avg_leaves']:10.0f} | {s['M_leaves_per_sec']:8.3f}"
        )

    summary_10s = {}
    print(f"\n=== 10s EXTENDED BUDGET ({args.subset_games} Games, dc in {{4,5}}, tie_as_draw=False) ===")
    header10 = (
        f"{'ttl':>3} | {'dc':>2} | {'st':>2} | {'n':>2} | {'done3s%':>7} | {'done10s%':>8} | "
        f"{'p50_10s':>8} | {'p90_10s':>8} | {'max_10s':>8} | {'avg_nodes':>10} | {'avg_leaves':>10} | {'M_leaf/s':>8}"
    )
    print(header10)
    print("-" * len(header10))
    for k in sorted(sub_10s.keys(), key=sort_key):
        ttl, dc, st = k
        s3 = summarize_records(sub_3s_for10[k], "3s")
        s10 = summarize_records(sub_10s[k], "10s")
        summary_10s[f"ttl{ttl}_dc{dc}_st{st}"] = {
            "ttl": ttl, "dc": dc, "stage": st,
            "s3_subset": s3,
            "s10_subset": s10,
        }
        print(
            f"{ttl:3d} | {dc:2d} | {st:2d} | {s10['n_positions']:2d} | "
            f"{s3['completed_3s_pct']:6.1f}% | {s10['completed_10s_pct']:7.1f}% | "
            f"{s10['p50_ms']:8.2f} | {s10['p90_ms']:8.2f} | {s10['max_ms']:8.2f} | "
            f"{s10['avg_nodes']:10.0f} | {s10['avg_leaves']:10.0f} | {s10['M_leaves_per_sec']:8.3f}"
        )

    summary_tie = {}
    print(f"\n=== BINARY vs TERNARY PRUNING ({args.subset_games} Games, dc <= 3, time_limit_ms=3000.0) ===")
    header_t = (
        f"{'ttl':>3} | {'dc':>2} | {'st':>2} | {'n':>2} | "
        f"{'bin_p50':>8} | {'ter_p50':>8} | {'bin_p90':>8} | {'ter_p90':>8} | "
        f"{'bin_nodes':>10} | {'ter_nodes':>10} | {'node_rat':>8} | {'ms_rat':>7}"
    )
    print(header_t)
    print("-" * len(header_t))
    for k in sorted(sub_3s_bin.keys(), key=sort_key):
        ttl, dc, st = k
        sb = summarize_records(sub_3s_bin[k], "3s")
        st_rec = summarize_records(sub_3s_tern[k], "3s")
        node_ratio = (st_rec["avg_nodes"] / sb["avg_nodes"]) if sb["avg_nodes"] > 0 else 1.0
        ms_ratio = (st_rec["mean_ms"] / sb["mean_ms"]) if sb["mean_ms"] > 0 else 1.0
        summary_tie[f"ttl{ttl}_dc{dc}_st{st}"] = {
            "ttl": ttl, "dc": dc, "stage": st,
            "binary_tie_false": sb,
            "ternary_tie_true": st_rec,
            "ternary_over_binary_nodes": node_ratio,
            "ternary_over_binary_mean_ms": ms_ratio,
        }
        print(
            f"{ttl:3d} | {dc:2d} | {st:2d} | {sb['n_positions']:2d} | "
            f"{sb['p50_ms']:8.2f} | {st_rec['p50_ms']:8.2f} | "
            f"{sb['p90_ms']:8.2f} | {st_rec['p90_ms']:8.2f} | "
            f"{sb['avg_nodes']:10.0f} | {st_rec['avg_nodes']:10.0f} | "
            f"{node_ratio:7.2f}x | {ms_ratio:6.2f}x"
        )

    out_payload = {
        "config": vars(args),
        "engine_file": eng.__file__,
        "total_wall_sec": time.time() - t_start,
        "games": game_summaries,
        "summary_main_30g_3s": summary_main,
        "summary_10g_10s_dc45": summary_10s,
        "summary_10g_binary_vs_ternary_dc03": summary_tie,
        "raw_records_main_3s": {f"ttl{k[0]}_dc{k[1]}_st{k[2]}": v for k, v in main_3s.items()},
        "raw_records_10s": {f"ttl{k[0]}_dc{k[1]}_st{k[2]}": v for k, v in sub_10s.items()},
        "raw_records_ternary": {f"ttl{k[0]}_dc{k[1]}_st{k[2]}": v for k, v in sub_3s_tern.items()},
    }
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved raw JSON results to {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
