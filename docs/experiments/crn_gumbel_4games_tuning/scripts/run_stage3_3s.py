#!/usr/bin/env python3
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/administrator/DinoBoard-service")
sys.path.insert(0, "/home/administrator/DinoBoard/scripts")

from arena_utils import atomic_write_json, paired_score_stats, run_arena_tasks


def elo_from_score(s: float) -> float:
    s = min(max(s, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(s / (1.0 - s))


def puct(mp, sims, cp, wc, lb):
    return {
        "model_path": mp, "algorithm": "puct", "simulations": sims,
        "c_puct": cp, "world_cap": wc, "leaf_batch_size": lb, "temperature": 0.0,
    }


def gumbel(mp, sims, m, cs, wc, lb, cv=50.0, rs=False):
    return {
        "model_path": mp, "algorithm": "gumbel", "simulations": sims,
        "gumbel_num_considered": m, "gumbel_c_visit": cv, "gumbel_c_scale": cs,
        "gumbel_rescale_values": rs, "world_cap": wc, "leaf_batch_size": lb,
        "temperature": 0.0,
    }


def run_chunked_match(out_path: Path, state: dict, match_id: str, game: str,
                      name_a: str, seat_a: dict, name_b: str, seat_b: dict,
                      games: int, max_plies: int, seed_base: int,
                      chunk_games: int = 32, threads: int = 32):
    scores_a = list(state["matches"].get(match_id, {}).get("scores_a", []))
    elapsed_prev = float(state["matches"].get(match_id, {}).get("elapsed_s", 0.0))
    t_match = time.time()
    while len(scores_a) < games:
        done_pairs = len(scores_a) // 2
        rem = games - len(scores_a)
        this_g = min(chunk_games, rem)
        this_pairs = this_g // 2
        tasks, meta = [], []
        for k in range(done_pairs, done_pairs + this_pairs):
            seed = seed_base + k
            tasks.append({"seed": seed, "seat_configs": [seat_a, seat_b]})
            meta.append(0)
            tasks.append({"seed": seed, "seat_configs": [seat_b, seat_a]})
            meta.append(1)
        tc = time.time()
        results = run_arena_tasks(
            game, tasks,
            threads=min(threads, len(tasks)),
            max_plies=max_plies,
            batch_size=1024,
            batch_timeout_us=50,
            inference_threads=2,
            providers=["cuda", "cpu"],
        )
        dc = time.time() - tc
        for a_seat, r in zip(meta, results):
            z = r["terminal_z_values"]
            scores_a.append((z[a_seat] + 1.0) / 2.0 if z else 0.5)
        elapsed_total = elapsed_prev + (time.time() - t_match)
        mean_s, ci95, w, l, d = paired_score_stats(scores_a)
        elo = elo_from_score(mean_s)
        elo_lo = elo_from_score(max(1e-4, mean_s - ci95))
        elo_hi = elo_from_score(min(1.0 - 1e-4, mean_s + ci95))
        rec = {
            "match_id": match_id,
            "game": game,
            "a": name_a, "sims_a": seat_a["simulations"], "seat_a": seat_a,
            "b": name_b, "sims_b": seat_b["simulations"], "seat_b": seat_b,
            "games": len(scores_a), "target_games": games,
            "score_a": round(mean_s, 4), "ci95": round(ci95, 4),
            "elo_a_vs_b": round(elo, 1), "elo_lo": round(elo_lo, 1), "elo_hi": round(elo_hi, 1),
            "W": w, "L": l, "D": d,
            "elapsed_s": round(elapsed_total, 1),
            "scores_a": scores_a,
        }
        state["matches"][match_id] = rec
        atomic_write_json(out_path, state)
        print(
            f"[{time.strftime('%H:%M:%S')}] {match_id:24s} [{len(scores_a):3d}/{games:3d}] | "
            f"{name_a}({seat_a['simulations']}) vs {name_b}({seat_b['simulations']}) | "
            f"{mean_s:.3f} ± {ci95:.3f} (Elo {elo:+6.1f} [{elo_lo:+6.1f},{elo_hi:+6.1f}]) "
            f"W{w}/L{l}/D{d} | chunk {dc/60:.1f}m | total {elapsed_total/60:.1f}m",
            flush=True,
        )


def main():
    out_path = Path("/tmp/gumbel_tune/stage3_3s.json")
    state = json.loads(out_path.read_text()) if out_path.exists() else {"matches": {}}

    mp_s = "games/splendor/model/splendor_tok_2p.onnx"
    mp_c = "games/carcassonne/model/carcassonne_rtok_v2_2p.onnx"

    # Single-table 3.0s calibrated agents (from calibrate_3s.json):
    # Splendor:
    #   PUCT lb=32 verified 3.01s -> 61,600 sims
    #   PUCT lb=16 scaled   3.00s -> 45,600 sims
    #   Gumbel m=16 lb=16 w=0     -> 19,500 sims
    #   Gumbel m=16 lb=16 w=100   -> 19,300 sims
    #   Gumbel m=32 lb=16 w=0     -> 17,000 sims
    # Carcassonne:
    #   PUCT lb=64 verified 3.01s -> 16,650 sims
    #   PUCT lb=32 scaled   3.00s -> 15,450 sims
    #   Gumbel m=8  lb=64 w=100   ->  8,350 sims
    #   Gumbel m=16 lb=32 w=0     ->  8,350 sims

    schedule = [
        # 1. Headline: Splendor 3s Live Gumbel vs 3s PUCT (lb=32)
        ("spl_3s_g_vs_puct", "splendor_tok",
         "g3s_m16_cs0.1_w0",  gumbel(mp_s, 19500, 16, 0.1, 0, 16),
         "puct_3s_lb32_c1.6", puct(mp_s, 61600, 1.6, 0, 32),
         80, 160, 80000, 16),

        # 2. Headline: Carcassonne 3s Live Gumbel vs 3s PUCT (lb=64)
        ("carc_3s_g_vs_puct", "carcassonne_rtok_v2",
         "g3s_m8_cs0.3_w100", gumbel(mp_c, 8350, 8, 0.3, 100, 64),
         "puct_3s_lb64_c1.6", puct(mp_c, 16650, 1.6, 0, 64),
         64, 200, 81000, 16),

        # 3. Splendor 3s PUCT leaf_batch tuning: lb=16 (45.6k) vs lb=32 (61.6k)
        ("spl_3s_puct_lb16_vs_32", "splendor_tok",
         "puct_3s_lb16_c1.6", puct(mp_s, 45600, 1.6, 0, 16),
         "puct_3s_lb32_c1.6", puct(mp_s, 61600, 1.6, 0, 32),
         64, 160, 82000, 16),

        # 4. Splendor 3s PUCT c_puct tuning: c=1.2 vs c=1.6
        ("spl_3s_puct_c1.2_vs_1.6", "splendor_tok",
         "puct_3s_lb32_c1.2", puct(mp_s, 61600, 1.2, 0, 32),
         "puct_3s_lb32_c1.6", puct(mp_s, 61600, 1.6, 0, 32),
         64, 160, 83000, 16),

        # 5. Splendor 3s Gumbel world_cap tuning: w=100 vs w=0
        ("spl_3s_g_w100_vs_w0", "splendor_tok",
         "g3s_m16_cs0.1_w100", gumbel(mp_s, 19300, 16, 0.1, 100, 16),
         "g3s_m16_cs0.1_w0",   gumbel(mp_s, 19500, 16, 0.1, 0, 16),
         80, 160, 84000, 16),

        # 6. Splendor 3s Gumbel wide-m / gentle c_scale tuning: m=32 cs=0.05 vs m=16 cs=0.1
        ("spl_3s_g_m32_vs_m16", "splendor_tok",
         "g3s_m32_cs0.05_w0", gumbel(mp_s, 17000, 32, 0.05, 0, 16),
         "g3s_m16_cs0.1_w0",  gumbel(mp_s, 19500, 16, 0.1, 0, 16),
         80, 160, 85000, 16),

        # 7. Carcassonne 3s Gumbel tuning: m=16 cs=0.1 w=0 vs m=8 cs=0.3 w=100
        ("carc_3s_g_m16_vs_m8", "carcassonne_rtok_v2",
         "g3s_m16_cs0.1_w0",  gumbel(mp_c, 8350, 16, 0.1, 0, 32),
         "g3s_m8_cs0.3_w100", gumbel(mp_c, 8350, 8, 0.3, 100, 64),
         64, 200, 86000, 16),

        # 8. Carcassonne 3s PUCT tuning: lb=32 c=1.2 (15.45k) vs lb=64 c=1.6 (16.65k)
        ("carc_3s_puct_c1.2_vs_1.6", "carcassonne_rtok_v2",
         "puct_3s_lb32_c1.2", puct(mp_c, 15450, 1.2, 0, 32),
         "puct_3s_lb64_c1.6", puct(mp_c, 16650, 1.6, 0, 64),
         48, 200, 87000, 16),
    ]

    for mid, game, na, sa, nb, sb, g, mp_plies, sb_seed, chunk in schedule:
        run_chunked_match(out_path, state, mid, game, na, sa, nb, sb, g, mp_plies, sb_seed, chunk_games=chunk, threads=32)

    print("=== ALL STAGE 3 (3s TARGET) MATCHES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
