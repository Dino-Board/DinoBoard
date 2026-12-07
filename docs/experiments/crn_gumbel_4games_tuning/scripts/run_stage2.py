#!/usr/bin/env python3
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/administrator/DinoBoard-service")
sys.path.insert(0, "/home/administrator/DinoBoard/scripts")

from arena_utils import atomic_write_json, calibrate_agent, paired_score_stats, run_arena_tasks


def elo_from_score(s: float) -> float:
    s = min(max(s, 1e-4), 1.0 - 1e-4)
    return 400.0 * math.log10(s / (1.0 - s))


def run_match(game: str, name_a: str, seat_a: dict, name_b: str, seat_b: dict,
              games: int, max_plies: int, seed_base: int = 70000, threads: int = 32) -> dict:
    n_pairs = games // 2
    tasks, meta = [], []
    for k in range(n_pairs):
        seed = seed_base + k
        tasks.append({"seed": seed, "seat_configs": [seat_a, seat_b]})
        meta.append(0)
        tasks.append({"seed": seed, "seat_configs": [seat_b, seat_a]})
        meta.append(1)
    t0 = time.time()
    results = run_arena_tasks(
        game, tasks,
        threads=min(threads, len(tasks)),
        max_plies=max_plies,
        batch_size=512,
        batch_timeout_us=50,
        inference_threads=2,
        providers=["cuda", "cpu"],
    )
    dt = time.time() - t0
    scores_a = []
    for a_seat, r in zip(meta, results):
        z = r["terminal_z_values"]
        scores_a.append((z[a_seat] + 1.0) / 2.0 if z else 0.5)
    mean_s, ci95, w, l, d = paired_score_stats(scores_a)
    elo = elo_from_score(mean_s)
    elo_lo = elo_from_score(max(1e-4, mean_s - ci95))
    elo_hi = elo_from_score(min(1.0 - 1e-4, mean_s + ci95))
    rec = {
        "type": "match",
        "game": game,
        "a": name_a,
        "b": name_b,
        "sims": seat_a.get("simulations"),
        "games": len(scores_a),
        "score_a": round(mean_s, 4),
        "ci95": round(ci95, 4),
        "elo_a_vs_b": round(elo, 1),
        "elo_lo": round(elo_lo, 1),
        "elo_hi": round(elo_hi, 1),
        "W": w, "L": l, "D": d,
        "elapsed_s": round(dt, 1),
        "g_per_s": round(len(scores_a) / max(dt, 1e-6), 2),
    }
    print(
        f"[{time.strftime('%H:%M:%S')}] {game:20s} @{rec['sims']} | {name_a:22s} vs {name_b:16s} | "
        f"{mean_s:.3f} ± {ci95:.3f} (Elo {elo:+6.1f} [{elo_lo:+6.1f},{elo_hi:+6.1f}]) "
        f"W{w}/L{l}/D{d} | {dt:5.1f}s ({rec['g_per_s']:.2f} g/s)",
        flush=True,
    )
    return rec


def run_cal(game: str, name: str, seat: dict, max_plies: int, games: int = 3) -> dict:
    st = calibrate_agent(
        game, seat, games=games, seed=777000, max_plies=max_plies,
        batch_size=512, batch_timeout_us=50, inference_threads=2, providers=["cuda", "cpu"],
    )
    sims_per_sec = st["sims_median"] / max(1e-9, st["search_ms_median"]) * 1000.0
    rec = {
        "type": "calibrate",
        "game": game,
        "name": name,
        "sims": seat.get("simulations"),
        "moves": st["moves"],
        "search_ms_median": round(st["search_ms_median"], 1),
        "search_ms_p90": round(st["search_ms_p90"], 1),
        "sims_median": round(st["sims_median"], 1),
        "sims_per_sec": round(sims_per_sec, 1),
        "evals_per_sec": round(st["evals_per_sec"], 1),
    }
    print(
        f"[{time.strftime('%H:%M:%S')}] CALIBRATE {game:20s} | {name:22s} | "
        f"med {rec['search_ms_median']:.0f}ms (p90 {rec['search_ms_p90']:.0f}ms) | "
        f"sims/s={rec['sims_per_sec']:.0f} evals/s={rec['evals_per_sec']:.0f}",
        flush=True,
    )
    return rec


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


def main():
    suite = sys.argv[1]
    out_path = Path(f"/tmp/gumbel_tune/{suite}.json")
    all_recs = []

    def add(rec):
        all_recs.append(rec)
        atomic_write_json(out_path, {"suite": suite, "results": all_recs})

    if suite == "stage2a":
        # Splendor Stage 2 @ 2000 sims, 200 paired games/pair
        print("=== Stage 2A: Splendor (2000 sims, 200g/pair) ===", flush=True)
        mp = "games/splendor/model/splendor_tok_2p.onnx"
        base = puct(mp, 2000, 1.6, 0, 16)
        add(run_match("splendor_tok", "g_m16_cs0.1_w0_rs1", gumbel(mp, 2000, 16, 0.1, 0, 16, rs=True), "puct_c1.6_w0", base, games=200, max_plies=160, seed_base=70000))
        add(run_match("splendor_tok", "g_m8_cs0.1_w0_rs1",  gumbel(mp, 2000, 8,  0.1, 0, 16, rs=True), "puct_c1.6_w0", base, games=200, max_plies=160, seed_base=70200))
        add(run_match("splendor_tok", "g_m16_cs0.1_w0",     gumbel(mp, 2000, 16, 0.1, 0, 16, rs=False), "puct_c1.6_w0", base, games=200, max_plies=160, seed_base=70400))
        # Also verify new_step16200 vs old_dec05 under Gumbel @ 800 sims (200 games)
        add(run_match(
            "splendor_tok",
            "new_step16200_g", gumbel(mp, 800, 16, 0.1, 0, 16, rs=True),
            "old_dec05_g",     gumbel("games/splendor/model/splendor_tok_2p.onnx.bak-20261206", 800, 16, 0.1, 0, 16, rs=True),
            games=200, max_plies=160, seed_base=70600,
        ))
        add(run_cal("splendor_tok", "puct_c1.6_w0", base, max_plies=160, games=3))
        add(run_cal("splendor_tok", "g_m16_cs0.1_w0_rs1", gumbel(mp, 2000, 16, 0.1, 0, 16, rs=True), max_plies=160, games=3))
        add(run_cal("splendor_tok", "g_m8_cs0.1_w0_rs1", gumbel(mp, 2000, 8, 0.1, 0, 16, rs=True), max_plies=160, games=3))

        # Harmonies Stage 2 @ 1200 sims, 160 paired games/pair
        print("=== Stage 2A: Harmonies (1200 sims, 160g/pair) ===", flush=True)
        mp = "games/harmonies/model/harmonies_tok_2p.onnx"
        base = puct(mp, 1200, 1.4, 150, 16)
        add(run_match("harmonies_tok", "g_m8_cs0.3_w0",     gumbel(mp, 1200, 8,  0.3, 0, 16, rs=False), "puct_c1.4_w150", base, games=160, max_plies=300, seed_base=71000))
        add(run_match("harmonies_tok", "g_m8_cs0.3_w0_rs1", gumbel(mp, 1200, 8,  0.3, 0, 16, rs=True),  "puct_c1.4_w150", base, games=160, max_plies=300, seed_base=71200))
        add(run_match("harmonies_tok", "g_m16_cs0.3_w0",    gumbel(mp, 1200, 16, 0.3, 0, 16, rs=False), "puct_c1.4_w150", base, games=160, max_plies=300, seed_base=71400))
        add(run_cal("harmonies_tok", "puct_c1.4_w150", base, max_plies=300, games=2))
        add(run_cal("harmonies_tok", "g_m8_cs0.3_w0", gumbel(mp, 1200, 8, 0.3, 0, 16, rs=False), max_plies=300, games=2))

    elif suite == "stage2b":
        # Carcassonne Stage 2 @ 1200 sims, 160 paired games/pair
        print("=== Stage 2B: Carcassonne (1200 sims, 160g/pair) ===", flush=True)
        mp = "games/carcassonne/model/carcassonne_rtok_v2_2p.onnx"
        base = puct(mp, 1200, 1.6, 0, 32)
        add(run_match("carcassonne_rtok_v2", "g_m16_cs0.1_w0",  gumbel(mp, 1200, 16, 0.1, 0, 32, rs=False),   "puct_c1.6_w0", base, games=160, max_plies=200, seed_base=72000))
        add(run_match("carcassonne_rtok_v2", "g_m8_cs0.3_w100", gumbel(mp, 1200, 8,  0.3, 100, 32, rs=False), "puct_c1.6_w0", base, games=160, max_plies=200, seed_base=72200))
        add(run_match("carcassonne_rtok_v2", "g_m8_cs0.3_w32",  gumbel(mp, 1200, 8,  0.3, 32, 32, rs=False),  "puct_c1.6_w0", base, games=160, max_plies=200, seed_base=72400))
        add(run_cal("carcassonne_rtok_v2", "puct_c1.6_w0", base, max_plies=200, games=2))
        add(run_cal("carcassonne_rtok_v2", "g_m16_cs0.1_w0", gumbel(mp, 1200, 16, 0.1, 0, 32, rs=False), max_plies=200, games=2))
        add(run_cal("carcassonne_rtok_v2", "g_m8_cs0.3_w100", gumbel(mp, 1200, 8, 0.3, 100, 32, rs=False), max_plies=200, games=2))

        # Burgundy Stage 2 @ 1000 sims, 160 paired games/pair
        print("=== Stage 2B: Burgundy (1000 sims, 160g/pair) ===", flush=True)
        mp = "games/burgundy/model/burgundy_2p.onnx"
        base = puct(mp, 1000, 0.75, 0, 8)
        add(run_match("burgundy", "g_m16_cs0.3_w0",  gumbel(mp, 1000, 16, 0.3, 0, 8, rs=False), "puct_c0.75_w0", base, games=160, max_plies=400, seed_base=73000))
        add(run_match("burgundy", "g_m16_cs0.5_w0",  gumbel(mp, 1000, 16, 0.5, 0, 8, rs=False), "puct_c0.75_w0", base, games=160, max_plies=400, seed_base=73200))
        add(run_match("burgundy", "g_m8_cs0.3_w0",   gumbel(mp, 1000, 8,  0.3, 0, 8, rs=False), "puct_c0.75_w0", base, games=160, max_plies=400, seed_base=73400))
        add(run_cal("burgundy", "puct_c0.75_w0", base, max_plies=400, games=2))
        add(run_cal("burgundy", "g_m16_cs0.3_w0", gumbel(mp, 1000, 16, 0.3, 0, 8, rs=False), max_plies=400, games=2))
        add(run_cal("burgundy", "g_m16_cs0.5_w0", gumbel(mp, 1000, 16, 0.5, 0, 8, rs=False), max_plies=400, games=2))


if __name__ == "__main__":
    main()
