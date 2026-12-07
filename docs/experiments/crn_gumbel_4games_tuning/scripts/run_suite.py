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


def run_match(game: str, name_a: str, seat_a: dict, name_b: str, seat_b: dict,
              games: int, max_plies: int, seed_base: int = 10000, threads: int = 32) -> dict:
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
        "game": game,
        "a": name_a,
        "b": name_b,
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
        f"[{time.strftime('%H:%M:%S')}] {game:20s} | {name_a:22s} vs {name_b:16s} | "
        f"{mean_s:.3f} ± {ci95:.3f} (Elo {elo:+6.1f} [{elo_lo:+6.1f},{elo_hi:+6.1f}]) "
        f"W{w}/L{l}/D{d} | {dt:5.1f}s ({rec['g_per_s']:.2f} g/s)",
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

    if suite == "batch_a":
        # 0. Verify new vs old downloaded models (under PUCT)
        print("=== 0. Model Upgrade Verification (New vs Old) ===", flush=True)
        add(run_match(
            "splendor_tok",
            "new_step16200", puct("games/splendor/model/splendor_tok_2p.onnx", 600, 1.6, 0, 16),
            "old_dec05", puct("games/splendor/model/splendor_tok_2p.onnx.bak-20261206", 600, 1.6, 0, 16),
            games=128, max_plies=160, seed_base=50000,
        ))
        add(run_match(
            "carcassonne_rtok_v2",
            "new_step5150", puct("games/carcassonne/model/carcassonne_rtok_v2_2p.onnx", 400, 1.6, 0, 32),
            "old_step3870", puct("games/carcassonne/model/carcassonne_rtok_v2_2p.onnx.bak-20261206", 400, 1.6, 0, 32),
            games=100, max_plies=200, seed_base=51000,
        ))

        # 1. Splendor Stage 1 (800 sims, 128 games/pair vs PUCT c=1.6 w=0)
        print("=== 1. Splendor Stage 1 (800 sims vs PUCT c1.6 w0) ===", flush=True)
        mp = "games/splendor/model/splendor_tok_2p.onnx"
        base = puct(mp, 800, 1.6, 0, 16)
        cands = [
            ("g_m16_cs0.1_w0",     gumbel(mp, 800, 16, 0.1, 0, 16)),
            ("g_m16_cs0.3_w0",     gumbel(mp, 800, 16, 0.3, 0, 16)),
            ("g_m8_cs0.1_w0",      gumbel(mp, 800, 8,  0.1, 0, 16)),
            ("g_m8_cs0.3_w0",      gumbel(mp, 800, 8,  0.3, 0, 16)),
            ("g_m16_cs0.1_w32",    gumbel(mp, 800, 16, 0.1, 32, 16)),
            ("g_m16_cs0.1_w0_rs1", gumbel(mp, 800, 16, 0.1, 0, 16, rs=True)),
        ]
        for cname, cseat in cands:
            add(run_match("splendor_tok", cname, cseat, "puct_c1.6_w0", base, games=128, max_plies=160, seed_base=60000))

        # 2. Harmonies Stage 1 (500 sims, 100 games/pair vs PUCT c=1.4 w=150)
        print("=== 2. Harmonies Stage 1 (500 sims vs PUCT c1.4 w150) ===", flush=True)
        mp = "games/harmonies/model/harmonies_tok_2p.onnx"
        base = puct(mp, 500, 1.4, 150, 16)
        cands = [
            ("puct_c1.4_w0",    puct(mp, 500, 1.4, 0, 16)),
            ("g_m16_cs0.1_w0",  gumbel(mp, 500, 16, 0.1, 0, 16)),
            ("g_m16_cs0.3_w0",  gumbel(mp, 500, 16, 0.3, 0, 16)),
            ("g_m8_cs0.1_w0",   gumbel(mp, 500, 8,  0.1, 0, 16)),
            ("g_m8_cs0.3_w0",   gumbel(mp, 500, 8,  0.3, 0, 16)),
            ("g_m16_cs0.3_w32", gumbel(mp, 500, 16, 0.3, 32, 16)),
        ]
        for cname, cseat in cands:
            add(run_match("harmonies_tok", cname, cseat, "puct_c1.4_w150", base, games=100, max_plies=300, seed_base=61000))

    elif suite == "batch_b":
        # 3. Carcassonne Stage 1 (400 sims, 100 games/pair vs PUCT c=1.6 w=0)
        print("=== 3. Carcassonne Stage 1 (400 sims vs PUCT c1.6 w0) ===", flush=True)
        mp = "games/carcassonne/model/carcassonne_rtok_v2_2p.onnx"
        base = puct(mp, 400, 1.6, 0, 32)
        cands = [
            ("puct_c1.6_w32",      puct(mp, 400, 1.6, 32, 32)),
            ("g_m8_cs0.3_w0",      gumbel(mp, 400, 8,  0.3, 0, 32)),
            ("g_m8_cs0.1_w0",      gumbel(mp, 400, 8,  0.1, 0, 32)),
            ("g_m16_cs0.1_w0",     gumbel(mp, 400, 16, 0.1, 0, 32)),
            ("g_m8_cs0.3_w32",     gumbel(mp, 400, 8,  0.3, 32, 32)),
            ("g_m8_cs0.1_w0_rs1",  gumbel(mp, 400, 8,  0.1, 0, 32, rs=True)),
            ("g_m16_cs0.1_w0_rs1", gumbel(mp, 400, 16, 0.1, 0, 32, rs=True)),
        ]
        for cname, cseat in cands:
            add(run_match("carcassonne_rtok_v2", cname, cseat, "puct_c1.6_w0", base, games=100, max_plies=200, seed_base=62000))

        # 4. Burgundy Stage 1 (400 sims, 100 games/pair vs PUCT c=0.75 w=0)
        print("=== 4. Burgundy Stage 1 (400 sims vs PUCT c0.75 w0) ===", flush=True)
        mp = "games/burgundy/model/burgundy_2p.onnx"
        base = puct(mp, 400, 0.75, 0, 8)
        cands = [
            ("g_m16_cs0.1_w0",     gumbel(mp, 400, 16, 0.1, 0, 8)),
            ("g_m16_cs0.3_w0",     gumbel(mp, 400, 16, 0.3, 0, 8)),
            ("g_m8_cs0.1_w0",      gumbel(mp, 400, 8,  0.1, 0, 8)),
            ("g_m16_cs0.1_w0_rs1", gumbel(mp, 400, 16, 0.1, 0, 8, rs=True)),
            ("g_m8_cs0.1_w0_rs1",  gumbel(mp, 400, 8,  0.1, 0, 8, rs=True)),
            ("g_m16_cs0.1_w16",    gumbel(mp, 400, 16, 0.1, 16, 8)),
            ("g_m16_cs1.0_w16",    gumbel(mp, 400, 16, 1.0, 16, 8)),
        ]
        for cname, cseat in cands:
            add(run_match("burgundy", cname, cseat, "puct_c0.75_w0", base, games=100, max_plies=400, seed_base=63000))


if __name__ == "__main__":
    main()
