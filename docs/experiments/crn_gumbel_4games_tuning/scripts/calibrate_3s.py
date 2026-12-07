#!/usr/bin/env python3
import json
import statistics
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/administrator/DinoBoard-service")
sys.path.insert(0, "/home/administrator/DinoBoard/scripts")

from arena_utils import atomic_write_json, calibrate_agent

def run_cal(game, name, seat, max_plies, games=1, seed=888000):
    st = calibrate_agent(
        game, seat, games=games, seed=seed, max_plies=max_plies,
        batch_size=512, batch_timeout_us=50, inference_threads=2, providers=["cuda", "cpu"],
    )
    sims_per_sec = st["sims_median"] / max(1e-9, st["search_ms_median"]) * 1000.0
    sims_for_3s = int(round(sims_per_sec * 3.0))
    rec = {
        "game": game, "name": name, "seat": seat,
        "moves": st["moves"],
        "search_ms_median": round(st["search_ms_median"], 1),
        "search_ms_p10": round(st["search_ms_p10"], 1),
        "search_ms_p90": round(st["search_ms_p90"], 1),
        "sims_median": round(st["sims_median"], 1),
        "sims_per_sec": round(sims_per_sec, 1),
        "evals_per_sec": round(st["evals_per_sec"], 1),
        "sims_for_3s": sims_for_3s,
    }
    print(
        f"[{time.strftime('%H:%M:%S')}] {game:20s} | {name:24s} | "
        f"med={rec['search_ms_median']:6.1f}ms (p90={rec['search_ms_p90']:6.1f}ms) | "
        f"sims_med={rec['sims_median']:7.0f} | sims/s={rec['sims_per_sec']:7.0f} -> 3s_sims={sims_for_3s}",
        flush=True,
    )
    return rec

out_path = Path("/tmp/gumbel_tune/calibrate_3s.json")
recs = []
def add(r):
    recs.append(r)
    atomic_write_json(out_path, {"results": recs})

# 1. Splendor calibration
mp_s = "games/splendor/model/splendor_tok_2p.onnx"
print("=== Calibrating Splendor (single-table GPU FP16) ===", flush=True)
for lb in (16, 32, 64):
    add(run_cal("splendor_tok", f"puct_1s_lb{lb}", {
        "model_path": mp_s, "algorithm": "puct", "simulations": 1000000, "time_limit_ms": 1000.0,
        "c_puct": 1.6, "world_cap": 0, "leaf_batch_size": lb, "temperature": 0.0,
    }, max_plies=160, games=1))
add(run_cal("splendor_tok", "puct_3s_lb32_verify", {
    "model_path": mp_s, "algorithm": "puct", "simulations": 1000000, "time_limit_ms": 3000.0,
    "c_puct": 1.6, "world_cap": 0, "leaf_batch_size": 32, "temperature": 0.0,
}, max_plies=160, games=1))
for name, m, lb, wc in [
    ("gumbel_m8_lb16_w0",    8, 16, 0),
    ("gumbel_m16_lb16_w0",  16, 16, 0),
    ("gumbel_m32_lb16_w0",  32, 16, 0),
    ("gumbel_m16_lb32_w0",  16, 32, 0),
    ("gumbel_m16_lb16_w100",16, 16, 100),
]:
    add(run_cal("splendor_tok", name, {
        "model_path": mp_s, "algorithm": "gumbel", "simulations": 8000,
        "gumbel_num_considered": m, "gumbel_c_visit": 50.0, "gumbel_c_scale": 0.1,
        "gumbel_rescale_values": False, "world_cap": wc, "leaf_batch_size": lb, "temperature": 0.0,
    }, max_plies=160, games=1))

# 2. Carcassonne calibration
mp_c = "games/carcassonne/model/carcassonne_rtok_v2_2p.onnx"
print("=== Calibrating Carcassonne (single-table GPU FP16) ===", flush=True)
for lb in (16, 32, 64):
    add(run_cal("carcassonne_rtok_v2", f"puct_1s_lb{lb}", {
        "model_path": mp_c, "algorithm": "puct", "simulations": 1000000, "time_limit_ms": 1000.0,
        "c_puct": 1.6, "world_cap": 0, "leaf_batch_size": lb, "temperature": 0.0,
    }, max_plies=200, games=1))
add(run_cal("carcassonne_rtok_v2", "puct_3s_lb64_verify", {
    "model_path": mp_c, "algorithm": "puct", "simulations": 1000000, "time_limit_ms": 3000.0,
    "c_puct": 1.6, "world_cap": 0, "leaf_batch_size": 64, "temperature": 0.0,
}, max_plies=200, games=1))
for name, m, lb, wc in [
    ("gumbel_m8_lb64_w100",  8, 64, 100),
    ("gumbel_m8_lb32_w0",    8, 32, 0),
    ("gumbel_m16_lb64_w100",16, 64, 100),
    ("gumbel_m16_lb32_w0",  16, 32, 0),
    ("gumbel_m32_lb64_w0",  32, 64, 0),
]:
    add(run_cal("carcassonne_rtok_v2", name, {
        "model_path": mp_c, "algorithm": "gumbel", "simulations": 4000,
        "gumbel_num_considered": m, "gumbel_c_visit": 50.0, "gumbel_c_scale": 0.3,
        "gumbel_rescale_values": False, "world_cap": wc, "leaf_batch_size": lb, "temperature": 0.0,
    }, max_plies=200, games=1))
