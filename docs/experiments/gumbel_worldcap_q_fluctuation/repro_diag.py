#!/usr/bin/env python3
"""Reproducible diagnostic for Burgundy & Harmonies:
1. Value calibration (1-sim raw NN vs MCTS) & overconfidence check
2. Same-turn deterministic Q jumps & depth-convergence check
3. Late-game seed-to-seed variance across Gumbel/PUCT, world_cap, and c_scale

Run from DinoBoard repo root:
  source .venv-train/bin/activate
  PYTHONPATH=. python3 docs/experiments/gumbel_worldcap_q_fluctuation/repro_diag.py
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

DEFAULT_B_MODEL = "/home/administrator/DinoBoard-service/games/burgundy/model/burgundy_2p.onnx"
DEFAULT_H_MODEL = "/home/administrator/DinoBoard-service/games/harmonies/model/harmonies_tok_2p.onnx"

G_C10 = {"algorithm": "gumbel", "gumbel_num_considered": 16, "gumbel_c_visit": 50.0, "gumbel_c_scale": 1.0, "gumbel_rescale_values": False}
G_C025 = {"algorithm": "gumbel", "gumbel_num_considered": 16, "gumbel_c_visit": 50.0, "gumbel_c_scale": 0.25, "gumbel_rescale_values": False}
G_C01 = {"algorithm": "gumbel", "gumbel_num_considered": 16, "gumbel_c_visit": 50.0, "gumbel_c_scale": 0.1, "gumbel_rescale_values": False}


def _play_one_game(args):
    g, game_id, model_path, sims, world_cap, c_puct, search_cfg, is_burgundy = args
    import dinoboard_engine as eng
    sess = eng.GameSession(game_id, 2026 + g * 37, model_path, False, "", providers=["cpu"])
    cur, turns, gpts, snaps = [], [], [], []
    step = 0
    while not sess.is_terminal:
        sd = sess.get_state_dict()
        p = int(sd["current_player"])
        ph = int(sd.get("phase", 0)) if is_burgundy else min(4, step // 24)
        rnd = int(sd.get("round", 0)) if is_burgundy else 0
        legal = sess.get_legal_actions()
        if len(legal) == 1:
            sess.apply_action(int(legal[0]))
            if cur:
                turns.append((g, cur))
                cur = []
            step += 1
            continue
        r1 = sess.get_ai_action(simulations=1, temperature=0.0, c_puct=c_puct, world_cap=0, opponent_selection="puct", top_k=0)
        q1 = float((r1.get("stats") or {}).get("best_value", 0.0))
        ex = {"search": search_cfg} if search_cfg else {}
        rm = sess.get_ai_action(simulations=sims, temperature=0.0, c_puct=c_puct, world_cap=world_cap, opponent_selection="puct", top_k=0, **ex)
        qm = float((rm.get("stats") or {}).get("best_value", 0.0))
        act = int(rm["action"])

        if len(snaps) < 2 and len(legal) >= 4 and abs(qm) < 0.90:
            if (is_burgundy and ph == 4 and rnd in (1, 2, 3)) or (not is_burgundy and step >= 55 and step % 5 == 0):
                snaps.append((sess.extract_initial_observation(p), p, f"g{g}_r{rnd}_s{step}"))

        if cur and (cur[-1][1] != p or (is_burgundy and (cur[-1][2] != ph or cur[-1][3] != rnd))):
            turns.append((g, cur))
            cur = []
        gpts.append((p, ph, q1, qm))
        cur.append((step, p, ph, rnd, act, q1, qm, len(legal)))
        sess.apply_action(act)
        step += 1
    if cur:
        turns.append((g, cur))
    w = int(sess.winner)
    cal_1 = [(ph, q1, 1.0 if w == p else (0.5 if w < 0 else 0.0)) for p, ph, q1, _ in gpts]
    cal_m = [(ph, qm, 1.0 if w == p else (0.5 if w < 0 else 0.0)) for p, ph, _, qm in gpts]
    return cal_1, cal_m, turns, snaps


def _eval_seed_cfg(args):
    clbl, game_id, model_path, c_puct, wc, sc, snaps, sims, n_seeds = args
    import dinoboard_engine as eng
    sessions = [eng.GameSession(game_id, 9000 + i * 97, model_path, False, "", providers=["cpu"]) for i in range(n_seeds)]
    stds, spans, flips = [], [], 0
    for obs, p, _ in snaps:
        qs, acts = [], []
        for s in sessions:
            s.apply_initial_observation(p, obs)
            ex = {"search": sc} if sc else {}
            rr = s.get_ai_action(simulations=sims, temperature=0.0, c_puct=c_puct, world_cap=wc, opponent_selection="puct", top_k=0, **ex)
            qs.append(float((rr.get("stats") or {}).get("best_value", 0.0)))
            acts.append(int(rr["action"]))
        stds.append(float(np.std(qs)))
        spans.append(float(max(qs) - min(qs)))
        if len(set(acts)) > 1:
            flips += 1
    return clbl, float(np.mean(stds)), float(np.mean(spans)), float(np.max(spans)), flips, len(snaps)


def run_suite(name, game_id, model_path, sims, world_cap, c_puct, search_cfg, n_games, is_burgundy, workers, var_sims):
    t0 = time.time()
    tasks = [(g, game_id, model_path, sims, world_cap, c_puct, search_cfg, is_burgundy) for g in range(n_games)]
    cal_1, cal_m, turns, snaps = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_play_one_game, t) for t in tasks]):
            c1, cm, ts, sn = f.result()
            cal_1.extend(c1)
            cal_m.extend(cm)
            turns.extend(ts)
            snaps.extend(sn)
    snaps = snaps[:8]

    print(f"\n==================== {name} ({n_games} games, {time.time()-t0:.1f}s) ====================", flush=True)
    for lbl, arr in [("1-sim NN", cal_1), ("MCTS    ", cal_m)]:
        brier = np.mean([(0.5 * (q + 1) - y) ** 2 for _, q, y in arr])
        confs = [max(0.5 * (q + 1), 1 - 0.5 * (q + 1)) for _, q, _ in arr]
        accs = [(y if q >= 0 else 1 - y) for _, q, y in arr]
        print(f"  [{lbl}] n={len(arr)} Brier={brier:.4f} | pred={np.mean(confs)*100:5.1f}% actual={np.mean(accs)*100:5.1f}% gap={(np.mean(confs)-np.mean(accs))*100:+5.1f}%")
        for lo, hi in [(0.50, 0.65), (0.65, 0.80), (0.80, 0.90), (0.90, 0.95), (0.95, 1.01)]:
            pts = [(0.5 * (q + 1), y) if q >= 0 else (1 - 0.5 * (q + 1), 1 - y) for _, q, y in arr]
            pts = [x for x in pts if lo <= x[0] < hi]
            if pts:
                mp, my = np.mean([x[0] for x in pts]), np.mean([x[1] for x in pts])
                print(f"      [{lo*100:3.0f}%,{min(hi,1)*100:3.0f}%): n={len(pts):4d} pred={mp*100:5.1f}% actual={my*100:5.1f}% gap={(mp-my)*100:+5.1f}%")

    det_dqs = []
    for _, t in turns:
        for i in range(len(t) - 1):
            if not is_burgundy and (5 <= t[i][4] < 37):
                continue
            det_dqs.append(t[i + 1][6] - t[i][6])
    if det_dqs:
        a = np.abs(det_dqs)
        print(f"  Same-turn deterministic pairs (n={len(det_dqs)}): mean|dq|={np.mean(a):.4f} p95={np.percentile(a,95):.3f} max={np.max(a):.3f}")

    if snaps:
        cfgs = [
            ("Gumbel w=16 c=1.0", 16, G_C10),
            ("Gumbel w=0  c=1.0", 0, G_C10),
            ("Gumbel w=0  c=0.25", 0, G_C025),
            ("Gumbel w=0  c=0.10", 0, G_C01),
            ("PUCT   w=16", 16, None),
            ("PUCT   w=0  (indep)", 0, None),
        ]
        print(f"  Late-game seed variance ({len(snaps)} snaps × 6 seeds × {var_sims} sims):", flush=True)
        with ProcessPoolExecutor(max_workers=min(workers, len(cfgs))) as ex:
            for clbl, ms, msp, mxsp, fl, nsn in ex.map(
                _eval_seed_cfg,
                [(c, game_id, model_path, c_puct, wc, sc, snaps, var_sims, 6) for c, wc, sc in cfgs],
            ):
                print(f"    {clbl:20s}: mean_std(q)={ms:.4f}  mean_span={msp:.4f}  max_span={mxsp:.4f}  act_disagree={fl}/{nsn}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--burgundy-model", default=DEFAULT_B_MODEL)
    ap.add_argument("--harmonies-model", default=DEFAULT_H_MODEL)
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--play-sims", type=int, default=64)
    ap.add_argument("--var-sims", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    run_suite("BURGUNDY (live Gumbel w=16 c=1.0)", "burgundy", args.burgundy_model, args.play_sims, 16, 0.75, G_C10, args.games, True, args.workers, args.var_sims)
    run_suite("HARMONIES (live PUCT w=150)", "harmonies_tok", args.harmonies_model, args.play_sims, 150, 1.4, None, args.games, False, args.workers, args.var_sims)


if __name__ == "__main__":
    main()
