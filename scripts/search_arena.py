"""Search-algorithm arena: A-B-B-A budget calibration and paired matches.

Agents are named seat configs in a JSON file:

    {"puct_3s":   {"model_path": "m.onnx", "algorithm": "puct", "simulations": 60000,
                   "c_puct": 1.4, "fpu_reduction": 0.2, "leaf_batch_size": 128},
     "gumbel_3s": {"model_path": "m.onnx", "algorithm": "gumbel", "simulations": 60000,
                   "gumbel_num_considered": 16, "gumbel_c_visit": 50.0,
                   "gumbel_c_scale": 1.0,
                   "gumbel_batch_slices": true, "leaf_batch_size": 128}}

Any run_concurrent_arena_batch seat key is accepted (temperature defaults to 0).

calibrate: plays single-threaded mirror games (nothing else on the GPU, as in
deployment) in symmetric A-B-B-A round order (default when >= 2 agents), and
reports per-move search time, sims/s, unique leaf rate (exp/sim), effective
unique leaf rate (eff_leaf/s), and projected 3.0s fixed simulation budget.

    python scripts/search_arena.py calibrate --game burgundy --agents agents.json \
        --names gumbel_lb64 gumbel_lb128 puct_lb128 --games 4

match: paired seed-swapped evaluation (round-robin by default, or star-match
against --anchor). Supports optional futility early stopping (--futility-games
80 --futility-wr 0.40). Prints the score matrix and Bradley-Terry Elo (anchored
at --anchor or names[0]) with bootstrap 95% intervals, and writes --out.

    # Single GPU: keep --threads 4..6 (high values like 64 thrash locks).
    # Multi-GPU: launch 1 process per GPU via CUDA_VISIBLE_DEVICES=0..N
    #            (sharing multiple GPUs in one process disables CUDA Graphs).
    python scripts/search_arena.py match --game burgundy --agents agents.json \
        --anchor g_c10 --names g_c10 g_c05 g_c20 \
        --games-per-pair 200 --futility-games 80 --futility-wr 0.40 \
        --threads 4 --out results.json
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
    PlayerSpec,
    atomic_write_json,
    bootstrap_bradley_terry,
    calibrate_agents_abba,
    infer_compatible_encoder_variant,
    load_agents,
    normalize_seat_config,
    paired_score_stats,
    parse_player_spec,
    resolve_max_plies,
    run_arena_tasks,
)


def _resolve_agents_from_args(
    args,
    requested_names: list[str] | None = None,
) -> dict[str, dict]:
    """Load agents from `--agents` JSON, repeatable `--player` specs, or `--model-a`/`--model-b`."""
    agents: dict[str, dict] = {}
    if getattr(args, "agents", None):
        names_to_load = requested_names if requested_names else (args.names or None)
        agents.update(load_agents(args.agents, names_to_load, game=args.game))

    shared_defaults: dict = {}
    if getattr(args, "sims", None) is not None:
        shared_defaults["simulations"] = int(args.sims)
    if getattr(args, "world_cap", None) is not None:
        shared_defaults["world_cap"] = int(args.world_cap)
    if getattr(args, "c_puct", None) is not None:
        shared_defaults["c_puct"] = float(args.c_puct)
    if getattr(args, "leaf_batch_size", None) is not None:
        shared_defaults["leaf_batch_size"] = int(args.leaf_batch_size)

    for idx, raw_spec in enumerate(getattr(args, "player", None) or []):
        ps: PlayerSpec = parse_player_spec(
            raw_spec, game=args.game, default_name=f"player_{idx}"
        )
        seat = dict(shared_defaults)
        seat.update(ps.to_seat_config(game=args.game))
        name = ps.name
        if name in agents:
            name = f"{name}_{idx}"
        agents[name] = seat

    model_a = getattr(args, "model_a", None)
    model_b = getattr(args, "model_b", None)
    if model_a or model_b:
        if not (model_a and model_b):
            raise SystemExit("--model-a and --model-b must be specified together")
        for tag, mp, bp, vp, nm in (
            ("a", model_a, getattr(args, "belief_a", None), getattr(args, "variant_a", None), getattr(args, "name_a", None)),
            ("b", model_b, getattr(args, "belief_b", None), getattr(args, "variant_b", None), getattr(args, "name_b", None)),
        ):
            seat = dict(shared_defaults)
            seat["model_path"] = mp
            seat.setdefault("temperature", 0.0)
            eff_bp = bp or getattr(args, "belief", None) or ""
            if eff_bp:
                seat["belief_model_path"] = eff_bp
            if vp:
                seat["encoder_variant"] = vp
            seat = normalize_seat_config(args.game, seat)
            label = nm or Path(mp).stem
            if label in agents:
                label = f"{label}_{tag}"
            agents[label] = seat

    if not agents:
        raise SystemExit(
            "Provide either `--agents <json> --names ...`, repeatable `--player <spec>`, "
            "or `--model-a <onnx> --model-b <onnx>`."
        )
    if requested_names:
        missing = [n for n in requested_names if n not in agents]
        if missing:
            raise KeyError(f"agents not found: {missing} (available: {list(agents)})")
        return {n: agents[n] for n in requested_names}
    return agents


def run_tasks(tasks, args, threads, max_plies):
    return run_arena_tasks(
        args.game,
        tasks,
        threads=threads,
        max_plies=max_plies,
        batch_size=args.batch_size,
        batch_timeout_us=args.batch_timeout_us,
        max_queue_size=args.max_queue_size,
        inference_threads=args.inference_threads,
        providers=args.providers.split(","),
    )


def calibrate(args):
    try:
        agents = _resolve_agents_from_args(args, list(args.names) if args.names else None)
    except KeyError as exc:
        raise SystemExit(str(exc))
    max_plies = resolve_max_plies(args.game, args.max_plies)
    use_abba = (not args.no_abba) and len(agents) >= 2
    mode_tag = "A-B-B-A" if use_abba else "sequential"
    print(
        f"Calibrating {len(agents)} agent(s) on game={args.game} "
        f"(games={args.games}, max_plies={max_plies}, order={mode_tag})",
        flush=True,
    )
    stats = calibrate_agents_abba(
        args.game,
        agents,
        games=args.games,
        seed=args.seed,
        max_plies=max_plies,
        batch_size=args.batch_size,
        batch_timeout_us=args.batch_timeout_us,
        max_queue_size=args.max_queue_size,
        inference_threads=args.inference_threads,
        providers=args.providers.split(","),
        abba=use_abba,
    )
    for name, st in stats.items():
        print(
            f"{name}: {st['moves']} moves in {st['elapsed_s']:.1f}s | "
            f"search_ms med {st['search_ms_median']:.0f} "
            f"(p10 {st['search_ms_p10']:.0f}, p90 {st['search_ms_p90']:.0f}) | "
            f"sims/s {st['sims_per_sec']:.0f} | exp/sim {st['exp_per_sim']:.4f} | "
            f"eff_leaf/s {st['eff_leaf_per_sec']:.0f} | S_3s {st['sims_3s']:.0f}",
            flush=True,
        )
    if args.out:
        atomic_write_json(
            Path(args.out),
            {
                "mode": "calibrate",
                "game": args.game,
                "max_plies": max_plies,
                "games": args.games,
                "abba": use_abba,
                "names": list(agents),
                "agents": agents,
                "stats": stats,
            },
        )


def _should_futility_stop(
    s_list: list[float],
    *,
    futility_games: int,
    futility_wr: float,
    anchor_mode: bool,
) -> tuple[bool, float]:
    """Return (should_stop, monitored_wr) for a pair (a, b) where s_list is a's scores."""
    if futility_games <= 0 or len(s_list) < futility_games:
        return False, 0.5
    mean_a, _, _, _, _ = paired_score_stats(s_list)
    if anchor_mode:
        # Pair is (anchor, candidate): only early-stop weak candidates.
        cand_wr = 1.0 - mean_a
        return cand_wr < futility_wr, cand_wr
    min_wr = min(mean_a, 1.0 - mean_a)
    return min_wr < futility_wr, min_wr


def match(args):
    req_names = list(args.names) if args.names else None
    anchor_name = args.anchor
    if anchor_name is not None and req_names is not None:
        if anchor_name in req_names:
            req_names = [anchor_name] + [n for n in req_names if n != anchor_name]
        else:
            req_names = [anchor_name] + req_names
    try:
        agents = _resolve_agents_from_args(args, req_names)
    except KeyError as exc:
        raise SystemExit(str(exc))
    if anchor_name is not None and req_names is None:
        if anchor_name not in agents:
            raise SystemExit(f"--anchor {anchor_name!r} not in agents {list(agents)}")
        ordered = [anchor_name] + [n for n in agents if n != anchor_name]
        agents = {n: agents[n] for n in ordered}
    names = list(agents)
    n = len(names)
    if n < 2:
        raise SystemExit("match requires at least 2 distinct agents")
    max_plies = resolve_max_plies(args.game, args.max_plies)
    out_path = Path(args.out) if args.out else None

    pair_records: dict[str, list[float]] = {}
    early_stopped: dict[str, dict[str, float | int | str]] = {}
    if out_path and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if (
                prev.get("names") == names
                and prev.get("games_per_pair") == args.games_per_pair
                and prev.get("anchor") == anchor_name
            ):
                pair_records = dict(prev.get("pair_scores") or {})
                early_stopped = dict(prev.get("early_stopped") or {})
        except Exception:
            pair_records = {}
            early_stopped = {}

    if anchor_name is not None:
        combos = [((0, names[0]), (i, names[i])) for i in range(1, n)]
    else:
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
        if key in early_stopped and s_list:
            pair_records[key] = s_list
            print(
                f"[{idx}/{len(combos)}] {a} vs {b}: (cached early-stop {len(s_list)}g) "
                f"score {sum(s_list) / len(s_list):.3f}",
                flush=True,
            )
            continue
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
            if args.futility_games > 0 and len(s_list) < args.futility_games:
                this_games = min(this_games, args.futility_games - len(s_list))
            this_pairs = this_games // 2
            tasks, meta = [], []
            for g in range(done_pairs, done_pairs + this_pairs):
                seed = args.seed + g
                tasks.append({"seed": seed, "seat_configs": [agents[a], agents[b]]})
                meta.append(0)
                tasks.append({"seed": seed, "seat_configs": [agents[b], agents[a]]})
                meta.append(1)
            tc = time.time()
            results = run_tasks(tasks, args, min(args.threads, len(tasks)), max_plies)
            dc = time.time() - tc
            for a_seat, r in zip(meta, results):
                z = r["terminal_z_values"]
                s_a = (z[a_seat] + 1.0) / 2.0 if z else 0.5
                s_list.append(s_a)
            pair_records[key] = s_list
            session_games_done += this_games

            mean_s, ci95, w, l, d = paired_score_stats(s_list)
            stopped, monitored_wr = _should_futility_stop(
                s_list,
                futility_games=args.futility_games,
                futility_wr=args.futility_wr,
                anchor_mode=(anchor_name is not None),
            )
            if stopped:
                early_stopped[key] = {
                    "games": len(s_list),
                    "monitored_wr": round(monitored_wr, 4),
                    "threshold": args.futility_wr,
                    "reason": "futility",
                }
            total_done_all = sum(
                len(pair_records.get(f"{ca}__vs__{cb}", []))
                for (_, ca), (_, cb) in combos
            )
            sec_per_game = (time.time() - t0) / max(1, session_games_done)
            eta_min = sec_per_game * max(0, total_games_all - total_done_all) / 60.0
            ts = time.strftime("%F %T")
            stop_tag = (
                f" [EARLY-STOP wr={monitored_wr:.3f} < {args.futility_wr:.2f}]"
                if stopped
                else ""
            )
            print(
                f"{ts} [{idx}/{len(combos)}] {a} vs {b} [{len(s_list)}/{args.games_per_pair}]: "
                f"score {mean_s:.3f} ± {ci95:.3f} (W{w} L{l} D{d}){stop_tag} | "
                f"chunk {dc / 60:.1f}m | pair {(time.time() - tp) / 60:.1f}m | "
                f"total {total_done_all}/{total_games_all} ETA {eta_min / 60:.1f}h",
                flush=True,
            )
            if out_path:
                atomic_write_json(out_path, {
                    "game": args.game, "max_plies": max_plies,
                    "anchor": anchor_name, "names": names, "agents": agents,
                    "games_per_pair": args.games_per_pair,
                    "pair_scores": pair_records, "early_stopped": early_stopped,
                    "partial": True,
                    "games_done": total_done_all, "games_total": total_games_all,
                    "eta_minutes": round(eta_min, 1),
                    "seconds": time.time() - t0,
                })
            if stopped:
                break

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
    print(f"{len(pairs)} games in {elapsed:.0f}s (max_plies={max_plies})", flush=True)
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
            "game": args.game, "max_plies": max_plies,
            "anchor": anchor_name, "names": names, "agents": agents,
            "games_per_pair": args.games_per_pair,
            "score": score.tolist(), "count": count.tolist(),
            "elo": elo.tolist(), "elo_lo": lo.tolist(), "elo_hi": hi.tolist(),
            "pair_scores": pair_records, "early_stopped": early_stopped,
            "partial": False,
            "seconds": elapsed,
        })


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["calibrate", "match"])
    p.add_argument("--agents", default=None, help="JSON file mapping agent names to seat configs")
    p.add_argument("--names", nargs="+", default=None, help="Agent names to load from --agents")
    p.add_argument("--player", action="append", default=None,
                   help="Inline player spec (repeatable): e.g. "
                        "'name=v1,model=games/forestshuffle/model/forestshuffle_2p.onnx,"
                        "belief=games/forestshuffle/model/forestshuffle_belief_2p.onnx,"
                        "variant=forestshuffle_v1,sims=1000,world_cap=32'")
    p.add_argument("--model-a", default=None, help="Shorthand seat A ONNX path")
    p.add_argument("--model-b", default=None, help="Shorthand seat B ONNX path")
    p.add_argument("--name-a", default=None, help="Display name for --model-a")
    p.add_argument("--name-b", default=None, help="Display name for --model-b")
    p.add_argument("--belief", default=None, help="Shared belief ONNX path for --model-a/--model-b")
    p.add_argument("--belief-a", default=None, help="Belief ONNX path for --model-a")
    p.add_argument("--belief-b", default=None, help="Belief ONNX path for --model-b")
    p.add_argument("--variant-a", default=None, help="Explicit encoder_variant for --model-a")
    p.add_argument("--variant-b", default=None, help="Explicit encoder_variant for --model-b")
    p.add_argument("--sims", type=int, default=None, help="Default simulations for --player / --model-a / --model-b")
    p.add_argument("--world-cap", type=int, default=None, help="Default world_cap for --player / --model-a / --model-b")
    p.add_argument("--c-puct", type=float, default=None, help="Default c_puct for --player / --model-a / --model-b")
    p.add_argument("--leaf-batch-size", type=int, default=None, help="Default leaf_batch_size for --player / --model-a / --model-b")
    p.add_argument("--game", required=True, help="Game ID (e.g. burgundy, splendor_tok, harmonies)")
    p.add_argument("--games", type=int, default=4, help="calibrate: games per agent (even for symmetric A-B-B-A)")
    p.add_argument("--no-abba", action="store_true", help="calibrate: run agents sequentially instead of A-B-B-A")
    p.add_argument("--anchor", default=None, help="match: star-match every other agent against this anchor only")
    p.add_argument("--games-per-pair", type=int, default=200, help="match: games per pair (even)")
    p.add_argument("--chunk-games", type=int, default=40, help="match: flush/checkpoint every N games (even, 0=all at once)")
    p.add_argument("--futility-games", type=int, default=0, help="match: early-stop pair after >= N games if wr < --futility-wr (even, 0=off)")
    p.add_argument("--futility-wr", type=float, default=0.40, help="match: win-rate threshold for futility early stopping")
    p.add_argument("--threads", type=int, default=4, help="match: concurrent game threads (single GPU optimal: 4-6; multi-GPU: 1 proc/GPU via CUDA_VISIBLE_DEVICES)")
    p.add_argument("--seed", type=int, default=777000)
    p.add_argument("--max-plies", type=int, default=0, help="max plies per game (0 = auto from game.json max_game_plies)")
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
    if args.mode == "match" and args.futility_games > 0 and args.futility_games % 2:
        raise SystemExit("--futility-games must be even (seats are swapped per seed)")
    calibrate(args) if args.mode == "calibrate" else match(args)


if __name__ == "__main__":
    sys.exit(main())
