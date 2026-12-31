#!/usr/bin/env python3
"""CLI head-to-head arena: DinoBoard Twilight Struggle vs DeepStruggle bots/models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from games.twilightstruggle.bridge.deepstruggle_bridge import run_paired_arena


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run paired A-B-B-A matches between DinoBoard and DeepStruggle."
    )
    parser.add_argument("--pairs", type=int, default=10, help="Number of paired seeds (2x games)")
    parser.add_argument("--base-seed", type=int, default=1000, help="Starting game seed")
    parser.add_argument(
        "--dino",
        type=str,
        default="heuristic:rule_v1",
        help="DinoBoard spec: heuristic:rule_v1, heuristic:random, mcts:<pv.onnx>[|<belief.onnx>]",
    )
    parser.add_argument(
        "--deepstruggle",
        type=str,
        default="strategic",
        help="DeepStruggle spec: random, heuristic, old_heuristic, strategic, heuristic_bot, "
        "event_heavy, exploratory, heuristic_mcts:16, or checkpoint/onnx path",
    )
    parser.add_argument("--simulations", type=int, default=None, help="MCTS simulations override")
    parser.add_argument("--time-limit-ms", type=float, default=None, help="MCTS wall-clock ms override")
    parser.add_argument("--world-cap", type=int, default=None, help="MCTS world_cap override")
    parser.add_argument(
        "--opponent-selection",
        type=str,
        default=None,
        help="Opponent selection spec (e.g. mmd:0.20:4.0)",
    )
    parser.add_argument("--config-profile", type=str, default="mcts", help="Config profile (mcts/default/gumbel_tuned_ref)")
    parser.add_argument("--ds-device", type=str, default="cpu", help="Device for DeepStruggle neural models")
    parser.add_argument("--ds-temperature", type=float, default=0.0, help="Sampling temperature for DeepStruggle")
    parser.add_argument("--dino-temperature", type=float, default=0.0, help="Sampling temperature for DinoBoard")
    parser.add_argument("--no-verify-sync", action="store_true", help="Disable per-ply engine parity assertions")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write JSON results")
    args = parser.parse_args(argv)

    dino_overrides = {
        "config_profile": args.config_profile,
        "temperature": args.dino_temperature,
    }
    if args.simulations is not None:
        dino_overrides["simulations"] = args.simulations
    if args.time_limit_ms is not None:
        dino_overrides["time_limit_ms"] = args.time_limit_ms
    if args.world_cap is not None:
        dino_overrides["world_cap"] = args.world_cap
    if args.opponent_selection is not None:
        dino_overrides["opponent_selection"] = args.opponent_selection

    summary = run_paired_arena(
        num_pairs=args.pairs,
        base_seed=args.base_seed,
        dino_spec=args.dino,
        ds_spec=args.deepstruggle,
        verify_sync=not args.no_verify_sync,
        dino_overrides=dino_overrides,
        ds_device=args.ds_device,
        ds_temperature=args.ds_temperature,
    )

    print(
        f"=== DinoBoard vs DeepStruggle ({summary['games']} games, {summary['num_pairs']} pairs) ==="
    )
    print(f"Matchup:       {summary['dino_name']} vs {summary['ds_name']}")
    print(
        f"Record (W-L-D): {summary['dino_wins']}-{summary['ds_wins']}-{summary['draws']} "
        f"({summary['dino_win_rate'] * 100:.1f}% | Elo diff: {summary['elo_diff']:+.1f})"
    )
    print(
        f"By Side:       Dino as US {summary['dino_as_us_wins']}/{summary['num_pairs']}, "
        f"Dino as USSR {summary['dino_as_ussr_wins']}/{summary['num_pairs']} | "
        f"Overall US {summary['us_wins']} vs USSR {summary['ussr_wins']}"
    )
    print(
        f"Avg Dino VP:   {summary['avg_dino_vp']:+.2f} | Avg Plies: {summary['avg_plies']:.1f} | "
        f"Divergences: {summary['divergences']}"
    )
    reasons_str = ", ".join(
        f"{k}={v}" for k, v in summary["win_reasons"].items() if v > 0
    )
    print(f"Win Reasons:   {reasons_str or 'none'}")

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
