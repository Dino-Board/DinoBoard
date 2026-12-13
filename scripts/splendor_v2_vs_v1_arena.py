"""Cross-version arena: Splendor V2 (153-action) vs Splendor V1 (70-action).

Uses a zero-leakage dual-referee architecture:
- Two synchronized V2 truth sessions (`gt_for_v2`, `gt_for_v1`) run with the
  exact same seed and receive identical V2 actions, extracting strictly
  perspective-filtered `public_snapshot` and `events` for `seat_v2` and
  `seat_v1` respectively (zero blind-reserve leakage).
- Bidirectional translation bridges V2 two-step purchases (with 6 payment modes
  including voluntary gold-for-gem replacement) and 83-combo single-step token
  returns against V1 single-step purchases and sequential k-step token returns.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dinoboard_engine as engine

if "splendor_tok_v2" not in engine.available_games() and Path("/tmp/splendor_ext").is_dir():
    sys.path.insert(0, "/tmp/splendor_ext")
    sys.modules.pop("dinoboard_engine", None)
    import dinoboard_engine as engine  # type: ignore[no-redef]

# Action offsets (2-player Splendor V1 vs V2)
CHOOSE_NOBLE_OFF = 60
V1_RETURN_OFF = 63
V1_PASS_ACTION = 69

V2_PAY_NORMAL = 63
V2_PAY_END = 69
V2_RETURN1_OFF = 69
V2_RETURN2_OFF = 75
V2_RETURN3_OFF = 96
V2_RETURN_END = 152
V2_PASS_ACTION = 152

RETURN2_COMBOS: list[tuple[int, ...]] = list(itertools.combinations_with_replacement(range(6), 2))
RETURN3_COMBOS: list[tuple[int, ...]] = list(itertools.combinations_with_replacement(range(6), 3))
_RETURN2_INDEX = {c: i for i, c in enumerate(RETURN2_COMBOS)}
_RETURN3_INDEX = {c: i for i, c in enumerate(RETURN3_COMBOS)}


def is_buy_action(action: int) -> bool:
    return (0 <= action < 12) or (27 <= action < 30)


def encode_v2_return_combo(tokens: list[int] | tuple[int, ...]) -> int:
    """Encode 1..3 returned token types (each in 0..5) into V2 action 69..151."""
    key = tuple(sorted(int(t) for t in tokens))
    if any(t < 0 or t >= 6 for t in key):
        raise ValueError(f"Invalid token type in {tokens}")
    k = len(key)
    if k == 1:
        return V2_RETURN1_OFF + key[0]
    if k == 2:
        return V2_RETURN2_OFF + _RETURN2_INDEX[key]
    if k == 3:
        return V2_RETURN3_OFF + _RETURN3_INDEX[key]
    raise ValueError(f"Expected 1..3 returned tokens, got {tokens}")


def decode_v2_return_combo(action: int) -> list[int]:
    """Decode V2 combo-return action 69..151 into sorted list of 1..3 tokens."""
    if V2_RETURN1_OFF <= action < V2_RETURN2_OFF:
        return [action - V2_RETURN1_OFF]
    if V2_RETURN2_OFF <= action < V2_RETURN3_OFF:
        return list(RETURN2_COMBOS[action - V2_RETURN2_OFF])
    if V2_RETURN3_OFF <= action < V2_RETURN_END:
        return list(RETURN3_COMBOS[action - V2_RETURN3_OFF])
    raise ValueError(f"Action {action} is not a V2 combo-return action (69..151)")


def v2_snap_to_v1(snap_v2: dict[str, Any], v1_plies: int) -> dict[str, Any]:
    """Convert a V2 public_snapshot into a V1-compatible public_snapshot."""
    snap = copy.deepcopy(snap_v2)
    for key in ("pending_buy_source", "pending_buy_cid"):
        snap.pop(key, None)
        if "__viz__" in snap and isinstance(snap["__viz__"], dict):
            snap["__viz__"].pop(key, None)
        if "__viz_all_viewers__" in snap and isinstance(snap["__viz_all_viewers__"], dict):
            snap["__viz_all_viewers__"].pop(key, None)
    snap["plies"] = [[], int(v1_plies)]
    return snap


def make_v1_inter_return_snap(
    prev_v1_snap: dict[str, Any], player: int, tok: int, v1_plies: int
) -> dict[str, Any]:
    """Construct intermediate V1 snapshot after returning 1 token `tok`."""
    snap = copy.deepcopy(prev_v1_snap)
    old_rem = int(snap["pending_returns"][1])
    assert old_rem >= 2, f"Intermediate return expects pending_returns >= 2, got {old_rem}"
    snap["pending_returns"] = [[], old_rem - 1]
    snap["plies"] = [[], int(v1_plies)]
    bank = snap["bank"]
    for i in range(0, len(bank), 2):
        if bank[i] == [tok]:
            bank[i + 1] = int(bank[i + 1]) + 1
            break
    pg = snap["player_gems"]
    for i in range(0, len(pg), 2):
        if pg[i] == [player, tok]:
            assert int(pg[i + 1]) >= 1, f"Player {player} lacks token {tok} to return"
            pg[i + 1] = int(pg[i + 1]) - 1
            break
    return snap


def map_v2_turn_legal_to_v1(legal_v2: list[int]) -> list[int]:
    """Map turn-start/noble V2 legal actions (0..62 or 152) to V1 action IDs."""
    return [V1_PASS_ACTION if a == V2_PASS_ACTION else a for a in legal_v2]


def _ensure_random_onnx(game_id: str = "splendor_tok_v2") -> str:
    out_dir = Path(os.environ.get("DINOBOARD_TEST_MODEL_DIR", "/tmp/dinoboard_test_models"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"arena_random_{game_id}.onnx"
    if out_path.is_file():
        return str(out_path)
    import torch
    from training.model import create_model_from_config, export_onnx

    meta = engine.game_metadata(game_id)
    fdim, adim, n_p = meta["feature_dim"], meta["action_space"], meta["num_players"]
    lay = meta.get("token_layout")
    seed = int.from_bytes(hashlib.md5(f"arena_rand:{game_id}".encode()).digest()[:4], "big") & 0x7FFFFFFF or 1
    rng_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        if lay is not None:
            net = create_model_from_config(
                {"type": "token_transformer", "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128},
                input_dim=fdim, policy_dim=adim, num_players=n_p, token_layout=lay)
        else:
            net = create_model_from_config({"feature_dim": fdim, "action_space": adim, "num_players": n_p})
    finally:
        torch.random.set_rng_state(rng_state)
    export_onnx(net.eval(), out_path, fdim)
    return str(out_path)


def _detect_onnx_dim(model_path: str) -> int:
    import onnxruntime as ort

    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return int(sess.get_inputs()[0].shape[-1])


def resolve_agent_spec(spec: str, *, is_v2: bool) -> tuple[str, str, str | None]:
    if spec.startswith("heuristic:"):
        return ("splendor_tok_v2" if is_v2 else "splendor_tok", "", spec.split(":", 1)[1] or "rule_v1")
    if spec in ("random", "random:tok", "random:flat"):
        gid = ("splendor_v2" if spec == "random:flat" else "splendor_tok_v2") if is_v2 else (
            "splendor" if spec == "random:flat" else "splendor_tok")
        return (gid, _ensure_random_onnx(gid), None)
    p = Path(spec)
    if not p.is_file() and (PROJECT_ROOT / spec).is_file():
        p = PROJECT_ROOT / spec
    mp = str(p.resolve())
    dim = _detect_onnx_dim(mp)
    if is_v2:
        gid = "splendor_tok_v2" if dim == 810 else "splendor_v2"
    else:
        gid = "splendor_tok" if dim == 810 else "splendor"
    return (gid, mp, None)


def _choose_action(
    gs: Any, heur: str | None, sims: int, c_puct: float,
    override: Callable[[Any, list[int]], int | None] | None = None,
) -> int:
    legal = gs.get_legal_actions()
    if override is not None:
        picked = override(gs, legal)
        if picked is not None:
            return int(picked)
    if len(legal) == 1:
        return int(legal[0])
    if heur is not None:
        return int(gs.get_heuristic_action(heur)["action"])
    return int(gs.get_ai_action(simulations=sims, temperature=0.0, c_puct=c_puct)["action"])


def run_match(
    model_v2: str = "heuristic:rule_v1", model_v1: str = "games/splendor/model/splendor_tok_2p.onnx",
    seed: int = 10000, sims: int = 200, c_puct: float = 1.4, seat_v2: int = 0,
    v2_override: Callable[[Any, list[int]], int | None] | None = None,
    v1_override: Callable[[Any, list[int]], int | None] | None = None,
) -> dict[str, Any]:
    seat_v1 = 1 - seat_v2
    v2_gid, v2_mp, v2_heur = resolve_agent_spec(model_v2, is_v2=True)
    v1_gid, v1_mp, v1_heur = resolve_agent_spec(model_v1, is_v2=False)
    gt_for_v2 = engine.GameSession("splendor_tok_v2", seed, "", False)
    gt_for_v1 = engine.GameSession("splendor_tok_v2", seed, "", False)
    gs_v2 = engine.GameSession(v2_gid, seed + 100003, v2_mp, False)
    gs_v1 = engine.GameSession(v1_gid, seed + 200003, v1_mp, False)
    gs_v2.apply_initial_observation(seat_v2, gt_for_v2.extract_initial_observation(seat_v2))
    init_v1 = gt_for_v1.extract_initial_observation(seat_v1)
    v1_plies, v2_plies, gold_rep_count, pay_decisions = 0, 0, 0, 0
    gs_v1.apply_initial_observation(seat_v1, {
        "public_snapshot": v2_snap_to_v1(init_v1["public_snapshot"], v1_plies),
        "tracker_init": copy.deepcopy(init_v1["tracker_init"]),
    })

    def step_gt(act: int) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal v2_plies
        t2 = gt_for_v2.apply_action_with_trace(act, seat_v2)
        t1 = gt_for_v1.apply_action_with_trace(act, seat_v1)
        v2_plies += 1
        assert (gt_for_v2.is_terminal, gt_for_v2.current_player, gt_for_v2.winner,
                gt_for_v2.get_state_dict()["stage"]) == (
                gt_for_v1.is_terminal, gt_for_v1.current_player, gt_for_v1.winner,
                gt_for_v1.get_state_dict()["stage"])
        return t2, t1

    def _pub_acts(acts: list[int]) -> list[int]:
        return sorted(a for a in acts if not (27 <= a < 30))

    while not gt_for_v2.is_terminal:
        cp, stg = gt_for_v2.current_player, gt_for_v2.get_state_dict()["stage"]
        v2_gt_leg = sorted(gt_for_v2.get_legal_actions())
        v1_gt_leg = sorted(map_v2_turn_legal_to_v1(gt_for_v1.get_legal_actions()))
        if cp == seat_v2:
            assert sorted(gs_v2.get_legal_actions()) == v2_gt_leg
            assert _pub_acts(gs_v1.get_legal_actions()) == _pub_acts(v1_gt_leg)
        else:
            assert sorted(gs_v1.get_legal_actions()) == v1_gt_leg
            assert _pub_acts(gs_v2.get_legal_actions()) == _pub_acts(v2_gt_leg)
        if cp == seat_v1:
            a1 = _choose_action(gs_v1, v1_heur, sims, c_puct, v1_override)
            a2 = V2_PASS_ACTION if (stg == 0 and a1 == V1_PASS_ACTION) else a1
            if stg == 0 and is_buy_action(a1):
                t2_1, t1_1 = step_gt(a2)
                gs_v2.apply_observation(t2_1["action"], t2_1["events"], t2_1["public_snapshot"])
                t2_2, t1_2 = step_gt(V2_PAY_NORMAL)
                gs_v2.apply_observation(t2_2["action"], t2_2["events"], t2_2["public_snapshot"])
                v1_plies += 1
                gs_v1.apply_observation(a1, list(t1_1["events"]) + list(t1_2["events"]),
                                        v2_snap_to_v1(t1_2["public_snapshot"], v1_plies))
            else:
                t2, t1 = step_gt(a2)
                gs_v2.apply_observation(t2["action"], t2["events"], t2["public_snapshot"])
                v1_plies += 1
                cur_snap = v2_snap_to_v1(t1["public_snapshot"], v1_plies)
                gs_v1.apply_observation(a1, t1["events"], cur_snap)
                k_ret = gt_for_v1.get_state_dict()["pending_returns"]
                if gt_for_v1.get_state_dict()["stage"] == 1 and k_ret > 0:
                    toks: list[int] = []
                    for idx in range(k_ret):
                        ra = _choose_action(gs_v1, v1_heur, sims, c_puct, v1_override)
                        tok = ra - V1_RETURN_OFF
                        toks.append(tok)
                        v1_plies += 1
                        if idx < k_ret - 1:
                            cur_snap = make_v1_inter_return_snap(cur_snap, seat_v1, tok, v1_plies)
                            gs_v1.apply_observation(ra, [], cur_snap)
                        else:
                            t2_r, t1_r = step_gt(encode_v2_return_combo(toks))
                            gs_v2.apply_observation(t2_r["action"], t2_r["events"], t2_r["public_snapshot"])
                            gs_v1.apply_observation(ra, t1_r["events"], v2_snap_to_v1(t1_r["public_snapshot"], v1_plies))
        else:
            a2 = _choose_action(gs_v2, v2_heur, sims, c_puct, v2_override)
            a1_obs = V1_PASS_ACTION if (stg == 0 and a2 == V2_PASS_ACTION) else a2
            if stg == 0 and is_buy_action(a2):
                t2_1, t1_1 = step_gt(a2)
                gs_v2.apply_observation(t2_1["action"], t2_1["events"], t2_1["public_snapshot"])
                a2_pay = _choose_action(gs_v2, v2_heur, sims, c_puct, v2_override)
                pay_decisions += 1
                if a2_pay > V2_PAY_NORMAL:
                    gold_rep_count += 1
                t2_2, t1_2 = step_gt(a2_pay)
                gs_v2.apply_observation(t2_2["action"], t2_2["events"], t2_2["public_snapshot"])
                v1_plies += 1
                gs_v1.apply_observation(a1_obs, list(t1_1["events"]) + list(t1_2["events"]),
                                        v2_snap_to_v1(t1_2["public_snapshot"], v1_plies))
            else:
                t2, t1 = step_gt(a2)
                gs_v2.apply_observation(t2["action"], t2["events"], t2["public_snapshot"])
                v1_plies += 1
                cur_snap = v2_snap_to_v1(t1["public_snapshot"], v1_plies)
                gs_v1.apply_observation(a1_obs, t1["events"], cur_snap)
                if gt_for_v2.get_state_dict()["stage"] == 1 and gt_for_v2.get_state_dict()["pending_returns"] > 0:
                    a2_ret = _choose_action(gs_v2, v2_heur, sims, c_puct, v2_override)
                    toks = decode_v2_return_combo(a2_ret)
                    t2_r, t1_r = step_gt(a2_ret)
                    gs_v2.apply_observation(t2_r["action"], t2_r["events"], t2_r["public_snapshot"])
                    for idx, tok in enumerate(toks):
                        v1_plies += 1
                        ra = V1_RETURN_OFF + tok
                        if idx < len(toks) - 1:
                            cur_snap = make_v1_inter_return_snap(cur_snap, seat_v2, tok, v1_plies)
                            gs_v1.apply_observation(ra, [], cur_snap)
                        else:
                            gs_v1.apply_observation(ra, t1_r["events"], v2_snap_to_v1(t1_r["public_snapshot"], v1_plies))

    w = gt_for_v2.winner
    return {"winner": w, "v2_won": w == seat_v2, "v1_won": w == seat_v1, "draw": w < 0,
            "v2_plies": v2_plies, "v1_plies": v1_plies,
            "voluntary_gold_replacements": gold_rep_count, "v2_pay_decisions": pay_decisions}


def compute_elo_diff(score: float) -> float:
    if score <= 0.0:
        return float("-inf")
    if score >= 1.0:
        return float("inf")
    return 400.0 * math.log10(score / (1.0 - score))


def main() -> None:
    parser = argparse.ArgumentParser(description="Splendor V2 vs V1 cross-version arena")
    parser.add_argument("--model-v2", default="heuristic:rule_v1")
    parser.add_argument("--model-v1", default="games/splendor/model/splendor_tok_2p.onnx")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--c-puct", type=float, default=1.4)
    parser.add_argument("--seed-base", type=int, default=10000)
    args = parser.parse_args()

    w_v2, w_v1, draws, gold_reps, pay_cnt = 0, 0, 0, 0, 0
    for i in range(args.games):
        seed = args.seed_base + (i // 2)
        seat_v2 = i % 2
        res = run_match(args.model_v2, args.model_v1, seed=seed, sims=args.sims,
                        c_puct=args.c_puct, seat_v2=seat_v2)
        w_v2 += int(res["v2_won"])
        w_v1 += int(res["v1_won"])
        draws += int(res["draw"])
        gold_reps += int(res["voluntary_gold_replacements"])
        pay_cnt += int(res["v2_pay_decisions"])
        if (i + 1) % 5 == 0 or (i + 1) == args.games:
            tot = w_v2 + w_v1 + draws
            sc = (w_v2 + 0.5 * draws) / max(1, tot)
            print(f"[{i + 1}/{args.games}] V2={w_v2} D={draws} V1={w_v1} | "
                  f"V2_score={sc:.1%} | V2_gold_replace={gold_reps}/{pay_cnt}")

    tot = max(1, w_v2 + w_v1 + draws)
    score = (w_v2 + 0.5 * draws) / tot
    elo = compute_elo_diff(score)
    elo_str = f"{elo:+.1f}" if math.isfinite(elo) else ("+inf" if elo > 0 else "-inf")
    print(f"\nSummary ({tot} games, sims={args.sims}, c_puct={args.c_puct}):")
    print(f"  V2 ({args.model_v2}) vs V1 ({args.model_v1})")
    print(f"  W-D-L (V2): {w_v2}-{draws}-{w_v1} | WinRate={w_v2 / tot:.1%} | Score={score:.1%} | Elo={elo_str}")
    print(f"  V2 voluntary gold-for-gem replacements: {gold_reps} / {pay_cnt} purchases")


if __name__ == "__main__":
    main()
