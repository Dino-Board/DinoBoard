#!/usr/bin/env python3
"""Phase 3C: Real BGA 2-Player Replay Trace & Scoring Verifier (2,000 games, 4 presets).

Verifies DinoBoard Wingspan C++ rules & scoring specs against real 2P BGA Arena games
sampled across all 4 `(powerful_birds, swift_start_birds)` option presets in `setup.csv`:
1. Preset deck-ban compliance (Big-4, Wood Duck, Swift Start) & 4 distinct physical goal tiles.
2. Setup `kept_birds + kept_food == 5` and `play + food + eggs + cards == 26` turns per seat.
3. Every played bird's habitat mask legality, `[0,1,1,2,2]` column egg cost, exact AND/OR/wild/
   2-for-1 food payment satisfiability, and `final_eggs <= egg_limit`.
4. All 4 round-goal payouts (`ScoreGreenGoal2P`) + Round-4 final board goal count exactness.
5. Every `bonus_score` event in `moves.csv` against C++ `BonusSpec` + sum == `vp_bonus`.
6. Exact 6-part VP breakdown (`birds + bonus + goals + eggs + cached + tucked == final_score`)
   and `unused_food` (`final_food` / `score_aux`) tiebreaker outcome.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import time
import typing

REPLAY_DIR = Path("/home/administrator/wingspan_refs/bga_replays/wingspan")
CATALOG_PATH = Path("/home/administrator/wingspan_refs/verified_catalog.json")

EGG_COL_COST = (0, 1, 1, 2, 2)
HAB_IDX = {"forest": 0, "grassland": 1, "wetland": 2}
NEST_NAMES = ("bowl", "cavity", "ground", "platform")


def score_green_goal_2p(round_idx: int, v0: int, v1: int) -> tuple[int, int]:
    p1 = (4, 5, 6, 7)[round_idx]
    p2 = (1, 2, 3, 4)[round_idx]
    if v0 <= 0 and v1 <= 0:
        return (0, 0)
    if v0 == v1:
        tie = (p1 + p2) // 2
        return (tie, tie)
    if v0 > v1:
        return (p1, p2 if v1 > 0 else 0)
    return (p2 if v0 > 0 else 0, p1)


def payment_satisfies_cost(bird_spec: dict[str, typing.Any], paid: list[int]) -> tuple[bool, bool]:
    """Returns `(satisfies_cost, is_exact_no_overpay)` matching C++ `can_afford_bird_food`
    and `exact_payment_meets` in `wingspan_rules.cpp` (BGA's UI checkbox allows human players
    to occasionally select an extra token when clicking 2-for-1 substitutions).
    """
    need = bird_spec["food_cost"]
    tot = sum(paid)
    if bird_spec["is_or_cost"]:
        if sum(need) == 0:
            return (True, tot == 0)
        has_listed = any(need[i] > 0 and paid[i] >= 1 for i in range(5))
        non_listed = sum(paid[i] for i in range(5) if need[i] == 0)
        sat = has_listed or (non_listed >= 2) or (tot >= 2)
        exact = (tot == 1 and has_listed) or (tot == 2 and not has_listed)
        return (sat, exact)
    s = sum(need)
    wild = int(bird_spec["wild_food_cost"])
    max_match = sum(min(need[i], paid[i]) for i in range(5))
    m = min(s, max_match)
    req = 2 * s + wild - m
    return (tot >= req, tot == req)


def eval_goal_board(
    p_birds: list[tuple[int, int, int]],
    goal_id: int,
    birds_cat: list[dict[str, typing.Any]],
) -> int:
    if 0 <= goal_id < 4:
        tn = NEST_NAMES[goal_id]
        return sum(e for bid, _, e in p_birds if birds_cat[bid]["nest_key"] in (tn, "wild"))
    if 4 <= goal_id < 7:
        th = goal_id - 4
        return sum(1 for _, h, _ in p_birds if h == th)
    if goal_id == 7:
        return len(p_birds)
    if 8 <= goal_id < 12:
        tn = NEST_NAMES[goal_id - 8]
        return sum(1 for bid, _, e in p_birds if e >= 1 and birds_cat[bid]["nest_key"] in (tn, "wild"))
    if 12 <= goal_id < 15:
        th = goal_id - 12
        return sum(e for _, h, e in p_birds if h == th)
    if goal_id == 15:
        eh = [0, 0, 0]
        for _, h, e in p_birds:
            eh[h] += e
        return min(eh)
    raise ValueError(f"Unknown goal_id={goal_id}")


def eval_bonus_board(
    p_birds: list[tuple[int, int, int]],
    final_hand: int,
    bonus_spec: dict[str, typing.Any],
) -> int:
    kid = bonus_spec["kind_id"]
    if kid == 0:
        bmask = bonus_spec["bird_mask"]
        q = sum(1 for bid, _, _ in p_birds if (bmask[bid >> 6] & (1 << (bid & 63))) != 0)
    elif kid == 1:
        q = sum(1 for _, _, e in p_birds if e >= 4)
    elif kid == 2:
        hc = [0, 0, 0]
        for _, h, _ in p_birds:
            hc[h] += 1
        q = min(hc)
    elif kid == 3:
        q = sum(1 for _, _, e in p_birds if e >= 1)
    else:
        q = final_hand

    if bonus_spec["per_bird_vp"] > 0:
        return q * int(bonus_spec["per_bird_vp"])
    if bonus_spec["tier2_min"] > 0 and q >= bonus_spec["tier2_min"]:
        return int(bonus_spec["tier2_vp"])
    if bonus_spec["tier1_min"] > 0 and q >= bonus_spec["tier1_min"]:
        return int(bonus_spec["tier1_vp"])
    return 0


def verify_bga_sample(num_games: int = 2000, seed: int = 202603, check_moves_bonus: bool = True) -> dict[str, typing.Any]:
    """Sample `num_games` completed 2P Green Goal Board games across all 4 BGA setup presets
    and verify 100% rules/cost/goal/bonus/6-part-VP/tiebreak invariants.
    """
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    birds_cat: list[dict[str, typing.Any]] = cat["birds"]
    bonuses_cat: list[dict[str, typing.Any]] = cat["bonuses"]
    bonus_by_name = {b["name"]: b for b in bonuses_cat}

    # 1. Scan setup.csv for 2P Green Goal Board tables grouped by (powerful_birds, swift_start_birds)
    presets_tids: dict[tuple[str, str], list[str]] = defaultdict(list)
    preset_of_tid: dict[str, tuple[str, str]] = {}
    setup_winner: dict[str, str] = {}
    with (REPLAY_DIR / "setup.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["num_players"] == "2" and row["goal_board"] == "Green":
                tid = row["table_id"]
                key = (row["powerful_birds"], row["swift_start_birds"])
                presets_tids[key].append(tid)
                preset_of_tid[tid] = key
                setup_winner[tid] = row["winner_player_id"]

    assert len(presets_tids) == 4, f"Expected 4 2P Green presets, got {list(presets_tids.keys())}"

    # Pre-filter to completed 26-turn games (exclude mid-game concessions/timeouts) via fast line scan
    p_rows_all: dict[str, list[list[str]]] = defaultdict(list)
    with (REPLAY_DIR / "player_results.csv").open(encoding="utf-8") as f:
        hdr = next(csv.reader(f))
        idx_map = {k: i for i, k in enumerate(hdr)}
        i_tid = idx_map["table_id"]
        i_t0, i_t1, i_t2, i_t3 = (
            idx_map["turns_play_bird"],
            idx_map["turns_gain_food"],
            idx_map["turns_lay_eggs"],
            idx_map["turns_draw_cards"],
        )
        for row in csv.reader(f):
            tid = row[i_tid]
            if tid in preset_of_tid:
                p_rows_all[tid].append(row)

    completed_by_preset: dict[tuple[str, str], list[str]] = {}
    for key, tids in presets_tids.items():
        comp = [
            tid
            for tid in tids
            if len(p_rows_all[tid]) == 2
            and all(
                int(r[i_t0]) + int(r[i_t1]) + int(r[i_t2]) + int(r[i_t3]) == 26
                for r in p_rows_all[tid]
            )
        ]
        completed_by_preset[key] = comp

    # Stratified allocation across all 4 presets totaling exactly `num_games`
    rng = random.Random(seed)
    rem_need = num_games
    rem_keys = sorted(completed_by_preset.keys(), key=lambda k: len(completed_by_preset[k]))
    sampled_tids: set[str] = set()
    preset_counts: dict[str, int] = {}
    for idx_k, key in enumerate(rem_keys):
        pool = completed_by_preset[key]
        quota = rem_need // (len(rem_keys) - idx_k)
        take = min(len(pool), quota)
        chosen = rng.sample(pool, take) if take < len(pool) else list(pool)
        sampled_tids.update(chosen)
        preset_counts[f"{key[0]} | {key[1]}"] = len(chosen)
        rem_need -= len(chosen)
    assert len(sampled_tids) == num_games, f"Sampled {len(sampled_tids)} != {num_games}"

    # 2. Load birds.csv and round_goals.csv ONLY for sampled_tids (fast prefix skip)
    played_birds: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
    bird_vp_sum: Counter[tuple[str, str]] = Counter()
    egg_vp_sum: Counter[tuple[str, str]] = Counter()
    cache_vp_sum: Counter[tuple[str, str]] = Counter()
    tuck_vp_sum: Counter[tuple[str, str]] = Counter()
    total_bird_plays_checked = 0
    exact_pay_cnt = 0

    with (REPLAY_DIR / "birds.csv").open(encoding="utf-8") as f:
        b_hdr = {k: i for i, k in enumerate(next(csv.reader(f)))}
        for line in f:
            tid_prefix = line.split(",", 1)[0]
            if tid_prefix not in sampled_tids:
                continue
            row = next(csv.reader([line]))
            tid, pid = row[b_hdr["table_id"]], row[b_hdr["player_id"]]
            bid = int(row[b_hdr["bird_id"]])
            spec = birds_cat[bid]
            pwr_opt, swift_opt = preset_of_tid[tid]
            assert bid not in (53, 62, 76, 96), f"{tid}: banned Big-4 bird {bid}"
            if "Wood Duck" in pwr_opt:
                assert bid != 163, f"{tid}: banned Wood Duck {bid}"
            if swift_opt == "Do not use":
                assert bid < 170, f"{tid}: unexpected Swift Start bird {bid}"

            hab_i = HAB_IDX[row[b_hdr["habitat"]]]
            fhab_i = HAB_IDX[row[b_hdr["final_habitat"]]]
            assert (spec["habitat_mask"] & (1 << hab_i)) != 0, f"{tid}: illegal habitat for {bid}"
            assert (spec["habitat_mask"] & (1 << fhab_i)) != 0, f"{tid}: illegal final_habitat for {bid}"

            col = int(row[b_hdr["column"]])
            assert 1 <= col <= 5
            assert int(row[b_hdr["cost_eggs"]]) == EGG_COL_COST[col - 1], f"{tid}: egg cost mismatch"

            paid = [
                int(row[b_hdr["cost_invertebrate"]]),
                int(row[b_hdr["cost_seed"]]),
                int(row[b_hdr["cost_fish"]]),
                int(row[b_hdr["cost_fruit"]]),
                int(row[b_hdr["cost_rodent"]]),
            ]
            sat, is_exact = payment_satisfies_cost(spec, paid)
            assert sat, f"{tid}: unaffordable food payment {paid} for bird {bid}"
            if is_exact:
                exact_pay_cnt += 1

            fe = int(row[b_hdr["final_eggs"]])
            fc = int(row[b_hdr["final_cached"]])
            ft = int(row[b_hdr["final_tucked"]])
            vp = int(row[b_hdr["vp"]])
            assert 0 <= fe <= spec["egg_limit"] and vp == spec["vp"]

            played_birds[(tid, pid)].append((bid, fhab_i, fe))
            bird_vp_sum[(tid, pid)] += vp
            egg_vp_sum[(tid, pid)] += fe
            cache_vp_sum[(tid, pid)] += fc
            tuck_vp_sum[(tid, pid)] += ft
            total_bird_plays_checked += 1


    # 3. Verify all 4 round-goal scores (`ScoreGreenGoal2P`) + R4 board goal counts
    rg_rows: dict[tuple[str, int], list[tuple[str, int, int, int]]] = defaultdict(list)
    with (REPLAY_DIR / "round_goals.csv").open(encoding="utf-8") as f:
        g_hdr = {k: i for i, k in enumerate(next(csv.reader(f)))}
        for line in f:
            if line.split(",", 1)[0] not in sampled_tids:
                continue
            row = next(csv.reader([line]))
            tid = row[g_hdr["table_id"]]
            r_num = int(row[g_hdr["round_number"]])
            gid = int(row[g_hdr["goal_id"]])
            pid = row[g_hdr["player_id"]]
            val = 0 if row[g_hdr["position"]] == "" else int(row[g_hdr["value"]])
            pts = int(row[g_hdr["points"]])
            rg_rows[(tid, r_num)].append((pid, gid, val, pts))

    goal_vp_sum: Counter[tuple[str, str]] = Counter()
    total_goals_checked = 0
    for tid in sampled_tids:
        seen_tiles: set[int] = set()
        for r_num in (1, 2, 3, 4):
            entries = rg_rows[(tid, r_num)]
            assert len(entries) == 2, f"{tid} R{r_num}: expected 2 goal rows, got {len(entries)}"
            (p0, g0, v0, pts0), (p1, g1, v1, pts1) = entries
            assert g0 == g1
            seen_tiles.add(g0 & 7)
            exp0, exp1 = score_green_goal_2p(r_num - 1, v0, v1)
            assert (pts0, pts1) == (exp0, exp1), (
                f"{tid} R{r_num} g={g0}: ({pts0},{pts1}) != ScoreGreenGoal2P({v0},{v1})=({exp0},{exp1})"
            )
            if r_num == 4:
                assert eval_goal_board(played_birds[(tid, p0)], g0, birds_cat) == v0
                assert eval_goal_board(played_birds[(tid, p1)], g0, birds_cat) == v1
            goal_vp_sum[(tid, p0)] += pts0
            goal_vp_sum[(tid, p1)] += pts1
            total_goals_checked += 2
        assert len(seen_tiles) == 4, f"{tid}: duplicate physical goal tile side co-occurrence!"

    # 4. Verify player_results.csv setup, turn counts, bonus cards, 6-part VP, and tiebreaker
    final_hands: dict[tuple[str, str], int] = {}
    for tid in sampled_tids:
        rows = p_rows_all[tid]
        assert len(rows) == 2
        seat_keys: list[tuple[int, int]] = []
        seat_ranks: list[int] = []
        for r in rows:
            pid = r[idx_map["player_id"]]
            fh = int(r[idx_map["final_hand"]])
            final_hands[(tid, pid)] = fh

            kept_birds = int(r[idx_map["starting_birds_kept"]])
            s_food_str = r[idx_map["starting_food"]].strip()
            kept_food = len([x for x in s_food_str.split(";") if x]) if s_food_str else 0
            assert kept_birds + kept_food == 5, f"{tid} P{pid}: setup {kept_birds}+{kept_food} != 5"

            turns_tot = (
                int(r[idx_map["turns_play_bird"]])
                + int(r[idx_map["turns_gain_food"]])
                + int(r[idx_map["turns_lay_eggs"]])
                + int(r[idx_map["turns_draw_cards"]])
            )
            assert turns_tot == 26, f"{tid} P{pid}: total turns {turns_tot} != 26"
            assert int(r[idx_map["num_birds"]]) == len(played_birds[(tid, pid)])

            bcards_s = r[idx_map["bonus_cards"]].strip()
            bcard_names = [x.strip() for x in bcards_s.split(";") if x.strip()] if bcards_s else []
            calc_bonus_vp = sum(
                eval_bonus_board(played_birds[(tid, pid)], fh, bonus_by_name[bn]) for bn in bcard_names
            )

            vp_birds = int(r[idx_map["vp_birds"]])
            vp_bonus = int(r[idx_map["vp_bonus"]])
            vp_goals = int(r[idx_map["vp_goals"]])
            vp_eggs = int(r[idx_map["vp_eggs"]])
            vp_cached = int(r[idx_map["vp_cached"]])
            vp_tucked = int(r[idx_map["vp_tucked"]])
            f_score = int(r[idx_map["final_score"]])
            f_food = int(r[idx_map["final_food"]])
            s_aux = int(r[idx_map["score_aux"]])

            assert bird_vp_sum[(tid, pid)] == vp_birds
            assert calc_bonus_vp == vp_bonus, f"{tid} P{pid}: bonus {calc_bonus_vp} != {vp_bonus}"
            assert goal_vp_sum[(tid, pid)] == vp_goals
            assert egg_vp_sum[(tid, pid)] == vp_eggs
            assert cache_vp_sum[(tid, pid)] == vp_cached
            assert tuck_vp_sum[(tid, pid)] == vp_tucked
            assert vp_birds + vp_bonus + vp_goals + vp_eggs + vp_cached + vp_tucked == f_score
            assert s_aux == f_food, f"{tid} P{pid}: score_aux {s_aux} != final_food {f_food}"

            seat_keys.append((f_score, f_food))
            seat_ranks.append(int(r[idx_map["final_rank"]]))

        if seat_keys[0] > seat_keys[1]:
            assert seat_ranks == [1, 2], f"{tid}: tiebreak rank mismatch {seat_keys} -> {seat_ranks}"
        elif seat_keys[1] > seat_keys[0]:
            assert seat_ranks == [2, 1], f"{tid}: tiebreak rank mismatch {seat_keys} -> {seat_ranks}"
        else:
            assert seat_ranks == [1, 1], f"{tid}: shared tie rank mismatch {seat_keys} -> {seat_ranks}"

    # 5. Verify individual `bonus_score` move events in moves.csv
    bonus_events_checked = 0
    if check_moves_bonus:
        proc = subprocess.Popen(
            ["grep", "-F", ",bonus_score,", str(REPLAY_DIR / "moves.csv")],
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.split(",", 1)[0] not in sampled_tids:
                continue
            row = next(csv.reader([line]))
            if row[9] != "bonus_score":
                continue
            tid, pid, bname, actual_vp = row[0], row[6], row[13], int(row[30])
            pred_vp = eval_bonus_board(
                played_birds[(tid, pid)], final_hands[(tid, pid)], bonus_by_name[bname]
            )
            assert pred_vp == actual_vp, f"{tid} P{pid} {bname}: pred {pred_vp} != {actual_vp}"
            bonus_events_checked += 1
        proc.wait()

    return {
        "games": len(sampled_tids),
        "presets": preset_counts,
        "bird_plays": total_bird_plays_checked,
        "exact_payments": exact_pay_cnt,
        "goal_rows": total_goals_checked,
        "bonus_events": bonus_events_checked,
    }


def test_bga_replays_verify_200() -> None:
    """Fast pytest suite (<2s): 200 real 2P BGA games across all 4 presets (0 failures)."""
    t0 = time.time()
    res = verify_bga_sample(num_games=200, seed=202603, check_moves_bonus=True)
    dt = time.time() - t0
    assert res["games"] == 200 and len(res["presets"]) == 4
    print(f"Pytest 200 real BGA games PASS in {dt:.2f}s: {res}")


def main() -> None:
    n = int(os.environ.get("WINGSPAN_BGA_GAMES", "2000"))
    t0 = time.time()
    res = verify_bga_sample(num_games=n, seed=202603, check_moves_bonus=True)
    dt = time.time() - t0
    print(
        f"PASS: {res['games']}/{n} real 2P BGA Arena games verified (0 failures) in {dt:.2f}s!\n"
        f"  presets={res['presets']}\n"
        f"  bird_plays_verified={res['bird_plays']}, round_goal_rows_verified={res['goal_rows']}, "
        f"bonus_score_events_verified={res['bonus_events']}"
    )


if __name__ == "__main__":
    main()
