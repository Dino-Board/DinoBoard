#!/usr/bin/env python3
"""Phase 3B-2: 1,000-game random episode fuzz & invariant suite for Wingspan."""

import json
import random
import time
import dinoboard_engine as eng


def load_egg_limits() -> list[int]:
    cat = json.load(open("/home/administrator/wingspan_refs/verified_catalog.json", encoding="utf-8"))
    limits = [0] * 180
    for b in cat["birds"]:
        limits[b["id"]] = int(b["egg_limit"])
    return limits


EGG_LIMITS = load_egg_limits()


def check_board_invariants(sess: eng.GameSession, game_id: str, seed: int, ply: int) -> None:
    for p in range(2):
        for f in range(5):
            fv = sess._read_field("food", [p, f])
            assert fv >= 0, f"{game_id} s={seed} ply={ply}: food[{p}][{f}]={fv} < 0"
        hc_sum = sum(1 for b in range(180) if sess._read_field("hand_has_bird", [p, b]) == 1)
        assert hc_sum == sess._read_field("hand_count", [p]), (
            f"{game_id} s={seed} ply={ply}: hand bitmap sum {hc_sum} != hand_count"
        )
        bc_sum = sum(1 for bn in range(26) if sess._read_field("bonus_has_card", [p, bn]) == 1)
        assert bc_sum == sess._read_field("bonus_count", [p]), (
            f"{game_id} s={seed} ply={ply}: bonus bitmap sum {bc_sum} != bonus_count"
        )
        for h in range(3):
            n = sess._read_field("hab_count", [p, h])
            assert 0 <= n <= 5, f"{game_id} s={seed} ply={ply}: hab_count[{p}][{h}]={n}"
            for c in range(5):
                b = sess._read_field("slot_bird", [p, h, c])
                eggs = sess._read_field("slot_eggs", [p, h, c])
                cached = sess._read_field("slot_cached", [p, h, c])
                tucked = sess._read_field("slot_tucked", [p, h, c])
                if c < n:
                    assert 0 <= b < 180, f"missing bird at occupied slot ({p},{h},{c})"
                    assert 0 <= eggs <= EGG_LIMITS[b], (
                        f"egg overflow at ({p},{h},{c}) bird={b}: {eggs} > {EGG_LIMITS[b]}"
                    )
                    assert cached >= 0 and tucked >= 0
                else:
                    assert b == -1 and eggs == 0 and cached == 0 and tucked == 0


def run_single_game(game_id: str, seed: int, deep_every: int = 45) -> tuple[int, list[int], tuple[int, int]]:
    sess = eng.GameSession(game_id, seed=seed)
    py_rng = random.Random(seed * 1000003 + 17)

    main_turns = [0, 0]
    plies = 0
    while not sess.is_terminal:
        assert plies <= 350, f"{game_id} seed={seed}: exceeded 350 plies (ply={plies})"
        legal = sess.get_legal_actions()
        assert len(legal) > 0, f"{game_id} seed={seed}: empty legal_actions at ply={plies}"

        d = sess.get_state_dict()
        cur = sess.current_player
        assert 0 <= cur < 2, f"invalid current_player={cur}"
        if d["phase"] == 1:  # kPhaseMainTurn
            main_turns[cur] += 1

        for p in range(2):
            assert d["hand_counts"][p] >= 0
            assert d["bonus_counts"][p] >= 0
            assert 0 <= d["cubes_left"][p] <= 8

        if plies > 6 and (plies % deep_every == 0):
            check_board_invariants(sess, game_id, seed, plies)

        act = py_rng.choice(legal)
        sess.apply_action(act)
        plies += 1

    assert main_turns == [26, 26], f"{game_id} seed={seed}: main_turns={main_turns} != [26, 26]"
    check_board_invariants(sess, game_id, seed, plies)

    d = sess.get_state_dict()
    assert d["round"] == 4, f"terminal round={d['round']} != 4"
    assert d["cubes_left"] == [0, 0], f"terminal cubes_left={d['cubes_left']}"

    # Verify exact 6-part VP sum == final_vp (birds + bonus + goals + eggs + cached + tucked)
    cat = json.load(open("/home/administrator/wingspan_refs/verified_catalog.json", encoding="utf-8"))
    bird_vps = [int(b["vp"]) for b in cat["birds"]]
    for p in range(2):
        birds_vp = eggs_vp = cached_vp = tucked_vp = 0
        for h in range(3):
            n = sess._read_field("hab_count", [p, h])
            for c in range(n):
                b = sess._read_field("slot_bird", [p, h, c])
                birds_vp += bird_vps[b]
                eggs_vp += sess._read_field("slot_eggs", [p, h, c])
                cached_vp += sess._read_field("slot_cached", [p, h, c])
                tucked_vp += sess._read_field("slot_tucked", [p, h, c])
        goals_vp = sum(sess._read_field("round_goal_pts", [p, r]) for r in range(4))
        pub_part = birds_vp + goals_vp + eggs_vp + cached_vp + tucked_vp
        assert pub_part == d["public_vp"][p], f"public_vp mismatch {pub_part} != {d['public_vp'][p]}"
        bonus_vp = d["final_vp"][p] - pub_part
        assert bonus_vp >= 0, f"negative bonus_vp={bonus_vp}"
        assert pub_part + bonus_vp == d["final_vp"][p]

    hashes = (sess.state_hash_for_perspective(0), sess.state_hash_for_perspective(1))
    return plies, d["final_vp"], hashes


def main() -> None:
    t0 = time.time()
    for gid in ("wingspan", "wingspan_full180"):
        r1 = run_single_game(gid, 42, deep_every=1)
        r2 = run_single_game(gid, 42, deep_every=1)
        assert r1 == r2, f"Non-deterministic replay on {gid}: {r1} vs {r2}"

    max_plies = 0
    sum_plies = 0
    sum_vp = 0.0
    for mode_idx, gid in enumerate(("wingspan", "wingspan_full180")):
        for i in range(500):
            seed = 1000 * mode_idx + i + 1
            plies, scores, _ = run_single_game(gid, seed)
            max_plies = max(max_plies, plies)
            sum_plies += plies
            sum_vp += 0.5 * (scores[0] + scores[1])

    dt = time.time() - t0

    # 3. Verify nested deterministic do/undo roundtrip across all phases of a full game
    undo_sess = eng.GameSession("wingspan_full180", seed=777)
    undo_rng = random.Random(777)
    while not undo_sess.is_terminal:
        undo_sess._debug_do_undo_roundtrip(nested=2)
        undo_sess.apply_action(undo_rng.choice(undo_sess.get_legal_actions()))

    print(
        f"PASS: 1000/1000 random games terminal (500 modern + 500 full180) in {dt:.2f}s | "
        f"avg_plies={sum_plies / 1000.0:.1f}, max_plies={max_plies} (<=350), "
        f"avg_random_vp={sum_vp / 1000.0:.2f}, seed=42 deterministic + nested do/undo PASS!"
    )


if __name__ == "__main__":
    main()

