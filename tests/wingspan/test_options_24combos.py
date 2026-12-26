#!/usr/bin/env python3
"""Phase 7A verification suite for all 24 BGA Wingspan option combinations (2 x 2 x 3 x 2)."""
from __future__ import annotations

from collections import Counter
import json
import numpy as np
import dinoboard_engine as eng
from training.game_ids import base_game_id

CATALOG = json.load(open("/home/administrator/wingspan_refs/verified_catalog.json", encoding="utf-8"))
BIRDS_CAT = CATALOG["birds"]
NEST_NAMES = ("bowl", "cavity", "ground", "platform")


def _eval_goal_from_fields(sess: eng.GameSession, p: int, gid: int) -> int:
    p_birds: list[tuple[int, int, int]] = []
    for h in range(3):
        for c in range(sess._read_field("hab_count", [p, h])):
            p_birds.append((
                sess._read_field("slot_bird", [p, h, c]),
                h,
                sess._read_field("slot_eggs", [p, h, c]),
            ))
    if 0 <= gid < 4:
        tn = NEST_NAMES[gid]
        return sum(e for bid, _, e in p_birds if BIRDS_CAT[bid]["nest_key"] in (tn, "wild"))
    if 4 <= gid < 7:
        return sum(1 for _, h, _ in p_birds if h == gid - 4)
    if gid == 7:
        return len(p_birds)
    if 8 <= gid < 12:
        tn = NEST_NAMES[gid - 8]
        return sum(1 for bid, _, e in p_birds if e >= 1 and BIRDS_CAT[bid]["nest_key"] in (tn, "wild"))
    if 12 <= gid < 15:
        return sum(e for _, h, e in p_birds if h == gid - 12)
    eh = [0, 0, 0]
    for _, h, e in p_birds:
        eh[h] += e
    return min(eh)

LANG_BONUSES = {0, 5, 12, 18}
BIG4_BIRDS = {53, 62, 76, 96}
WOOD_DUCK = 163
SWIFT_BIRDS = set(range(170, 180))
BGA_DEFAULT = (0, 1, 2, 1)


def _opt_tuple(st: dict) -> tuple[int, int, int, int]:
    return (
        int(st["goal_board_type"]),
        int(st["include_lang_bonuses"]),
        int(st["powerful_birds_mode"]),
        int(st["include_swift_start"]),
    )


def _banned_sets(opt: tuple[int, int, int, int]) -> tuple[set[int], set[int]]:
    _, lb, pb, ss = opt
    banned_bonuses = set(LANG_BONUSES) if lb == 0 else set()
    banned_birds: set[int] = set()
    if pb >= 1:
        banned_birds |= BIG4_BIRDS
    if pb >= 2:
        banned_birds.add(WOOD_DUCK)
    if ss == 0:
        banned_birds |= SWIFT_BIRDS
    return banned_birds, banned_bonuses


def _all_state_birds_and_bonuses(st: dict) -> tuple[set[int], set[int]]:
    p0, p1 = st["players"][0], st["players"][1]
    birds = (
        set(p0["hand"]) | set(p1["hand"])
        | set(p0["setup_dealt_birds"]) | set(p1["setup_dealt_birds"])
        | set(p0["board_birds"]) | set(p1["board_birds"])
        | {b for b in st["tray_birds"] if b >= 0}
        | {b for b in st["display_birds"] if b >= 0}
        | set(st["_test_bird_deck"]) | set(st["_test_bird_discard"])
    )
    if st["pending_bird"] >= 0:
        birds.add(st["pending_bird"])
    bonuses = (
        set(p0["bonuses"]) | set(p1["bonuses"])
        | set(p0["setup_dealt_bonuses"]) | set(p1["setup_dealt_bonuses"])
        | set(p0["pending_bonus_choices"]) | set(p1["pending_bonus_choices"])
        | set(st["_test_bonus_deck"]) | set(st["_test_bonus_discard"])
    )
    return birds, bonuses


def test_game_id_variants_and_1000_seed_option_distribution() -> None:
    assert base_game_id("wingspan") == "wingspan"
    assert base_game_id("wingspan_bga") == "wingspan"

    # 1. "wingspan_bga" is 100% BGA default (0, 1, 2, 1); "wingspan_full180" is 100% (0, 1, 0, 1).
    for s in range(50):
        st_bga = eng.GameSession("wingspan_bga", seed=s).get_state_dict()
        assert _opt_tuple(st_bga) == BGA_DEFAULT
        st_180 = eng.GameSession("wingspan_full180", seed=s).get_state_dict()
        assert _opt_tuple(st_180) == (0, 1, 0, 1)

    # 2. "wingspan" covers all 24 combinations across 1,000 seeds (~55-60% BGA default).
    counts: Counter[tuple[int, int, int, int]] = Counter()
    for s in range(1000):
        st = eng.GameSession("wingspan", seed=s).get_state_dict()
        counts[_opt_tuple(st)] += 1

    assert len(counts) == 24, f"Expected all 24 option combos in 1000 seeds, got {len(counts)}: {counts}"
    bga_frac = counts[BGA_DEFAULT] / 1000.0
    assert 0.50 <= bga_frac <= 0.66, f"Unexpected BGA default share: {bga_frac:.3f}"


def test_all_24_option_combinations_rule_v1_belief_encoder_and_blue_scoring() -> None:
    # Locate 2 distinct seeds for every one of the 24 option combinations.
    combo_seeds: dict[tuple[int, int, int, int], list[int]] = {}
    seed_cursor = 0
    while len(combo_seeds) < 24 or any(len(v) < 2 for v in combo_seeds.values()):
        opt = _opt_tuple(eng.GameSession("wingspan", seed=seed_cursor).get_state_dict())
        if len(combo_seeds.setdefault(opt, [])) < 2:
            combo_seeds[opt].append(seed_cursor)
        seed_cursor += 1
        assert seed_cursor < 5000

    for opt, seeds in sorted(combo_seeds.items()):
        gb, lb, pb, ss = opt
        banned_birds, banned_bonuses = _banned_sets(opt)
        exp_bird_cnt = 180 - len(banned_birds)
        exp_bonus_cnt = 26 - len(banned_bonuses)

        for idx, s in enumerate(seeds):
            # Verify randomize_unseen samples across setup & midgame NEVER violate bird/bonus exclusions.
            if idx == 0:
                for plies in (0, 3, 25, 70):
                    tr = eng.test_belief_tracker("wingspan", seed=s, plies=plies, randomize_trials=4)
                    for ts in tr["trial_states"]:
                        assert _opt_tuple(ts) == opt
                        t_birds, t_bonuses = _all_state_birds_and_bonuses(ts)
                        assert not (t_birds & banned_birds), f"opt={opt}: banned bird in randomize_unseen!"
                        assert not (t_bonuses & banned_bonuses), f"opt={opt}: banned bonus in randomize_unseen!"
                        assert len(t_bonuses) == exp_bonus_cnt

            # Play full game with rule_v1 + check WingspanEncoder & exact Blue/Green round-end scoring!
            sess = eng.GameSession("wingspan", seed=s)
            init_birds, init_bonuses = _all_state_birds_and_bonuses(sess.get_state_dict())
            assert len(init_birds) == exp_bird_cnt and not (init_birds & banned_birds)
            assert len(init_bonuses) == exp_bonus_cnt and not (init_bonuses & banned_bonuses)

            prev_round = 0
            while not sess.is_terminal:
                cur = sess.current_player
                st = sess.get_state_dict()
                if sess._read_field("ply", []) in (0, 6, 40, 95):
                    tok_dim = int(eng.game_metadata("wingspan")["token_layout"]["token_dim"])
                    tok = np.asarray(sess._encode(cur)["features"], dtype=np.float32).reshape(-1, tok_dim)
                    assert np.all(np.isfinite(tok))
                    # kTokGlobal f[38..41] = tok[0, 42..45] must match (gb, lb, pb/2, ss)
                    assert np.isclose(tok[0, 42], float(gb))
                    assert np.isclose(tok[0, 43], float(lb))
                    assert np.isclose(tok[0, 44], float(pb) / 2.0)
                    assert np.isclose(tok[0, 45], float(ss))

                act = sess.get_heuristic_action("rule_v1", 0.0)["action"]
                assert act in sess.get_legal_actions()
                sess.apply_action(act)
                st_after = sess.get_state_dict()
                birds_now, bonuses_now = _all_state_birds_and_bonuses(st_after)
                assert not (birds_now & banned_birds) and not (bonuses_now & banned_bonuses)
                if gb == 1 and st_after["round"] > prev_round:
                    r_scored = prev_round
                    for p in range(2):
                        pts = sess._read_field("round_goal_pts", [p, r_scored])
                        assert 0 <= pts <= 5, f"Blue board awarded {pts} outside [0, 5]!"
                    prev_round = st_after["round"]

            # Direct exact check of Blue board R4 goal pts == min(5, R4 progress) on terminal state!
            if gb == 1:
                g_r4 = sess._read_field("round_goals", [3])
                for p in range(2):
                    pts_r4 = sess._read_field("round_goal_pts", [p, 3])
                    cnt = _eval_goal_from_fields(sess, p, g_r4)
                    assert pts_r4 == min(5, max(0, cnt)), (
                        f"Blue R4 goal {g_r4}: {pts_r4} != min(5, {cnt})"
                    )
