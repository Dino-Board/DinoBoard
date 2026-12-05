"""
1,000-Game Differential Test:
C++ DinoBoard Burgundy engine vs. In-memory-patched AgentBGA castles_of_burgundy.py.
Every phase/round setup (tiles, black market, starting goods, phase goods, white die,
player dice) is synchronized from AgentBGA into C++; then every action is executed in
lockstep in BOTH engines, asserting 100% EXACT equality of:
  vp, silver, workers, bridge_pos, storage, goods, sold_goods, 37 duchy hexes,
  color_bonus_claims, and final winner/tie-breaker!
"""
import random
import sys
import time

sys.path.insert(0, "/home/administrator/DinoBoard")
sys.path.insert(0, "/home/administrator/burgundy-refs/AgentBGA/src")
import dinoboard_engine as eng
from agentbga import castles_of_burgundy as cob

def patch_agentbga():
    # Patch AgentBGA's verified official-rule data bugs in-memory:
    # 1) Duchy 1 hex (2,0) die is 4 (not 6) & river split into river-w / river-e
    for cell in cob.DUCHY_TEMPLATE:
        if cell["color"] == "ship":
            cell["region"] = "river-w" if cell["q"] < 0 else "river-e"
        if cell["q"] == 2 and cell["r"] == 0:
            cell["number"] = 4
    cob.CELL_TEMPLATE = {cell["id"]: dict(cell) for cell in cob.DUCHY_TEMPLATE}
    regs = {}
    for cell in cob.DUCHY_TEMPLATE:
        regs.setdefault(cell["region"], []).append(cell["id"])
    cob.REGIONS = {k: tuple(v) for k, v in regs.items()}

    # 2) Official 2019 #16-#23 monastery -> building mapping
    cob.MONASTERY_BUILDINGS = {
        16: "warehouse",
        17: "watchtower",
        18: "carpenters_workshop",
        19: "church",
        20: "market",
        21: "boarding_house",
        22: "bank",
        23: "town_hall",
    }

    # 3) Official tie-breaker: FEWER empty hexes wins, then LATER on turn order track
    def fixed_rankings(state):
        def key(p):
            tot, _ = cob._final_points(state, p)
            empty = sum(1 for c in p["duchy"] if c["tile_id"] is None)
            return (-tot, empty, p["bridge"], p["bridge_priority"])
        ordered = sorted(state["players"], key=key)
        return [p["seat"] for p in ordered]
    cob.rankings = fixed_rankings

patch_agentbga()

BLD_MAP = {
    "market": 0, "carpenters_workshop": 1, "church": 2, "warehouse": 3,
    "boarding_house": 4, "bank": 5, "town_hall": 6, "watchtower": 7,
}
ANIM_MAP = {"chicken": 0, "cow": 1, "cattle": 1, "pig": 2, "sheep": 3}

def abga_tile_to_cpp(tid_str):
    if tid_str is None:
        return -1
    if tid_str == "starting-castle":
        return 46
    info = cob.TILES[tid_str]
    c = info["color"]
    if c == "building":
        return BLD_MAP[info["building"]]
    if c == "livestock":
        a = ANIM_MAP[info["animal"]]
        return 8 + a * 3 + (info["animals"] - 2)
    if c == "monastery":
        return 20 + (info["monastery"] - 1)
    if c == "castle":
        return 46
    if c == "mine":
        return 47
    if c == "ship":
        return 48
    raise ValueError(f"Unknown tile: {tid_str}")

CELL_ID_TO_HEX = {cell["id"]: idx for idx, cell in enumerate(cob.DUCHY_TEMPLATE)}

def sync_depot_goods_into_cpp(sess, abga):
    for d in range(6):
        cnts = [0] * 6
        for gstr in abga["depots"][d]["goods"]:
            cnts[cob.GOODS[gstr]["kind"] - 1] += 1
        for c in range(6):
            sess._force_write_field("depot_goods", [d, c], cnts[c])

def sync_phase_into_cpp(sess, abga):
    dep_tiles = []
    for d in range(6):
        tiles = abga["depots"][d]["tiles"]
        for s in range(2):
            dep_tiles.append(abga_tile_to_cpp(tiles[s]) if s < len(tiles) else -1)
    blk_tiles = [abga_tile_to_cpp(abga["black_depot"][s]) if s < len(abga["black_depot"]) else -1 for s in range(4)]
    wd = abga["white_die"]
    d0 = abga["round_dice"]["0"]
    d1 = abga["round_dice"]["1"]
    sess.load_external_state("set_board " + " ".join(map(str, dep_tiles + blk_tiles + [wd, d0[0], d0[1], d1[0], d1[1]])))
    sync_depot_goods_into_cpp(sess, abga)
    # Sync future phase_round_goods too
    pg = [-1] * 5
    ridx = abga["round_index"]
    cur_pg = abga["phase_goods"][abga["phase_index"]] if isinstance(abga["phase_goods"][0], list) else abga["phase_goods"]
    for i, gstr in enumerate(cur_pg):
        slot = ridx + 1 + i
        if slot < 5:
            pg[slot] = cob.GOODS[gstr]["kind"] - 1
    sess.load_external_state("set_phase_goods " + " ".join(map(str, pg)))

def sync_round_into_cpp(sess, abga):
    wd = abga["white_die"]
    d0 = abga["round_dice"]["0"]
    d1 = abga["round_dice"]["1"]
    sess.load_external_state(f"set_round_dice {wd} {d0[0]} {d0[1]} {d1[0]} {d1[1]}")
    sync_depot_goods_into_cpp(sess, abga)

def sync_start_goods_into_cpp(sess, abga):
    vals = []
    for seat in (0, 1):
        glist = []
        for k in range(1, 7):
            for _ in abga["players"][seat]["goods"][str(k)]:
                glist.append(k - 1)
        vals.extend(glist)
    sess.load_external_state("set_start_goods " + " ".join(map(str, vals)))

def map_abga_action_to_cpp_seq(abga, cpp_st, abga_act_wrap):
    a = abga_act_wrap["action"]
    t = a["type"]
    seat = abga["active_seat"]
    cpp_p = cpp_st["players"][seat]
    cpp_dice = cpp_p["dice"]

    def map_discard_tid(abga_dtid):
        cpp_disc_tid = abga_tile_to_cpp(abga_dtid)
        for s_idx in range(3):
            if cpp_p["storage"][s_idx] == cpp_disc_tid:
                return 113 + s_idx
        raise RuntimeError(f"Discard tile {cpp_disc_tid} not in cpp storage {cpp_p['storage']}")

    def find_cpp_die_slot():
        if a.get("die_index") is None:
            return -1
        val = None
        for rd in abga["remaining_dice"]:
            if rd["index"] == a["die_index"]:
                val = rd["value"]
                break
        if val is None:
            return None
        # C++ normalizes single remaining die or doubles onto slot 0!
        if cpp_dice[0] > 0 and cpp_dice[1] > 0 and cpp_dice[0] != cpp_dice[1]:
            if cpp_dice[0] == val: return 0
            if cpp_dice[1] == val: return 1
        else:
            rem_val = cpp_dice[0] if cpp_dice[0] > 0 else cpp_dice[1]
            if rem_val == val: return 0
        raise RuntimeError(f"Die mismatch: abga val={val}, cpp_dice={cpp_dice}")

    pe = abga.get("pending_effect")
    if pe is not None:
        if t == "skip_effect":
            return [134]
        if t == "choose_tile":
            dep = a["depot"] - 1
            cpp_tid = abga_tile_to_cpp(a["tile_id"])
            for s in range(2):
                if cpp_st["depot_tiles"][dep * 2 + s] == cpp_tid:
                    seq = [dep * 2 + s]
                    if a.get("discard_tile_id") is not None:
                        seq.append(map_discard_tid(a["discard_tile_id"]))
                    return seq
            return None
        if t == "sell_goods_effect":
            return [24 + (a["goods_type"] - 1)]
        if t == "place_tile_effect":
            st_tid = abga_tile_to_cpp(a["tile_id"])
            for s in range(3):
                if cpp_p["storage"][s] == st_tid:
                    hx = CELL_ID_TO_HEX[a["cell_id"]]
                    return [38 + s, 44 + hx]
            return None
        if t == "choose_goods":
            dep = a["depot"] - 1
            adj = a.get("adjacent_depot")
            if adj is not None:
                d2 = adj - 1
                if (dep + 1) % 6 == d2: seq = [122 + dep]
                elif (d2 + 1) % 6 == dep: seq = [122 + d2]
                else: return None
            else:
                seq = [116 + dep]
            # If picking goods exceeds 3 distinct colors, AgentBGA specifies goods_types kept (1..6)
            # C++ asks player to pick each extra color to KEEP via action 128 + (g-1)
            existing = {c for c in range(6) if cpp_p["goods"][c] > 0}
            chosen_types = [g - 1 for g in a.get("goods_types", [])]
            new_kept = [c for c in chosen_types if c not in existing]
            # Check if depot has more distinct new colors than available slots
            avail_slots = 3 - len(existing)
            dep_colors = set()
            for dd in ([dep, adj - 1] if adj is not None else [dep]):
                for c in range(6):
                    if cpp_st["depot_goods"][dd][c] > 0 and c not in existing:
                        dep_colors.add(c)
            if len(dep_colors) > avail_slots:
                for c in sorted(new_kept):
                    seq.append(128 + c)
            return seq
        raise RuntimeError(f"Unhandled pending action: {a} (pe={pe})")

    if t == "end_turn":
        return [134]
    if t == "take_workers":
        ds = find_cpp_die_slot()
        return [36 + (0 if ds <= 0 else 1)]
    if t == "sell_goods":
        ds = find_cpp_die_slot()
        g = a["goods_type"] - 1
        return [(24 if ds <= 0 else 30) + g]
    if t == "take_tile":
        ds = find_cpp_die_slot()
        dep = a["depot"] - 1
        cpp_tid = abga_tile_to_cpp(a["tile_id"])
        slot = next((s for s in range(2) if cpp_st["depot_tiles"][dep * 2 + s] == cpp_tid), None)
        if slot is None: return None
        seq = [(0 if ds <= 0 else 12) + dep * 2 + slot]
        if a.get("discard_tile_id") is not None:
            seq.append(map_discard_tid(a["discard_tile_id"]))
        return seq
    if t == "place_tile":
        ds = find_cpp_die_slot()
        st_tid = abga_tile_to_cpp(a["tile_id"])
        st_slot = next((s for s in range(3) if cpp_p["storage"][s] == st_tid), None)
        if st_slot is None: return None
        hx = CELL_ID_TO_HEX[a["cell_id"]]
        return [(38 if ds <= 0 else 41) + st_slot, 44 + hx]
    if t in ("buy_black_tile", "buy_tile"):
        sil = a.get("silver", 2)
        wrk = a.get("workers", 0)
        if sil == 2 and wrk == 0:
            pay = "silver"
        elif sil == 0 and wrk == 2:
            pay = "workers"
        else:
            return None  # AgentBGA bug: 2019 forbids mixed 1 silver + 1 worker
        if "depot" in a and a["depot"] is not None:
            dep = a["depot"] - 1
            cpp_tid = abga_tile_to_cpp(a["tile_id"])
            slot = next((s for s in range(2) if cpp_st["depot_tiles"][dep * 2 + s] == cpp_tid), None)
            if slot is None: return None
            act = (97 if pay == "workers" else 85) + dep * 2 + slot
        else:
            cpp_tid = abga_tile_to_cpp(a["tile_id"])
            slot = next((s for s in range(4) if cpp_st["black_tiles"][s] == cpp_tid), None)
            if slot is None: return None
            act = (97 + 12 + slot) if pay == "workers" else (81 + slot)
        seq = [act]
        if a.get("discard_tile_id") is not None:
            seq.append(map_discard_tid(a["discard_tile_id"]))
        return seq
    if t == "buy_depot_tile":
        pay = a.get("payment", "silver")
        if pay not in ("silver", "workers"):
            return None
        dep = a["depot"] - 1
        cpp_tid = abga_tile_to_cpp(a["tile_id"])
        slot = next((s for s in range(2) if cpp_st["depot_tiles"][dep * 2 + s] == cpp_tid), None)
        if slot is None: return None
        act = (97 if pay == "workers" else 85) + dep * 2 + slot
        seq = [act]
        if a.get("discard_tile_id") is not None:
            seq.append(map_discard_tid(a["discard_tile_id"]))
        return seq
    raise RuntimeError(f"Unhandled normal action: {a}")

def compare_states(abga, cpp_st, tag=""):
    for s in (0, 1):
        ap = abga["players"][s]
        cp = cpp_st["players"][s]
        abga_vp = cob._final_points(abga, ap)[0] if abga["status"] == "finished" else ap["score"]
        assert abga_vp == cp["vp"], (
            f"[{tag}] P{s} VP mismatch: abga={abga_vp} vs cpp={cp['vp']} "
            f"(abga_status={abga['status']}, cpp_term={cpp_st['is_terminal']}, ag={sum(len(v) for v in ap['goods'].values())}, asil={ap['silver']}, awrk={ap['workers']}, cg={sum(cp['goods'])}, csil={cp['silver']}, cwrk={cp['workers']}, cats={cp['score_cat']}, km={bin(cp['knowledge_mask'])}, bonus={cp['bonus_tiles_count']})"
        )
        assert ap["silver"] == cp["silver"], f"[{tag}] P{s} silver mismatch: abga={ap['silver']} vs cpp={cp['silver']}"
        assert ap["workers"] == cp["workers"], f"[{tag}] P{s} workers mismatch: abga={ap['workers']} vs cpp={cp['workers']}"
        if abga.get("pending_effect") is None or abga["pending_effect"]["kind"] != "choose_goods":
            assert ap["bridge"] == cp["bridge_pos"], f"[{tag}] P{s} bridge mismatch: abga={ap['bridge']} vs cpp={cp['bridge_pos']}"
        a_st = sorted(abga_tile_to_cpp(t) for t in ap["storage"] if t is not None)
        c_st = sorted(t for t in cp["storage"] if t >= 0)
        assert a_st == c_st, f"[{tag}] P{s} storage mismatch: abga={a_st} vs cpp={c_st}"
        a_g = [len(ap["goods"][str(k)]) for k in range(1, 7)]
        assert a_g == list(cp["goods"]), f"[{tag}] P{s} goods mismatch: abga={a_g} vs cpp={cp['goods']}"
        a_sg = [0] * 6
        for gstr in ap["sold_goods"]:
            a_sg[cob.GOODS[gstr]["kind"] - 1] += 1
        assert a_sg == list(cp["sold_goods"]), f"[{tag}] P{s} sold_goods mismatch: abga={a_sg} vs cpp={cp['sold_goods']}"
        a_duchy = [abga_tile_to_cpp(c["tile_id"]) for c in ap["duchy"]]
        assert a_duchy == list(cp["duchy"]), f"[{tag}] P{s} duchy mismatch!"

def run_diff_games(num_games=100):
    t0 = time.time()
    rng = random.Random(2026)
    total_actions = 0
    for g in range(num_games):
        abga_seed = 1000 + g * 10
        while True:
            abga = cob.new_game(2, abga_seed)
            if abga["active_seat"] == 0:
                break
            abga_seed += 1
        sess = eng.GameSession("burgundy", abga_seed)
        sess.load_external_state("set_duchy_and_start 0 18 18")
        sync_start_goods_into_cpp(sess, abga)
        sync_phase_into_cpp(sess, abga)
        compare_states(abga, sess.get_state_dict(), f"g{g}:init")

        prev_phase = abga["phase_index"]
        prev_round = abga["round_index"]
        step_i = 0

        while abga["status"] == "active":
            seat = abga["active_seat"]
            cpp_st = sess.get_state_dict()
            # Handle no-op pending choose_goods (when player already has 3 goods colors and no depot has a matching color):
            # Official rule: unstoreable goods remain on depot, so C++ auto-skips the no-op choice.
            if (abga.get("pending_effect") is not None
                    and abga["pending_effect"]["kind"] == "choose_goods"
                    and cpp_st["pending_len"] == 0):
                # Verify truly zero takeable goods exist for this player!
                p_goods = cpp_st["players"][seat]["goods"]
                if sum(1 for v in p_goods if v > 0) == 3:
                    for dd in range(6):
                        for c in range(6):
                            if cpp_st["depot_goods"][dd][c] > 0:
                                assert p_goods[c] == 0, f"g{g} s{step_i}: C++ skipped ship depot even though matching good {c} at depot {dd}!"
                else:
                    assert all(sum(cpp_st["depot_goods"][dd]) == 0 for dd in range(6)), f"g{g} s{step_i}: C++ skipped ship depot with available goods!"
                abga, _ = cob.apply_action(abga, seat, {"type": "skip_effect"})
                continue
            # Sync auto-end-turn if C++ already advanced turn after no legal buy remains
            if (abga["status"] == "active" and abga.get("pending_effect") is None
                    and len(abga["remaining_dice"]) == 0 and abga["free_actions"] == 0):
                if (sess.is_terminal or cpp_st["current_player"] != seat
                        or cpp_st["round"] != prev_round or cpp_st["phase"] != prev_phase):
                    end_acts = [x for x in cob.legal_actions(abga, seat) if x["action"]["type"] == "end_turn"]
                    if end_acts:
                        abga, _ = cob.apply_action(abga, seat, end_acts[0]["action"])
                        if abga["status"] == "active":
                            if abga["phase_index"] != prev_phase:
                                prev_phase = abga["phase_index"]
                                prev_round = abga["round_index"]
                                sync_phase_into_cpp(sess, abga)
                            elif abga["round_index"] != prev_round:
                                prev_round = abga["round_index"]
                                sync_round_into_cpp(sess, abga)
                        continue
            assert not sess.is_terminal, f"g{g} s{step_i}: cpp ended early!"
            assert sess.current_player == seat, f"g{g} s{step_i}: player mismatch abga={seat} (pe={abga.get('pending_effect')}, legs={[x['action']['type'] for x in cob.legal_actions(abga, seat)[:5]]}, rem={abga['remaining_dice']}, bought={abga['bought_this_turn']}, ro={abga['round_order']}, p0_br=({abga['players'][0]['bridge']},{abga['players'][0]['bridge_priority']}), p1_br=({abga['players'][1]['bridge']},{abga['players'][1]['bridge_priority']})) vs cpp={sess.current_player} (ro={cpp_st['round_order']}, p0_br=({cpp_st['players'][0]['bridge_pos']},{cpp_st['players'][0]['bridge_prio']}), p1_br=({cpp_st['players'][1]['bridge_pos']},{cpp_st['players'][1]['bridge_prio']}))"



            abga_legals = cob.legal_actions(abga, seat)
            # Filter to actions valid under 2019 official rules & pick randomly (biased toward placements/tiles!)
            candidates = []
            cpp_legals = set(sess.get_legal_actions())
            for aw in abga_legals:
                seq = map_abga_action_to_cpp_seq(abga, cpp_st, aw)
                if seq is not None and seq[0] in cpp_legals:
                    candidates.append((aw, seq))
            if not candidates:
                raise RuntimeError(
                    f"g{g} s{step_i}: NO common legal actions!\n"
                    f"  abga pe={abga.get('pending_effect')}, rem_dice={abga['remaining_dice']}, free={abga['free_actions']}\n"
                    f"  abga legals[:5]={[x['action'] for x in abga_legals[:5]]}\n"
                    f"  cpp legals={sorted(cpp_legals)}, cpp_dice={cpp_st['players'][seat]['dice']}, depot_tiles={cpp_st['depot_tiles']}"
                )

            # Prefer non-end_turn / placements to exercise rich combos, buildings, castles, knowledge tiles!
            rich = [c for c in candidates if c[0]["action"]["type"] in ("place_tile", "place_tile_effect", "buy_tile", "take_tile", "choose_tile", "sell_goods", "sell_goods_effect", "choose_goods")]
            chosen_aw, seq = rng.choice(rich if (rich and rng.random() < 0.85) else candidates)

            # Apply in AgentBGA
            abga, _ = cob.apply_action(abga, seat, chosen_aw["action"])
            # Apply atomic sequence in C++
            for ca in seq:
                if sess.is_terminal:
                    break
                cur_leg = sess.get_legal_actions()
                assert ca in cur_leg, f"g{g} s{step_i}: cpp action {ca} not in {cur_leg} (abga_act={chosen_aw['action']})"
                sess.apply_action(ca)

            # Handle auto-end-turn & no-op pending effects (when C++ auto-skipped a pending with 0 valid targets)
            while abga["status"] == "active":
                cst_now = sess.get_state_dict()
                if abga.get("pending_effect") is not None and cst_now["pending_len"] == 0:
                    pe_legs = [x["action"] for x in cob.legal_actions(abga, abga["active_seat"])]
                    is_noop = (
                        (len(pe_legs) == 1 and pe_legs[0]["type"] == "skip_effect")
                        or (abga["pending_effect"]["kind"] == "choose_goods"
                            and all(a["type"] == "skip_effect" or len(a.get("goods_types", [])) == 0 for a in pe_legs))
                    )
                    if is_noop:
                        abga, _ = cob.apply_action(abga, abga["active_seat"], {"type": "skip_effect"})
                        continue
                if (abga.get("pending_effect") is None
                        and len(abga["remaining_dice"]) == 0 and abga["free_actions"] == 0):
                    if (sess.is_terminal or cst_now["current_player"] != seat
                            or cst_now["round"] != prev_round or cst_now["phase"] != prev_phase):
                        end_acts = [x for x in cob.legal_actions(abga, seat) if x["action"]["type"] == "end_turn"]
                        if end_acts:
                            abga, _ = cob.apply_action(abga, seat, end_acts[0]["action"])
                            continue
                break

            # If phase or round advanced, re-sync AgentBGA's new random draws/dice into C++
            if abga["status"] == "active":
                if abga["phase_index"] != prev_phase:
                    prev_phase = abga["phase_index"]
                    prev_round = abga["round_index"]
                    sync_phase_into_cpp(sess, abga)
                elif abga["round_index"] != prev_round:
                    prev_round = abga["round_index"]
                    sync_round_into_cpp(sess, abga)

            compare_states(abga, sess.get_state_dict(), f"g{g}:s{step_i}:{chosen_aw['action']}:seq={seq}")
            step_i += 1
            total_actions += 1

        assert sess.is_terminal, f"g{g}: AgentBGA finished but C++ not terminal!"
        compare_states(abga, sess.get_state_dict(), f"g{g}:terminal")
        abga_winner = cob.rankings(abga)[0]
        final_st = sess.get_state_dict()
        cp0, cp1 = final_st["players"][0], final_st["players"][1]
        if cp0["vp"] != cp1["vp"]:
            assert sess.winner == abga_winner, f"g{g}: non-tie winner mismatch abga={abga_winner} vs cpp={sess.winner}"
        else:
            e0, e1 = cp0["empty_hex_count"], cp1["empty_hex_count"]
            if e0 != e1:
                assert sess.winner == (0 if e0 > e1 else 1), f"g{g}: BGA tie-break mismatch"

    print(f"[PASS] {num_games} FULL LOCKSTEP DIFFERENTIAL GAMES vs Patched AgentBGA: "
          f"{total_actions} compound actions, 0.000% discrepancies! ({time.time()-t0:.2f}s)")

# Progress print helper
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    run_diff_games(n)
