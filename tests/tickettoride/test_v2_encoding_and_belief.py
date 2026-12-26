"""M4 V2 targeted regression tests for Ticket to Ride (USA 2p) encoding & belief tracker.

Covers all 9 V2 upgrades:
  1. P0-1: Blocked / over-budget opponent ticket penalty does not collapse when opp_rem >= 999
  2. P0-2: Optimal subset stop-loss (should_abandon) & zero color pollution in plan_color_need
  3. P0-3: Cross-reshuffle deck_supply_cap & guaranteed_opp_cards conservation (+ randomize_unseen)
  4. P0-4: Negative public tells (colored wild-exhaust, gray dump keeps faceup_passed, 9-bit passed_mask)
  5. P1-8: Buried FIFO ticket -2/-3 deterministic opponent-hand locking
  6. P0-5: Midgame Draw Tickets FIFO-top candidate valuation (draw_tickets_net_ev / free_prob)
  7. P0-6 & P1-4 & P1-5: ChoosePayment net delta, DrawSecond 1-card completion, gray clean_deficit
  8. P0-7c & P1-7: Physical opp_can_snipe pruning, twin_route lock threat, midgame TtrBeliefMemory restore
  9. P1-6: Longest trail active tips & 2-hop edge welding gain
"""
from __future__ import annotations

import numpy as np
import pytest

import dinoboard_engine as eng
from tests.tickettoride.test_differential_oracle import ROUTES, TOTAL_PER_TYPE

GAME_ID = "tickettoride"

ACT_DRAW_FU = 0
ACT_DRAW_BLIND = 9
ACT_DRAW_TICKETS = 10
ACT_CLAIM = 11
ACT_PAY = 101
ACT_PAY_ALL_WILD = 149
ACT_KEEP = 150
ACT_PASS = 157

COL_PINK = 0
COL_WHITE = 1
COL_BLUE = 2
COL_YELLOW = 3
COL_ORANGE = 4
COL_BLACK = 5
COL_RED = 6
COL_GREEN = 7
COL_WILD = 8


def _pay_act(color: int, wilds: int) -> int:
    return ACT_PAY + color * 6 + wilds


def _keep_act(mask: int) -> int:
    return ACT_KEEP + (mask - 1)


def _make_main_session(seed: int = 42) -> eng.GameSession:
    sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
    sess.apply_action(_keep_act(7))
    sess.apply_action(_keep_act(7))
    assert sess.get_state_dict()["phase"] == 1
    return sess


def _sync_obs_session(gt: eng.GameSession, perspective: int = 0, seed: int = 9999) -> eng.GameSession:
    obs = eng.GameSession(GAME_ID, seed=seed + perspective, model_path="", use_filter=False)
    obs.apply_initial_observation(perspective, gt.extract_initial_observation(perspective))
    return obs


def _decode_tokens(sess: eng.GameSession, perspective: int = 0, use_tracker: bool = True) -> dict:
    raw = np.asarray(sess._encode(perspective, use_tracker=use_tracker)["features"], dtype=np.float32)
    toks = raw.reshape(-1, 64)
    return {
        "global": toks[toks[:, 3] == 0][0, 4:60],
        "players": toks[toks[:, 3] == 1][:, 4:60],
        "colors": toks[toks[:, 3] == 2][:, 4:60],
        "tickets": {int(round(r[1])) - 136: r[4:60] for r in toks[toks[:, 3] == 3]},
        "cities": toks[toks[:, 3] == 4][:, 4:60],
        "routes": toks[toks[:, 3] == 5][:, 4:60],
    }


def _set_card_supply(
    gt: eng.GameSession,
    hand0: list[int],
    hand1: list[int],
    face_up: list[int],
    discard: list[int],
) -> None:
    deck_counts = []
    for c in range(9):
        used = hand0[c] + hand1[c] + face_up[c] + discard[c]
        rem = TOTAL_PER_TYPE[c] - used
        assert rem >= 0, f"Color {c} exceeds conservation ({used} > {TOTAL_PER_TYPE[c]})"
        deck_counts.append(rem)
    deck_cards = []
    for c, n in enumerate(deck_counts):
        deck_cards.extend([c] * n)
    assert sum(deck_counts) + sum(hand0) + sum(hand1) + sum(face_up) + sum(discard) == 110

    for c in range(9):
        gt._force_write_field("hand_counts", [0, c], int(hand0[c]))
        gt._force_write_field("hand_counts", [1, c], int(hand1[c]))
        gt._force_write_field("face_up_counts", [c], int(face_up[c]))
        gt._force_write_field("discard_counts", [c], int(discard[c]))
    gt._force_write_field("hand_count", [0], int(sum(hand0)))
    gt._force_write_field("hand_count", [1], int(sum(hand1)))
    gt._force_write_field("train_deck_size", [], int(len(deck_cards)))
    for idx in range(110):
        gt._force_write_field("train_deck", [idx], int(deck_cards[idx]) if idx < len(deck_cards) else -1)


def _set_player_tickets(gt: eng.GameSession, player: int, ticket_ids: list[int]) -> None:
    tset = set(ticket_ids)
    for t in range(30):
        gt._force_write_field("player_tickets", [player, t], 1 if t in tset else 0)
    gt._force_write_field("ticket_count", [player], len(tset))


def _set_routes_claimed(gt: eng.GameSession, p0_routes: list[int], p1_routes: list[int]) -> None:
    route_pts = [0, 1, 2, 4, 7, 10, 15]
    p0_set, p1_set = set(p0_routes), set(p1_routes)
    assert not (p0_set & p1_set)
    vp = [0, 0]
    used = [0, 0]
    for r in range(90):
        if r in p0_set:
            gt._force_write_field("route_owner", [r], 0)
            used[0] += ROUTES[r][3]
            vp[0] += route_pts[ROUTES[r][3]]
        elif r in p1_set:
            gt._force_write_field("route_owner", [r], 1)
            used[1] += ROUTES[r][3]
            vp[1] += route_pts[ROUTES[r][3]]
        else:
            gt._force_write_field("route_owner", [r], -1)
    gt._force_write_field("trains_left", [0], 45 - used[0])
    gt._force_write_field("trains_left", [1], 45 - used[1])
    gt._force_write_field("route_vp", [0], vp[0])
    gt._force_write_field("route_vp", [1], vp[1])


def _setup_spec(train_deck: list[int], ticket_deck: list[int], forced_fp: int = 0, rseed: int = 1) -> str:
    assert len(train_deck) == 110
    assert len(ticket_deck) == 30
    return "setup " + " ".join(str(x) for x in train_deck) + " " + " ".join(str(x) for x in ticket_deck) + f" {forced_fp} {rseed}"


def _step_sync(gt: eng.GameSession, obs_list: list[eng.GameSession], action: int) -> None:
    traces = [gt.apply_action_with_trace(action, p) if p == 0 else None for p in range(2)]
    # apply_action_with_trace already advances gt once; for multi-perspective use extract_initial or 1 obs.
    raise RuntimeError("unused")


def _play_synced(gt: eng.GameSession, obs: eng.GameSession, perspective: int, action: int) -> None:
    tr = gt.apply_action_with_trace(action, perspective)
    obs.apply_observation(tr["action"], events=tr["events"], public_snapshot=tr.get("public_snapshot", {}))


def test_01_p0_1_blocked_opponent_penalty_never_collapses() -> None:
    """P0-1: When opponent's near-complete ticket corridor is sealed off (opp_rem >= 999),
    opp_expected_neg_vp increases and opp_projected_vp drops sharply without collapsing to 0."""
    gt = _make_main_session(seed=101)
    # Opp (seat 1) holds chain Miami(15)-Charleston(3)-Raleigh(25)-Washington(34)-NewYork(19)-Montreal(16).
    # Me (seat 0) already claimed Boston(1)-Montreal(16) (route 6), leaving Boston(1)-NewYork(19) (7/8) as sole throat.
    opp_chain = [13, 14, 84, 72, 64]
    _set_routes_claimed(gt, p0_routes=[6], p1_routes=opp_chain)
    _set_player_tickets(gt, 0, [0])
    _set_player_tickets(gt, 1, [18])  # Boston(1) - Miami(15), 12 pts
    # Verify both locked (-3) and unlocked (-1) states before/after sealing Boston's sole exit.
    for ba_val, min_neg_delta, min_proj_drop in ((-3, 3.0, 5.0), (-1, 1.0, 2.0)):
        _set_routes_claimed(gt, p0_routes=[6], p1_routes=opp_chain)
        gt._force_write_field("buried_above", [0, 18], ba_val)
        obs_before = _sync_obs_session(gt, 0)
        tok_before = _decode_tokens(obs_before, 0, use_tracker=True)
        opp_pos_before = float(tok_before["players"][1, 15]) * 80.0
        opp_neg_before = float(tok_before["players"][1, 16]) * 80.0
        opp_proj_before = float(tok_before["players"][1, 24]) * 150.0

        # Seal Boston's final exit: me claims Boston(1)-NewYork(19) (route 7, locking twin 8).
        _set_routes_claimed(gt, p0_routes=[6, 7], p1_routes=opp_chain)
        obs_after = _sync_obs_session(gt, 0)
        tok_after = _decode_tokens(obs_after, 0, use_tracker=True)
        opp_pos_after = float(tok_after["players"][1, 15]) * 80.0
        opp_neg_after = float(tok_after["players"][1, 16]) * 80.0
        opp_proj_after = float(tok_after["players"][1, 24]) * 150.0

        assert opp_pos_after < opp_pos_before
        assert opp_neg_after > opp_neg_before + min_neg_delta
        assert opp_proj_after < opp_proj_before - min_proj_drop
        assert opp_proj_after > 50.0


def test_02_p0_2_optimal_subset_stop_loss_and_no_color_pollution() -> None:
    """P0-2: With budget for only the Blue ticket (ticket 21) and not the Red ticket (ticket 0),
    should_abandon=1 on ticket 0, in_optimal_subset=1 on ticket 21, and Red plan_color_need == 0."""
    gt = _make_main_session(seed=202)
    # Me (seat 0): own NewOrleans(18)-Atlanta(0)-Raleigh(25)-Washington(34)-NewYork(19) -> len 4+2+2+2=10,
    # plus Denver(6)-KansasCity(11)-OklahomaCity(20)-Dallas(5) -> len 4+2+2=8 (total 18 used -> 27 left).
    # Then force trains_left[0] = 5 so only ticket 21 (Montreal-NewOrleans, needs route 64 len 3 Blue) fits,
    # while ticket 0 (Denver-ElPaso, needs route 22 len 4 Red) cannot fit jointly (3+4=7 > 5) and loses to 13pts.
    p0_routes = [3, 5, 84, 72, 27, 50, 25]
    _set_routes_claimed(gt, p0_routes=p0_routes, p1_routes=[])
    gt._force_write_field("trains_left", [0], 5)
    gt._force_write_field("trains_left", [1], 20)
    # Block Denver-SantaFe(34) and ElPaso-SantaFe(44) by opp so ticket 0 must go via Red route 22 (Dallas-ElPaso).
    gt._force_write_field("route_owner", [34], 1)
    gt._force_write_field("route_owner", [44], 1)
    _set_player_tickets(gt, 0, [21, 0])  # 21: Montreal-NewOrleans (13pt), 0: Denver-ElPaso (4pt)

    hand0 = [0] * 9
    _set_card_supply(gt, hand0, [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)

    obs = _sync_obs_session(gt, 0)
    tok = _decode_tokens(obs, 0, use_tracker=True)
    t_blue = tok["tickets"][21]
    t_red = tok["tickets"][0]

    assert t_blue[27] == 1.0  # in_optimal_subset
    assert t_blue[28] == 0.0  # should_abandon
    assert t_red[27] == 0.0   # in_optimal_subset
    assert t_red[28] == 1.0   # should_abandon
    assert tok["colors"][COL_BLUE, 17] > 0.0
    assert tok["colors"][COL_RED, 17] == 0.0, "Abandoned Red ticket polluted plan_color_need!"


def test_03_p0_3_cross_reshuffle_deck_supply_cap_and_randomize_unseen() -> None:
    """P0-3: A blind-drawn Pink card locked by card counting before deck exhaustion remains
    locked in guaranteed_opp_cards across reshuffle (both PV & Belief tokens), and
    randomize_unseen honors guaranteed_opp_cards across all sampled worlds."""
    # Construct 110-card deck (bottom=0 .. top=109):
    # Top 13 dealt at init (4 to p0, 4 to p1, 5 face-up).
    # Put 0 Pink in init 13 cards; put 1 Pink at top of remaining deck for opp's blind draw before reshuffle;
    # put 11 Pink in remaining deck? Wait: we want 11 Pink in discard before opp blind-draws the 12th Pink!
    # Easiest: start with 14 cards in deck? No, load_external_state always starts with 110 cards in deck.
    # Let's drive a short deterministic setup: p0 holds 0 Pink, p1 gets 1 Pink via blind draw after 11 Pink discarded,
    # OR let's put 11 Pink in p0's hand? Wait: if p0 claims routes with 11 Pink (discarding 11 Pink into discard),
    # and the remaining 1 Pink is at index 0 (bottom) of train_deck!
    # Better yet: put 11 Pink at top (indices 109..99 -> p0 gets 4 Pink + 5 face_up has 2 Pink etc.),
    # wait: let's simply verify via deterministic game steps + forced pre-reshuffle deck OR real game steps!
    gt = eng.GameSession(GAME_ID, seed=303, model_path="", use_filter=False)
    # Use load_external_state with 11 Pink in first 109 cards and 1 Pink at bottom? Even simpler:
    # Let p0 claim routes spending 11 Pink -> 11 Pink in discard, 1 Pink left in train_deck (size=1).
    # Wait: use _setup_spec with 4 Pink in p0 initial hand (109..106), 0 in p1 (105..102), 2 Pink in FU (101..97),
    # wait: face-up takes 5! If p0 draws face-up/claims Atlanta-Miami? Let's just construct pre-exhaustion state cleanly
    # and play real actions through the reshuffle transition!
    # Put 11 Pink in discard + 1 Pink as the ONLY card in train_deck (size=1), then opp blind-draws it -> deck_size=0,
    # then p0 claims/draws triggering reshuffle of the 11 Pink back into train_deck!
    # Construct 110-card deck with Wilds at the bottom (index 0..13) so init never 3-wild wipes.
    tdeck = []
    for c in reversed(range(9)):
        tdeck.extend([c] * TOTAL_PER_TYPE[c])
    assert len(tdeck) == 110
    ddeck = list(range(30))
    gt.load_external_state(_setup_spec(tdeck, ddeck, forced_fp=0, rseed=303))
    gt._force_write_field("phase", [], 1)
    gt._force_write_field("first_player", [], 0)
    gt._force_write_field("acts_mask", [0], 1)
    gt._force_write_field("acts_mask", [1], 1)
    gt._force_write_field("pending_commits", [0], 7)
    gt._force_write_field("pending_commits", [1], 7)
    _set_player_tickets(gt, 0, [0, 1, 2])
    _set_player_tickets(gt, 1, [3, 4, 5])
    # Set exact pre-exhaustion supply: 11 Pink in discard, 1 Pink ONLY in train_deck (size=1), 0 Pink in hands/FU.
    h0 = [0, 2, 2, 2, 0, 0, 0, 0, 0]
    h1 = [0, 2, 2, 2, 0, 0, 0, 0, 0]
    fu = [0, 1, 1, 1, 1, 1, 0, 0, 0]
    dc = [11, 7, 7, 7, 11, 11, 12, 12, 14]
    # Note: remaining deck = 110 - 6 - 6 - 5 - 92 = 1 card, which is 1 Pink!
    _set_card_supply(gt, h0, h1, fu, dc)
    gt._force_write_field("current_player", [], 1)  # Opp (seat 1) to act

    obs = _sync_obs_session(gt, 0, seed=888)
    # Opp blind-draws the 1 Pink -> train_deck_size drops to 0!
    _play_synced(gt, obs, 0, ACT_DRAW_BLIND)
    assert gt.get_state_dict()["train_deck_size"] == 0
    # DrawSecond: opp draws face-up White (1) -> triggers reshuffle of discard (including 11 Pink) into train_deck!
    _play_synced(gt, obs, 0, ACT_DRAW_FU + COL_WHITE)

    st_post = gt.get_state_dict()
    assert st_post["train_deck_size"] > 0
    assert sum(st_post["discard_counts"]) == 0
    snap = obs.get_belief_snapshot()
    assert snap["min_known_hand"][1][COL_PINK] == 0
    assert snap["deck_supply_cap"][COL_PINK] <= 11

    pv_tok = _decode_tokens(obs, 0, use_tracker=True)
    assert pv_tok["colors"][COL_PINK, 25] >= 1.0 / 6.0 - 1e-5
    bf = np.asarray(obs.belief_features(0), dtype=np.float32).reshape(96, 48)
    assert bf[31 + COL_PINK, 10] >= 1.0 / 6.0 - 1e-5

    # Also verify randomize_unseen across real trajectories that hit reshuffle with guaranteed_opp_cards > 0.
    checked_trials = 0
    for seed in range(1, 35):
        res = eng.test_belief_tracker(GAME_ID, seed=seed, plies=200, randomize_trials=15)
        st = res["original_state"]
        bs = res["belief_snapshot"]
        if sum(st["discard_counts"]) == 0 and st["ply"] > 40:
            h0_c = st["players"][0]["hand_counts"]
            fu_c = st["face_up_counts"]
            dc_c = st["discard_counts"]
            for c in range(9):
                unseen = TOTAL_PER_TYPE[c] - h0_c[c] - fu_c[c] - dc_c[c]
                known = bs["min_known_hand"][1][c]
                eff_cap = min(unseen - known, st["train_deck_size"], bs["deck_supply_cap"][c])
                guar = known + max(0, (unseen - known) - eff_cap)
                if guar > known:
                    checked_trials += 1
                    for ts in res["trial_states"]:
                        assert ts["players"][1]["hand_counts"][c] >= guar
    assert checked_trials >= 1, "Expected at least one post-reshuffle guaranteed_opp_cards check in randomize_unseen"


def test_04_p0_4_negative_public_tells() -> None:
    """P0-4: DrawSecond blind pass records 9-bit passed_mask in 96x48 event tokens;
    gray dump preserves faceup_passed & increments gray_color_dumped; colored wild-exhaust sets flag."""
    # Construct 110-card deck (top = index 109..0):
    # p0 init (4): 4 Blue; p1 init (4): 2 Pink, 1 Yellow, 1 Wild; FU (5): 1 Pink, 4 Orange.
    top = [
        COL_BLUE, COL_BLUE, COL_BLUE, COL_BLUE,
        COL_PINK, COL_PINK, COL_YELLOW, COL_WILD,
        COL_PINK, COL_ORANGE, COL_ORANGE, COL_ORANGE, COL_ORANGE,
    ]
    rem = []
    used = [top.count(c) for c in range(9)]
    for c in reversed(range(9)):
        rem.extend([c] * (TOTAL_PER_TYPE[c] - used[c]))
    tdeck = rem + list(reversed(top))  # top is index 109 -> reversed(top)[-1] = top[0]
    gt = eng.GameSession(GAME_ID, seed=404, model_path="", use_filter=False)
    gt.load_external_state(_setup_spec(tdeck, list(range(30)), forced_fp=1, rseed=404))
    obs = _sync_obs_session(gt, 0, seed=4404)

    _play_synced(gt, obs, 0, _keep_act(7))
    _play_synced(gt, obs, 0, _keep_act(7))
    assert gt.current_player == 1  # Opp (seat 1) to act

    # Opp draws blind twice while Pink(0) and Orange(4) are face-up.
    _play_synced(gt, obs, 0, ACT_DRAW_BLIND)
    _play_synced(gt, obs, 0, ACT_DRAW_BLIND)
    snap = obs.get_belief_snapshot()
    assert snap["faceup_passed"][1][COL_PINK] >= 1
    bf = np.asarray(obs.belief_features(0), dtype=np.float32).reshape(96, 48)
    ev0 = bf[80]  # most recent opp event: blind_draw
    assert ev0[0] == 1.0 and ev0[2] == 1.0
    assert ev0[17 + COL_PINK] == 1.0, "9-bit passed_mask missing Pink bit in 96x48 event token!"

    # Me (seat 0) draws blind twice.
    _play_synced(gt, obs, 0, ACT_DRAW_BLIND)
    _play_synced(gt, obs, 0, ACT_DRAW_BLIND)

    # Opp claims gray route 0 (Atlanta-Charleston, len 2) paying 2 Pink (no wilds).
    _play_synced(gt, obs, 0, ACT_CLAIM + 0)
    _play_synced(gt, obs, 0, _pay_act(COL_PINK, 0))
    snap = obs.get_belief_snapshot()
    assert snap["faceup_passed"][1][COL_PINK] >= 1, "Gray route dump cleared faceup_passed!"
    assert snap["gray_color_dumped"][1][COL_PINK] == 2
    bf = np.asarray(obs.belief_features(0), dtype=np.float32).reshape(96, 48)
    assert bf[31 + COL_PINK, 20] > 0.0
    assert abs(bf[31 + COL_PINK, 24] - 2.0 / 8.0) < 1e-6

    # Me draws blind twice.
    _play_synced(gt, obs, 0, ACT_DRAW_BLIND)
    _play_synced(gt, obs, 0, ACT_DRAW_BLIND)

    # Opp claims colored route 7 (Boston-NewYork, len 2, Yellow) using 1 Yellow + 1 Wild.
    _play_synced(gt, obs, 0, ACT_CLAIM + 7)
    if gt.get_state_dict()["phase"] == 3:
        _play_synced(gt, obs, 0, _pay_act(COL_YELLOW, 1))
    snap = obs.get_belief_snapshot()
    assert snap["has_wild_exhaust"][1][COL_YELLOW] == 1
    bf = np.asarray(obs.belief_features(0), dtype=np.float32).reshape(96, 48)
    assert bf[31 + COL_YELLOW, 25] == 1.0


def test_05_p1_8_buried_ticket_deterministic_lock() -> None:
    """P1-8: Me's rejected init ticket rises to top, opp draws & keeps all (kept==dealt),
    locking buried_above[me][tA] == -3 across PV, Belief features, and randomize_unseen."""
    tdeck = []
    for c in reversed(range(9)):
        tdeck.extend([c] * TOTAL_PER_TYPE[c])
    ddeck = list(range(30))
    gt = eng.GameSession(GAME_ID, seed=505, model_path="", use_filter=False)
    gt.load_external_state(_setup_spec(tdeck, ddeck, forced_fp=0, rseed=505))
    obs = _sync_obs_session(gt, 0, seed=5505)

    # Seat 0 offered [27, 28, 29]; keep mask 3 -> rejects slot 2 (tA = 29) to bottom.
    tA = gt.get_state_dict()["players"][0]["offered_tickets"][2]
    _play_synced(gt, obs, 0, _keep_act(3))
    _play_synced(gt, obs, 0, _keep_act(7))
    assert gt.get_state_dict()["players"][0]["buried_above"][tA] == 24

    # Drive 8 rounds of opp drawing 3 tickets & keeping all 3 (24 tickets), then 9th draw gets tA!
    for _ in range(9):
        if gt.get_state_dict()["train_deck_size"] == 0:
            break
        _play_synced(gt, obs, 0, ACT_DRAW_BLIND)
        if gt.get_state_dict()["phase"] == 2:
            _play_synced(gt, obs, 0, ACT_DRAW_BLIND)
        _play_synced(gt, obs, 0, ACT_DRAW_TICKETS)
        pending = gt.get_state_dict()["pending_ticket_count"]
        _play_synced(gt, obs, 0, _keep_act((1 << pending) - 1))

    assert gt.get_state_dict()["players"][0]["buried_above"][tA] == -3
    pv_tok = _decode_tokens(obs, 0, use_tracker=True)
    assert pv_tok["players"][1, 32] >= 1.0 / 6.0 - 1e-6  # locked_cnt / 6
    bf = np.asarray(obs.belief_features(0), dtype=np.float32).reshape(96, 48)
    assert bf[tA, 8] == 0.0   # -3 is locked in opp hand, not unavailable
    assert bf[tA, 10] == 0.0  # no longer buried in deck
    assert bf[tA, 12] == 1.0  # buried_above == -3
    assert bf[30, 25] >= 1.0 / 6.0 - 1e-6  # count_locked_opp / 6

    # Also verify randomize_unseen honors -3 lock on real random trajectories where -3 occurs.
    locked_trials = 0
    for seed in range(100, 160):
        res = eng.test_belief_tracker(GAME_ID, seed=seed, plies=220, randomize_trials=15)
        ba0 = res["original_state"]["players"][0]["buried_above"]
        locked_ts = [t for t, v in enumerate(ba0) if v == -3]
        if locked_ts:
            locked_trials += 1
            for ts in res["trial_states"]:
                opp_tks = set(ts["players"][1]["tickets"])
                for lt in locked_ts:
                    assert lt in opp_tks
            break
    if locked_trials == 0:
        # Fallback: verify NetMcts search on `obs` with -3 lock runs cleanly without error.
        from conftest import get_test_model
        m_obs = eng.GameSession(GAME_ID, seed=5505, model_path=get_test_model(GAME_ID), use_filter=False)
        m_obs.apply_initial_observation(0, gt.extract_initial_observation(0))
        act_res = m_obs.get_ai_action(simulations=16, world_cap=8)
        assert act_res["action"] in m_obs.get_legal_actions()


def test_06_p0_5_draw_tickets_fifo_top_valuation() -> None:
    """P0-5: Global Token midgame Draw Tickets free_prob & net_ev distinguish rich covered
    networks from low-train / buried-dead-top states."""
    # Case A: Rich connected network covering many ticket cities, ample trains.
    gt_a = _make_main_session(seed=601)
    rich_routes = [5, 84, 72, 64, 66, 21, 16, 51, 50, 25, 22, 43, 60, 4, 49]
    _set_routes_claimed(gt_a, p0_routes=rich_routes, p1_routes=[])
    _set_player_tickets(gt_a, 0, [0])
    obs_a = _sync_obs_session(gt_a, 0)
    g_a = _decode_tokens(obs_a, 0, use_tracker=True)["global"]

    # Case B: Only 3 trains left, 0 routes claimed, and 3 long dead tickets buried at top (0, 1, 2).
    gt_b = _make_main_session(seed=602)
    _set_routes_claimed(gt_b, p0_routes=[], p1_routes=[])
    gt_b._force_write_field("trains_left", [0], 3)
    _set_player_tickets(gt_b, 0, [0])
    for slot, tid in enumerate((27, 28, 29)):
        gt_b._force_write_field("buried_above", [0, tid], slot)
    obs_b = _sync_obs_session(gt_b, 0)
    g_b = _decode_tokens(obs_b, 0, use_tracker=True)["global"]

    assert g_a[40] > g_b[40] + 0.3  # draw_tickets_free_prob
    assert g_a[43] > g_b[43] + 0.3  # draw_tickets_net_ev
    assert g_b[44] == 1.0           # buried_dead_top_frac
    assert g_b[45] == 1.0           # known_top_cnt / 3


def test_07_p0_6_p1_4_p1_5_subphase_and_gray_clean_features() -> None:
    """P0-6 & P1-4 & P1-5: ChoosePayment deduction delta, DrawSecond 1-card completion,
    and gray route clean_deficit / opportunity_conflict."""
    # 7a: ChoosePayment on gray route 0 (len 2). Ticket 2 (Atlanta-NewYork) needs route 72 (2 Orange).
    gt = _make_main_session(seed=701)
    _set_routes_claimed(gt, p0_routes=[5, 84], p1_routes=[])
    _set_player_tickets(gt, 0, [2])
    hand0 = [3, 0, 0, 0, 2, 0, 0, 0, 0]  # 3 Pink (idle), 2 Orange (needed!)
    _set_card_supply(gt, hand0, [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
    gt._force_write_field("phase", [], 3)  # kPhaseChoosePayment
    gt._force_write_field("pending_route", [], 0)
    obs = _sync_obs_session(gt, 0)
    cols = _decode_tokens(obs, 0, use_tracker=True)["colors"]
    assert cols[COL_PINK, 41] == 0.0   # breaks_ready_route
    assert cols[COL_ORANGE, 41] == 1.0
    assert cols[COL_PINK, 40] < cols[COL_ORANGE, 40]  # post_pay_deficit_delta

    # 7b: DrawSecond with 2 Blue -> 1 card completes route 64 (Montreal-NewYork, 3 Blue) + ticket 8!
    gt2 = _make_main_session(seed=702)
    _set_routes_claimed(gt2, p0_routes=[5, 84, 72], p1_routes=[])
    _set_player_tickets(gt2, 0, [8])  # Atlanta(0)-Montreal(16)
    hand2 = [0, 0, 2, 0, 0, 0, 0, 0, 0]  # 2 Blue
    _set_card_supply(gt2, hand2, [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
    gt2._force_write_field("phase", [], 2)  # kPhaseDrawSecond
    obs2 = _sync_obs_session(gt2, 0)
    cols2 = _decode_tokens(obs2, 0, use_tracker=True)["colors"]
    assert cols2[COL_BLUE, 33] == 1.0  # completes_any_route
    assert cols2[COL_BLUE, 34] == 1.0  # completes_ticket_route
    assert cols2[COL_BLUE, 36] == 1.0  # completes_final_bridge

    # 7c: Gray clean_deficit & opportunity_conflict on len-3 gray route 11 (Calgary-Vancouver).
    gt3 = _make_main_session(seed=703)
    _set_routes_claimed(gt3, p0_routes=[5, 84], p1_routes=[])
    _set_player_tickets(gt3, 0, [2])  # Needs route 72 (2 Orange)
    hand3 = [1, 0, 0, 0, 3, 0, 0, 0, 0]  # 3 Orange (2 needed + 1 surplus), 1 Pink
    _set_card_supply(gt3, hand3, [0] * 9, [1, 1, 1, 1, 1, 0, 0, 0, 0], [0] * 9)
    obs3 = _sync_obs_session(gt3, 0)
    rts3 = _decode_tokens(obs3, 0, use_tracker=True)["routes"]
    assert abs(rts3[11, 45] - 2.0 / 6.0) < 1e-6  # clean_deficit = 3 - 1 = 2
    assert rts3[11, 47] == 1.0                   # opportunity_conflict


def test_08_p0_7c_p1_7_snipe_pruning_twin_lock_and_midgame_restore() -> None:
    """P0-7c & P1-7: Physical opp_can_snipe pruning (< 5 unseen -> 0 even when opp_adj),
    twin_route lock threat, and bit-exact midgame TtrBeliefMemory restore."""
    # 8a + 8b: Route 1 (Atlanta-Miami, 5 Blue), Route 81/82 (Portland-SF, 5 Pink / 5 Green).
    gt = _make_main_session(seed=801)
    _set_routes_claimed(gt, p0_routes=[], p1_routes=[0])  # Opp adj to Atlanta (route 0)
    # Opp takes 5 Green face-up; me + discard hold all Blue & Pink & Wild so unseen Blue+Wild < 5 & Pink+Wild < 5.
    hand0 = [10, 0, 10, 0, 0, 0, 0, 0, 12]
    hand1 = [0, 0, 0, 0, 0, 0, 0, 5, 0]
    fu = [0, 5, 0, 0, 0, 0, 0, 0, 0]
    dc = [2, 0, 2, 0, 0, 0, 0, 0, 2]
    _set_card_supply(gt, hand0, hand1, fu, dc)
    obs = _sync_obs_session(gt, 0)
    # Give obs tracker min_known_hand[1][Green] = 5 via apply_observation events or check:
    # Actually pack_init_payload starts min_known_hand=0; let opp draw 5 faceup Green in a real setup,
    # OR drive 5 faceup Green draws here! Even simpler: check 8a first (uses unseen_cards directly!),
    # then drive 5 Green faceup draws for 8b.
    rts = _decode_tokens(obs, 0, use_tracker=True)["routes"]
    assert rts[1, 41] == 0.0, "opp_can_snipe triggered despite physical unseen Blue+Wild == 0!"

    # Drive 5 faceup Green draws by opp so min_known_hand[1][Green] == 5 (Wilds at bottom).
    tdeck = []
    used = [0] * 9
    top = [COL_PINK] * 4 + [COL_ORANGE] * 4 + [COL_GREEN] * 5
    for c in top:
        used[c] += 1
    for c in reversed(range(9)):
        tdeck.extend([c] * (TOTAL_PER_TYPE[c] - used[c]))
    tdeck = tdeck + list(reversed(top))
    gt2 = eng.GameSession(GAME_ID, seed=802, model_path="", use_filter=False)
    gt2.load_external_state(_setup_spec(tdeck, list(range(30)), forced_fp=1, rseed=802))
    obs2 = _sync_obs_session(gt2, 0, seed=8802)
    _play_synced(gt2, obs2, 0, _keep_act(7))
    _play_synced(gt2, obs2, 0, _keep_act(7))
    for _ in range(2):
        _play_synced(gt2, obs2, 0, ACT_DRAW_FU + COL_GREEN)
        _play_synced(gt2, obs2, 0, ACT_DRAW_FU + COL_GREEN)
        _play_synced(gt2, obs2, 0, ACT_DRAW_BLIND)
        if gt2.get_state_dict()["phase"] == 2:
            _play_synced(gt2, obs2, 0, ACT_DRAW_BLIND)
    if gt2.get_state_dict()["face_up_counts"][COL_GREEN] > 0:
        _play_synced(gt2, obs2, 0, ACT_DRAW_FU + COL_GREEN)
        if gt2.get_state_dict()["phase"] == 2:
            _play_synced(gt2, obs2, 0, ACT_DRAW_BLIND)
    assert obs2.get_belief_snapshot()["min_known_hand"][1][COL_GREEN] == 5
    rts2 = _decode_tokens(obs2, 0, use_tracker=True)["routes"]
    assert rts2[81, 42] == 1.0  # opp_twin_can_snipe on 5-Pink (twin 82 is 5-Green)
    assert rts2[81, 43] > 0.5, f"Expected twin_lock_threat > 0.5, got {rts2[81, 43]}"

    # 8c: Midgame TtrBeliefMemory full restore after 30+ plies (both api & gt extract_initial_observation)!
    gt3 = eng.GameSession(GAME_ID, seed=803, model_path="", use_filter=False)
    api3 = _sync_obs_session(gt3, 0, seed=9803)
    for _ in range(32):
        if gt3.is_terminal:
            break
        act = gt3.get_heuristic_action("rule_v1", 0.0)["action"]
        _play_synced(gt3, api3, 0, act)
    snap_before = api3.get_belief_snapshot()
    bf_before = np.asarray(api3.belief_features(0), dtype=np.float32)

    recovered = eng.GameSession(GAME_ID, seed=12345, model_path="", use_filter=False)
    recovered.apply_initial_observation(0, gt3.extract_initial_observation(0))
    assert recovered.get_belief_snapshot() == snap_before
    bf_after = np.asarray(recovered.belief_features(0), dtype=np.float32)
    assert np.array_equal(bf_before, bf_after)


def test_09_p1_6_longest_trail_tips_and_two_hop_weld() -> None:
    """P1-6: Disconnected chains activate is_longest_tip on longest chain endpoints and
    activate two_hop_weld_gain on 2-hop bridge routes."""
    gt = _make_main_session(seed=901)
    # Chain 1 (len 8): NewYork(19)-Montreal(16) (route 64, 3) + Montreal(16)-SaultStMarie(30) (route 65, 5).
    # Chain 2 (len 6): Raleigh(25)-Charleston(3) (route 14, 2) + Charleston(3)-Miami(15) (route 13, 4).
    # 2-hop bridge: route 72 (NewYork-Washington, 2) + route 84 (Washington-Raleigh, 2) -> welds to 18!
    _set_routes_claimed(gt, p0_routes=[64, 65, 14, 13], p1_routes=[])
    obs = _sync_obs_session(gt, 0)
    tok = _decode_tokens(obs, 0, use_tracker=True)
    cities = tok["cities"]
    routes = tok["routes"]

    assert cities[19, 19] == 1.0  # New York is longest tip
    assert cities[30, 19] == 1.0  # Sault St. Marie is longest tip
    assert routes[72, 48] > 0.0   # two_hop_weld_gain on New York - Washington
    assert routes[84, 48] > 0.0   # two_hop_weld_gain on Washington - Raleigh
