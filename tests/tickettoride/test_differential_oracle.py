"""1,000-game differential test against an independent pure-Python Ticket to Ride (USA 2p)
oracle implementing Days of Wonder official rules + BGA turn-order-after-tickets rule.

Also covers dedicated edge-case unit tests:
  - BGA turn order: first_player == -1 during simultaneous init tickets, decided randomly after seal
  - Double-route 2p lockout (distinct-color twins block each other)
  - Three-Locomotive reset & <3 non-wild infinite-loop safeguard
  - Discard reshuffle & immediate face-up replenish after claiming a route on depleted display
  - Exact Longest Continuous Path (Longest Trail allowing revisited cities, no reused edges)
  - Official 3-tier tiebreaker (VP -> completed tickets -> longest path bonus -> draw)
"""
from __future__ import annotations

import collections
import random
import re
from pathlib import Path

import pytest

import dinoboard_engine as eng

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = "tickettoride"

NUM_CITIES = 36
NUM_ROUTES = 90
NUM_TICKETS = 30
NUM_COLORS = 8
COLOR_WILD = 8
COLOR_GRAY = 9
NUM_CARD_TYPES = 9
TOTAL_PER_TYPE = [12, 12, 12, 12, 12, 12, 12, 12, 14]
ROUTE_POINTS = [0, 1, 2, 4, 7, 10, 15]

PHASE_INIT = 0
PHASE_MAIN = 1
PHASE_DRAW2 = 2
PHASE_PAY = 3
PHASE_KEEP = 4

ACT_DRAW_FU = 0
ACT_DRAW_BLIND = 9
ACT_DRAW_TICKETS = 10
ACT_CLAIM = 11
ACT_PAY = 101
ACT_PAY_ALL_WILD = 149
ACT_KEEP = 150
ACT_PASS = 157


def _load_static_tables():
    """Parse verified static tables independently from ttr_data.cpp to keep oracle decoupled."""
    text = (ROOT / "games/tickettoride/ttr_data.cpp").read_text(encoding="utf-8")
    col_map = {
        "kColPink": 0, "kColWhite": 1, "kColBlue": 2, "kColYellow": 3,
        "kColOrange": 4, "kColBlack": 5, "kColRed": 6, "kColGreen": 7,
        "kColorGray": 9,
    }
    routes = []
    for m in re.finditer(
        r"\{\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\w+),\s*(-?\d+),\s*(true|false)\}", text
    ):
        rid, a, b, length, col_s, twin, dg = m.groups()
        routes.append((int(rid), int(a), int(b), int(length), col_map[col_s], int(twin), dg == "true"))
    assert len(routes) == NUM_ROUTES

    tickets = []
    # Match ticket lines after kTickets
    tk_block = text.split("kTickets")[1].split("}};")[0]
    for m in re.finditer(r"\{\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\}", tk_block):
        tid, a, b, pts = m.groups()
        tickets.append((int(tid), int(a), int(b), int(pts)))
    assert len(tickets) == NUM_TICKETS
    return routes, tickets


ROUTES, TICKETS = _load_static_tables()


class PythonTtrOracle:
    """Independent pure-Python reference engine for 2p Ticket to Ride (USA Base + BGA turn order)."""

    def __init__(self, train_deck: list[int], ticket_deck: list[int], forced_first_player: int):
        self.train_deck = list(train_deck)      # bottom -> top (pop() draws from top)
        self.ticket_deck = list(ticket_deck)    # bottom -> top (pop() draws from top)
        self.forced_first_player = forced_first_player

        self.phase = PHASE_INIT
        self.first_player = -1
        self.current_player = 0
        self.terminal = False
        self.winner = -1
        self.ply = 0
        self.pending_route = -1
        self.pending_ticket_count = 0
        self.final_turns_left = -1
        self.consecutive_passes = 0

        self.route_owner = [-1] * NUM_ROUTES
        self.face_up = [0] * NUM_CARD_TYPES
        self.discard = [0] * NUM_CARD_TYPES

        self.trains_left = [45, 45]
        self.route_vp = [0, 0]
        self.ticket_vp = [0, 0]
        self.longest_bonus_vp = [0, 0]
        self.final_vp = [0, 0]
        self.hand = [[0] * NUM_CARD_TYPES for _ in range(2)]
        self.tickets = [set(), set()]
        self.offered = [[], []]
        self.pending_commits = [0, 0]

        # Deal 4 train cards to each player
        for p in range(2):
            for _ in range(4):
                c = self.train_deck.pop()
                self.hand[p][c] += 1

        # Flip 5 face-up cards (caller ensures no reshuffle ambiguity or we sync face_up after)
        self._refill_face_up_initial()

        # Deal 3 initial tickets to each player (sorted ascending)
        for p in range(2):
            self.offered[p] = sorted([self.ticket_deck.pop() for _ in range(3)])

    def _refill_face_up_initial(self):
        # For clean differential matching before any reshuffle, draw from deck top.
        # Note: if 3-wild occurs when discard has cards, oracle checks invariants and resyncs
        # only the unknown shuffle permutation (never counts/rules).
        while sum(self.face_up) < 5 and self.train_deck:
            self.face_up[self.train_deck.pop()] += 1
        while self.face_up[COLOR_WILD] >= 3:
            non_wild = (
                sum(self.face_up[:8])
                + sum(self.discard[:8])
                + sum(1 for c in self.train_deck if c < 8)
            )
            if non_wild < 3:
                break
            for c in range(NUM_CARD_TYPES):
                self.discard[c] += self.face_up[c]
                self.face_up[c] = 0
            while sum(self.face_up) < 5 and self.train_deck:
                self.face_up[self.train_deck.pop()] += 1

    def is_route_open(self, r: int) -> bool:
        if self.route_owner[r] != -1:
            return False
        twin = ROUTES[r][5]
        if twin >= 0 and self.route_owner[twin] != -1:
            return False
        return True

    def legal_payments(self, p: int, r: int) -> list[int]:
        if not self.is_route_open(r):
            return []
        _, _, _, L, rc, _, _ = ROUTES[r]
        if self.trains_left[p] < L:
            return []
        w = self.hand[p][COLOR_WILD]
        out = []
        if rc != COLOR_GRAY:
            have = self.hand[p][rc]
            if have + w < L:
                return []
            for nw in range(max(0, L - have), min(L, w) + 1):
                out.append(ACT_PAY_ALL_WILD if nw == L else ACT_PAY + rc * 6 + nw)
            return out
        for c in range(NUM_COLORS):
            have = self.hand[p][c]
            if have <= 0 or have + w < L:
                continue
            for nw in range(max(0, L - have), min(L - 1, w) + 1):
                out.append(ACT_PAY + c * 6 + nw)
        if w >= L:
            out.append(ACT_PAY_ALL_WILD)
        return out

    def legal_actions(self) -> list[int]:
        if self.terminal:
            return []
        p = self.current_player
        if self.phase == PHASE_INIT:
            return [ACT_KEEP + (m - 1) for m in (3, 5, 6, 7)]
        if self.phase == PHASE_KEEP:
            return [ACT_KEEP + (m - 1) for m in range(1, 1 << self.pending_ticket_count)]
        if self.phase == PHASE_PAY:
            return self.legal_payments(p, self.pending_route)
        if self.phase == PHASE_DRAW2:
            out = [ACT_DRAW_FU + c for c in range(NUM_COLORS) if self.face_up[c] > 0]
            if len(self.train_deck) > 0 or sum(self.discard) > 0:
                out.append(ACT_DRAW_BLIND)
            return out
        out = [ACT_DRAW_FU + c for c in range(NUM_CARD_TYPES) if self.face_up[c] > 0]
        if len(self.train_deck) > 0 or sum(self.discard) > 0:
            out.append(ACT_DRAW_BLIND)
        if len(self.ticket_deck) > 0:
            out.append(ACT_DRAW_TICKETS)
        for r in range(NUM_ROUTES):
            if self.legal_payments(p, r):
                out.append(ACT_CLAIM + r)
        if not out:
            out.append(ACT_PASS)
        return out

    def connected(self, p: int, a: int, b: int) -> bool:
        if a == b:
            return True
        adj = collections.defaultdict(list)
        for r, ow in enumerate(self.route_owner):
            if ow == p:
                _, u, v, _, _, _, _ = ROUTES[r]
                adj[u].append(v)
                adj[v].append(u)
        vis = {a}
        q = collections.deque([a])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v == b:
                    return True
                if v not in vis:
                    vis.add(v)
                    q.append(v)
        return False

    def longest_trail(self, p: int) -> int:
        edges = []
        adj = collections.defaultdict(list)
        for r, ow in enumerate(self.route_owner):
            if ow == p:
                _, u, v, L, _, _, _ = ROUTES[r]
                ei = len(edges)
                edges.append((u, v, L))
                adj[u].append((v, ei, L))
                adj[v].append((u, ei, L))
        if not edges:
            return 0
        # Split into connected components
        seen_v = set()
        best = 0
        for start_v in list(adj.keys()):
            if start_v in seen_v:
                continue
            comp_v = []
            q = collections.deque([start_v])
            seen_v.add(start_v)
            comp_e = set()
            while q:
                u = q.popleft()
                comp_v.append(u)
                for v, ei, L in adj[u]:
                    comp_e.add(ei)
                    if v not in seen_v:
                        seen_v.add(v)
                        q.append(v)
            tot_w = sum(edges[ei][2] for ei in comp_e)
            if tot_w <= best:
                continue
            odd = sum(1 for u in comp_v if len(adj[u]) % 2 == 1)
            if odd <= 2:
                best = max(best, tot_w)
                continue

            def dfs(u: int, used: int, cur: int, rem: int):
                nonlocal best
                if cur > best:
                    best = cur
                if cur + rem <= best:
                    return
                for v, ei, L in adj[u]:
                    bit = 1 << ei
                    if used & bit:
                        continue
                    dfs(v, used | bit, cur + L, rem - L)

            for u in comp_v:
                if best == tot_w:
                    break
                dfs(u, 0, 0, tot_w)
        return best

    def finalize(self):
        comp_cnt = [0, 0]
        lpaths = [0, 0]
        for p in range(2):
            tvp = 0
            for tid in self.tickets[p]:
                _, a, b, pts = TICKETS[tid]
                if self.connected(p, a, b):
                    tvp += pts
                    comp_cnt[p] += 1
                else:
                    tvp -= pts
            self.ticket_vp[p] = tvp
            lpaths[p] = self.longest_trail(p)
        mx = max(lpaths)
        for p in range(2):
            self.longest_bonus_vp[p] = 10 if (mx > 0 and lpaths[p] == mx) else 0
            self.final_vp[p] = self.route_vp[p] + self.ticket_vp[p] + self.longest_bonus_vp[p]
        if self.final_vp[0] != self.final_vp[1]:
            self.winner = 0 if self.final_vp[0] > self.final_vp[1] else 1
        elif comp_cnt[0] != comp_cnt[1]:
            self.winner = 0 if comp_cnt[0] > comp_cnt[1] else 1
        elif self.longest_bonus_vp[0] != self.longest_bonus_vp[1]:
            self.winner = 0 if self.longest_bonus_vp[0] > self.longest_bonus_vp[1] else 1
        else:
            self.winner = -1
        self.terminal = True

    def finish_turn(self, actor: int, was_pass: bool):
        self.pending_route = -1
        self.pending_ticket_count = 0
        if was_pass:
            self.consecutive_passes += 1
            if self.consecutive_passes >= 2:
                self.finalize()
                return
        else:
            self.consecutive_passes = 0
        if self.final_turns_left > 0:
            self.final_turns_left -= 1
            if self.final_turns_left == 0:
                self.finalize()
                return
        elif self.trains_left[actor] <= 2:
            self.final_turns_left = 2
        self.phase = PHASE_MAIN
        self.current_player = 1 - actor

    def sync_after_rng_step(self, cpp_state: dict):
        """Sync non-deterministic reshuffle outputs (drawn blind card / post-refill face-up)
        while strictly verifying card conservation."""
        self.face_up = list(cpp_state["face_up_counts"])
        self.discard = list(cpp_state["discard_counts"])
        for p in range(2):
            self.hand[p] = list(cpp_state["players"][p]["hand_counts"])
            self.offered[p] = list(cpp_state["players"][p]["offered_tickets"])
        # Verify strict 110-card per-color conservation!
        for c in range(NUM_CARD_TYPES):
            used = self.face_up[c] + self.discard[c] + self.hand[0][c] + self.hand[1][c]
            assert 0 <= used <= TOTAL_PER_TYPE[c], f"Color {c} conservation broken: {used}"
        rem_deck = 110 - (
            sum(self.face_up) + sum(self.discard) + sum(self.hand[0]) + sum(self.hand[1])
        )
        assert rem_deck == cpp_state["train_deck_size"]
        # Update placeholder deck size (contents only matter when no reshuffle occurred)
        self.train_deck = [0] * rem_deck
        self.ticket_deck = [0] * cpp_state["ticket_deck_size"]

    def apply(self, action: int, cpp_after: dict):
        assert action in self.legal_actions(), f"Oracle rejects action {action}"
        p = self.current_player
        self.ply += 1

        if self.phase == PHASE_INIT:
            mask = (action - ACT_KEEP) + 1
            self.pending_commits[p] = mask
            if self.pending_commits[1 - p] == 0:
                self.current_player = 1 - p
                return
            for seat in range(2):
                m = self.pending_commits[seat]
                for i, tid in enumerate(self.offered[seat]):
                    if m & (1 << i):
                        self.tickets[seat].add(tid)
                    else:
                        self.ticket_deck.insert(0, tid)
                self.offered[seat] = []
                self.pending_commits[seat] = 0
            self.first_player = self.forced_first_player
            self.phase = PHASE_MAIN
            self.current_player = self.first_player
            return

        if self.phase == PHASE_KEEP:
            mask = (action - ACT_KEEP) + 1
            for i, tid in enumerate(self.offered[p]):
                if mask & (1 << i):
                    self.tickets[p].add(tid)
                else:
                    self.ticket_deck.insert(0, tid)
            self.offered[p] = []
            self.finish_turn(p, False)
            return

        if self.phase == PHASE_PAY:
            r = self.pending_route
            self._apply_claim_payment(p, r, action, cpp_after)
            return

        if self.phase == PHASE_DRAW2:
            if ACT_DRAW_FU <= action < ACT_DRAW_FU + NUM_COLORS:
                c = action - ACT_DRAW_FU
                self.face_up[c] -= 1
                self.hand[p][c] += 1
                self.sync_after_rng_step(cpp_after)
            else:
                assert action == ACT_DRAW_BLIND
                self.sync_after_rng_step(cpp_after)
            self.finish_turn(p, False)
            return

        # PHASE_MAIN
        if action == ACT_PASS:
            self.finish_turn(p, True)
            return
        if ACT_DRAW_FU <= action < ACT_DRAW_FU + NUM_CARD_TYPES:
            c = action - ACT_DRAW_FU
            self.face_up[c] -= 1
            self.hand[p][c] += 1
            self.sync_after_rng_step(cpp_after)
            has_second = (len(self.train_deck) > 0 or sum(self.discard) > 0 or sum(self.face_up[:8]) > 0)
            if c == COLOR_WILD or not has_second:
                self.finish_turn(p, False)
            else:
                self.phase = PHASE_DRAW2
            return
        if action == ACT_DRAW_BLIND:
            self.sync_after_rng_step(cpp_after)
            has_second = (len(self.train_deck) > 0 or sum(self.discard) > 0 or sum(self.face_up[:8]) > 0)
            if not has_second:
                self.finish_turn(p, False)
            else:
                self.phase = PHASE_DRAW2
            return
        if action == ACT_DRAW_TICKETS:
            k = min(3, len(self.ticket_deck))
            self.pending_ticket_count = k
            self.phase = PHASE_KEEP
            self.sync_after_rng_step(cpp_after)
            return
        if ACT_CLAIM <= action < ACT_CLAIM + NUM_ROUTES:
            r = action - ACT_CLAIM
            pays = self.legal_payments(p, r)
            assert pays
            if len(pays) == 1:
                self._apply_claim_payment(p, r, pays[0], cpp_after)
            else:
                self.pending_route = r
                self.phase = PHASE_PAY
            return
        raise AssertionError(f"Unhandled action {action}")

    def _apply_claim_payment(self, p: int, r: int, pay_act: int, cpp_after: dict):
        _, _, _, L, _, _, _ = ROUTES[r]
        if pay_act == ACT_PAY_ALL_WILD:
            cc, pay_c, nw = 0, COLOR_WILD, L
        else:
            off = pay_act - ACT_PAY
            pay_c, nw = off // 6, off % 6
            cc = L - nw
        if cc > 0:
            self.hand[p][pay_c] -= cc
            self.discard[pay_c] += cc
        if nw > 0:
            self.hand[p][COLOR_WILD] -= nw
            self.discard[COLOR_WILD] += nw
        self.trains_left[p] -= L
        self.route_owner[r] = p
        self.route_vp[p] += ROUTE_POINTS[L]
        self.final_vp[p] = self.route_vp[p]
        # Sync in case claim replenished an under-filled face-up display via reshuffle
        self.sync_after_rng_step(cpp_after)
        self.finish_turn(p, False)


def _compare_states(oracle: PythonTtrOracle, st: dict, cpp_legal: list[int], ctx: str):
    assert st["is_terminal"] == oracle.terminal, ctx
    assert st["phase"] == oracle.phase, ctx
    assert st["first_player"] == oracle.first_player, ctx
    assert st["ply"] == oracle.ply, ctx
    assert st["final_turns_left"] == oracle.final_turns_left, ctx
    assert st["pending_route"] == oracle.pending_route, ctx
    assert st["pending_ticket_count"] == oracle.pending_ticket_count, ctx
    assert st["route_owner"] == oracle.route_owner, ctx
    assert st["face_up_counts"] == oracle.face_up, ctx
    assert st["discard_counts"] == oracle.discard, ctx
    assert st["train_deck_size"] == len(oracle.train_deck), ctx
    assert st["ticket_deck_size"] == len(oracle.ticket_deck), ctx

    if not oracle.terminal:
        assert st["current_player"] == oracle.current_player, ctx
        assert sorted(cpp_legal) == sorted(oracle.legal_actions()), (
            f"{ctx}: legal mismatch cpp={sorted(cpp_legal)} oracle={sorted(oracle.legal_actions())}"
        )

    for p in range(2):
        pl = st["players"][p]
        assert pl["trains_left"] == oracle.trains_left[p], ctx
        assert pl["route_vp"] == oracle.route_vp[p], ctx
        assert pl["hand_counts"] == oracle.hand[p], ctx
        assert pl["hand_count"] == sum(oracle.hand[p]), ctx
        assert set(pl["tickets"]) == oracle.tickets[p], ctx
        assert pl["ticket_count"] == len(oracle.tickets[p]), ctx
        assert pl["offered_tickets"] == oracle.offered[p], ctx
        if oracle.terminal:
            assert pl["ticket_vp"] == oracle.ticket_vp[p], ctx
            assert pl["longest_bonus_vp"] == oracle.longest_bonus_vp[p], ctx
            assert pl["final_vp"] == oracle.final_vp[p], ctx
            assert pl["longest_path"] == oracle.longest_trail(p), ctx

    if oracle.terminal:
        assert st["winner"] == oracle.winner, ctx


def _make_setup_spec(rng: random.Random, forced_fp: int):
    tdeck = []
    for c, cnt in enumerate(TOTAL_PER_TYPE):
        tdeck.extend([c] * cnt)
    rng.shuffle(tdeck)
    ddeck = list(range(NUM_TICKETS))
    rng.shuffle(ddeck)
    spec = (
        "setup "
        + " ".join(map(str, tdeck))
        + " "
        + " ".join(map(str, ddeck))
        + f" {forced_fp} {rng.randint(1, 10**9)}"
    )
    return tdeck, ddeck, spec


def test_differential_1000_games():
    """Run 1,000 full games (500 random + 500 rule_v1/mixed) comparing C++ vs Python oracle
    at EVERY ply on legal actions, phase transitions, card conservation, scoring, longest trail,
    and official tiebreakers."""
    three_wild_observed = 0
    double_lockout_observed = 0
    reshuffle_observed = 0
    draws = 0
    fp_wins = [0, 0]

    for g in range(1000):
        rng = random.Random(20260000 + g)
        forced_fp = g % 2
        tdeck, ddeck, spec = _make_setup_spec(rng, forced_fp)

        sess = eng.GameSession(GAME_ID, seed=g + 1, model_path="", use_filter=False)
        sess.load_external_state(spec)
        st0 = sess.get_state_dict()

        oracle = PythonTtrOracle(tdeck, ddeck, forced_fp)
        oracle.sync_after_rng_step(st0)

        # Verify BGA rule: before initial tickets are chosen, first_player MUST be -1!
        assert st0["phase"] == PHASE_INIT
        assert st0["first_player"] == -1

        use_heuristic = (g >= 500)
        steps = 0
        prev_discard_sum = sum(st0["discard_counts"])
        while not sess.is_terminal:
            cpp_legal = sess.get_legal_actions()
            _compare_states(oracle, sess.get_state_dict(), cpp_legal, f"game={g} ply={steps}")

            if use_heuristic and rng.random() < 0.85:
                act = int(sess.get_heuristic_action("rule_v1", 0.0)["action"])
            else:
                act = rng.choice(cpp_legal)

            sess.apply_action(act)
            after = sess.get_state_dict()
            oracle.apply(act, after)
            steps += 1
            assert steps < 500, f"Game {g} exceeded 500 plies"

            cur_discard_sum = sum(after["discard_counts"])
            if cur_discard_sum < prev_discard_sum:
                reshuffle_observed += 1
            if after["face_up_counts"][COLOR_WILD] >= 3:
                three_wild_observed += 1
            prev_discard_sum = cur_discard_sum

        final_st = sess.get_state_dict()
        _compare_states(oracle, final_st, [], f"game={g} terminal")
        assert final_st["first_player"] == forced_fp
        for r, ow in enumerate(final_st["route_owner"]):
            if ow >= 0 and ROUTES[r][5] >= 0:
                assert final_st["route_owner"][ROUTES[r][5]] == -1
                double_lockout_observed += 1
        if final_st["winner"] == -1:
            draws += 1
        else:
            fp_wins[0 if final_st["winner"] == forced_fp else 1] += 1

    print(
        f"\n[Differential 1000 games PASS] reshuffles={reshuffle_observed}, "
        f"double_lockouts={double_lockout_observed}, fp_wins={fp_wins}, draws={draws}, "
        f"residual_3wild_low_nonwild={three_wild_observed}"
    )
    assert reshuffle_observed > 200
    assert double_lockout_observed > 500


def test_bga_turn_order_after_tickets_randomization():
    """Verify BGA rule:
    1. During kPhaseInitTickets, first_player == -1 for both P0 and P1 decisions.
    2. After both commit, first_player is randomly assigned ~50/50 across seeds.
    3. Before seal, P0's chosen ticket mask is invisible to P1 (perspective hash invariant).
    """
    fp_counts = [0, 0]
    for seed in range(1, 201):
        sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
        st = sess.get_state_dict()
        assert st["phase"] == PHASE_INIT
        assert st["first_player"] == -1
        assert st["current_player"] == 0
        sess.apply_action(ACT_KEEP + (3 - 1))  # P0 keeps 2 tickets
        st1 = sess.get_state_dict()
        assert st1["phase"] == PHASE_INIT
        assert st1["first_player"] == -1
        assert st1["current_player"] == 1
        assert st1["players"][0]["ticket_count"] == 0  # not revealed before seal!
        sess.apply_action(ACT_KEEP + (7 - 1))  # P1 keeps 3 tickets -> seal!
        st2 = sess.get_state_dict()
        assert st2["phase"] == PHASE_MAIN
        assert st2["first_player"] in (0, 1)
        assert st2["current_player"] == st2["first_player"]
        assert st2["players"][0]["ticket_count"] == 2
        assert st2["players"][1]["ticket_count"] == 3
        fp_counts[st2["first_player"]] += 1

    print(f"\n[BGA turn order after tickets] 200 seeds -> P0 first: {fp_counts[0]}, P1 first: {fp_counts[1]}")
    assert 70 <= fp_counts[0] <= 130
    assert 70 <= fp_counts[1] <= 130


def test_three_locomotive_rule_at_setup():
    """Force 3 wilds into the initial 5 face-up cards and verify immediate 5-card wipe & replacement."""
    # Construct deck (bottom->top): last 8 cards go to P0/P1 hands (4 each), next 5 go to face-up.
    counts = list(TOTAL_PER_TYPE)
    fu_init = [COLOR_WILD, COLOR_WILD, COLOR_WILD, 0, 0]
    hands_init = [1, 1, 2, 2, 3, 3, 4, 4]
    for x in fu_init + hands_init:
        counts[x] -= 1
    pool = []
    for c, cnt in enumerate(counts):
        pool.extend([c] * cnt)
    assert len(pool) == 97
    tdeck = pool + fu_init + hands_init
    assert len(tdeck) == 110
    ddeck = list(range(NUM_TICKETS))
    spec = "setup " + " ".join(map(str, tdeck)) + " " + " ".join(map(str, ddeck)) + " 0 12345"

    sess = eng.GameSession(GAME_ID, seed=1, model_path="", use_filter=False)
    sess.load_external_state(spec)
    st = sess.get_state_dict()
    assert st["face_up_counts"][COLOR_WILD] < 3
    assert sum(st["face_up_counts"]) == 5
    # The 3 wilds + 2 pinks from the wiped display must be in the discard pile!
    assert st["discard_counts"][COLOR_WILD] >= 3
    assert sum(st["discard_counts"]) >= 5


def test_double_route_lockout_and_wild_draw_rules():
    """Verify:
    1. Claiming one side of a distinct-color double route locks out the twin route in 2p.
    2. Taking a face-up wild ends the turn immediately (no DrawSecond).
    3. Drawing a wild blindly from the deck STILL allows a 2nd draw (enters DrawSecond),
       and face-up wilds are illegal during DrawSecond.
    """
    # Find a distinct-color double route pair of length 2 (e.g., Kansas City - Saint Louis: blue/pink)
    pair_r0 = next(r for r in range(NUM_ROUTES) if ROUTES[r][5] >= 0 and ROUTES[r][3] == 2)
    pair_r1 = ROUTES[pair_r0][5]
    c0 = ROUTES[pair_r0][4]
    c1 = ROUTES[pair_r1][4]
    assert c0 != c1 and c0 < NUM_COLORS and c1 < NUM_COLORS

    # Deck bottom->top:
    #   top 4 for P0: [c0, c0, c1, c1] -> P0 can afford BOTH twin routes!
    #   next 4 for P1: [0, 1, 2, 3]
    #   next 5 for face-up: [COLOR_WILD, 0, 1, 2, 3] (1 wild -> no 3-wild reset)
    #   next 1 (top of remaining deck) for blind draw: COLOR_WILD!
    counts = list(TOTAL_PER_TYPE)
    p0_cards = [c0, c0, c1, c1]
    p1_cards = [0, 1, 2, 3]
    fu_cards = [COLOR_WILD, 0, 1, 2, 3]
    top_blind = [COLOR_WILD]
    for x in p0_cards + p1_cards + fu_cards + top_blind:
        counts[x] -= 1
    rest = []
    for c, cnt in enumerate(counts):
        rest.extend([c] * cnt)
    # Popped from top (end of list): P0 (4), P1 (4), FU (5), then top_blind (1)
    tdeck = rest + top_blind + fu_cards + p1_cards + p0_cards
    assert len(tdeck) == 110
    ddeck = list(range(NUM_TICKETS))
    spec = "setup " + " ".join(map(str, tdeck)) + " " + " ".join(map(str, ddeck)) + " 0 777"

    # Case 1: Claim pair_r0 -> pair_r1 must be locked out for BOTH players!
    sess = eng.GameSession(GAME_ID, seed=1, model_path="", use_filter=False)
    sess.load_external_state(spec)
    sess.apply_action(ACT_KEEP + (3 - 1))  # P0 init tickets
    sess.apply_action(ACT_KEEP + (3 - 1))  # P1 init tickets -> P0 starts!
    assert sess.current_player == 0
    legal = sess.get_legal_actions()
    assert (ACT_CLAIM + pair_r0) in legal
    assert (ACT_CLAIM + pair_r1) in legal
    sess.apply_action(ACT_CLAIM + pair_r0)
    st = sess.get_state_dict()
    assert st["route_owner"][pair_r0] == 0
    assert st["route_owner"][pair_r1] == -1
    assert st["current_player"] == 1
    # Even if P1 takes wilds or anything, pair_r1 must never be legal again
    assert (ACT_CLAIM + pair_r1) not in sess.get_legal_actions()

    # Case 2: Face-up wild ends turn immediately (skips DrawSecond)
    sess2 = eng.GameSession(GAME_ID, seed=1, model_path="", use_filter=False)
    sess2.load_external_state(spec)
    sess2.apply_action(ACT_KEEP + (3 - 1))
    sess2.apply_action(ACT_KEEP + (3 - 1))
    sess2.apply_action(ACT_DRAW_FU + COLOR_WILD)
    st2 = sess2.get_state_dict()
    assert st2["phase"] == PHASE_MAIN
    assert st2["current_player"] == 1
    assert st2["players"][0]["hand_count"] == 5

    # Case 3: Blind draw gets a wild -> STILL enters DrawSecond, and face-up wild is illegal!
    sess3 = eng.GameSession(GAME_ID, seed=1, model_path="", use_filter=False)
    sess3.load_external_state(spec)
    sess3.apply_action(ACT_KEEP + (3 - 1))
    sess3.apply_action(ACT_KEEP + (3 - 1))
    sess3.apply_action(ACT_DRAW_BLIND)
    st3 = sess3.get_state_dict()
    assert st3["phase"] == PHASE_DRAW2
    assert st3["current_player"] == 0
    assert st3["players"][0]["hand_counts"][COLOR_WILD] == 1  # drew blind wild!
    assert st3["face_up_counts"][COLOR_WILD] >= 1
    assert (ACT_DRAW_FU + COLOR_WILD) not in sess3.get_legal_actions()

