"""Clean-room BGA Coup (`bga-coupcitystate`) differential oracle & rule tests."""
from __future__ import annotations
import random
import pytest
import dinoboard_engine as eng

INCOME, FOREIGN_AID, COUP_BASE, TAX = 0, 1, 2, 6
ASSASSINATE_BASE, STEAL_BASE, EXCHANGE = 7, 11, 15
CHALLENGE, ALLOW = 16, 17
BLOCK_DUKE, BLOCK_CONTESSA, BLOCK_AMBASSADOR, BLOCK_CAPTAIN, ALLOW_NO_BLOCK = 18, 19, 20, 21, 22
REVEAL0, REVEAL1, LOSE0, LOSE1, RETURN_BASE = 23, 24, 25, 26, 27
DUKE, ASSASSIN, CAPTAIN, AMBASSADOR, CONTESSA = 0, 1, 2, 3, 4
BLOCK_ROLE = {BLOCK_DUKE: DUKE, BLOCK_CONTESSA: CONTESSA, BLOCK_AMBASSADOR: AMBASSADOR, BLOCK_CAPTAIN: CAPTAIN}


def _coup_available() -> bool:
    try: return bool(eng.game_metadata("coup"))
    except Exception: return False

pytestmark = pytest.mark.skipif(not _coup_available(), reason="coup not built")


class BgaCoupOracle:
    """Independent clean-room state machine mirroring BGA coupcitystate.game.php."""

    def __init__(self, n: int, init_d: dict):
        self.n, self.coins, self.alive = n, [1 if n == 2 else 2] * n, [True] * n
        self.rev = [[False, False] for _ in range(n)]
        self.hand = [[init_d["players"][p]["influences"][s]["character"] for s in range(2)] for p in range(n)]
        self.deck = list(init_d["deck_count"])
        assert sum(self.deck) == 15 - 2 * n
        self.stage = self.active = self.current = self.idx = 0
        self.terminal, self.winner = False, -1
        self.act = self.target = self.claimed = self.challenger = self.loser = self.blocker = self.block_role = -1
        self.drawn, self.drawn_live = [-1, -1], [False, False]

    def _lives(self, p: int) -> int:
        return (not self.rev[p][0]) + (not self.rev[p][1])

    def _nth_alive(self, excl: int, idx: int) -> int:
        alives = [(excl + off) % self.n for off in range(1, self.n) if self.alive[(excl + off) % self.n]]
        return alives[idx] if idx < len(alives) else -1

    def _check_end(self) -> bool:
        rem = [p for p in range(self.n) if self.alive[p]]
        if len(rem) == 1: self.terminal, self.winner = True, rem[0]
        return self.terminal

    def _next_turn(self) -> None:
        if self._check_end(): return
        self.active = self.current = self._nth_alive(self.active, 0)
        self.stage = self.idx = 0
        self.act = self.target = self.claimed = self.challenger = self.loser = self.blocker = self.block_role = -1
        self.drawn, self.drawn_live = [-1, -1], [False, False]

    def _finish_block(self) -> None:
        if ASSASSINATE_BASE <= self.act < ASSASSINATE_BASE + 4: self.coins[self.active] = max(0, self.coins[self.active] - 3)
        self._next_turn()

    def _lose(self, p: int, s: int) -> None:
        assert not self.rev[p][s]
        self.rev[p][s] = True
        if self._lives(p) == 0: self.alive[p] = False

    def _block_or_exec(self, post_d: dict) -> None:
        if self.act == FOREIGN_AID and self._nth_alive(self.active, 0) >= 0: self.stage, self.idx, self.current = 4, 0, self._nth_alive(self.active, 0)
        elif ASSASSINATE_BASE <= self.act < STEAL_BASE + 4 and 0 <= self.target < self.n and self.alive[self.target]: self.stage, self.current = 4, self.target
        else: self._exec(post_d)

    def _exec(self, post_d: dict) -> None:
        a, me, t = self.act, self.active, self.target
        if a in (FOREIGN_AID, TAX): self.coins[me] += 2 if a == FOREIGN_AID else 3; self._next_turn()
        elif STEAL_BASE <= a < STEAL_BASE + 4:
            if 0 <= t < self.n and self.alive[t]: amt = min(2, self.coins[t]); self.coins[t] -= amt; self.coins[me] += amt
            self._next_turn()
        elif ASSASSINATE_BASE <= a < ASSASSINATE_BASE + 4:
            self.coins[me] = max(0, self.coins[me] - 3)
            if 0 <= t < self.n and self.alive[t] and self._lives(t) > 0: self.stage, self.current = 10, t
            else: self._next_turn()
        elif a == EXCHANGE:
            for i, c in enumerate(post_d["exchange_drawn"]):
                assert 0 <= c < 5 and self.deck[c] >= 1
                self.deck[c] -= 1; self.drawn[i], self.drawn_live[i] = c, True
            self.stage, self.current = 8, me

    def legal_actions(self) -> list[int]:
        if self.terminal:
            return []
        st, me = self.stage, self.active
        if st == 0:
            w, opps = self.coins[me], [t for t in range(self.n) if t != me and self.alive[t]]
            if w >= 10:
                return [COUP_BASE + t for t in opps]
            acts = [INCOME, FOREIGN_AID, TAX, EXCHANGE]
            acts += [COUP_BASE + t for t in opps] if w >= 7 else []
            acts += [ASSASSINATE_BASE + t for t in opps] if w >= 3 else []
            acts += [STEAL_BASE + t for t in opps if self.coins[t] > 0]
            return sorted(acts)
        if st in (1, 5):
            return [CHALLENGE, ALLOW]
        if st in (2, 6):
            return [REVEAL0 + s for s in range(2) if not self.rev[self.current][s]]
        if st in (3, 7, 10):
            return [LOSE0 + s for s in range(2) if not self.rev[self.current][s]]
        if st == 4:
            if self.act == FOREIGN_AID:
                return [BLOCK_DUKE, ALLOW_NO_BLOCK]
            return [BLOCK_CONTESSA, ALLOW_NO_BLOCK] if self.act < STEAL_BASE else [BLOCK_AMBASSADOR, BLOCK_CAPTAIN, ALLOW_NO_BLOCK]
        pool = [self.hand[me][s] for s in range(2) if not self.rev[me][s] and self.hand[me][s] >= 0]
        return sorted({RETURN_BASE + c for c in pool + [self.drawn[i] for i in range(2) if self.drawn_live[i]]})

    def step(self, act: int, post_d: dict) -> None:
        assert act in self.legal_actions()
        st = self.stage
        if st == 0:
            self.act = act
            if act == INCOME: self.coins[self.active] += 1; self._next_turn()
            elif act == FOREIGN_AID: self._block_or_exec(post_d)
            elif COUP_BASE <= act < COUP_BASE + 4: self.target = act - COUP_BASE; self.coins[self.active] -= 7; self.stage, self.current = 10, self.target
            else:
                if act == TAX: self.claimed = DUKE
                elif ASSASSINATE_BASE <= act < ASSASSINATE_BASE + 4: self.claimed, self.target = ASSASSIN, act - ASSASSINATE_BASE
                elif STEAL_BASE <= act < STEAL_BASE + 4: self.claimed, self.target = CAPTAIN, act - STEAL_BASE
                else: self.claimed = AMBASSADOR
                self.stage, self.idx, self.current = 1, 0, self._nth_alive(self.active, 0)
        elif st in (1, 5):
            owner = self.active if st == 1 else self.blocker
            if act == CHALLENGE: self.challenger, self.stage, self.current = self.current, st + 1, owner
            elif self._nth_alive(owner, self.idx + 1) >= 0: self.idx += 1; self.current = self._nth_alive(owner, self.idx)
            else: self._block_or_exec(post_d) if st == 1 else self._finish_block()
        elif st in (2, 6):
            owner, role, sl = (self.active, self.claimed, act - REVEAL0) if st == 2 else (self.blocker, self.block_role, act - REVEAL0)
            c = self.hand[owner][sl]
            if c == role:
                self.deck[c] += 1; nc = post_d["players"][owner]["influences"][sl]["character"]
                assert self.deck[nc] >= 1
                self.deck[nc] -= 1; self.hand[owner][sl] = nc; self.loser, self.stage, self.current = self.challenger, st + 1, self.challenger
            else:
                self._lose(owner, sl)
                if not self._check_end(): self._next_turn() if st == 2 else self._exec(post_d)
        elif st in (3, 7, 10):
            self._lose(self.current if st == 10 else self.loser, act - LOSE0)
            if not self._check_end(): self._block_or_exec(post_d) if st == 3 else (self._finish_block() if st == 7 else self._next_turn())
        elif st == 4:
            if act == ALLOW_NO_BLOCK:
                if self.act == FOREIGN_AID and self._nth_alive(self.active, self.idx + 1) >= 0: self.idx += 1; self.current = self._nth_alive(self.active, self.idx)
                else: self._exec(post_d)
            else: self.blocker, self.block_role, self.stage, self.idx, self.current = self.current, BLOCK_ROLE[act], 5, 0, self._nth_alive(self.current, 0)
        else:
            ret, me = act - RETURN_BASE, self.active
            for i in range(2):
                if self.drawn_live[i] and self.drawn[i] == ret: self.drawn[i], self.drawn_live[i] = -1, False; break
            else: self.hand[me][next(s for s in range(2) if not self.rev[me][s] and self.hand[me][s] == ret)] = -1
            self.deck[ret] += 1
            if st == 8: self.stage = 9
            else:
                it = iter([self.hand[me][s] for s in range(2) if not self.rev[me][s] and self.hand[me][s] >= 0] + [self.drawn[i] for i in range(2) if self.drawn_live[i]])
                for s in range(2):
                    if not self.rev[me][s]: self.hand[me][s] = next(it)
                self._next_turn()

    def verify(self, gs: eng.GameSession) -> None:
        d = gs.get_state_dict()
        assert (d["is_terminal"], d["winner"], sorted(gs.get_legal_actions())) == (self.terminal, self.winner, self.legal_actions())
        if not self.terminal:
            assert (d["stage"], d["current_player"], d["active_player"]) == (self.stage, self.current, self.active)
        assert d["deck_count"] == self.deck and d["deck_size"] == sum(self.deck)
        tot = list(self.deck)
        for i in range(2):
            if self.drawn_live[i]:
                tot[self.drawn[i]] += 1
        for p, pd in enumerate(d["players"]):
            assert (pd["coins"], pd["alive"]) == (self.coins[p], self.alive[p])
            for s, inf in enumerate(pd["influences"]):
                assert (inf["revealed"], inf["character"]) == (self.rev[p][s], self.hand[p][s])
                if self.hand[p][s] >= 0:
                    tot[self.hand[p][s]] += 1
        assert tot == [3, 3, 3, 3, 3]


@pytest.mark.parametrize("variant,n_players", [("coup", 2), ("coup_3p", 3), ("coup_4p", 4)])
def test_bga_differential_1500_games(variant: str, n_players: int) -> None:
    for ep in range(500):
        seed = 10_000 * n_players + ep
        rng, gs = random.Random(seed ^ 0x9E3779B9), eng.GameSession(variant, seed=seed)
        oracle = BgaCoupOracle(n_players, gs.get_state_dict())
        oracle.verify(gs)
        while not gs.is_terminal:
            legal = gs.get_legal_actions()
            tactical = [a for a in legal if a >= TAX] if (ep % 2 == 1 and oracle.stage == 0) else []
            act = rng.choice(tactical if tactical and rng.random() < 0.75 else legal)
            gs.apply_action(act)
            oracle.step(act, gs.get_state_dict())
            oracle.verify(gs)


def test_starting_coins_2p_vs_3p_4p() -> None:
    assert [p["coins"] for p in eng.GameSession("coup", seed=1).get_state_dict()["players"]] == [1, 1]
    assert [p["coins"] for p in eng.GameSession("coup_3p", seed=1).get_state_dict()["players"]] == [2, 2, 2]
    assert [p["coins"] for p in eng.GameSession("coup_4p", seed=1).get_state_dict()["players"]] == [2, 2, 2, 2]


def test_steal_zero_coin_ban_and_one_coin_transfer() -> None:
    seed = next(s for s in range(1, 200) if DUKE not in [i["character"] for i in eng.GameSession("coup", seed=s).get_state_dict()["players"][1]["influences"]])
    g = eng.GameSession("coup", seed=seed)
    assert STEAL_BASE + 1 in g.get_legal_actions()
    for a in (STEAL_BASE + 1, ALLOW, ALLOW_NO_BLOCK):
        g.apply_action(a)
    assert [p["coins"] for p in g.get_state_dict()["players"]] == [2, 0]
    for a in (TAX, CHALLENGE, REVEAL0):
        g.apply_action(a)
    assert g.get_state_dict()["active_player"] == 0 and (STEAL_BASE + 1) not in g.get_legal_actions()


def test_assassinate_challenged_bluff_refund_vs_block_cost() -> None:
    seed = next(s for s in range(1, 200) if ASSASSIN not in [i["character"] for i in eng.GameSession("coup", seed=s).get_state_dict()["players"][0]["influences"]])
    g = eng.GameSession("coup", seed=seed)
    for a in (TAX, ALLOW, INCOME, ASSASSINATE_BASE + 1):
        g.apply_action(a)
    assert g.get_state_dict()["players"][0]["coins"] == 4
    for a in (CHALLENGE, REVEAL0):
        g.apply_action(a)
    assert g.get_state_dict()["players"][0]["coins"] == 4
    gb = eng.GameSession("coup", seed=1)
    for a in (TAX, ALLOW, INCOME, ASSASSINATE_BASE + 1, ALLOW, BLOCK_CONTESSA, ALLOW):
        gb.apply_action(a)
    assert gb.get_state_dict()["players"][0]["coins"] == 1


def test_assassinate_second_chance_and_double_loss() -> None:
    seed = next(s for s in range(1, 300) if eng.GameSession("coup", seed=s).get_state_dict()["players"][0]["influences"][0]["character"] == ASSASSIN and CONTESSA not in [i["character"] for i in eng.GameSession("coup", seed=s).get_state_dict()["players"][1]["influences"]])
    g1, g2, g3 = (eng.GameSession("coup", seed=seed) for _ in range(3))
    for g in (g1, g2, g3):
        for a in (TAX, ALLOW, INCOME, ASSASSINATE_BASE + 1):
            g.apply_action(a)
    for a in (CHALLENGE, REVEAL0, LOSE0):
        g1.apply_action(a)
    assert (g1.get_state_dict()["stage"], g1.get_state_dict()["current_player"]) == (4, 1)
    for a in (BLOCK_CONTESSA, ALLOW):
        g1.apply_action(a)
    assert not g1.is_terminal and g1.get_state_dict()["players"][0]["coins"] == 1
    for a in (CHALLENGE, REVEAL0, LOSE0, ALLOW_NO_BLOCK, LOSE1):
        g2.apply_action(a)
    assert g2.is_terminal and g2.winner == 0
    for a in (ALLOW, BLOCK_CONTESSA, CHALLENGE, REVEAL0, LOSE1):
        g3.apply_action(a)
    assert g3.is_terminal and g3.winner == 0
