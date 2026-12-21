#!/usr/bin/env python3
"""Phase 3C: Closed-loop turn-by-turn lockstep differential test vs bmboucher_wingspan.

Drives DinoBoard C++ ("wingspan_full180", all 180 Base + Swift Start birds, 26 bonuses,
16 goals) and bmboucher_wingspan in exact lockstep from Setup through Round 4 Game Over:
- Exact 64-bit std::mt19937_64 synchronization for birdfeeder rerolls, dice-outside-feeder
  predator rolls, and mid-game discard-to-deck reshuffles.
- Normalizes the 3 BGA-verified bonus card first-printing errata in bmboucher's catalog
  (Backyard Birder 5..6->3/7+->6, Photographer 4..5->3/6+->6, Anatomist excludes #151
  Tufted Titmouse) + bmboucher's 3 non-clockwise `for p in state.players` loops on P1's
  turn (`ALL_PLAYERS_DRAW`, `FEWEST_FOREST_GAINS_DIE`, `FEWEST_WETLAND_DRAWS_CARD`).
- Verifies legal options at decision points and asserts full board/resource/hand/bonus/
  tray/feeder/deck/goal/6-category-VP/tiebreaker parity after EVERY turn and at Game Over.
"""

from __future__ import annotations

from collections import Counter
import os
import random
import sys
import time
import typing

import dinoboard_engine as eng

BM_SRC = "/home/administrator/wingspan_refs/engines/bmboucher_wingspan/src"
if BM_SRC not in sys.path:
    sys.path.insert(0, BM_SRC)

from wingspan import cards, decisions, state as bm_state
from wingspan.engine import actions as bm_actions, core as bm_core, ledger as bm_ledger
from wingspan.engine.powers import dispatch as bm_dispatch, registry as bm_registry, tray_trade as bm_tray_trade
from wingspan.gamelog import models as gamelog_models

FOOD_TO_IDX = {f: i for i, f in enumerate(cards.ALL_FOODS)}
IDX_TO_FOOD = list(cards.ALL_FOODS)
HAB_TO_IDX = {h: i for i, h in enumerate(cards.ALL_HABITATS)}
IDX_TO_HAB = list(cards.ALL_HABITATS)

ACT_BIRD_BASE = 0
ACT_TRAY_BASE = 180
ACT_SLOT_BASE = 183
ACT_HAB_BASE = 198
ACT_HAB_TRADE_BASE = 201
ACT_FEEDER_BASE = 204
ACT_FEEDER_INV_CHOICE = 209
ACT_FEEDER_SEED_CHOICE = 210
ACT_GAIN_FOOD_BASE = 211
ACT_PAY_FOOD_BASE = 216
ACT_BONUS_BASE = 221
ACT_SETUP_MASK_BASE = 247
ACT_DRAW_DECK = 279
ACT_REROLL_FEEDER = 280
ACT_CONFIRM = 281
ACT_SKIP = 282


class CppMt19937_64(random.Random):
    """Bit-exact Python replica of C++ std::mt19937_64 (`GameSessionWrapper::step_rng_`)."""

    def __init__(self, seed: int) -> None:
        self._mt = [0] * 312
        self._idx = 312
        self.seed(seed)

    def seed(self, a: typing.Any = 0, version: int = 2) -> None:
        s = int(a) & 0xFFFFFFFFFFFFFFFF
        self._mt[0] = s
        for i in range(1, 312):
            prev = self._mt[i - 1]
            self._mt[i] = (6364136223846793005 * (prev ^ (prev >> 62)) + i) & 0xFFFFFFFFFFFFFFFF
        self._idx = 312

    def _twist(self) -> None:
        mt = self._mt
        for i in range(312):
            x = (mt[i] & 0xFFFFFFFF80000000) | (mt[(i + 1) % 312] & 0x7FFFFFFF)
            xa = x >> 1
            if x & 1:
                xa ^= 0xB5026F5AA96619E9
            mt[i] = mt[(i + 156) % 312] ^ xa
        self._idx = 0

    def next_u64(self) -> int:
        if self._idx >= 312:
            self._twist()
        y = self._mt[self._idx]
        self._idx += 1
        y ^= (y >> 29) & 0x5555555555555555
        y ^= (y << 17) & 0x71D67FFFEDA60000
        y ^= (y << 37) & 0xFFF7EEE000000000
        y ^= y >> 43
        return y & 0xFFFFFFFFFFFFFFFF

    def randint(self, a: int, b: int) -> int:
        span = b - a + 1
        return a + int(self.next_u64() % span)

    def shuffle(self, x: list[typing.Any]) -> None:  # type: ignore[override]
        for i in range(len(x) - 1, 0, -1):
            j = int(self.next_u64() % (i + 1))
            x[i], x[j] = x[j], x[i]


_ORACLE_PATCHED = False


def install_bga_oracle_normalizations() -> None:
    """Normalize bmboucher's 3 non-clockwise `state.players` multi-player loops to
    official Wingspan/BGA clockwise order `[(player.id + k) % n]`.
    """
    global _ORACLE_PATCHED
    if _ORACLE_PATCHED:
        return
    _ORACLE_PATCHED = True

    def _cw_all_players_draw(
        engine: bm_core.Engine,
        agent: bm_core.Agent,
        player: bm_state.Player,
        pb: bm_state.PlayedBird,
        habitat: cards.Habitat,
        eff: cards.Effect,
        trigger: str,
    ) -> None:
        n_players = len(engine.state.players)
        if n_players > 1:
            accepted = bm_dispatch.offer_activation_veto(
                engine,
                agent,
                player,
                f"[{player.name}] activate {pb.bird.name}?",
                decisions.PayCostChoice(
                    label="activate",
                    gained_card_count=eff.amount,
                    opp_gained_card_count=(n_players - 1) * eff.amount,
                ),
            )
            if not accepted:
                return
        for k in range(n_players):
            tp = engine.state.players[(player.id + k) % n_players]
            for _ in range(eff.amount):
                bm_ledger.draw_from_deck(engine, tp)

    def _cw_fewest_forest(
        engine: bm_core.Engine,
        agent: bm_core.Agent,
        player: bm_state.Player,
        pb: bm_state.PlayedBird,
        habitat: cards.Habitat,
        eff: cards.Effect,
        trigger: str,
    ) -> None:
        res = bm_tray_trade._fewest_habitat_gate(
            engine,
            agent,
            player,
            pb.bird,
            cards.Habitat.FOREST,
            lambda n_opp: decisions.PayCostChoice(
                label="activate", gained_food_count=1, opp_gained_food_count=n_opp
            ),
        )
        if res is None:
            return
        counts, fewest = res
        n_players = len(engine.state.players)
        for k in range(n_players):
            idx = (player.id + k) % n_players
            if counts[idx] == fewest:
                tp = engine.state.players[idx]
                bm_actions.take_one_from_feeder(
                    engine, engine.agent_for(tp), tp, prompt=f"[{tp.name}] take 1 die"
                )

    def _cw_fewest_wetland(
        engine: bm_core.Engine,
        agent: bm_core.Agent,
        player: bm_state.Player,
        pb: bm_state.PlayedBird,
        habitat: cards.Habitat,
        eff: cards.Effect,
        trigger: str,
    ) -> None:
        res = bm_tray_trade._fewest_habitat_gate(
            engine,
            agent,
            player,
            pb.bird,
            cards.Habitat.WETLAND,
            lambda n_opp: decisions.PayCostChoice(
                label="activate", gained_card_count=1, opp_gained_card_count=n_opp
            ),
        )
        if res is None:
            return
        counts, fewest = res
        n_players = len(engine.state.players)
        for k in range(n_players):
            idx = (player.id + k) % n_players
            if counts[idx] == fewest:
                tp = engine.state.players[idx]
                bm_actions.draw_one_card(engine, engine.agent_for(tp), tp)

    bm_registry._HANDLERS[cards.EffectKind.ALL_PLAYERS_DRAW] = _cw_all_players_draw
    bm_registry._HANDLERS[cards.EffectKind.FEWEST_FOREST_GAINS_DIE] = _cw_fewest_forest
    bm_registry._HANDLERS[cards.EffectKind.FEWEST_WETLAND_DRAWS_CARD] = _cw_fewest_wetland


class LockstepEngine(bm_core.Engine):
    """Engine subclass that routes single-choice forced decisions through agent() too."""

    def ask(self, agent: bm_core.Agent, decision: decisions.Decision[typing.Any]) -> typing.Any:
        choice = agent(self, decision)
        if choice not in decision.choices:
            raise ValueError(f"Illegal choice {choice!r} for {type(decision).__name__}")
        return choice


GOAL_ID_TO_BM_CAT = [
    "eggs_bowl",
    "eggs_cavity",
    "eggs_ground",
    "eggs_platform",
    "birds_forest",
    "birds_grassland",
    "birds_wetland",
    "total_birds",
    "bowl_birds_with_eggs",
    "cavity_birds_with_eggs",
    "ground_birds_with_eggs",
    "platform_birds_with_eggs",
    "eggs_forest",
    "eggs_grassland",
    "eggs_wetland",
    "egg_sets_3habitats",
]


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


class CatalogBridge:
    """1-to-1 lookup between DinoBoard C++ IDs (0..179, 0..25, 0..15) and bmboucher models."""

    def __init__(self) -> None:
        import json

        install_bga_oracle_normalizations()
        cat = json.load(open("/home/administrator/wingspan_refs/verified_catalog.json", encoding="utf-8"))
        bm_birds, bm_bonuses, bm_goals = cards.load_all()

        # Apply the 3 BGA-verified bonus card errata to bmboucher's loaded catalog:
        # 1) Backyard Birder: ((5, 3), (7, 6))
        # 2) Photographer: ((4, 3), (6, 6))
        # 3) Anatomist: excludes #151 Tufted Titmouse
        fixed_bonuses: dict[str, cards.BonusCard] = {}
        for bc_obj in bm_bonuses:
            if bc_obj.name == "Backyard Birder":
                bc_obj = bc_obj.model_copy(update={"thresholds": ((5, 3), (7, 6))})
            elif bc_obj.name == "Photographer":
                bc_obj = bc_obj.model_copy(update={"thresholds": ((4, 3), (6, 6))})
            fixed_bonuses[_norm(bc_obj.name)] = bc_obj

        fixed_birds: dict[str, cards.Bird] = {}
        for b_obj in bm_birds:
            if _norm(b_obj.name) == "tuftedtitmouse" and "Anatomist" in b_obj.bonus_categories:
                cats = tuple(c for c in b_obj.bonus_categories if c != "Anatomist")
                b_obj = b_obj.model_copy(update={"bonus_categories": cats})
            fixed_birds[_norm(b_obj.name)] = b_obj

        goal_by_cat = {g.category: g for g in bm_goals}

        self.bird_by_id: list[cards.Bird] = [fixed_birds[_norm(b["name"])] for b in cat["birds"]]
        self.bird_id_by_name: dict[str, int] = {self.bird_by_id[i].name: i for i in range(180)}
        self.bird_meta: list[dict[str, typing.Any]] = cat["birds"]

        self.bonus_by_id: list[cards.BonusCard] = [
            fixed_bonuses[_norm(bn["name"])] for bn in cat["bonuses"]
        ]
        self.bonus_id_by_name: dict[str, int] = {self.bonus_by_id[i].name: i for i in range(26)}
        self.goal_by_id: list[cards.EndRoundGoal] = [goal_by_cat[c] for c in GOAL_ID_TO_BM_CAT]


BRIDGE: CatalogBridge | None = None


def get_bridge() -> CatalogBridge:
    global BRIDGE
    if BRIDGE is None:
        BRIDGE = CatalogBridge()
    return BRIDGE


def build_synced_game_pair(seed: int) -> tuple[eng.GameSession, bm_state.GameState]:
    """Initialize C++ GameSession('wingspan_full180') and an identically seeded bmboucher GameState."""
    br = get_bridge()
    sess = eng.GameSession("wingspan_full180", seed=seed)

    deck_sz = sess._read_field("bird_deck_size", [])
    bird_deck = [br.bird_by_id[sess._read_field("bird_deck", [i])] for i in range(deck_sz)]
    # Push P1 dealt birds (reverse) then P0 dealt birds (reverse) so _setup_phase pops identical deals!
    for p in (1, 0):
        dealt_b = [br.bird_by_id[sess._read_field("setup_dealt_birds", [p, i])] for i in range(5)]
        for card in reversed(dealt_b):
            bird_deck.append(card)

    bdeck_sz = sess._read_field("bonus_deck_size", [])
    bonus_deck = [br.bonus_by_id[sess._read_field("bonus_deck", [i])] for i in range(bdeck_sz)]
    for p in (1, 0):
        dealt_bn = [br.bonus_by_id[sess._read_field("setup_dealt_bonuses", [p, i])] for i in range(2)]
        for bcard in reversed(dealt_bn):
            bonus_deck.append(bcard)

    tray = [
        br.bird_by_id[tid] if (tid := sess._read_field("tray_birds", [i])) >= 0 else None
        for i in range(3)
    ]
    feeder = bm_state.Birdfeeder()
    fcnt = sess._read_field("feeder_count", [])
    for i in range(fcnt):
        face = sess._read_field("feeder_dice", [i])
        if face == 5:
            feeder.choice_dice += 1
        else:
            feeder.counts.counts[face] += 1

    rgoals = [br.goal_by_id[sess._read_field("round_goals", [r])] for r in range(4)]
    first_p = sess._read_field("first_player", [])

    gs = bm_state.GameState(
        rng=CppMt19937_64(seed),
        players=[bm_state.Player(id=0, name="P0"), bm_state.Player(id=1, name="P1")],
        current_player=first_p,
        start_player=first_p,
        round_idx=0,
        bird_deck=bird_deck,
        bonus_deck=bonus_deck,
        tray=tray,
        birdfeeder=feeder,
        round_goals=rgoals,
    )
    return sess, gs


def assert_full_state_parity(
    sess: eng.GameSession,
    gs: bm_state.GameState,
    tag: str,
    *,
    at_turn_boundary: bool = False,
    at_game_over: bool = False,
) -> None:
    """Assert 100% state parity across board, eggs, cache, tuck, food, hands, bonuses,
    tray, feeder, deck sizes, round-goal scores, 6-part VP breakdown, and winner.
    """
    from wingspan.engine import scoring as bm_scoring

    br = get_bridge()
    if at_game_over:
        assert sess.is_terminal and gs.game_over, f"{tag}: terminal mismatch"
        assert sess._read_field("round", []) == 4, f"{tag}: round != 4"
        assert [sess._read_field("cubes_left", [0]), sess._read_field("cubes_left", [1])] == [0, 0]
    elif at_turn_boundary:
        assert sess._read_field("round", []) == gs.round_idx, f"{tag}: round mismatch"
        for p in range(2):
            c_cpp = sess._read_field("cubes_left", [p])
            c_bm = gs.players[p].action_cubes_left
            assert c_cpp == c_bm, f"{tag}: cubes_left[{p}] {c_cpp} != {c_bm}"

    # Tray & deck/discard parity (at end of Round 4, bmboucher runs an unused post-R4 reset_tray())
    cpp_tray = [sess._read_field("tray_birds", [i]) for i in range(3)]
    bm_tray = [br.bird_id_by_name[b.name] if b is not None else -1 for b in gs.tray]
    cpp_deck_sz = sess._read_field("bird_deck_size", [])
    cpp_disc_sz = sess._read_field("bird_discard_size", [])
    if not at_game_over:
        assert cpp_tray == bm_tray, f"{tag}: tray {cpp_tray} != {bm_tray}"
        assert cpp_deck_sz == len(gs.bird_deck), f"{tag}: bird_deck_size {cpp_deck_sz} != {len(gs.bird_deck)}"
        assert cpp_disc_sz == len(gs.bird_discard), f"{tag}: bird_discard_size {cpp_disc_sz} != {len(gs.bird_discard)}"
    else:
        assert cpp_deck_sz + cpp_disc_sz + sum(1 for t in cpp_tray if t >= 0) == (
            len(gs.bird_deck) + len(gs.bird_discard) + sum(1 for t in bm_tray if t >= 0)
        ), f"{tag}: terminal card conservation mismatch"

    # Birdfeeder exact face multiset parity
    cpp_feeder = Counter(
        sess._read_field("feeder_dice", [i]) for i in range(sess._read_field("feeder_count", []))
    )
    bm_feeder: Counter[int] = Counter()
    for f_idx, cnt in enumerate(gs.birdfeeder.counts.counts):
        if cnt > 0:
            bm_feeder[f_idx] = cnt
    if gs.birdfeeder.choice_dice > 0:
        bm_feeder[5] = gs.birdfeeder.choice_dice
    assert cpp_feeder == bm_feeder, f"{tag}: feeder {cpp_feeder} != {bm_feeder}"

    assert sess._read_field("bonus_deck_size", []) == len(gs.bonus_deck), f"{tag}: bonus_deck_size"
    assert sess._read_field("bonus_discard_size", []) == len(gs.bonus_discard), f"{tag}: bonus_discard_size"

    # Scored round goals so far
    for r_idx, sg in enumerate(gs.scored_goals):
        for p in range(2):
            g_cpp = sess._read_field("round_goal_pts", [p, r_idx])
            assert g_cpp == sg.vp_awarded[p], (
                f"{tag}: round_goal_pts[p={p}, r={r_idx}] {g_cpp} != {sg.vp_awarded[p]}"
            )

    for p in range(2):
        pl = gs.players[p]
        cpp_food = [sess._read_field("food", [p, f]) for f in range(5)]
        assert cpp_food == list(pl.food.counts), f"{tag} P{p}: food {cpp_food} != {pl.food.counts}"

        cpp_hand = {b for b in range(180) if sess._read_field("hand_has_bird", [p, b]) == 1}
        bm_hand = {br.bird_id_by_name[c.name] for c in pl.hand}
        assert cpp_hand == bm_hand, f"{tag} P{p}: hand {cpp_hand} != {bm_hand}"

        cpp_bonus = {bn for bn in range(26) if sess._read_field("bonus_has_card", [p, bn]) == 1}
        bm_bonus = {br.bonus_id_by_name[c.name] for c in pl.bonus_cards}
        assert cpp_bonus == bm_bonus, f"{tag} P{p}: bonus {cpp_bonus} != {bm_bonus}"

        birds_vp = eggs_vp = cached_vp = tucked_vp = 0
        for h_idx, hab in enumerate(IDX_TO_HAB):
            row = pl.board[hab]
            n_cpp = sess._read_field("hab_count", [p, h_idx])
            assert n_cpp == len(row), f"{tag} P{p} h={h_idx}: hab_count {n_cpp} != {len(row)}"
            for c_idx in range(5):
                b_cpp = sess._read_field("slot_bird", [p, h_idx, c_idx])
                e_cpp = sess._read_field("slot_eggs", [p, h_idx, c_idx])
                ca_cpp = sess._read_field("slot_cached", [p, h_idx, c_idx])
                tu_cpp = sess._read_field("slot_tucked", [p, h_idx, c_idx])
                if c_idx < len(row):
                    pb = row[c_idx]
                    b_bm = br.bird_id_by_name[pb.bird.name]
                    assert b_cpp == b_bm, f"{tag} P{p} ({h_idx},{c_idx}): bird {b_cpp} != {b_bm}"
                    assert e_cpp == pb.eggs, f"{tag} P{p} ({h_idx},{c_idx}): eggs {e_cpp} != {pb.eggs}"
                    assert ca_cpp == pb.cached_food.total(), (
                        f"{tag} P{p} ({h_idx},{c_idx}): cached {ca_cpp} != {pb.cached_food.total()}"
                    )
                    assert tu_cpp == pb.tucked_cards, (
                        f"{tag} P{p} ({h_idx},{c_idx}): tucked {tu_cpp} != {pb.tucked_cards}"
                    )
                    birds_vp += pb.bird.points
                    eggs_vp += e_cpp
                    cached_vp += ca_cpp
                    tucked_vp += tu_cpp
                else:
                    assert (b_cpp, e_cpp, ca_cpp, tu_cpp) == (-1, 0, 0, 0)

        if at_game_over:
            d = sess.get_state_dict()
            goals_vp = sum(sess._read_field("round_goal_pts", [p, r]) for r in range(4))
            pub_vp = birds_vp + goals_vp + eggs_vp + cached_vp + tucked_vp
            assert d["public_vp"][p] == pub_vp, f"{tag} P{p}: public_vp {d['public_vp'][p]} != {pub_vp}"
            cpp_bonus_vp = d["final_vp"][p] - pub_vp
            bm_bonus_vp = sum(bm_scoring.bonus_score(pl, bc_obj) for bc_obj in pl.bonus_cards)
            assert cpp_bonus_vp == bm_bonus_vp, f"{tag} P{p}: bonus_vp {cpp_bonus_vp} != {bm_bonus_vp}"
            assert d["final_vp"][p] == pl.final_score, (
                f"{tag} P{p}: final_vp {d['final_vp'][p]} != {pl.final_score}"
            )
            assert sum(cpp_food) == pl.total_food()

    if at_game_over:
        bm_win = bm_scoring.determine_winner(gs.players)
        assert sess.winner == bm_win, f"{tag}: winner {sess.winner} != {bm_win}"


class CoverageStats:
    """Tracks deep rule/mechanic coverage across the lockstep differential batch."""

    def __init__(self) -> None:
        self.games = 0
        self.turns = 0
        self.decisions = 0
        self.birds_played: Counter[int] = Counter()
        self.birds_seen_in_hand_or_tray: set[int] = set()
        self.hab_len_5_hits = 0
        self.full_egg_birds = 0
        self.habitat_trades = 0
        self.deck_reshuffles = 0
        self.birds_moved = 0
        self.repeats_fired = 0
        self.pinks_fired = 0
        self.oystercatcher_drafts = 0
        self.extra_plays_used = 0
        self.voluntary_rerolls = 0
        self.ambiguous_food_payments = 0


def _take_auto_single_feeder_die(sess: eng.GameSession, food_idx: int) -> None:
    """Mirror bmboucher's `take_all_of_food(..., limit=1)` plain-die-first auto-pick."""
    legal = sess.get_legal_actions()
    plain_act = ACT_FEEDER_BASE + food_idx
    if plain_act in legal:
        sess.apply_action(plain_act)
        return
    if food_idx == 0 and ACT_FEEDER_INV_CHOICE in legal:
        sess.apply_action(ACT_FEEDER_INV_CHOICE)
        return
    if food_idx == 1 and ACT_FEEDER_SEED_CHOICE in legal:
        sess.apply_action(ACT_FEEDER_SEED_CHOICE)
        return
    if ACT_SKIP in legal:
        sess.apply_action(ACT_SKIP)


def auto_advance_cpp(sess: eng.GameSession, bm_eng: bm_core.Engine, stats: CoverageStats) -> None:
    """Advance C++ across steps that bmboucher executes automatically without `ask()`."""
    br = get_bridge()
    while not sess.is_terminal:
        ph = sess._read_field("phase", [])
        legal = sess.get_legal_actions()
        if ph == 11:  # kPhasePowerConfirm
            sb = sess._read_field("active_spec_bird", [])
            sub_half = sess._read_field("pending_sub_half", [])
            if sb < 0 or sub_half != 0:
                break
            pkind = br.bird_meta[sb]["power_kind_id"]
            if pkind in (1, 6, 9, 13, 36, 37, 40):
                sess.apply_action(ACT_CONFIRM)
                continue
            if pkind in (7, 8):
                opp = 1 - sess.current_player
                n_opp_feeders = sum(
                    1
                    for h_i in range(3)
                    for c_i in range(sess._read_field("hab_count", [opp, h_i]))
                    if sess._read_field("pink_used", [opp, h_i, c_i]) == 0
                    and br.bird_meta[sess._read_field("slot_bird", [opp, h_i, c_i])]["power_kind_id"] == 32
                )
                if n_opp_feeders == 0:
                    sess.apply_action(ACT_CONFIRM)
                    continue
                break
            if pkind == 39:  # kPowerGainAllFoodFeeder
                if ACT_REROLL_FEEDER not in legal:
                    sess.apply_action(ACT_CONFIRM if ACT_CONFIRM in legal else ACT_SKIP)
                    continue
                break
            break
        if ph == 13:  # kPhasePowerGainFeederDie
            sb = sess._read_field("active_spec_bird", [])
            if sb >= 0:
                meta = br.bird_meta[sb]
                pkind = meta["power_kind_id"]
                if pkind in (2, 4) and ACT_REROLL_FEEDER not in legal:
                    f_map = {
                        "kFoodInvertebrate": 0,
                        "kFoodSeed": 1,
                        "kFoodFish": 2,
                        "kFoodFruit": 3,
                        "kFoodRodent": 4,
                    }
                    _take_auto_single_feeder_die(sess, f_map[meta["power_food_a_cpp"]])
                    continue
            break
        if ph == 24:  # kPhasePinkResolve
            q_kind = sess._read_field("pink_q_kind", [0])
            if q_kind in (33, 35):
                stats.pinks_fired += 1
                sess.apply_action(ACT_CONFIRM)
                continue
            break
        break


def apply_cpp_food_payment(
    sess: eng.GameSession, bird_meta: dict[str, typing.Any], paid_counts: list[int]
) -> None:
    """Feed a chosen FoodPool multiset into C++ `kPhasePlayPayFood` in canonical order:
    1-for-1 matched tokens first (reducing `rem[f]` to 0 for any `paid[f] > need[f]`),
    followed by remaining wild / 2-for-1 tokens.
    """
    if sess._read_field("phase", []) != 3:
        return
    if bird_meta["is_or_cost"]:
        tokens = [f for f in range(5) for _ in range(paid_counts[f])]
    else:
        need = bird_meta["food_cost"]
        matched: list[int] = []
        extra: list[int] = []
        for f in range(5):
            m = min(need[f], paid_counts[f])
            matched.extend([f] * m)
            extra.extend([f] * (paid_counts[f] - m))
        tokens = matched + extra
    for f in tokens:
        assert sess._read_field("phase", []) == 3
        act = ACT_PAY_FOOD_BASE + f
        assert act in sess.get_legal_actions(), f"pay token {f} not legal in {sess.get_legal_actions()}"
        sess.apply_action(act)
    assert sess._read_field("phase", []) != 3, "C++ still in kPhasePlayPayFood after payment"


class LockstepCoordinator:
    """Translates every bmboucher Decision <-> DinoBoard C++ ActionId in lockstep."""

    def __init__(
        self,
        sess: eng.GameSession,
        seed: int,
        mode: str,
        stats: CoverageStats,
    ) -> None:
        self.sess = sess
        self.seed = seed
        self.mode = mode  # "coverage_greedy", "card_churn", or "random"
        self.py_rng = random.Random(seed * 6364136223846793005 + 1442695040888963407)
        self.stats = stats
        self.prev_deck_size = sess._read_field("bird_deck_size", [])
        self.pending_convert: tuple[str, bool, int | None] | None = None
        self.queued_play_eggs: list[tuple[int, int]] = []
        self.queued_food_pay: list[int] | None = None
        self.oyster_pass_queue: list[int] = []

    def _track_deck(self) -> None:
        cur_sz = self.sess._read_field("bird_deck_size", [])
        if cur_sz > self.prev_deck_size:
            self.stats.deck_reshuffles += 1
        self.prev_deck_size = cur_sz

    def _step_cpp(self, action: int) -> None:
        legal = self.sess.get_legal_actions()
        assert action in legal, (
            f"seed={self.seed} phase={self.sess._read_field('phase', [])}: "
            f"action {action} not in C++ legal {legal}"
        )
        self.sess.apply_action(action)
        self._track_deck()

    def _pick_bird_score(self, bird_id: int) -> float:
        meta = get_bridge().bird_meta[bird_id]
        if self.mode == "card_churn":
            pk = meta["power_kind_key"]
            is_wet = 40.0 if (meta["habitat_mask"] & 4) != 0 else 0.0
            churn = 35.0 if ("draw" in pk or "tuck" in pk or "predator" in pk) else 0.0
            return is_wet + churn - 6.0 * float(meta["total_food_cost"]) + self.py_rng.random()
        underplayed_bonus = -8.0 * float(self.stats.birds_played[bird_id])
        return underplayed_bonus + float(meta["vp"]) + 2.0 * (meta["power_color_key"] != "none") + self.py_rng.random()

    def __call__(self, engine: bm_core.Engine, decision: decisions.Decision[typing.Any]) -> typing.Any:
        br = get_bridge()
        self.stats.decisions += 1

        # 0. Queued follow-ups from PlayBird / Habitat Convert / Oystercatcher pass
        if isinstance(decision, decisions.RemoveEggDecision) and self.queued_play_eggs:
            h_idx, slot_idx = self.queued_play_eggs.pop(0)
            hab = IDX_TO_HAB[h_idx]
            for ch in decision.choices:
                if isinstance(ch, decisions.BoardTargetChoice) and ch.habitat == hab and ch.slot == slot_idx:
                    return ch
            raise AssertionError(f"Queued egg ({hab}, {slot_idx}) not in {decision.choices}")

        if isinstance(decision, decisions.PayBirdFoodDecision):
            assert self.queued_food_pay is not None
            target = self.queued_food_pay
            self.queued_food_pay = None
            for ch in decision.choices:
                if list(ch.payment.counts) == target:
                    return ch
            raise AssertionError(f"Queued food payment {target} not in {decision.choices}")

        if self.pending_convert is not None:
            kind, will_trade, payload = self.pending_convert
            if isinstance(decision, decisions.AcceptExchangeDecision):
                if not will_trade:
                    self.pending_convert = None
                    return next(c for c in decision.choices if isinstance(c, decisions.SkipChoice))
                return next(c for c in decision.choices if isinstance(c, decisions.PayCostChoice))
            if isinstance(decision, decisions.DiscardBirdForFoodDecision) and kind == "forest":
                self.pending_convert = None
                assert payload is not None
                return next(c for c in decision.choices if br.bird_id_by_name[c.bird.name] == payload)
            if isinstance(decision, decisions.SpendFoodForEggDecision) and kind == "grassland":
                self.pending_convert = None
                assert payload is not None
                return next(c for c in decision.choices if FOOD_TO_IDX[c.food] == payload)
            if isinstance(decision, decisions.RemoveEggDecision) and kind == "wetland":
                self.pending_convert = None
                assert payload is not None
                th, tc = payload // 5, payload % 5
                return next(
                    c
                    for c in decision.choices
                    if isinstance(c, decisions.BoardTargetChoice)
                    and c.habitat == IDX_TO_HAB[th]
                    and c.slot == tc
                )

        if isinstance(decision, decisions.BirdPowerDiscardFromHandDecision) and self.oyster_pass_queue:
            bid = self.oyster_pass_queue.pop(0)
            return next(c for c in decision.choices if br.bird_id_by_name[c.bird.name] == bid)

        # Advance C++ across automatic zero-decision steps before matching current decision
        auto_advance_cpp(self.sess, engine, self.stats)

        if isinstance(decision, decisions.SetupDecision):
            return self._handle_setup(decision)
        if isinstance(decision, decisions.MainActionDecision):
            return self._handle_main_action(engine, decision)
        if isinstance(decision, decisions.PlayBirdDecision):
            return self._handle_play_bird(engine, decision)
        return self._handle_subdecision(engine, decision)


    def _handle_setup(self, decision: decisions.SetupDecision) -> decisions.SetupChoice:
        br = get_bridge()
        p = decision.player_id
        assert self.sess._read_field("phase", []) == 0 and self.sess.current_player == p
        for b in decision.dealt_cards:
            self.stats.birds_seen_in_hand_or_tray.add(br.bird_id_by_name[b.name])

        if self.mode == "random":
            chosen = self.py_rng.choice(decision.choices)
        else:
            # Prefer keeping 2-3 high-priority / underplayed birds so early plays succeed quickly
            best_s = -1e18
            chosen = decision.choices[0]
            for ch in decision.choices:
                if len(ch.kept_cards) not in (2, 3):
                    continue
                s = sum(self._pick_bird_score(br.bird_id_by_name[c.name]) for c in ch.kept_cards)
                if s > best_s:
                    best_s = s
                    chosen = ch

        kept_set = {c.name for c in chosen.kept_cards}
        bmask = sum(1 << i for i, c in enumerate(decision.dealt_cards) if c.name in kept_set)
        fmask = sum(1 << FOOD_TO_IDX[f] for f in chosen.kept_foods)
        assert chosen.bonus_card is not None
        bn_id = br.bonus_id_by_name[chosen.bonus_card.name]
        self._step_cpp(ACT_SETUP_MASK_BASE + bmask)
        self._step_cpp(ACT_SETUP_MASK_BASE + fmask)
        self._step_cpp(ACT_BONUS_BASE + bn_id)
        return chosen

    def _handle_main_action(
        self, engine: bm_core.Engine, decision: decisions.MainActionDecision
    ) -> decisions.MainActionChoice:
        br = get_bridge()
        p = decision.player_id
        assert self.sess._read_field("phase", []) == 1, (
            f"seed={self.seed}: expected kPhaseMainTurn(1), got {self.sess._read_field('phase', [])}"
        )
        assert self.sess.current_player == p
        for i in range(3):
            tb = self.sess._read_field("tray_birds", [i])
            if tb >= 0:
                self.stats.birds_seen_in_hand_or_tray.add(tb)

        assert_full_state_parity(
            self.sess,
            engine.state,
            f"seed={self.seed} r={engine.state.round_idx} t={engine.state.turn_counter}",
            at_turn_boundary=True,
        )
        self.stats.turns += 1

        cpp_legal = self.sess.get_legal_actions()
        bm_has_play = any(c.action == decisions.MainAction.PLAY_BIRD for c in decision.choices)
        cpp_has_play = any(0 <= a < 180 for a in cpp_legal)
        assert bm_has_play == cpp_has_play, (
            f"seed={self.seed}: PLAY_BIRD availability mismatch bm={bm_has_play} cpp={cpp_has_play}"
        )

        if self.mode == "random":
            chosen = self.py_rng.choice(decision.choices)
        elif self.mode == "card_churn":
            play_ch = next((c for c in decision.choices if c.action == decisions.MainAction.PLAY_BIRD), None)
            pl = engine.state.players[p]
            w_len = len(pl.board[cards.Habitat.WETLAND])
            has_wet_play = play_ch is not None and any(
                c.habitat == cards.Habitat.WETLAND
                for c in bm_actions.playable_bird_plays(pl, cards.Habitat.WETLAND)
            ) if False else (
                play_ch is not None and len(bm_actions.playable_bird_plays(pl, cards.Habitat.WETLAND)) > 0
            )
            if has_wet_play and w_len < 5:
                chosen = play_ch
            elif w_len < 4 and pl.total_eggs < 2 and sum(len(r) for r in pl.board.values()) > 0 and self.py_rng.random() < 0.7:
                chosen = next(c for c in decision.choices if c.action == decisions.MainAction.LAY_EGGS)
            elif w_len < 4 and pl.total_food() < 2 and len(pl.hand) >= 2 and self.py_rng.random() < 0.75:
                chosen = next(c for c in decision.choices if c.action == decisions.MainAction.GAIN_FOOD)
            else:
                chosen = next(c for c in decision.choices if c.action == decisions.MainAction.DRAW_CARDS)
        else:
            play_ch = next((c for c in decision.choices if c.action == decisions.MainAction.PLAY_BIRD), None)
            pl = engine.state.players[p]
            if play_ch is not None and self.py_rng.random() < 0.82:
                chosen = play_ch
            else:
                need_eggs = any(
                    len(pl.board[h]) in (1, 2, 3, 4) and pl.total_eggs < 2 for h in cards.ALL_HABITATS
                )
                if pl.total_food() <= 1 and self.py_rng.random() < 0.7:
                    act_t = decisions.MainAction.GAIN_FOOD
                elif (need_eggs or self.py_rng.random() < 0.45) and any(len(pl.board[h]) > 0 for h in cards.ALL_HABITATS):
                    act_t = decisions.MainAction.LAY_EGGS
                elif len(pl.hand) <= 1 and self.py_rng.random() < 0.7:
                    act_t = decisions.MainAction.DRAW_CARDS
                else:
                    act_t = self.py_rng.choice(
                        [decisions.MainAction.GAIN_FOOD, decisions.MainAction.LAY_EGGS, decisions.MainAction.DRAW_CARDS]
                    )
                chosen = next(c for c in decision.choices if c.action == act_t)

        if chosen.action == decisions.MainAction.PLAY_BIRD:
            return chosen

        pl = engine.state.players[p]
        if chosen.action == decisions.MainAction.GAIN_FOOD:
            can_t = (ACT_HAB_TRADE_BASE + 0) in cpp_legal
            assert can_t == (pl.board.action_offers_convert(cards.Habitat.FOREST) and len(pl.hand) > 0)
            if can_t and self.py_rng.random() < 0.55:
                disc_b = min(
                    (br.bird_id_by_name[c.name] for c in pl.hand), key=self._pick_bird_score
                )
                self._step_cpp(ACT_HAB_TRADE_BASE + 0)
                self._step_cpp(ACT_BIRD_BASE + disc_b)
                self.pending_convert = ("forest", True, disc_b)
                self.stats.habitat_trades += 1
            else:
                self._step_cpp(ACT_HAB_BASE + 0)
                if can_t:
                    self.pending_convert = ("forest", False, None)
        elif chosen.action == decisions.MainAction.LAY_EGGS:
            egg_room = sum(pb.bird.egg_limit - pb.eggs for row in pl.board.values() for pb in row)
            base_eggs = pl.board.lay_eggs_count()
            can_t_bm = pl.board.action_offers_convert(cards.Habitat.GRASSLAND) and pl.total_food() > 0 and egg_room > base_eggs
            if can_t_bm and self.py_rng.random() < 0.55:
                avail_f = [f for f in range(5) if pl.food.counts[f] > 0]
                pay_f = self.py_rng.choice(avail_f)
                self._step_cpp(ACT_HAB_TRADE_BASE + 1)
                self._step_cpp(ACT_PAY_FOOD_BASE + pay_f)
                self.pending_convert = ("grassland", True, pay_f)
                self.stats.habitat_trades += 1
            else:
                self._step_cpp(ACT_HAB_BASE + 1)
                # Note: if egg_room <= base_eggs, bmboucher won't offer convert after base eggs fill board!
                if can_t_bm:
                    self.pending_convert = ("grassland", False, None)
        else:
            avail_cards = sum(1 for t in engine.state.tray if t is not None) + len(engine.state.bird_deck) + len(engine.state.bird_discard)
            base_cards = pl.board.draw_cards_count()
            can_t = (ACT_HAB_TRADE_BASE + 2) in cpp_legal and avail_cards > base_cards
            if can_t and self.py_rng.random() < 0.55:
                egg_slots = [
                    h_i * 5 + s_i
                    for h_i, h in enumerate(IDX_TO_HAB)
                    for s_i, pb in enumerate(pl.board[h])
                    if pb.eggs > 0
                ]
                es = self.py_rng.choice(egg_slots)
                self._step_cpp(ACT_HAB_TRADE_BASE + 2)
                self._step_cpp(ACT_SLOT_BASE + es)
                self.pending_convert = ("wetland", True, es)
                self.stats.habitat_trades += 1
            else:
                self._step_cpp(ACT_HAB_BASE + 2)
                if can_t:
                    self.pending_convert = ("wetland", False, None)
        return chosen


    def _handle_play_bird(
        self, engine: bm_core.Engine, decision: decisions.PlayBirdDecision
    ) -> decisions.PlayBirdChoice:
        from wingspan.engine import helpers as bm_helpers

        br = get_bridge()
        p = decision.player_id
        ph = self.sess._read_field("phase", [])
        assert ph in (1, 23), f"seed={self.seed}: PlayBirdDecision at unexpected phase {ph}"
        if ph == 23:
            self.stats.extra_plays_used += 1

        cpp_legal = set(self.sess.get_legal_actions())
        bm_birds_offered = {br.bird_id_by_name[c.bird.name] for c in decision.choices}
        cpp_birds_offered = {a for a in cpp_legal if 0 <= a < 180}
        assert bm_birds_offered == cpp_birds_offered, (
            f"seed={self.seed} ph={ph}: playable birds mismatch bm={bm_birds_offered} cpp={cpp_birds_offered}"
        )

        if self.mode == "random":
            chosen = self.py_rng.choice(decision.choices)
        else:
            chosen = max(
                decision.choices,
                key=lambda c: self._pick_bird_score(br.bird_id_by_name[c.bird.name])
                + (2.5 if self.mode == "card_churn" and c.habitat == cards.Habitat.WETLAND else 0.0),
            )

        bid = br.bird_id_by_name[chosen.bird.name]
        h_idx = HAB_TO_IDX[chosen.habitat]
        self.stats.birds_played[bid] += 1

        # Verify habitat choices for this specific bird match C++
        bm_habs_for_bird = {HAB_TO_IDX[c.habitat] for c in decision.choices if c.bird.name == chosen.bird.name}
        self._step_cpp(ACT_BIRD_BASE + bid)
        if self.sess._read_field("phase", []) == 2:  # kPhasePlayChooseHabitat
            cpp_habs = {a - ACT_HAB_BASE for a in self.sess.get_legal_actions()}
            assert bm_habs_for_bird == cpp_habs, (
                f"seed={self.seed} bird={bid}: habs {bm_habs_for_bird} != {cpp_habs}"
            )
            self._step_cpp(ACT_HAB_BASE + h_idx)
        else:
            assert len(bm_habs_for_bird) == 1

        # Resolve food payment (C++ pays food before eggs; bmboucher removes eggs before paying food)
        pl = engine.state.players[p]
        payments = bm_helpers.enumerate_payments(pl.food, chosen.bird.food_cost)
        assert len(payments) >= 1
        if len(payments) >= 2:
            assert self.sess._read_field("phase", []) == 3
            self.stats.ambiguous_food_payments += 1
        chosen_pay = self.py_rng.choice(payments)
        self.queued_food_pay = list(chosen_pay.counts)
        if self.sess._read_field("phase", []) == 3:
            apply_cpp_food_payment(self.sess, br.bird_meta[bid], self.queued_food_pay)

        # Resolve egg cost removals
        egg_cost = pl.board.next_egg_cost(chosen.habitat)
        self.queued_play_eggs = []
        for _ in range(egg_cost):
            assert self.sess._read_field("phase", []) == 4
            cpp_egg_slots = [a - ACT_SLOT_BASE for a in self.sess.get_legal_actions()]
            chosen_slot = self.py_rng.choice(cpp_egg_slots)
            self._step_cpp(ACT_SLOT_BASE + chosen_slot)
            self.queued_play_eggs.append((chosen_slot // 5, chosen_slot % 5))

        if len(pl.board[chosen.habitat]) + 1 == 5:
            self.stats.hab_len_5_hits += 1
        return chosen


    def _handle_subdecision(
        self, engine: bm_core.Engine, decision: decisions.Decision[typing.Any]
    ) -> typing.Any:
        br = get_bridge()
        p = decision.player_id
        ph = self.sess._read_field("phase", [])
        cpp_legal = set(self.sess.get_legal_actions())

        if isinstance(decision, decisions.AcceptExchangeDecision):
            # When all 180 cards are in hands/boards (deck==0 and discard==0), C++ auto-skips
            # deck-only powers (AllPlayersDraw, PredatorHunt, DrawNPlusOneDraft, TuckFromDeckPaid)
            # instead of posing a 0-card question. Decline in bmboucher without stepping C++.
            if len(engine.state.bird_deck) + len(engine.state.bird_discard) == 0:
                sb_now = self.sess._read_field("active_spec_bird", [])
                if sb_now < 0 or br.bird_meta[sb_now]["name"] not in decision.prompt:
                    return next(c for c in decision.choices if isinstance(c, decisions.SkipChoice))
            assert self.sess.current_player == p
            accept_p = 0.85 if self.mode != "random" else 0.55
            chosen = (
                next(c for c in decision.choices if isinstance(c, decisions.PayCostChoice))
                if self.py_rng.random() < accept_p
                else next(c for c in decision.choices if isinstance(c, decisions.SkipChoice))
            )
            is_accept = isinstance(chosen, decisions.PayCostChoice)
            if ph == 14:  # kPhasePowerMayCache
                self._step_cpp(ACT_CONFIRM if is_accept else ACT_SKIP)
            elif ph == 23:  # kPhasePowerPlayAdditionalBird
                if not is_accept:
                    self._step_cpp(ACT_SKIP)
            elif ph == 16:  # kPhasePowerPayEgg
                if not is_accept:
                    self._step_cpp(ACT_SKIP)
            elif ph == 17:  # kPhasePowerPayFood (#22 TuckFromDeckPaid)
                if is_accept:
                    pay_acts = [a for a in cpp_legal if ACT_PAY_FOOD_BASE <= a < ACT_PAY_FOOD_BASE + 5]
                    assert len(pay_acts) == 1
                    self._step_cpp(pay_acts[0])
                else:
                    self._step_cpp(ACT_SKIP)
            elif ph == 11:  # kPhasePowerConfirm
                self._step_cpp(ACT_CONFIRM if is_accept else ACT_SKIP)
            else:
                raise AssertionError(f"AcceptExchangeDecision at unexpected C++ phase {ph}")
            return chosen

        if isinstance(decision, decisions.ActivateTuckDecision):
            assert ph in (18, 24) and self.sess.current_player == p
            accept_p = 0.80 if self.mode != "random" else 0.55
            chosen = (
                next(c for c in decision.choices if isinstance(c, decisions.TuckActivateChoice))
                if self.py_rng.random() < accept_p
                else next(c for c in decision.choices if isinstance(c, decisions.SkipChoice))
            )
            if isinstance(chosen, decisions.SkipChoice):
                self._step_cpp(ACT_SKIP)
            elif ph == 24:
                self.stats.pinks_fired += 1
            return chosen

        if isinstance(decision, decisions.BirdPowerTuckFromHandDecision):
            assert ph in (18, 24) and self.sess.current_player == p
            bm_ids = {br.bird_id_by_name[c.bird.name] for c in decision.choices}
            cpp_ids = {a for a in cpp_legal if 0 <= a < 180}
            assert bm_ids == cpp_ids, f"tuck hand mismatch {bm_ids} != {cpp_ids}"
            chosen = min(decision.choices, key=lambda c: self._pick_bird_score(br.bird_id_by_name[c.bird.name]))
            self._step_cpp(ACT_BIRD_BASE + br.bird_id_by_name[chosen.bird.name])
            return chosen

        if isinstance(decision, decisions.ResetBirdfeederDecision):
            assert ph in (6, 11, 13, 24) and self.sess.current_player == p
            assert ACT_REROLL_FEEDER in cpp_legal
            chosen = self.py_rng.choice(decision.choices)
            is_reset = isinstance(chosen, decisions.ResetBirdfeederChoice)
            if is_reset:
                self.stats.voluntary_rerolls += 1
            sb = self.sess._read_field("active_spec_bird", [])
            prev_slot = self.sess._read_field("active_slot", [])
            pkind = br.bird_meta[sb]["power_kind_id"] if sb >= 0 else 0
            f_map = {"kFoodInvertebrate": 0, "kFoodSeed": 1, "kFoodFish": 2, "kFoodFruit": 3, "kFoodRodent": 4}
            if ph == 11 and pkind == 39:  # kPowerGainAllFoodFeeder
                if is_reset:
                    self._step_cpp(ACT_REROLL_FEEDER)
                if self.sess._read_field("phase", []) == 11 and self.sess._read_field("active_slot", []) == prev_slot:
                    leg2 = self.sess.get_legal_actions()
                    self._step_cpp(ACT_CONFIRM if ACT_CONFIRM in leg2 else ACT_SKIP)
            elif ph == 13 and pkind in (2, 4):
                if is_reset:
                    self._step_cpp(ACT_REROLL_FEEDER)
                if self.sess._read_field("phase", []) == 13 and self.sess._read_field("active_slot", []) == prev_slot:
                    _take_auto_single_feeder_die(self.sess, f_map[br.bird_meta[sb]["power_food_a_cpp"]])
                    self._track_deck()
            elif ph == 13 and pkind == 3:
                if is_reset:
                    self._step_cpp(ACT_REROLL_FEEDER)
                if self.sess._read_field("phase", []) == 13 and self.sess._read_field("active_slot", []) == prev_slot:
                    leg2 = self.sess.get_legal_actions()
                    if not any(204 <= a <= 210 for a in leg2):
                        self._step_cpp(ACT_SKIP)
            else:
                if is_reset:
                    self._step_cpp(ACT_REROLL_FEEDER)
            return chosen

        if isinstance(decision, decisions.GainFoodDecision):
            assert self.sess.current_player == p
            if ph == 12:  # kPhasePowerChooseSupplyFood
                bm_f = {FOOD_TO_IDX[c.food] for c in decision.choices if isinstance(c, decisions.FoodChoice)}
                cpp_f = {a - ACT_GAIN_FOOD_BASE for a in cpp_legal}
                assert bm_f == cpp_f, f"supply gain mismatch {bm_f} != {cpp_f}"
                chosen = self.py_rng.choice(decision.choices)
                assert isinstance(chosen, decisions.FoodChoice)
                self._step_cpp(ACT_GAIN_FOOD_BASE + FOOD_TO_IDX[chosen.food])
                return chosen
            assert ph in (6, 13, 24), f"GainFoodDecision at unexpected phase {ph}"
            if ph == 24:
                self.stats.pinks_fired += 1
            bm_opts: set[int] = set()
            for c in decision.choices:
                assert isinstance(c, decisions.FoodChoice)
                fi = FOOD_TO_IDX[c.food]
                act = (ACT_FEEDER_INV_CHOICE if fi == 0 else ACT_FEEDER_SEED_CHOICE) if c.from_choice_die else (ACT_FEEDER_BASE + fi)
                bm_opts.add(act)
            cpp_opts = {a for a in cpp_legal if 204 <= a <= 210}
            assert bm_opts == cpp_opts, f"feeder gain mismatch {bm_opts} != {cpp_opts}"
            chosen = self.py_rng.choice(decision.choices)
            assert isinstance(chosen, decisions.FoodChoice)
            fi = FOOD_TO_IDX[chosen.food]
            act = (ACT_FEEDER_INV_CHOICE if fi == 0 else ACT_FEEDER_SEED_CHOICE) if chosen.from_choice_die else (ACT_FEEDER_BASE + fi)
            self._step_cpp(act)
            return chosen

        return self._handle_subdecision_tail(engine, decision, ph, p, cpp_legal)


    def _handle_subdecision_tail(
        self,
        engine: bm_core.Engine,
        decision: decisions.Decision[typing.Any],
        ph: int,
        p: int,
        cpp_legal: set[int],
    ) -> typing.Any:
        br = get_bridge()
        assert self.sess.current_player == p, f"player mismatch cpp={self.sess.current_player} bm={p} ph={ph}"

        if isinstance(decision, decisions.SpendFoodDecision):
            assert ph == 17
            bm_f = {FOOD_TO_IDX[c.food] for c in decision.choices if isinstance(c, decisions.FoodChoice)}
            cpp_f = {a - ACT_PAY_FOOD_BASE for a in cpp_legal if ACT_PAY_FOOD_BASE <= a < ACT_PAY_FOOD_BASE + 5}
            assert bm_f == cpp_f
            chosen = self.py_rng.choice(decision.choices)
            assert isinstance(chosen, decisions.FoodChoice)
            self._step_cpp(ACT_PAY_FOOD_BASE + FOOD_TO_IDX[chosen.food])
            return chosen

        if isinstance(decision, decisions.RemoveEggDecision):
            assert ph == 16
            bm_slots = {HAB_TO_IDX[c.habitat] * 5 + c.slot for c in decision.choices if isinstance(c, decisions.BoardTargetChoice)}
            cpp_slots = {a - ACT_SLOT_BASE for a in cpp_legal if ACT_SLOT_BASE <= a < ACT_SLOT_BASE + 15}
            assert bm_slots == cpp_slots
            chosen = self.py_rng.choice(decision.choices)
            assert isinstance(chosen, decisions.BoardTargetChoice)
            self._step_cpp(ACT_SLOT_BASE + HAB_TO_IDX[chosen.habitat] * 5 + chosen.slot)
            return chosen

        if isinstance(decision, decisions.LayEggDecision):
            if ph == 11:  # TUCK_FROM_HAND_THEN_LAY_ON_THIS forced single-slot lay
                assert len(decision.choices) == 1
                self._step_cpp(ACT_CONFIRM)
                return decision.choices[0]
            assert ph in (8, 15, 24)
            if ph == 24:
                self.stats.pinks_fired += 1
            bm_slots = {HAB_TO_IDX[c.habitat] * 5 + c.slot for c in decision.choices if isinstance(c, decisions.BoardTargetChoice)}
            cpp_slots = {a - ACT_SLOT_BASE for a in cpp_legal if ACT_SLOT_BASE <= a < ACT_SLOT_BASE + 15}
            assert bm_slots == cpp_slots, f"lay egg slots {bm_slots} != {cpp_slots}"
            chosen = self.py_rng.choice(decision.choices)
            assert isinstance(chosen, decisions.BoardTargetChoice)
            pb = engine.state.players[p].board[chosen.habitat][chosen.slot]
            if pb.eggs + 1 == pb.bird.egg_limit:
                self.stats.full_egg_birds += 1
            self._step_cpp(ACT_SLOT_BASE + HAB_TO_IDX[chosen.habitat] * 5 + chosen.slot)
            return chosen

        if isinstance(decision, decisions.DrawCardsPickSourceDecision):
            assert ph == 10
            bm_acts = {
                ACT_DRAW_DECK if c.source == "deck" else (ACT_TRAY_BASE + int(c.tray_index or 0))
                for c in decision.choices
            }
            cpp_acts = {a for a in cpp_legal if (ACT_TRAY_BASE <= a < ACT_TRAY_BASE + 3) or a == ACT_DRAW_DECK}
            assert bm_acts == cpp_acts, f"draw source {bm_acts} != {cpp_acts}"
            tray_opts = [c for c in decision.choices if c.source == "tray" and c.bird is not None]
            deck_opt = next((c for c in decision.choices if c.source == "deck"), None)
            if self.mode == "card_churn" and deck_opt is not None and self.py_rng.random() < 0.90:
                chosen = deck_opt
            elif tray_opts and self.mode != "random" and self.py_rng.random() < 0.7:
                chosen = max(tray_opts, key=lambda c: self._pick_bird_score(br.bird_id_by_name[c.bird.name]))  # type: ignore[union-attr]
            else:
                chosen = self.py_rng.choice(decision.choices)
            act = ACT_DRAW_DECK if chosen.source == "deck" else (ACT_TRAY_BASE + int(chosen.tray_index or 0))
            self._step_cpp(act)
            return chosen

        if isinstance(decision, decisions.BirdPowerDiscardFromHandDecision):
            if ph == 22:  # American Oystercatcher draft
                bm_ids = {br.bird_id_by_name[c.bird.name] for c in decision.choices}
                cpp_ids = {a for a in cpp_legal if 0 <= a < 180}
                assert bm_ids == cpp_ids
                turn_owner = self.sess._read_field("turn_owner", [])
                keep_ch = max(decision.choices, key=lambda c: self._pick_bird_score(br.bird_id_by_name[c.bird.name]))
                keep_id = br.bird_id_by_name[keep_ch.bird.name]
                self._step_cpp(ACT_BIRD_BASE + keep_id)
                others = [c for c in decision.choices if br.bird_id_by_name[c.bird.name] != keep_id]
                if p == turn_owner:
                    self.stats.oystercatcher_drafts += 1
                    self.oyster_pass_queue = [br.bird_id_by_name[c.bird.name] for c in others[1:]]
                    return others[0]
                assert len(others) == 1
                return others[0]
            assert ph == 25
            bm_ids = {br.bird_id_by_name[c.bird.name] for c in decision.choices}
            cpp_ids = {a for a in cpp_legal if 0 <= a < 180}
            assert bm_ids == cpp_ids
            chosen = min(decision.choices, key=lambda c: self._pick_bird_score(br.bird_id_by_name[c.bird.name]))
            self._step_cpp(ACT_BIRD_BASE + br.bird_id_by_name[chosen.bird.name])
            return chosen

        if isinstance(decision, decisions.BirdPowerPickBonusCardDecision):
            if len(decision.choices) == 1 and ph != 21:
                return decision.choices[0]
            assert ph == 21
            bm_bns = {br.bonus_id_by_name[c.bonus_card.name] for c in decision.choices}
            cpp_bns = {a - ACT_BONUS_BASE for a in cpp_legal}
            assert bm_bns == cpp_bns
            chosen = self.py_rng.choice(decision.choices)
            self._step_cpp(ACT_BONUS_BASE + br.bonus_id_by_name[chosen.bonus_card.name])
            return chosen

        if isinstance(decision, decisions.BirdPowerPickHabitatDecision):
            assert ph == 19
            from_h = HAB_TO_IDX[decision.from_habitat]
            bm_other = {HAB_TO_IDX[c.habitat] for c in decision.choices if c.habitat != decision.from_habitat}
            cpp_other = {a - ACT_HAB_BASE for a in cpp_legal if ACT_HAB_BASE <= a < ACT_HAB_BASE + 3}
            assert bm_other == cpp_other and ACT_SKIP in cpp_legal
            move_opts = [c for c in decision.choices if HAB_TO_IDX[c.habitat] != from_h]
            chosen = self.py_rng.choice(move_opts) if (move_opts and self.py_rng.random() < 0.75) else decision.choices[0]
            if chosen.habitat == decision.from_habitat:
                self._step_cpp(ACT_SKIP)
            else:
                self.stats.birds_moved += 1
                self._step_cpp(ACT_HAB_BASE + HAB_TO_IDX[chosen.habitat])
            return chosen

        if isinstance(decision, decisions.BirdPowerPickPlayedBirdDecision):
            assert ph == 20
            act_h = self.sess._read_field("active_slot", []) // 5
            row = engine.state.players[p].board[IDX_TO_HAB[act_h]]
            slot_of_pb = {id(pb): act_h * 5 + idx for idx, pb in enumerate(row)}
            bm_slots = {slot_of_pb[id(c.played_bird)] for c in decision.choices}
            cpp_slots = {a - ACT_SLOT_BASE for a in cpp_legal if ACT_SLOT_BASE <= a < ACT_SLOT_BASE + 15}
            assert bm_slots == cpp_slots, f"repeat targets {bm_slots} != {cpp_slots}"
            chosen = self.py_rng.choice(decision.choices)
            self.stats.repeats_fired += 1
            self._step_cpp(ACT_SLOT_BASE + slot_of_pb[id(chosen.played_bird)])
            return chosen

        if isinstance(decision, decisions.BirdPowerPickGainOrderDecision):
            assert ph == 11 and self.sess._read_field("pending_sub_half", []) == 1
            for c in decision.choices:
                assert (ACT_SETUP_MASK_BASE + c.player_id) in cpp_legal
            chosen = self.py_rng.choice(decision.choices)
            self._step_cpp(ACT_SETUP_MASK_BASE + chosen.player_id)
            return chosen

        raise AssertionError(f"Unhandled decision class: {type(decision).__name__} at phase {ph}")



def run_lockstep_game(seed: int, mode: str, stats: CoverageStats) -> None:
    """Run one complete 2-player game on 'wingspan_full180' in lockstep with bmboucher."""
    sess, gs = build_synced_game_pair(seed)
    coord = LockstepCoordinator(sess, seed=seed, mode=mode, stats=stats)
    bm_eng = LockstepEngine(gs, agents=[coord, coord], combine_gain_food=False, verbose_turn_log=False)
    bm_eng._setup_phase([coord, coord], defer_bonus=False, defer_food=False)
    for r_idx in range(4):
        bm_eng._play_round(r_idx, [coord, coord])
    from wingspan.engine import scoring as bm_scoring

    bm_scoring.final_scoring(bm_eng)
    bm_eng.state.game_over = True
    auto_advance_cpp(sess, bm_eng, stats)
    assert_full_state_parity(sess, gs, f"seed={seed} GAME_OVER", at_game_over=True)
    stats.games += 1


def run_lockstep_batch(num_games: int, seed_base: int = 10000) -> CoverageStats:
    stats = CoverageStats()
    modes = ("coverage_greedy", "random", "card_churn")
    for i in range(num_games):
        mode = modes[i % len(modes)]
        run_lockstep_game(seed_base + i + 1, mode=mode, stats=stats)
    return stats


def test_lockstep_bmboucher_100() -> None:
    """Fast pytest suite (<5s): 100 full closed-loop lockstep 2P games vs bmboucher."""
    t0 = time.time()
    stats = run_lockstep_batch(100, seed_base=50000)
    dt = time.time() - t0
    assert stats.games == 100 and stats.turns == 5200
    print(f"Pytest 100 lockstep games PASS in {dt:.2f}s ({len(stats.birds_played)}/180 birds played)")


def main() -> None:
    n_games = int(os.environ.get("WINGSPAN_DIFF_GAMES", "1250"))
    t0 = time.time()
    stats = run_lockstep_batch(n_games, seed_base=10000)
    dt = time.time() - t0
    min_plays = min(stats.birds_played.get(b, 0) for b in range(180))
    print(
        f"PASS: {stats.games}/{n_games} closed-loop lockstep 2P games vs bmboucher (0 discrepancies) in {dt:.2f}s!\n"
        f"  turns_verified={stats.turns}, decisions_verified={stats.decisions}\n"
        f"  unique_birds_played={len(stats.birds_played)}/180 (min_plays_per_bird={min_plays}), "
        f"unique_birds_seen={len(stats.birds_seen_in_hand_or_tray)}/180\n"
        f"  5_bird_habitats={stats.hab_len_5_hits}, full_egg_birds={stats.full_egg_birds}, "
        f"habitat_trades={stats.habitat_trades}, deck_reshuffles={stats.deck_reshuffles}\n"
        f"  birds_moved={stats.birds_moved}, repeats_fired={stats.repeats_fired}, "
        f"pinks_fired={stats.pinks_fired}, oystercatcher_drafts={stats.oystercatcher_drafts}, "
        f"extra_plays_used={stats.extra_plays_used}, voluntary_rerolls={stats.voluntary_rerolls}, "
        f"ambiguous_food_payments={stats.ambiguous_food_payments}"
    )
    if n_games >= 1000:
        assert len(stats.birds_played) == 180, f"Only played {len(stats.birds_played)}/180 birds!"
        assert stats.hab_len_5_hits >= 50 and stats.full_egg_birds >= 50
        assert stats.habitat_trades >= 50 and stats.deck_reshuffles >= 10
        assert stats.birds_moved >= 20 and stats.repeats_fired >= 20
        assert stats.pinks_fired >= 50 and stats.oystercatcher_drafts >= 10
        assert stats.extra_plays_used >= 20


if __name__ == "__main__":
    main()
