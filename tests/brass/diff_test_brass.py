"""Exact differential tester: DinoBoard C++ Brass: Birmingham (2p) vs BrassBot Python engine.

Runs N full 2-player games from identical shuffled deals, merchant placements,
turn orders, and Canal->Rail reshuffles, translating every BrassBot macro action
into DinoBoard atomic actions and asserting bit-exact state equivalence after
every single macro move and at game end.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, "/tmp/brass_refs/BrassBot")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import dinoboard_engine as eng
from brassbot.actions import Build, Develop, Loan, Network, Pass, Scout, Sell
from brassbot.cards import Card, CardKind
from brassbot.engine import apply_action as bb_apply
from brassbot.engine import legal_actions as bb_legal
from brassbot.engine import winners as bb_winners
from brassbot.gamedata import Era, Industry, load as bb_load
from brassbot.state import new_game as bb_new_game

# Must match games/brass/brass_data.h exactly.
IND_TO_ID = {
    Industry.COAL_MINE: 0,
    Industry.IRON_WORKS: 1,
    Industry.BREWERY: 2,
    Industry.COTTON_MILL: 3,
    Industry.MANUFACTURER: 4,
    Industry.POTTERY: 5,
}
ID_TO_IND = {v: k for k, v in IND_TO_ID.items()}

MERCH_KIND_TO_ID = {
    "blank": 0,
    "any": 1,
    "cotton_mill": 2,
    "manufacturer": 3,
    "pottery": 4,
}
MERCH_ORDER = [("shrewsbury", 0), ("gloucester", 0), ("gloucester", 1), ("oxford", 0), ("oxford", 1)]
MERCH_KEY_TO_IDX = {k: i for i, k in enumerate(MERCH_ORDER)}

TOWN_CARD_TO_KIND = {
    "stafford": 0, "burton_on_trent": 1, "cannock": 2, "tamworth": 3,
    "walsall": 4, "coalbrookdale": 5, "dudley": 6, "kidderminster": 7,
    "wolverhampton": 8, "worcester": 9, "birmingham": 10, "coventry": 11,
    "nuneaton": 12, "redditch": 13,
}
IND_CARD_TO_KIND = {
    Industry.IRON_WORKS: 14,
    Industry.COAL_MINE: 15,
    Industry.POTTERY: 16,
    Industry.BREWERY: 17,
}
KIND_FIRST_CARD_ID = [0, 2, 4, 6, 7, 8, 11, 13, 15, 17, 19, 22, 25, 26, 27, 31, 33, 35]
KIND_DECK_COUNT = [2, 2, 2, 1, 1, 3, 2, 2, 2, 2, 3, 3, 1, 1, 4, 2, 2, 5]

# Action constants matching brass_data.h
ACT_BUILD = 0
ACT_NETWORK = 1
ACT_DEVELOP = 2
ACT_SELL = 3
ACT_LOAN = 4
ACT_SCOUT = 5
ACT_PASS = 6
ACT_CARD_BASE = 7
ACT_SLOT_BASE = 27
ACT_IND_BASE = 76
ACT_LINK_BASE = 82
ACT_MERCH_BASE = 121
ACT_USE_MERCH_BEER = 126
ACT_DONE = 127

# Phases matching brass_state.h
PH_CHOOSE = 0
PH_BUILD_CARD = 1
PH_BUILD_SLOT = 2
PH_BUILD_IND = 3
PH_NET_LINK1 = 4
PH_NET_LINK2 = 5
PH_DEV1 = 6
PH_DEV2 = 7
PH_SELL_TILE = 8
PH_SELL_MERCH = 9
PH_SCOUT_CARD = 10
PH_DISCARD_FUEL = 11
PH_PICK_COAL = 12
PH_PICK_IRON = 13
PH_PICK_BEER = 14
PH_MERCH_FREE_DEV = 15
PH_SHORTFALL = 16


def card_to_kind(card: Card) -> int:
    if card.kind is CardKind.LOCATION:
        return TOWN_CARD_TO_KIND[card.town]
    if card.kind is CardKind.INDUSTRY:
        assert len(card.industries) == 1
        return IND_CARD_TO_KIND[next(iter(card.industries))]
    if card.kind is CardKind.WILD_LOCATION:
        return 18
    if card.kind is CardKind.WILD_INDUSTRY:
        return 19
    raise ValueError(f"Unknown card {card}")


def cards_to_physical_ids(cards: list[Card]) -> list[int]:
    """Assign each Card in a 40-card sequence a unique physical card_id in [0..39]."""
    used = [0] * 18
    ids = []
    for c in cards:
        k = card_to_kind(c)
        cid = KIND_FIRST_CARD_ID[k] + used[k]
        used[k] += 1
        assert used[k] <= KIND_DECK_COUNT[k], f"Too many copies of kind {k}"
        ids.append(cid)
    assert len(ids) == 40 and len(set(ids)) == 40
    return ids


def build_slot_lookup(sess) -> dict[tuple[str, int], int]:
    st = sess.get_state_dict()
    return {(s["town"], s["local_idx"]): i for i, s in enumerate(st["slots"])}


def build_link_lookup() -> dict[str, int]:
    data = bb_load()
    return {lk.id: i for i, lk in enumerate(data.links)}


def step_checked(sess, action: int, label: str) -> None:
    leg = sess.get_legal_actions()
    if action not in leg:
        st = sess.get_state_dict()
        raise AssertionError(
            f"[{label}] C++ rejected action {action} (phase={st['phase']}, cp={st['current_player']}). "
            f"Legal={leg[:20]}"
        )
    sess.apply_action(action)


def brassbot_gloucester_choice(bb_state, p_idx: int) -> int:
    """Replicate BrassBot's exact deterministic Gloucester free-develop tie-break."""
    p = bb_state.players[p_idx]
    best = None
    for ind in Industry:
        lv = p.lowest_level(ind)
        if lv is None or not bb_state.data.tile(ind, lv).can_develop:
            continue
        uncovers = p.mat[ind][lv - 1] == 1
        gain = 0
        if uncovers:
            try:
                gain = bb_state.data.tile(ind, lv + 1).vp
            except Exception:
                gain = 0
        rank = (uncovers, gain)
        if best is None or rank > best[0]:
            best = (rank, ind)
    assert best is not None
    return IND_TO_ID[best[1]]


def resolve_shortfall_like_brassbot(sess, bb_after) -> None:
    """If C++ pauses at kPhaseShortfallSell, sell whichever tile(s) BrassBot removed."""
    while True:
        st = sess.get_state_dict()
        if st["is_terminal"] or st["phase"] != PH_SHORTFALL:
            return
        leg = sess.get_legal_actions()
        data = bb_load()
        town_rank = {t: i for i, t in enumerate(bb_after.tiles.keys())}
        cands = [
            a for a in leg
            if bb_after.tiles[st["slots"][a - ACT_SLOT_BASE]["town"]][st["slots"][a - ACT_SLOT_BASE]["local_idx"]] is None
        ]
        if not cands:
            cands = list(leg)
        def _k(a):
            sl = st["slots"][a - ACT_SLOT_BASE]
            sp = data.tile(ID_TO_IND[sl["industry"]], sl["level"])
            return (sp.cost // 2, town_rank.get(sl["town"], 999), sl["local_idx"])
        chosen = min(cands, key=_k)
        sess.apply_action(chosen)


def translate_and_apply(sess, bb_state, action, slot_map, link_map) -> None:
    """Translate a BrassBot macro action into DinoBoard atomic actions and apply them."""
    p_idx = bb_state.current.idx
    hand = bb_state.players[p_idx].hand

    if isinstance(action, Build):
        card_kind = card_to_kind(hand[action.card])
        slot_id = slot_map[(action.town, action.slot)]
        ind_id = IND_TO_ID[action.industry]
        step_checked(sess, ACT_BUILD, "Build:top")
        if sess.get_state_dict()["phase"] == PH_BUILD_CARD:
            step_checked(sess, ACT_CARD_BASE + card_kind, "Build:card")
        if sess.get_state_dict()["phase"] == PH_BUILD_SLOT:
            step_checked(sess, ACT_SLOT_BASE + slot_id, "Build:slot")
        if sess.get_state_dict()["phase"] == PH_BUILD_IND:
            step_checked(sess, ACT_IND_BASE + ind_id, "Build:ind")
        # Consume coal / iron tie-breaks matching BrassBot's chosen plans.
        coal_idx = 0
        iron_idx = 0
        while not sess.get_state_dict()["is_terminal"]:
            ph = sess.get_state_dict()["phase"]
            if ph == PH_PICK_COAL:
                while coal_idx < len(action.coal) and action.coal[coal_idx].kind != "tile":
                    coal_idx += 1
                d = action.coal[coal_idx]
                coal_idx += 1
                step_checked(sess, ACT_SLOT_BASE + slot_map[(d.town, d.slot)], "Build:coal")
            elif ph == PH_PICK_IRON:
                while iron_idx < len(action.iron) and action.iron[iron_idx].kind != "tile":
                    iron_idx += 1
                d = action.iron[iron_idx]
                iron_idx += 1
                step_checked(sess, ACT_SLOT_BASE + slot_map[(d.town, d.slot)], "Build:iron")
            else:
                break

    elif isinstance(action, Network):
        card_kind = card_to_kind(hand[action.card])
        step_checked(sess, ACT_NETWORK, "Net:top")
        step_checked(sess, ACT_LINK_BASE + link_map[action.lines[0]], "Net:link1")
        coal_idx = 0
        beer_idx = 0
        while not sess.get_state_dict()["is_terminal"]:
            ph = sess.get_state_dict()["phase"]
            if ph == PH_PICK_COAL:
                while coal_idx < len(action.coal) and action.coal[coal_idx].kind != "tile":
                    coal_idx += 1
                d = action.coal[coal_idx]
                coal_idx += 1
                step_checked(sess, ACT_SLOT_BASE + slot_map[(d.town, d.slot)], "Net:coal")
            elif ph == PH_NET_LINK2:
                if len(action.lines) == 2:
                    coal_idx = 1
                    step_checked(sess, ACT_LINK_BASE + link_map[action.lines[1]], "Net:link2")
                else:
                    step_checked(sess, ACT_DONE, "Net:link2_done")
            elif ph == PH_PICK_BEER:
                d = action.beer[beer_idx]
                beer_idx += 1
                step_checked(sess, ACT_SLOT_BASE + slot_map[(d.town, d.slot)], "Net:beer")
            elif ph == PH_DISCARD_FUEL:
                step_checked(sess, ACT_CARD_BASE + card_kind, "Net:fuel")
                break
            else:
                break

    elif isinstance(action, Develop):
        card_kind = card_to_kind(hand[action.card])
        step_checked(sess, ACT_DEVELOP, "Dev:top")
        step_checked(sess, ACT_IND_BASE + IND_TO_ID[action.industries[0]], "Dev:ind1")
        iron_idx = 0
        while not sess.get_state_dict()["is_terminal"]:
            ph = sess.get_state_dict()["phase"]
            if ph == PH_PICK_IRON:
                while iron_idx < len(action.iron) and action.iron[iron_idx].kind != "tile":
                    iron_idx += 1
                d = action.iron[iron_idx]
                iron_idx += 1
                step_checked(sess, ACT_SLOT_BASE + slot_map[(d.town, d.slot)], "Dev:iron")
            elif ph == PH_DEV2:
                if len(action.industries) == 2:
                    iron_idx = 1
                    step_checked(sess, ACT_IND_BASE + IND_TO_ID[action.industries[1]], "Dev:ind2")
                else:
                    step_checked(sess, ACT_DONE, "Dev:ind2_done")
            elif ph == PH_DISCARD_FUEL:
                step_checked(sess, ACT_CARD_BASE + card_kind, "Dev:fuel")
                break
            else:
                break

    elif isinstance(action, Sell):
        card_kind = card_to_kind(hand[action.card])
        # Simulate BrassBot's exact per-sale beer choices on a probe so we feed identical beer sources!
        from brassbot.resources import beer_plans, apply_plan
        probe = bb_state.clone()
        step_checked(sess, ACT_SELL, "Sell:top")
        for sale in action.sales:
            slot_id = slot_map[(sale.town, sale.slot)]
            ms_id = MERCH_KEY_TO_IDX[(sale.merchant, sale.mslot)]
            step_checked(sess, ACT_SLOT_BASE + slot_id, "Sell:tile")
            if sess.get_state_dict()["phase"] == PH_SELL_MERCH:
                step_checked(sess, ACT_MERCH_BASE + ms_id, "Sell:merch")

            tile = probe.tiles[sale.town][sale.slot]
            need = probe.data.tile(tile.industry, tile.level).beer_to_sell or 0
            merch_arg = None if action.own_beer else (sale.merchant, sale.mslot)
            plan = beer_plans(probe, p_idx, sale.town, need, merch_arg, 1)[0]
            b_idx = 0
            while not sess.get_state_dict()["is_terminal"]:
                ph = sess.get_state_dict()["phase"]
                if ph == PH_PICK_BEER:
                    d = plan[b_idx]
                    b_idx += 1
                    if d.is_merchant_beer:
                        step_checked(sess, ACT_USE_MERCH_BEER, "Sell:merch_beer")
                    else:
                        step_checked(sess, ACT_SLOT_BASE + slot_map[(d.town, d.slot)], "Sell:brew_beer")
                elif ph == PH_MERCH_FREE_DEV:
                    ind_id = brassbot_gloucester_choice(probe, p_idx)
                    step_checked(sess, ACT_IND_BASE + ind_id, "Sell:gloucester_dev")
                    # Also apply that develop to probe so subsequent sales see accurate mat
                    lv = probe.players[p_idx].lowest_level(ID_TO_IND[ind_id])
                    probe.players[p_idx].mat[ID_TO_IND[ind_id]][lv - 1] -= 1
                else:
                    break
            # Advance probe to match completed sale
            apply_plan(probe, p_idx, plan)
            tile.flipped = True

        if not sess.get_state_dict()["is_terminal"] and sess.get_state_dict()["phase"] == PH_SELL_TILE:
            step_checked(sess, ACT_DONE, "Sell:done")
        if not sess.get_state_dict()["is_terminal"] and sess.get_state_dict()["phase"] == PH_DISCARD_FUEL:
            step_checked(sess, ACT_CARD_BASE + card_kind, "Sell:fuel")

    elif isinstance(action, Loan):
        card_kind = card_to_kind(hand[action.card])
        step_checked(sess, ACT_LOAN, "Loan:top")
        if not sess.get_state_dict()["is_terminal"] and sess.get_state_dict()["phase"] == PH_DISCARD_FUEL:
            step_checked(sess, ACT_CARD_BASE + card_kind, "Loan:fuel")

    elif isinstance(action, Scout):
        kinds = sorted([card_to_kind(hand[action.card]),
                        card_to_kind(hand[action.extra[0]]),
                        card_to_kind(hand[action.extra[1]])])
        step_checked(sess, ACT_SCOUT, "Scout:top")
        for k in kinds:
            step_checked(sess, ACT_CARD_BASE + k, "Scout:card")

    elif isinstance(action, Pass):
        card_kind = card_to_kind(hand[action.card])
        step_checked(sess, ACT_PASS, "Pass:top")
        if not sess.get_state_dict()["is_terminal"] and sess.get_state_dict()["phase"] == PH_DISCARD_FUEL:
            step_checked(sess, ACT_CARD_BASE + card_kind, "Pass:fuel")
    else:
        raise ValueError(f"Unknown action {action}")



def assert_states_equal(sess, bb_state, context: str) -> None:
    st = sess.get_state_dict()
    assert st["is_terminal"] == bb_state.finished, f"{context}: terminal {st['is_terminal']} vs {bb_state.finished}"
    assert st["era"] == (0 if bb_state.era is Era.CANAL else 1), f"{context}: era mismatch"
    assert st["round"] == bb_state.round, f"{context}: round {st['round']} vs {bb_state.round}"
    assert st["turn_order"] == bb_state.turn_order, f"{context}: turn_order {st['turn_order']} vs {bb_state.turn_order}"
    if not bb_state.finished:
        assert st["phase"] == PH_CHOOSE, f"{context}: expected phase 0, got {st['phase']}"
        assert st["current_player"] == bb_state.current.idx, f"{context}: cp {st['current_player']} vs {bb_state.current.idx}"
        assert st["actions_left"] == bb_state.actions_left, f"{context}: actions_left {st['actions_left']} vs {bb_state.actions_left}"
    assert st["coal_market"] == bb_state.coal, f"{context}: coal {st['coal_market']} vs {bb_state.coal}"
    assert st["iron_market"] == bb_state.iron, f"{context}: iron {st['iron_market']} vs {bb_state.iron}"
    assert st["wild_loc_pool"] == bb_state.wild_location, f"{context}: wild_loc {st['wild_loc_pool']} vs {bb_state.wild_location}"
    assert st["wild_ind_pool"] == bb_state.wild_industry, f"{context}: wild_ind {st['wild_ind_pool']} vs {bb_state.wild_industry}"
    assert st["deck_size"] == len(bb_state.deck), f"{context}: deck_size {st['deck_size']} vs {len(bb_state.deck)}"

    for p in range(2):
        cp = st["players"][p]
        bp = bb_state.players[p]
        assert cp["money"] == bp.money, f"{context} p{p}: money {cp['money']} vs {bp.money}"
        assert cp["spent"] == bp.spent, f"{context} p{p}: spent {cp['spent']} vs {bp.spent}"
        assert cp["income_space"] == bp.income_space, f"{context} p{p}: inc_space {cp['income_space']} vs {bp.income_space}"
        assert cp["income"] == bp.income, f"{context} p{p}: inc {cp['income']} vs {bp.income}"
        assert cp["vp"] == bp.vp, f"{context} p{p}: vp {cp['vp']} vs {bp.vp}"
        assert cp["links_left"] == bp.links_left, f"{context} p{p}: links_left {cp['links_left']} vs {bp.links_left}"
        assert cp["hand_count"] == len(bp.hand), f"{context} p{p}: hand_count {cp['hand_count']} vs {len(bp.hand)}"

        # Compare hand multisets by card kind!
        bb_hand_cnt = Counter(card_to_kind(c) for c in bp.hand)
        cpp_hand_cnt = Counter()
        for cid in cp["hand"]:
            # map physical card id -> card kind
            k = 0
            while k < 17 and cid >= KIND_FIRST_CARD_ID[k + 1]:
                k += 1
            cpp_hand_cnt[k] += 1
        if cp["wild_loc_in_hand"]:
            cpp_hand_cnt[18] += cp["wild_loc_in_hand"]
        if cp["wild_ind_in_hand"]:
            cpp_hand_cnt[19] += cp["wild_ind_in_hand"]
        assert cpp_hand_cnt == bb_hand_cnt, f"{context} p{p}: hand multiset {cpp_hand_cnt} vs {bb_hand_cnt}"

        for ind, ind_id in IND_TO_ID.items():
            assert cp["mat"][ind_id] == bp.mat[ind], f"{context} p{p} {ind}: mat {cp['mat'][ind_id]} vs {bp.mat[ind]}"

    # Compare all 49 board slots
    for s in st["slots"]:
        bt = bb_state.tiles[s["town"]][s["local_idx"]]
        if bt is None:
            assert s["owner"] == -1, f"{context} slot {s['town']}[{s['local_idx']}]: expected empty, got {s}"
        else:
            assert s["owner"] == bt.owner, f"{context} slot {s['town']}[{s['local_idx']}]: owner mismatch"
            assert s["industry"] == IND_TO_ID[bt.industry], f"{context} slot {s['town']}[{s['local_idx']}]: ind mismatch"
            assert s["level"] == bt.level, f"{context} slot {s['town']}[{s['local_idx']}]: level mismatch"
            assert bool(s["flipped"]) == bt.flipped, f"{context} slot {s['town']}[{s['local_idx']}]: flipped mismatch"
            assert s["resources"] == bt.resources, f"{context} slot {s['town']}[{s['local_idx']}]: res mismatch"

    # Compare all 39 links
    data = bb_load()
    for i, lk in enumerate(data.links):
        bo = bb_state.links.get(lk.id, -1)
        assert st["links"][i] == bo, f"{context} link {lk.id}: {st['links'][i]} vs {bo}"

    # Compare all 5 active merchant slots
    for ms_idx, (mid, lidx) in enumerate(MERCH_ORDER):
        bm = bb_state.merchants[mid][lidx]
        cm = st["merchants"][ms_idx]
        assert cm["kind"] == MERCH_KIND_TO_ID[bm.kind], f"{context} merch {mid}[{lidx}]: kind mismatch"
        assert cm["beer"] == bm.beer, f"{context} merch {mid}[{lidx}]: beer mismatch"

    if bb_state.finished:
        bw = bb_winners(bb_state)
        cw = st["winner"]
        if len(bw) == 1:
            assert cw == bw[0], f"{context}: winner {cw} vs {bw}"
        else:
            assert cw == -1, f"{context}: expected tie (-1), got {cw}"


def run_diff_games(num_games: int, seed0: int, mode: str) -> None:
    t0 = time.time()
    link_map = build_link_lookup()
    action_counts = Counter()
    total_macros = 0

    for g in range(num_games):
        seed = seed0 + g
        rng = random.Random(seed * 7919 + 17)
        bb_state = bb_new_game(n_players=2, seed=seed)

        # Reconstruct exact initial 40-card deck order popped from back:
        # bb_new_game did: for p in (0, 1): hand = [deck.pop() x8], discard = [deck.pop()]
        # So deck_order = bb_state.deck + [p1.discard[0]] + list(reversed(p1.hand)) + [p0.discard[0]] + list(reversed(p0.hand))
        init_cards = (
            list(bb_state.deck)
            + [bb_state.players[1].discard[0]]
            + list(reversed(bb_state.players[1].hand))
            + [bb_state.players[0].discard[0]]
            + list(reversed(bb_state.players[0].hand))
        )
        init_ids = cards_to_physical_ids(init_cards)
        mk_ids = [MERCH_KIND_TO_ID[bb_state.merchants[m][idx].kind] for m, idx in MERCH_ORDER]
        setup_str = (
            "setup "
            + " ".join(map(str, init_ids))
            + " "
            + " ".join(map(str, mk_ids))
            + f" {bb_state.turn_order[0]} {bb_state.turn_order[1]} 12345"
        )

        sess = eng.GameSession("brass", seed)
        sess.load_external_state(setup_str)
        slot_map = build_slot_lookup(sess)
        assert_states_equal(sess, bb_state, f"game={g} init")

        step_i = 0
        while not bb_state.finished:
            acts = bb_legal(bb_state)
            assert acts, f"game={g} step={step_i}: BrassBot had no legal actions"
            # Weighted action sampling to ensure high coverage of rare actions (Scout, Loan, Sell, Double Rail, Overbuild, Develop)
            if mode == "diverse":
                by_type = {}
                for a in acts:
                    by_type.setdefault(type(a).__name__, []).append(a)
                # Boost non-Pass productive actions & rare actions
                kinds = list(by_type.keys())
                if len(kinds) > 1 and "Pass" in kinds and rng.random() < 0.9:
                    kinds.remove("Pass")
                chosen_type = rng.choice(kinds)
                # For Network, prefer double rail 50% of the time when available!
                pool = by_type[chosen_type]
                if chosen_type == "Network":
                    doubles = [a for a in pool if len(a.lines) == 2]
                    if doubles and rng.random() < 0.6:
                        pool = doubles
                elif chosen_type == "Sell":
                    multis = [a for a in pool if len(a.sales) >= 2]
                    if multis and rng.random() < 0.6:
                        pool = multis
                action = rng.choice(pool)
            else:
                action = rng.choice(acts)

            action_counts[type(action).__name__] += 1
            if isinstance(action, Network) and len(action.lines) == 2:
                action_counts["DoubleRail"] += 1
            if isinstance(action, Sell) and len(action.sales) >= 2:
                action_counts["MultiSell"] += 1

            era_before = bb_state.era
            translate_and_apply(sess, bb_state, action, slot_map, link_map)
            bb_apply(bb_state, action)
            resolve_shortfall_like_brassbot(sess, bb_state)

            # Sync exact Rail Era reshuffle deck if era just transitioned!
            if era_before is Era.CANAL and bb_state.era is Era.RAIL:
                rail_cards = (
                    list(bb_state.deck)
                    + list(reversed(bb_state.players[1].hand))
                    + list(reversed(bb_state.players[0].hand))
                )
                rail_ids = cards_to_physical_ids(rail_cards)
                sess.load_external_state("rail_deck " + " ".join(map(str, rail_ids)))

            assert_states_equal(sess, bb_state, f"game={g} seed={seed} step={step_i} act={action}")
            step_i += 1
            total_macros += 1

    dt = time.time() - t0
    print(f"PASS: {num_games} full 2p games ({total_macros} macro actions) matched 100% bit-exactly in {dt:.2f}s!")
    print("Action coverage:", dict(sorted(action_counts.items())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--mode", choices=["diverse", "uniform"], default="diverse")
    args = ap.parse_args()
    run_diff_games(args.games, args.seed, args.mode)
