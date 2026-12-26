from __future__ import annotations

import json
from collections import Counter

from brass import data as D
from brass import engine as E

CITIES = [
    'Barrow-in-Furness', 'Lancaster', 'Fleetwood', 'Preston', 'Blackburn',
    'Burnley', 'Colne', 'Bury', 'Rochdale', 'Oldham',
    'Wigan', 'Bolton', 'Manchester', 'Stockport', 'Macclesfield',
    'Warrington', 'Liverpool', 'Birkenhead', 'Ellesmere Port',
]
IND_NAMES = ['cotton', 'port', 'shipyard', 'iron', 'coal']
CITY_TO_CT = {name: i for i, name in enumerate(CITIES)}
IND_TO_ID = {name: i for i, name in enumerate(IND_NAMES)}

CARD_COUNTS = {
    2: [0, 0, 0, 3, 0, 0, 0, 1, 2, 2, 2, 2, 4, 2, 2, 2, 3, 2, 1, 0, 3, 3, 3, 3],
    3: [2, 2, 1, 3, 2, 0, 0, 1, 2, 2, 2, 2, 4, 2, 2, 2, 3, 2, 1, 5, 4, 3, 3, 4],
    4: [2, 3, 1, 3, 2, 2, 2, 1, 2, 2, 2, 2, 4, 2, 2, 2, 4, 2, 1, 8, 5, 3, 3, 4],
}

ACT_BUILD = 0
ACT_DOUBLE_BUILD = 1
ACT_NETWORK = 2
ACT_DEVELOP = 3
ACT_SELL = 4
ACT_LOAN10 = 5
ACT_LOAN20 = 6
ACT_LOAN30 = 7
ACT_PASS = 8
ACT_SELL_DCM = 9
ACT_DONE = 10
ACT_CARD_BASE = 12
ACT_SLOT_BASE = 36
ACT_LINK_BASE = 79
ACT_IND_BASE = 115

PH_CHOOSE = 0
PH_BUILD_CARD = 1
PH_DOUBLE_CARD1 = 2
PH_DOUBLE_CARD2 = 3
PH_BUILD_SLOT = 4
PH_BUILD_IND = 5
PH_DISCARD_FUEL = 6
PH_NET_LINK1 = 7
PH_NET_LINK2 = 8
PH_DEV1 = 9
PH_DEV2 = 10
PH_SELL_MILL = 11
PH_SELL_TARGET = 12
PH_PICK_COAL = 13
PH_PICK_IRON = 14
PH_SHORTFALL = 15


def card_to_type(card: str) -> int:
    kind, _, name = card.partition(':')
    if kind == 'L':
        return CITY_TO_CT[name]
    if kind == 'I':
        return 19 + IND_TO_ID[name]
    raise ValueError(f'Unknown card: {card!r}')


def assign_card_ids(groups: list[list[str]], n_players: int) -> list[list[int]]:
    counts = CARD_COUNTS[n_players]
    first_id = []
    cur = 0
    for c in counts:
        first_id.append(cur if c > 0 else -1)
        cur += c
    used = [0] * 24
    out = []
    for grp in groups:
        ids = []
        for card in grp:
            ct = card_to_type(card)
            cid = first_id[ct] + used[ct]
            used[ct] += 1
            assert used[ct] <= counts[ct], f'Too many cards of type {ct} ({card})'
            ids.append(cid)
        out.append(ids)
    return out


def make_setup_payload(bb_state: dict, n_players: int) -> str:
    under = list(bb_state['underTile'])
    hands = [list(pl['hand']) for pl in bb_state['players']]
    deck = list(bb_state['deck'])
    ids = assign_card_ids([under, *hands, deck], n_players)
    return json.dumps({
        'cmd': 'reset_setup',
        'card_mode': 'card_id',
        'turn_order': list(bb_state['turnOrder']),
        'under_deck': ids[0],
        'hands': ids[1:1 + n_players],
        'deck': ids[1 + n_players],
        'distant_deck': list(bb_state['dcm']['pile']),
        'reshuffle_seed': 12345,
    })


def make_rail_deck_payload(bb_state: dict, n_players: int) -> str:
    hands = [list(pl['hand']) for pl in bb_state['players']]
    deck = list(bb_state['deck'])
    ids = assign_card_ids([*hands, deck], n_players)
    return json.dumps({
        'cmd': 'set_rail_decks',
        'card_mode': 'card_id',
        'hands': ids[:n_players],
        'deck': ids[n_players],
        'distant_deck': list(bb_state['dcm']['pile']),
    })


def step_checked(sess, action: int, label: str) -> None:
    leg = sess.get_legal_actions()
    if action not in leg:
        st = sess.get_state_dict()
        raise AssertionError(
            f'[{label}] C++ rejected action {action} '
            f'(phase={st["phase"]}, cp={st["current_player"]}). Legal={leg}'
        )
    sess.apply_action(action)


def consume_coal_picks(sess, plan: dict | None, slot_map: dict, label: str) -> None:
    queue = []
    if plan:
        for t in plan['takes']:
            sid = slot_map[(t['loc'], t['slot'])]
            queue.extend([sid] * t['k'])
    while not sess.is_terminal:
        st = sess.get_state_dict()
        if st['phase'] != PH_PICK_COAL:
            return
        leg = set(sess.get_legal_actions())
        idx = next((i for i, sid in enumerate(queue) if (ACT_SLOT_BASE + sid) in leg), None)
        assert idx is not None, f'[{label}] coal queue {queue} missing in {leg}'
        sid = queue.pop(idx)
        step_checked(sess, ACT_SLOT_BASE + sid, label)


def consume_iron_picks(sess, plan: dict | None, slot_map: dict, label: str) -> None:
    queue = []
    if plan:
        for t in plan['takes']:
            sid = slot_map[(t['loc'], t['slot'])]
            queue.extend([sid] * t['k'])
    while not sess.is_terminal:
        st = sess.get_state_dict()
        if st['phase'] != PH_PICK_IRON:
            return
        leg = set(sess.get_legal_actions())
        idx = next((i for i, sid in enumerate(queue) if (ACT_SLOT_BASE + sid) in leg), None)
        assert idx is not None, f'[{label}] iron queue {queue} missing in {leg}'
        sid = queue.pop(idx)
        step_checked(sess, ACT_SLOT_BASE + sid, label)


def resolve_shortfall_like_brassbot(sess) -> None:
    while not sess.is_terminal:
        st = sess.get_state_dict()
        if st['phase'] != PH_SHORTFALL:
            return
        leg = sess.get_legal_actions()
        def _key(act):
            sl = st['slots'][act - ACT_SLOT_BASE]
            ind_name = IND_NAMES[sl['industry']]
            cost = D.TILES[ind_name][sl['level']].cost
            return (sl['flipped'], cost, act - ACT_SLOT_BASE)
        sess.apply_action(min(leg, key=_key))


def assert_legal_macro_actions_equal(sess, bb_moves: list[dict], ctx: str) -> None:
    st = sess.get_state_dict()
    assert st['phase'] == PH_CHOOSE, f'{ctx}: expected PH_CHOOSE, got {st["phase"]}'
    leg = set(sess.get_legal_actions())
    bb_acts = set()
    for m in bb_moves:
        tp = m['type']
        if tp == 'build':
            bb_acts.add(ACT_DOUBLE_BUILD if m.get('double') else ACT_BUILD)
        elif tp == 'network':
            bb_acts.add(ACT_NETWORK)
        elif tp == 'develop':
            bb_acts.add(ACT_DEVELOP)
        elif tp == 'sell':
            bb_acts.add(ACT_SELL)
        elif tp == 'loan':
            bb_acts.add({10: ACT_LOAN10, 20: ACT_LOAN20, 30: ACT_LOAN30}[m['amount']])
        elif tp == 'pass':
            bb_acts.add(ACT_PASS)
    assert leg == bb_acts, f'{ctx}: macro legal mismatch cpp={sorted(leg)} bb={sorted(bb_acts)}'