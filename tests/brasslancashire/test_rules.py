from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import dinoboard_engine as eng

ACT_BUILD, ACT_DOUBLE_BUILD, ACT_NETWORK, ACT_DEVELOP, ACT_SELL = 0, 1, 2, 3, 4
ACT_LOAN10, ACT_LOAN20, ACT_LOAN30, ACT_PASS, ACT_SELL_DCM, ACT_DONE = 5, 6, 7, 8, 9, 10
ACT_CARD_BASE, ACT_SLOT_BASE, ACT_LINK_BASE, ACT_IND_BASE = 12, 36, 79, 115

IND_COTTON, IND_PORT, IND_SHIPYARD, IND_IRON, IND_COAL = 0, 1, 2, 3, 4


def _load(game_id: str, payload: dict, seed: int = 1) -> eng.GameSession:
    sess = eng.GameSession(game_id, seed)
    sess.load_external_state(json.dumps(payload))
    return sess


def _slot_idx(st: dict, city: str, local_idx: int = 0) -> int:
    return next(s['slot'] for s in st['slots'] if s['city'] == city and s['local_idx'] == local_idx)


def _link_idx(st: dict, a: str, b: str) -> int:
    return next(lk['link'] for lk in st['links'] if {lk['city_a'], lk['city_b']} == {a, b})


def _empty_slots(n: int = 43) -> list[dict]:
    return [{'owner': -1, 'industry': -1, 'level': 0, 'flipped': 0, 'cubes': 0} for _ in range(n)]


def test_canal_r1_single_action_and_double_build():
    sess = eng.GameSession('brasslancashire', 42)
    st = sess.get_state_dict()
    assert st['era'] == 0 and st['round'] == 1 and st['actions_left'] == 1
    assert ACT_DOUBLE_BUILD not in sess.get_legal_actions()

    for _ in range(2):
        sess.apply_action(ACT_PASS)
        st = sess.get_state_dict()
        if st['phase'] == 6:
            sess.apply_action(sess.get_legal_actions()[0])

    st = sess.get_state_dict()
    assert st['round'] == 2 and st['actions_left'] == 2
    assert ACT_DOUBLE_BUILD in sess.get_legal_actions()

    sess.load_external_state(json.dumps({
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 2, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0,
        'players': [
            {'money': 30, 'hand_cards': ['Preston', 'Preston', 'Preston']},
            {'money': 30, 'hand_cards': ['Bolton', 'Bolton']},
        ],
    }))
    st = sess.get_state_dict()
    wigan_slot = _slot_idx(st, 'Wigan', 0)
    cp0 = st['current_player']
    sess.apply_action(ACT_DOUBLE_BUILD)
    assert sess.get_state_dict()['phase'] == 4
    assert (ACT_SLOT_BASE + wigan_slot) in sess.get_legal_actions()
    sess.apply_action(ACT_SLOT_BASE + wigan_slot)
    st = sess.get_state_dict()
    assert st['slots'][wigan_slot]['owner'] == cp0
    assert st['slots'][wigan_slot]['industry'] == IND_COAL
    assert st['current_player'] == 1


def test_shipyard_lv0_develop_and_auto_flip():
    s_base = eng.GameSession('brasslancashire', 1).get_state_dict()
    trade_path = [
        {'Liverpool', 'Warrington'}, {'Warrington', 'Manchester'},
        {'Manchester', 'Oldham'}, {'Oldham', 'Rochdale'}, {'Rochdale', 'Yorkshire'},
    ]
    links = [0 if {lk['city_a'], lk['city_b']} in trade_path else -1 for lk in s_base['links']]

    sess = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 2, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0, 'coal_market': 8, 'iron_market': 8, 'links': links,
        'players': [
            {'money': 40, 'income_space': 10, 'hand_cards': ['shipyard', 'Liverpool', 'Bolton']},
            {'money': 30, 'hand_cards': ['Manchester', 'Manchester']},
        ],
    })
    assert ACT_BUILD in sess.get_legal_actions()
    sess.apply_action(ACT_BUILD)
    if sess.get_state_dict()['phase'] == 1:
        assert (ACT_CARD_BASE + 21) not in sess.get_legal_actions()

    sess = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 2, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0, 'coal_market': 8, 'iron_market': 8, 'links': links,
        'players': [
            {'money': 40, 'income_space': 10, 'hand_cards': ['shipyard', 'Liverpool', 'Bolton']},
            {'money': 30, 'hand_cards': ['Manchester', 'Manchester']},
        ],
    })
    sess.apply_action(ACT_DEVELOP)
    sess.apply_action(ACT_IND_BASE + IND_SHIPYARD)
    sess.apply_action(ACT_IND_BASE + IND_SHIPYARD)
    sess.apply_action(ACT_CARD_BASE + 11)

    st = sess.get_state_dict()
    assert st['players'][0]['mat_counts'][IND_SHIPYARD][0] == 0
    assert st['players'][0]['mat_counts'][IND_SHIPYARD][1] == 2

    liv_ship = _slot_idx(st, 'Liverpool', 2)
    sess.apply_action(ACT_BUILD)
    sess.apply_action(ACT_CARD_BASE + 21)  # shipyard
    sess.apply_action(ACT_SLOT_BASE + liv_ship)
    st = sess.get_state_dict()
    assert st['slots'][liv_ship]['industry'] == IND_SHIPYARD
    assert st['slots'][liv_ship]['level'] == 1
    assert st['slots'][liv_ship]['flipped'] == 1
    assert st['players'][0]['income_space'] == 12

    birk_links = [0 if {lk['city_a'], lk['city_b']} in [{'Birkenhead', 'Ellesmere Port'}, {'Ellesmere Port', 'Northwich'}, {'Northwich', 'The Midlands'}] else -1 for lk in s_base['links']]
    for era, allowed in [('canal', False), ('rail', True)]:
        s2 = _load('brasslancashire', {
            'cmd': 'load_bga_state', 'era': era, 'round': 2, 'actions_left': 2,
            'turn_order': [0, 1], 'turn_idx': 0, 'coal_market': 8, 'iron_market': 8, 'links': birk_links,
            'players': [{
                'money': 40, 'hand_cards': ['Birkenhead'],
                'mat_counts': [[0,3,3,3,3],[0,2,2,2,2],[0,0,2,0,0],[0,1,1,1,1],[0,1,2,2,2]],
            }, {'money': 30, 'hand_cards': ['Bolton']}],
        })
        assert (ACT_BUILD in s2.get_legal_actions()) == allowed
        if allowed:
            birk = _slot_idx(s2.get_state_dict(), 'Birkenhead', 0)
            s2.apply_action(ACT_BUILD)
            s2.apply_action(ACT_SLOT_BASE + birk)
            st2 = s2.get_state_dict()
            assert st2['slots'][birk]['level'] == 2 and st2['slots'][birk]['flipped'] == 1


def test_sell_cotton_multi_port_and_dcm_closure():
    slots = _empty_slots()
    s_base = eng.GameSession('brasslancashire', 1).get_state_dict()
    m0 = _slot_idx(s_base, 'Manchester', 0)
    m1 = _slot_idx(s_base, 'Manchester', 1)
    p0 = _slot_idx(s_base, 'Liverpool', 0)
    for m_idx in (m0, m1):
        slots[m_idx] = {'owner': 0, 'industry': IND_COTTON, 'level': 2, 'flipped': 0, 'cubes': 0}
    slots[p0] = {'owner': 1, 'industry': IND_PORT, 'level': 1, 'flipped': 0, 'cubes': 0}

    links = [-1] * 36
    for a, b in [('Manchester', 'Warrington'), ('Warrington', 'Liverpool')]:
        links[_link_idx(s_base, a, b)] = 0

    sess = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 2, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0,
        'distant_market_pos': 6, 'distant_deck': [-3, -1],
        'slots': slots, 'links': links,
        'players': [
            {'money': 20, 'income_space': 10, 'hand_cards': ['Preston', 'Bolton']},
            {'money': 20, 'income_space': 10, 'hand_cards': ['Manchester', 'Manchester']},
        ],
    })
    sess.apply_action(ACT_SELL)
    sess.apply_action(ACT_SLOT_BASE + m0)
    sess.apply_action(ACT_SLOT_BASE + p0)
    sess.apply_action(ACT_SLOT_BASE + m1)
    sess.apply_action(ACT_CARD_BASE + 3)
    st = sess.get_state_dict()
    assert st['slots'][m0]['flipped'] == 1 and st['slots'][p0]['flipped'] == 1
    assert st['slots'][m1]['flipped'] == 1 and st['distant_market_pos'] == 7
    assert st['players'][1]['income_space'] == 13

    slots2 = _empty_slots()
    slots2[m0] = {'owner': 0, 'industry': IND_COTTON, 'level': 2, 'flipped': 0, 'cubes': 0}
    links2 = [-1] * 36
    for a, b in [('Manchester', 'Oldham'), ('Oldham', 'Rochdale'), ('Rochdale', 'Yorkshire')]:
        links2[_link_idx(s_base, a, b)] = 0
    s2 = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 2, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0,
        'distant_market_pos': 6, 'distant_deck': [-3],
        'slots': slots2, 'links': links2,
        'players': [
            {'money': 20, 'income_space': 10, 'hand_cards': ['Preston', 'Preston']},
            {'money': 20, 'hand_cards': ['Manchester', 'Manchester']},
        ],
    })
    s2.apply_action(ACT_SELL)
    s2.apply_action(ACT_SLOT_BASE + m0)
    st2 = s2.get_state_dict()
    assert st2['distant_market_pos'] == 8
    assert st2['slots'][m0]['flipped'] == 0
    assert st2['players'][0]['income_space'] == 10

def test_overbuild_and_canal_one_per_city():
    s_base = eng.GameSession('brasslancashire', 1).get_state_dict()
    m0 = _slot_idx(s_base, 'Manchester', 0)
    m1 = _slot_idx(s_base, 'Manchester', 1)
    m3 = _slot_idx(s_base, 'Manchester', 3)
    w0 = _slot_idx(s_base, 'Wigan', 0)
    w1 = _slot_idx(s_base, 'Wigan', 1)

    slots = _empty_slots()
    slots[m0] = {'owner': 0, 'industry': IND_COTTON, 'level': 1, 'flipped': 0, 'cubes': 0}
    slots[w0] = {'owner': 1, 'industry': IND_COAL, 'level': 1, 'flipped': 0, 'cubes': 1}
    slots[w1] = {'owner': 1, 'industry': IND_COAL, 'level': 1, 'flipped': 0, 'cubes': 1}
    slots[m3] = {'owner': 1, 'industry': IND_IRON, 'level': 1, 'flipped': 0, 'cubes': 1}
    links = [0 if {lk['city_a'], lk['city_b']} in [{'Manchester', 'Oldham'}, {'Oldham', 'Rochdale'}, {'Rochdale', 'Yorkshire'}] else -1 for lk in s_base['links']]
    sess = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 2, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0, 'coal_market': 8, 'iron_market': 0,
        'slots': slots, 'links': links,
        'players': [{
            'money': 40, 'hand_cards': ['Manchester', 'Wigan'],
            'mat_counts': [[0,0,3,3,3],[0,2,2,2,2],[2,2,2,0,0],[0,1,1,1,1],[0,0,2,2,2]],
        }, {'money': 30, 'hand_cards': ['Bolton', 'Bolton']}],
    })
    sess.apply_action(ACT_BUILD)
    assert sess.get_state_dict()['phase'] == 4
    leg = sess.get_legal_actions()
    assert leg == [ACT_SLOT_BASE + m0]
    assert (ACT_SLOT_BASE + m1) not in leg

    slots[w0]['cubes'] = 0
    slots[w1]['cubes'] = 0
    slots[m3]['cubes'] = 0
    slots[m0] = {'owner': -1, 'industry': -1, 'level': 0, 'flipped': 0, 'cubes': 0}
    s2 = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 2, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0, 'coal_market': 0, 'iron_market': 0,
        'slots': slots,
        'players': [{
            'money': 40, 'hand_cards': ['Manchester', 'Wigan'],
            'mat_counts': [[0,0,3,3,3],[0,2,2,2,2],[2,2,2,0,0],[0,0,1,1,1],[0,0,2,2,2]],
        }, {'money': 30, 'hand_cards': ['Bolton', 'Bolton']}],
    })
    s2.apply_action(ACT_BUILD)
    s2.apply_action(ACT_CARD_BASE + 10)  # Wigan
    assert (ACT_SLOT_BASE + w0) in s2.get_legal_actions()


def test_rail_second_link_extends_network_and_coal():
    s_base = eng.GameSession('brasslancashire', 1).get_state_dict()
    b0 = _slot_idx(s_base, 'Burnley', 0)
    c0 = _slot_idx(s_base, 'Colne', 0)
    l_bc = _link_idx(s_base, 'Burnley', 'Colne')
    l_cy = _link_idx(s_base, 'Colne', 'Yorkshire')
    slots = _empty_slots()
    slots[b0] = {'owner': 0, 'industry': IND_COTTON, 'level': 2, 'flipped': 0, 'cubes': 0}
    slots[c0] = {'owner': 1, 'industry': IND_COAL, 'level': 2, 'flipped': 0, 'cubes': 1}
    sess = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'rail', 'round': 1, 'actions_left': 2,
        'turn_order': [0, 1], 'turn_idx': 0, 'coal_market': 8,
        'slots': slots,
        'players': [
            {'money': 20, 'hand_cards': ['Preston', 'Preston']},
            {'money': 20, 'hand_cards': ['Bolton', 'Bolton']},
        ],
    })
    sess.apply_action(ACT_NETWORK)
    assert (ACT_LINK_BASE + l_cy) not in sess.get_legal_actions()
    assert (ACT_LINK_BASE + l_bc) in sess.get_legal_actions()
    sess.apply_action(ACT_LINK_BASE + l_bc)
    assert sess.get_state_dict()['phase'] == 8
    assert (ACT_LINK_BASE + l_cy) in sess.get_legal_actions()
    sess.apply_action(ACT_LINK_BASE + l_cy)
    st = sess.get_state_dict()
    assert st['players'][0]['money'] == 4
    assert st['players'][0]['round_spent'] == 16
    assert st['coal_market'] == 7
    assert st['slots'][c0]['flipped'] == 1


def test_rothschild_loans_shortfall_and_tiebreak():
    for deck_start, allowed in [(4, True), (3, False)]:
        s_loan = _load('brasslancashire', {
            'cmd': 'load_bga_state', 'era': 'rail', 'round': 6 if allowed else 7, 'actions_left': 2,
            'turn_order': [0, 1], 'turn_idx': 0, 'deck_at_round_start': deck_start,
            'players': [
                {'money': 10, 'income_space': 10, 'hand_cards': ['Preston', 'Bolton']},
                {'money': 10, 'income_space': 10, 'hand_cards': ['Manchester', 'Wigan']},
            ],
        })
        leg = s_loan.get_legal_actions()
        assert (ACT_LOAN10 in leg) == allowed
        assert (ACT_LOAN30 in leg) == allowed

    s_base = eng.GameSession('brasslancashire', 1).get_state_dict()
    m0 = _slot_idx(s_base, 'Manchester', 0)
    slots = _empty_slots()
    slots[m0] = {'owner': 0, 'industry': IND_COTTON, 'level': 1, 'flipped': 0, 'cubes': 0}
    s_sf = _load('brasslancashire', {
        'cmd': 'load_bga_state', 'era': 'canal', 'round': 9, 'actions_left': 1,
        'turn_order': [0, 1], 'turn_idx': 1, 'slots': slots, 'deck_size': 0,
        'players': [
            {'money': 1, 'income_space': 4, 'hand_cards': []},
            {'money': 20, 'income_space': 10, 'hand_cards': ['Bolton']},
        ],
    })
    s_sf.apply_action(ACT_PASS)
    st = s_sf.get_state_dict()
    assert st['slots'][m0]['owner'] == -1
    assert st['players'][0]['money'] == 1

    cases = [(50, 29, 10, 51, 10, 0), (50, 19, 12, 51, 10, 1), (50, 25, 10, 51, 10, 0), (50, 10, 10, 50, 10, -1)]
    for vp0, m0_val, inc1, vp1, m1_val, exp_winner in cases:
        s_end = _load('brasslancashire', {
            'cmd': 'load_bga_state', 'era': 'rail', 'round': 10, 'actions_left': 1,
            'turn_order': [0, 1], 'turn_idx': 1, 'deck_size': 0,
            'players': [
                {'money': m0_val, 'income_space': 10, 'vp': vp0, 'hand_cards': []},
                {'money': m1_val, 'income_space': inc1, 'vp': vp1, 'hand_cards': ['Bolton']},
            ],
        })
        s_end.apply_action(ACT_PASS)
        st_e = s_end.get_state_dict()
        assert st_e['is_terminal'] is True
        assert st_e['winner'] == exp_winner