from __future__ import annotations

from collections import Counter

from brass import data as D
from brass import engine as E
from diff_helpers import (
    ACT_BUILD, ACT_CARD_BASE, ACT_DEVELOP, ACT_DONE, ACT_DOUBLE_BUILD,
    ACT_IND_BASE, ACT_LINK_BASE, ACT_LOAN10, ACT_LOAN20, ACT_LOAN30,
    ACT_NETWORK, ACT_PASS, ACT_SELL, ACT_SELL_DCM, ACT_SLOT_BASE,
    IND_NAMES, IND_TO_ID, PH_BUILD_CARD, PH_BUILD_IND, PH_BUILD_SLOT,
    PH_CHOOSE, PH_DEV1, PH_DEV2, PH_DISCARD_FUEL, PH_DOUBLE_CARD1,
    PH_DOUBLE_CARD2, PH_NET_LINK1, PH_NET_LINK2, PH_SELL_MILL, PH_SELL_TARGET,
    card_to_type, consume_coal_picks, consume_iron_picks, step_checked,
)


def translate_and_apply(
    sess,
    bb_state: dict,
    move: dict,
    bb_moves: list[dict],
    slot_map: dict[tuple[str, int], int],
    ctx: str,
) -> None:
    p = E.current_player(bb_state)
    tp = move['type']

    if tp == 'build':
        is_double = bool(move.get('double', False))
        cards = [card_to_type(c) for c in move['cards']]
        sid = slot_map[(move['loc'], move['slot'])]
        ind_id = IND_TO_ID[move['ind']]
        cost_info = E.build_cost(bb_state, p, move['loc'], move['ind'])
        assert cost_info is not None, f'{ctx}: brass-bot build_cost is None'

        if is_double:
            step_checked(sess, ACT_DOUBLE_BUILD, f'{ctx}:db')
            if sess.get_state_dict()['phase'] == PH_DOUBLE_CARD1:
                step_checked(sess, ACT_CARD_BASE + cards[0], f'{ctx}:db_c1')
            if sess.get_state_dict()['phase'] == PH_DOUBLE_CARD2:
                step_checked(sess, ACT_CARD_BASE + cards[1], f'{ctx}:db_c2')
            exp_slots = {
                ACT_SLOT_BASE + slot_map[(m['loc'], m['slot'])]
                for m in bb_moves if m['type'] == 'build' and m.get('double')
            }
        else:
            step_checked(sess, ACT_BUILD, f'{ctx}:b')
            if sess.get_state_dict()['phase'] == PH_BUILD_CARD:
                exp_cards = {
                    ACT_CARD_BASE + card_to_type(m['cards'][0])
                    for m in bb_moves if m['type'] == 'build' and not m.get('double')
                }
                leg_cards = set(sess.get_legal_actions())
                assert leg_cards == exp_cards, f'{ctx}: build cards {leg_cards} != {exp_cards}'
                step_checked(sess, ACT_CARD_BASE + cards[0], f'{ctx}:b_c')
            exp_slots = {
                ACT_SLOT_BASE + slot_map[(m['loc'], m['slot'])]
                for m in bb_moves
                if m['type'] == 'build' and not m.get('double') and m['cards'][0] == move['cards'][0]
            }

        assert sess.get_state_dict()['phase'] == PH_BUILD_SLOT, f'{ctx}: expected PH_BUILD_SLOT'
        leg_slots = set(sess.get_legal_actions())
        assert leg_slots == exp_slots, f'{ctx}: build slots {leg_slots} != {exp_slots}'
        step_checked(sess, ACT_SLOT_BASE + sid, f'{ctx}:b_slot')
        if sess.get_state_dict()['phase'] == PH_BUILD_IND:
            step_checked(sess, ACT_IND_BASE + ind_id, f'{ctx}:b_ind')
        consume_coal_picks(sess, cost_info['coal'], slot_map, f'{ctx}:b_coal')
        consume_iron_picks(sess, cost_info['iron'], slot_map, f'{ctx}:b_iron')
        return

    card_ct = card_to_type(move['cards'][0])

    if tp == 'network':
        links = move['links']
        l1 = links[0]
        plan1 = None
        if bb_state['era'] == 'rail':
            lk1 = E.the_map(bb_state).links[l1]
            plan1 = E.plan_coal(bb_state, p, [lk1.a, lk1.b], 1, extra_links=[l1])
        step_checked(sess, ACT_NETWORK, f'{ctx}:net')
        assert sess.get_state_dict()['phase'] == PH_NET_LINK1
        exp_l1 = {ACT_LINK_BASE + m['links'][0] for m in bb_moves if m['type'] == 'network'}
        leg_l1 = set(sess.get_legal_actions())
        assert leg_l1 == exp_l1, f'{ctx}: net link1 {leg_l1} != {exp_l1}'
        step_checked(sess, ACT_LINK_BASE + l1, f'{ctx}:net_l1')
        if bb_state['era'] == 'rail':
            consume_coal_picks(sess, plan1, slot_map, f'{ctx}:net_c1')
            if sess.get_state_dict()['phase'] == PH_NET_LINK2:
                exp_l2 = {
                    ACT_LINK_BASE + m['links'][1]
                    for m in bb_moves if m['type'] == 'network' and len(m['links']) == 2 and m['links'][0] == l1
                } | {
                    ACT_LINK_BASE + m['links'][0]
                    for m in bb_moves
                    if m['type'] == 'network' and len(m['links']) == 2 and m['links'][1] == l1
                    and E.rail_coal_sources(bb_state, p, [l1, m['links'][0]])
                    == E.rail_coal_sources(bb_state, p, [m['links'][0], l1])
                }
                leg_l2 = set(sess.get_legal_actions()) - {ACT_DONE}
                assert leg_l2 == exp_l2, f'{ctx}: net link2 {leg_l2} != {exp_l2}'
                if len(links) == 2:
                    l2 = links[1]
                    used = {'market': plan1['market']}
                    for t in plan1['takes']:
                        used[(t['loc'], t['slot'])] = t['k']
                    lk2 = E.the_map(bb_state).links[l2]
                    plan2 = E.plan_coal(bb_state, p, [lk2.a, lk2.b], 1, extra_links=[l1, l2], used=used)
                    step_checked(sess, ACT_LINK_BASE + l2, f'{ctx}:net_l2')
                    consume_coal_picks(sess, plan2, slot_map, f'{ctx}:net_c2')
                else:
                    step_checked(sess, ACT_DONE, f'{ctx}:net_done')
        if sess.get_state_dict()['phase'] == PH_DISCARD_FUEL:
            step_checked(sess, ACT_CARD_BASE + card_ct, f'{ctx}:net_fuel')
        return

    if tp == 'develop':
        inds = move['inds']
        plan1 = E.plan_iron(bb_state, p, 1)
        step_checked(sess, ACT_DEVELOP, f'{ctx}:dev')
        assert sess.get_state_dict()['phase'] == PH_DEV1
        step_checked(sess, ACT_IND_BASE + IND_TO_ID[inds[0]], f'{ctx}:dev_i1')
        consume_iron_picks(sess, plan1, slot_map, f'{ctx}:dev_ir1')
        if sess.get_state_dict()['phase'] == PH_DEV2:
            if len(inds) == 2:
                probe = E.clone(bb_state)
                E._use_cubes(probe, plan1, D.IRON)
                plan2 = E.plan_iron(probe, p, 1)
                step_checked(sess, ACT_IND_BASE + IND_TO_ID[inds[1]], f'{ctx}:dev_i2')
                consume_iron_picks(sess, plan2, slot_map, f'{ctx}:dev_ir2')
            else:
                step_checked(sess, ACT_DONE, f'{ctx}:dev_done')
        if sess.get_state_dict()['phase'] == PH_DISCARD_FUEL:
            step_checked(sess, ACT_CARD_BASE + card_ct, f'{ctx}:dev_fuel')
        return

    if tp == 'sell':
        step_checked(sess, ACT_SELL, f'{ctx}:sell')
        assert sess.get_state_dict()['phase'] == PH_SELL_MILL
        exp_mills = {
            ACT_SLOT_BASE + slot_map[tuple(s['mill'])]
            for m in bb_moves if m['type'] == 'sell' for s in m['sales']
        }
        leg_mills = set(sess.get_legal_actions())
        assert leg_mills == exp_mills, f'{ctx}: sell mills {leg_mills} != {exp_mills}'
        for i, sale in enumerate(move['sales']):
            if sess.get_state_dict()['phase'] != PH_SELL_MILL:
                break
            mill_sid = slot_map[tuple(sale['mill'])]
            step_checked(sess, ACT_SLOT_BASE + mill_sid, f'{ctx}:sell_m{i}')
            if sess.get_state_dict()['phase'] == PH_SELL_TARGET:
                if 'port' in sale:
                    port_sid = slot_map[tuple(sale['port'])]
                    step_checked(sess, ACT_SLOT_BASE + port_sid, f'{ctx}:sell_p{i}')
                else:
                    step_checked(sess, ACT_SELL_DCM, f'{ctx}:sell_dcm{i}')
        if sess.get_state_dict()['phase'] == PH_SELL_MILL:
            step_checked(sess, ACT_DONE, f'{ctx}:sell_done')
        if sess.get_state_dict()['phase'] == PH_DISCARD_FUEL:
            step_checked(sess, ACT_CARD_BASE + card_ct, f'{ctx}:sell_fuel')
        return

    if tp == 'loan':
        act = {10: ACT_LOAN10, 20: ACT_LOAN20, 30: ACT_LOAN30}[move['amount']]
        step_checked(sess, act, f'{ctx}:loan')
    elif tp == 'pass':
        step_checked(sess, ACT_PASS, f'{ctx}:pass')
    else:
        raise ValueError(f'Unknown move type: {tp}')

    if sess.get_state_dict()['phase'] == PH_DISCARD_FUEL:
        step_checked(sess, ACT_CARD_BASE + card_ct, f'{ctx}:fuel')


def assert_states_equal(sess, bb_state: dict, ctx: str) -> None:
    st = sess.get_state_dict()
    assert st['is_terminal'] == bb_state['gameOver'], f'{ctx}: gameOver mismatch'
    assert st['era'] == (0 if bb_state['era'] == 'canal' else 1), f'{ctx}: era mismatch'
    assert st['round'] == bb_state['round'], f'{ctx}: round mismatch'
    assert list(st['turn_order']) == list(bb_state['turnOrder']), f'{ctx}: turn_order mismatch'
    assert st['coal_market'] == bb_state['coalMarket'], f'{ctx}: coal_market mismatch'
    assert st['iron_market'] == bb_state['ironMarket'], f'{ctx}: iron_market mismatch'
    assert st['distant_market_pos'] == bb_state['dcm']['pos'], f'{ctx}: dcm pos mismatch'

    if not bb_state['gameOver']:
        assert st['phase'] == PH_CHOOSE, f'{ctx}: expected PH_CHOOSE, got {st["phase"]}'
        assert st['current_player'] == E.current_player(bb_state), f'{ctx}: current_player mismatch'
        assert st['actions_left'] == bb_state['actionsLeft'], f'{ctx}: actions_left mismatch'

    for sl in st['slots']:
        bt = bb_state['board'][sl['city']][sl['local_idx']]
        if bt is None:
            assert sl['owner'] == -1 and sl['industry'] == -1 and sl['level'] == 0
        else:
            assert sl['owner'] == bt['owner'], f'{ctx} slot {sl["slot"]}: owner'
            assert IND_NAMES[sl['industry']] == bt['ind'], f'{ctx} slot {sl["slot"]}: ind'
            assert sl['level'] == bt['level'], f'{ctx} slot {sl["slot"]}: level'
            assert bool(sl['flipped']) == bool(bt['flipped']), f'{ctx} slot {sl["slot"]}: flipped'
            assert sl['cubes'] == bt['cubes'], f'{ctx} slot {sl["slot"]}: cubes'

    for lk in st['links']:
        bl = bb_state['links'][lk['link']]
        exp_owner = -1 if bl is None else bl['owner']
        assert lk['owner'] == exp_owner, f'{ctx} link {lk["link"]}: owner {lk["owner"]} != {exp_owner}'

    for p, (cp, bp) in enumerate(zip(st['players'], bb_state['players'])):
        assert cp['money'] == bp['money'], f'{ctx} p{p}: money {cp["money"]} != {bp["money"]}'
        assert cp['income_space'] == bp['incomeSpace'], f'{ctx} p{p}: income_space'
        assert cp['income_level'] == E.income_level(bp['incomeSpace']), f'{ctx} p{p}: income_level'
        assert cp['vp'] == bp['vp'], f'{ctx} p{p}: vp {cp["vp"]} != {bp["vp"]}'
        assert cp['round_spent'] == bp['spent'], f'{ctx} p{p}: round_spent'
        assert cp['links_left'] == bp['linksLeft'], f'{ctx} p{p}: links_left'
        c_hand = Counter(cp['hand_cards'])
        b_hand = Counter(card_to_type(c) for c in bp['hand'])
        assert c_hand == b_hand, f'{ctx} p{p}: hand {c_hand} != {b_hand}'
        for ind_id, ind_name in enumerate(IND_NAMES):
            for lv_str, cnt in bp['mat'][ind_name].items():
                assert cp['mat_counts'][ind_id][int(lv_str)] == cnt, f'{ctx} p{p} {ind_name} lv{lv_str}: mat'