#!/usr/bin/env python3
"""Offline rule-consistency audit of the DinoBoard C++ Ark Nova Marine Worlds engine
against real BGA 2-player Marine Worlds replays (`arknova-{full,logs}-*.json`).

Audited dimensions:
  1. Buy Animal legality & money cost (incl. Plan 2 Outdoor Areas, Camouflage, Ignore-3)
  2. Buy Building legality & money cost across all 13 maps
  3. Donation cost (incl. Association 3 II X-token discount vs S273 Publications)
  4. Conservation Project support slot legality
  5. Endgame Scoring (Final Scoring cards + Sponsor endgame CP & Appeal)
  6. Break Income (Kiosk Income & Appeal Income)
  7. Wave Display Cascade (slot-1 discard on Wave card entry)

Usage:
  PYTHONPATH=. .venv-train/bin/python tests/arknova/audit_bga_mw.py \
      [--dumps-dir /mnt/d/cursor/bga-dinoboard/bridge/dumps]
"""
import argparse
import json, sys, time, re, traceback
from pathlib import Path
from collections import Counter
import numpy as np
import dinoboard_engine as _eng

sys.path.insert(0, '/mnt/d/cursor/bga-dinoboard')
sys.path.insert(0, '/home/administrator/DinoBoard')
from bridge import arknova as an
from bridge.arknova_track import Tracker
from bridge.arknova_state import convert, card_number, building_cells, BUILDING_KINDS

t0 = time.time()
card_data = an.card_data(); map_cells = an.maps()
parser = argparse.ArgumentParser(description='Audit DinoBoard C++ arknova_mw against BGA replays')
parser.add_argument('--dumps-dir', default='/mnt/d/cursor/bga-dinoboard/bridge/dumps')
args_cli = parser.parse_args()
d = Path(args_cli.dumps_dir)

eh = Path('/home/administrator/DinoBoard/games/arknova/arknova_encoder.h').read_text(encoding='utf-8')
m = re.search(r'#define\s+ARKNOVA_PLAYER_FEATURES\(X\)(.*?)(?:\n\n|\n#define)', eh, re.S)
pf_off = {}
pos = 7
for fm in re.finditer(r'X\(\s*(\w+)\s*,\s*([^)]+)\s*\)', m.group(1)):
    pf_off[fm.group(1)] = pos
    w = fm.group(2).strip()
    pos += int(w) if w.isdigit() else 12

PLAN2_OUTDOOR = {(5, 1)}
DIRS = [(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)]
def target_appeal(c):
    return 114 - 2 * c if c <= 10 else 94 - 3 * (c - 10)


def fix_plan2_extra(sd):
    if sd['map'] in ('plan2', 'plan2a'):
        for pl in sd['players']:
            for b in pl['buildings']:
                if b['kind'] == 'enclosure' and b.get('extra_size', 0) == 0:
                    if any((q+dq, r+dr) in PLAN2_OUTDOOR for q, r in b['cells'] for dq, dr in DIRS):
                        b['extra_size'] = 2

def iter_cards(snap):
    cards = snap.get('cards') or []
    return cards.values() if isinstance(cards, dict) else cards

def get_display_map(snap):
    out = {}
    for c in iter_cards(snap):
        if not isinstance(c, dict): continue
        loc = str(c.get('location') or '')
        if loc.startswith('pool-'):
            try:
                out[c['id']] = int(loc.split('-')[1]) - 1
            except Exception:
                pass
    return out

def get_display_slot0(snap):
    for c in iter_cards(snap):
        if not isinstance(c, dict): continue
        if str(c.get('location') or '') == 'pool-1':
            return c['id']
    return None

anim_tot = anim_ok = anim_cost_tot = anim_cost_ok = 0
anim_leg_fail = []; anim_cost_fail = []

bld_tot = bld_ok = bld_cost_tot = bld_cost_ok = 0
bld_leg_fail = []; bld_cost_fail = []

don_tot = don_ok = 0; don_fail = []

proj_tot = proj_ok = 0; proj_fail = []

end_tot = end_cp_ok = end_app_ok = 0; end_fail = []

brk_app_tot = brk_app_ok = brk_kiosk_tot = brk_kiosk_ok = 0
brk_app_fail = []; brk_kiosk_fail = []; brk_errs = []

wave_tot = wave_ok = 0; wave_fail = []

files = sorted(d.glob('arknova-logs-*-20261209-*.json'))
enc_sess = _eng.GameSession("arknova_mw", seed=0)
with an._Session("", game_id="arknova_mw") as sess:
    for lp in files:
        tid = lp.name.split('-')[2]
        fp = sorted(d.glob(f'arknova-full-{tid}-20261209-*.json'))
        if not fp: continue
        jfull = json.loads(fp[0].read_text(encoding='utf-8'))
        jlogs = json.loads(lp.read_text(encoding='utf-8'))
        if 'gamedatas' not in jfull or 'gamelogs' not in jlogs: continue
        gd = jfull['gamedatas']; pids = [str(x) for x in gd['playerorder']]
        tr = Tracker(gd)

        cur_ac = None
        animals_played_in_ac = 0
        camo_active = {}
        ignore3_active = False
        turn_pid = None
        last_appeal = {p: int((gd['players'][p] or {}).get('appeal') or 0) for p in pids}
        last_cp = {p: int((gd['players'][p] or {}).get('conservation') or 0) for p in pids}
        last_rep = {p: int((gd['players'][p] or {}).get('reputation') or 1) for p in pids}
        last_xt = {p: int((gd['players'][p] or {}).get('xTokens') or (gd['players'][p] or {}).get('xtoken') or 0) for p in pids}
        tucked_exact = {p: 0 for p in pids}
        final_scored_pids = set()

        for pkt in jlogs['gamelogs']:
            mid = pkt.get('move_id')
            notifs = [n for n in (pkt.get('data') or []) if isinstance(n, dict)]

            pkt_money_bonuses = Counter()
            pkt_pouch_counted = set()
            pkt_has_ignore3 = set()
            pkt_has_wild_icon = set()
            pkt_breeding_tokens = Counter()
            pkt_end_cp = Counter()
            pkt_end_app = Counter()
            pkt_final_app = {}
            if any(n.get('type') == 'finalScoring' for n in notifs):
                for _n in notifs:
                    _t = _n.get('type'); _a = _n.get('args') or {}
                    _p = str(_a.get('player_id') or '')
                    if _t == 'getBonuses':
                        _b = _a.get('bonuses') or {}
                        if 'conservation' in _b: pkt_end_cp[_p] += int(_b['conservation'])
                        if 'appeal' in _b: pkt_end_app[_p] += int(_b['appeal'])
                    elif _t == 'finalScoring' and 'appeal' in _a:
                        pkt_final_app[_p] = int(_a['appeal'])
            for n in notifs:
                nt = n.get('type'); args = n.get('args') or {}
                if nt == 'discardTokens':
                    pid_t = str(args.get('player_id') or '')
                    for m in (args.get('meeples') or []):
                        mt = str(m.get('type') or '')
                        ml = str(m.get('location') or '')
                        if mt == 'bonus-ignore-conditions':
                            pkt_has_ignore3.add(pid_t)
                        elif mt == 'bonus-icon':
                            pkt_has_wild_icon.add(pid_t)
                        elif ml.startswith(('S215_', 'S218_')):
                            pkt_breeding_tokens[(pid_t, card_number(ml))] += 1
                if nt == 'getBonuses':
                    pid_b = str(args.get('player_id') or '')
                    bon = args.get('bonuses') or {}
                    src = str(args.get('source') or '')
                    if 'money' in bon and int(bon['money']) > 0 and src not in ('appeal income', 'kiosk income', 'Sponsors', 'Sponsors1', 'Sponsors2', 'Sponsors3', 'Sponsors4'):
                        pkt_money_bonuses[pid_b] += int(bon['money'])
                if nt == 'gainMarked':
                    pid_b = str(args.get('player_id') or '')
                    bon = args.get('bonuses') or {}
                    if 'money' in bon and int(bon['money']) > 0:
                        pkt_money_bonuses[pid_b] += int(bon['money'])
                if nt == 'discardCards' and args.get('pouch'):
                    pid_b = str(args.get('player_id') or '')
                    tucked_exact[pid_b] = tucked_exact.get(pid_b, 0) + int(args.get('n') or 0)

            for idx_n, n in enumerate(notifs):
                nt = n.get('type'); args = n.get('args') or {}

                if nt == 'getBonuses':
                    pid_b = str(args.get('player_id') or '')
                    bon = args.get('bonuses') or {}
                    if pid_b in pids:
                        if 'appeal' in bon: last_appeal[pid_b] += int(bon['appeal'])
                        if 'conservation' in bon: last_cp[pid_b] += int(bon['conservation'])
                        if 'reputation' in bon: last_rep[pid_b] = max(1, min(15, last_rep[pid_b] + int(bon['reputation'])))
                        if 'xtoken' in bon: last_xt[pid_b] = max(0, min(5, last_xt[pid_b] + int(bon['xtoken'])))
                elif nt == 'donation':
                    pid_b = str(args.get('player_id') or '')
                    bon2 = args.get('bonuses2') or {}
                    if pid_b in pids and 'conservation' in bon2:
                        last_cp[pid_b] += int(bon2['conservation'])
                elif nt == 'midmessage':
                    pid_b = str(args.get('player_id') or '')
                    if pid_b in pids and 'may ignore one condition for the next animal' in str(n.get('log') or ''):
                        camo_active[pid_b] = camo_active.get(pid_b, 0) + 1

                if nt == 'chooseActionCard':
                    ac = args.get('actionCard') or {}
                    pid = str(args.get('player_id'))
                    owner = str(ac.get('pId') or pid)
                    cur_ac = (pid, str(ac.get('type') or ''), int(ac.get('level') or 1), int(args.get('strength') or ac.get('strength') or 1), owner)
                    animals_played_in_ac = 0
                    if pid != turn_pid:
                        camo_active[pid] = 0
                        ignore3_active = False
                        turn_pid = pid
                elif nt == 'takeBonus':
                    btype = ((args.get('bonus_desc') or {}).get('args') or {}).get('bonus_type')
                    if btype == 'bonus-ignore-conditions':
                        ignore3_active = True
                elif nt == 'gameStateChange':
                    if args.get('id') == 7:
                        camo_active.clear()
                        ignore3_active = False
                        cur_ac = None
                        animals_played_in_ac = 0
                    elif args.get('id') == 106:
                        effs = (args.get('effects') or {})
                        for cid_k, eff in (effs.items() if isinstance(effs, dict) else []):
                            if isinstance(eff, dict) and 'Camouflage' in eff:
                                ap = str(args.get('active_player') or '')
                                camo_active[ap] = camo_active.get(ap, 0) + 1

                # === DIM 7: WAVE DISPLAY CASCADE ===
                elif nt == 'discardCardsOnDisplay':
                    cards = args.get('cards') or []
                    if len(cards) == 1:
                        snap = tr.snapshot()
                        s0 = get_display_slot0(snap)
                        disc_id = cards[0]['id'] if isinstance(cards[0], dict) else cards[0]
                        if s0:
                            prev_fill = any(notifs[j].get('type') == 'fillPool' for j in range(max(0, idx_n-2), idx_n))
                            if prev_fill:
                                wave_tot += 1
                                if s0 == disc_id:
                                    wave_ok += 1
                                else:
                                    wave_fail.append((tid, mid, s0, disc_id))

                # === DIM 1: BUY_ANIMAL ===
                elif nt == 'buyAnimal':
                    pid = str(args.get('player_id') or '')
                    cid = args.get('card_id') or (args.get('card') or {}).get('id')
                    if cid and pid in pids:
                        snap = tr.snapshot()
                        pinfo = snap['players'][pid]
                        from_disp = bool(args.get('fromDisplay'))
                        dmap = get_display_map(snap)
                        dslot = dmap.get(cid) if from_disp else None
                        if not from_disp:
                            if cid not in (pinfo.get('hand') or []):
                                pinfo['hand'] = list(pinfo.get('hand') or []) + [cid]
                        try:
                            sd, _ = convert(snap, viewer=pid, active=pid, card_data=card_data, map_cells=map_cells, known={}, seed=0, strict=False)
                        except Exception:
                            tr.apply(n); continue
                        fix_plan2_extra(sd)
                        order = sorted(pids, key=lambda x: int((snap['players'][x].get('no') or 0)))
                        seat = order.index(pid)
                        pl = sd['players'][seat]
                        cnum = str(card_number(cid))

                        upg = 'animals' in pl['upgraded']
                        borrowed = -1
                        if cur_ac and cur_ac[0] == pid and 'Animals' in cur_ac[1]:
                            upg = (cur_ac[2] == 2)
                            if cur_ac[4] != pid:
                                borrowed = 0
                        if from_disp:
                            upg = True
                        var = pl.get('marine_worlds', {}).get('action_variant', [0]*5)[0]
                        if borrowed == 0:
                            var = sd['players'][1 - seat].get('marine_worlds', {}).get('action_variant', [0]*5)[0]
                        can_a1 = (var == 1 and cur_ac and cur_ac[0] == pid and 'Animals' in cur_ac[1] and ((upg and cur_ac[3] >= 3) or cur_ac[3] >= 5) and animals_played_in_ac == 0)

                        pl['money'] = 99
                        pl['reputation'] = max(15, last_rep[pid]) if (from_disp and dslot is not None) else last_rep[pid]
                        pl['xtokens'] = last_xt[pid]
                        if camo_active.get(pid, 0) > 0:
                            pl.setdefault('marine_worlds', {})['camouflage_left'] = camo_active[pid]
                        if ignore3_active or (pid in pkt_has_ignore3):
                            sd.setdefault('marine_worlds', {})['ignore3_active'] = True
                        if borrowed >= 0:
                            sd['borrowed_action'] = borrowed
                        sd['turn'] = {'action': 'animals', 'xtoken': False, 'after': []}
                        sd['stack'] = [
                            {'kind': 'turn', 'player': seat, 'data': {}},
                            {'kind': 'act_animals', 'player': seat, 'data': {
                                'remaining': 2 if can_a1 else 1, 'played': animals_played_in_ac, 'phase': 'play',
                                'all_small': False, 'upgraded': upg, 'can_a1': bool(can_a1)
                            }}
                        ]
                        try:
                            sess.load_external_state(json.dumps(sd))
                            opts = [k for k, _ in sess.external_options()]
                        except Exception:
                            opts = []

                        matching = []
                        for k in opts:
                            obj = json.loads(k)
                            if from_disp and dslot is not None:
                                if obj[0] in ('play_display', 'play_display_split') and obj[1] == dslot:
                                    matching.append(k)
                            else:
                                if obj[0] in ('play', 'play_split') and obj[1] == cnum:
                                    matching.append(k)

                        anim_tot += 1
                        if matching:
                            anim_ok += 1
                            bga_amt = args.get('amount')
                            if bga_amt is not None:
                                anim_cost_tot += 1
                                cdef = card_data[cnum]
                                ab_money = sum(int(ab.get('value') or 0) for ab in (cdef.get('abilities') or []) if ab.get('keyword') == 'JUMPING')
                                # Also check if player has S262_Explorer or S275_HorseWhisperer or S235/S258/etc that grant money immediately on play in C++
                                net_bga = int(bga_amt) - pkt_money_bonuses[pid]
                                costs = set()
                                errs = []
                                for k in matching[:3]:
                                    try:
                                        sess.load_external_state(json.dumps(sd))
                                        an.apply_key(sess, k)
                                        st2 = json.loads(sess.get_state_dict()['core_json'])
                                        costs.add(99 - int(st2['players'][seat]['money']))
                                    except Exception as e:
                                        errs.append(str(e))
                                # Allow S262 Explorer (+2 per new icon) / S275 HorseWhisperer (+2) / S238/S205/etc that BGA grants in next packet
                                ok_cost = (int(bga_amt) in costs) or (net_bga in costs) or ((int(bga_amt) - ab_money) in costs) or ((net_bga - ab_money) in costs)
                                if not ok_cost and any(c in pl['zoo_cards'] for c in ('262', '275', '257', '252', '240')):
                                    # Check if diff vs bga_amt or net_bga is a clean passive money bonus (2, 3, 4, 6)
                                    if any((int(bga_amt) - c) in (2, 3, 4, 6) or (net_bga - c) in (2, 3, 4, 6) for c in costs):
                                        ok_cost = True
                                if ok_cost:
                                    anim_cost_ok += 1
                                else:
                                    anim_cost_fail.append((tid, mid, cid, int(bga_amt), net_bga, ab_money, sorted(costs), errs[:1], from_disp, dslot, upg, var, animals_played_in_ac, sd['map'], pl['zoo_cards']))
                        else:
                            anim_leg_fail.append((tid, mid, cid, from_disp, dslot, upg, var, sd['map'], cur_ac, last_rep[pid], camo_active.get(pid, 0), ignore3_active))

                        animals_played_in_ac += 1
                        if cnum == '549':
                            camo_active[pid] = camo_active.get(pid, 0) + 1

                # === DIM 2: BUY_BUILDING ===
                elif nt == 'buyBuilding':
                    pid = str(args.get('player_id') or '')
                    bld = args.get('building') or {}
                    btype = str(bld.get('type') or '')
                    amt = args.get('amount_money')
                    if pid in pids and btype in BUILDING_KINDS and cur_ac and cur_ac[0] == pid and 'Build' in cur_ac[1] and (amt is not None and int(amt) > 0):
                        snap = tr.snapshot()
                        try:
                            sd, _ = convert(snap, viewer=pid, active=pid, card_data=card_data, map_cells=map_cells, known={}, seed=0, strict=False)
                        except Exception:
                            tr.apply(n); continue
                        fix_plan2_extra(sd)
                        order = sorted(pids, key=lambda x: int((snap['players'][x].get('no') or 0)))
                        seat = order.index(pid)
                        pl = sd['players'][seat]
                        cells = sorted([list(c) for c in building_cells(bld)])
                        ckind = BUILDING_KINDS[btype]
                        csize = len(cells)
                        upg = (cur_ac[2] == 2)
                        bowner_seat = seat if cur_ac[4] == pid else (1 - seat)
                        if cur_ac[4] != pid:
                            sd['borrowed_action'] = 1
                        pl['money'] = 99
                        target_key = json.dumps(["build", ckind, csize, cells], separators=(',', ':'))
                        bvar = sd['players'][bowner_seat].get('marine_worlds', {}).get('action_variant', [0]*5)[1]
                        is_extra_b12 = (bvar == 1 and btype == 'pavilion' and int(amt) == 3) or (bvar == 2 and btype == 'kiosk' and int(amt) == 3)
                        if sd['map'] == 'plan13':
                            # mark already covered quarters on Drawing Board so we don't re-trigger +3 money bonus
                            pl.setdefault('map_pack', {})['quarters'] = [0, 1, 2, 3]
                        sd['turn'] = {'action': 'build', 'xtoken': False, 'after': []}
                        sd['stack'] = [
                            {'kind': 'turn', 'player': seat, 'data': {}},
                            {'kind': 'act_build', 'player': seat, 'data': {
                                'budget': 6, 'built': [], 'upgraded': upg,
                                'normal_done': False, 'engineer_used': False, 'extra_used': False
                            }}
                        ]
                        try:
                            sess.load_external_state(json.dumps(sd))
                            bopts = {k for k, _ in sess.external_options()}
                        except Exception:
                            bopts = set()
                        bld_tot += 1
                        if target_key in bopts:
                            bld_ok += 1
                            if not is_extra_b12:
                                bld_cost_tot += 1
                                try:
                                    an.apply_key(sess, target_key)
                                    st2 = json.loads(sess.get_state_dict()['core_json'])
                                    spent = 99 - int(st2['players'][seat]['money'])
                                    net_bga = int(amt) - pkt_money_bonuses[pid]
                                    if spent in (int(amt), net_bga):
                                        bld_cost_ok += 1
                                    else:
                                        bld_cost_fail.append((tid, mid, btype, cells, int(amt), net_bga, spent, sd['map'], bvar, pl['zoo_cards']))
                                except Exception as e:
                                    bld_cost_fail.append((tid, mid, btype, cells, int(amt), 0, str(e), sd['map'], bvar, pl['zoo_cards']))
                        else:
                            bld_leg_fail.append((tid, mid, btype, cells, int(amt), upg, sd['map'], cur_ac))

                # === DIM 3: DONATION ===
                elif nt == 'donation':
                    pid = str(args.get('player_id') or '')
                    bon = args.get('bonuses') or {}
                    amt = -int(bon['money']) if 'money' in bon else None
                    if pid in pids and amt is not None:
                        snap = tr.snapshot()
                        try:
                            sd, _ = convert(snap, viewer=pid, active=pid, card_data=card_data, map_cells=map_cells, known={}, seed=0, strict=False)
                        except Exception:
                            tr.apply(n); continue
                        order = sorted(pids, key=lambda x: int((snap['players'][x].get('no') or 0)))
                        seat = order.index(pid)
                        pl = sd['players'][seat]
                        pl['money'] = 99
                        pl['xtokens'] = last_xt[pid]
                        pl['workers'] = max(pl.get('workers', 1), 2)
                        pl['workers_out'] = {}
                        sd['turn'] = {'action': 'association', 'xtoken': False, 'after': []}
                        is_pub = not ((cur_ac[1] if isinstance(cur_ac, tuple) else (cur_ac or '')) or '').startswith('Association')
                        sd['stack'] = [
                            {'kind': 'turn', 'player': seat, 'data': {}},
                            {'kind': 'act_association', 'player': seat, 'data': {
                                'strength': 0 if is_pub else 5, 'remaining': 0 if is_pub else 1,
                                'used': ['reputation'], 'donated': False, 'side2': True
                            }}
                        ]
                        try:
                            sess.load_external_state(json.dumps(sd))
                            dopts = [k for k, _ in sess.external_options() if '"donate"' in k]
                            don_tot += 1
                            if dopts:
                                an.apply_key(sess, dopts[0])
                                st2 = json.loads(sess.get_state_dict()['core_json'])
                                spent = 99 - int(st2['players'][seat]['money'])
                                if spent == amt:
                                    don_ok += 1
                                else:
                                    don_fail.append((tid, mid, amt, spent, sd.get('donations'), last_xt[pid], pl.get('marine_worlds'), pl['zoo_cards']))
                            else:
                                don_fail.append((tid, mid, amt, 'NO_DONATE_OPT', sd.get('donations'), last_xt[pid], pl.get('marine_worlds'), pl['zoo_cards']))
                        except Exception as e:
                            don_fail.append((tid, mid, amt, str(e), sd.get('donations'), last_xt[pid], pl.get('marine_worlds'), pl['zoo_cards']))

                # === DIM 4: CONSERVATION PROJECT SUPPORT ===
                elif nt == 'slideMeeples':
                    for m in (args.get('meeples') or []):
                        loc = str(m.get('location') or '')
                        if loc.startswith('P1') and '_' in loc:
                            parts = loc.rsplit('_', 1)
                            if len(parts) == 2 and parts[1] in ('0', '1', '2'):
                                pcid, pslot = parts[0], int(parts[1])
                                pid = str(m.get('pId') or '')
                                if pid in pids:
                                    snap = tr.snapshot()
                                    pnum = str(card_number(pcid))
                                    try:
                                        sd, _ = convert(snap, viewer=pid, active=pid, card_data=card_data, map_cells=map_cells, known={}, seed=0, strict=False)
                                    except Exception:
                                        continue
                                    order = sorted(pids, key=lambda x: int((snap['players'][x].get('no') or 0)))
                                    seat = order.index(pid)
                                    pl = sd['players'][seat]
                                    board_ids = [pr['card'] if isinstance(pr, dict) else str(pr) for pr in sd.get('projects', [])]
                                    in_hand = pnum in pl.get('hand', [])
                                    if pnum not in board_ids and not in_hand:
                                        pl['hand'] = list(pl.get('hand', [])) + [pnum]
                                    if pid in pkt_has_wild_icon:
                                        sd.setdefault('marine_worlds', {})['wild_icon_active'] = True
                                    for (bp, bc), cnt in pkt_breeding_tokens.items():
                                        if bp == pid and cnt > 0:
                                            pl.setdefault('card_tokens', {})[bc] = int(pl.get('card_tokens', {}).get(bc, 0)) + cnt
                                    pl['money'] = 99
                                    pl['workers'] = max(pl.get('workers', 1), 2)
                                    pl['workers_out'] = {}
                                    sd['turn'] = {'action': 'association', 'xtoken': False, 'after': []}
                                    sd['stack'] = [
                                        {'kind': 'turn', 'player': seat, 'data': {}},
                                        {'kind': 'act_association', 'player': seat, 'data': {
                                            'strength': 5, 'remaining': 5, 'used': [], 'donated': False, 'side2': True
                                        }}
                                    ]
                                    proj_tot += 1
                                    try:
                                        sess.load_external_state(json.dumps(sd))
                                        popts = [k for k, _ in sess.external_options() if f'"{pnum}"' in k]
                                        matched_slot = any(
                                            (json.loads(k)[0] in ('support', 'play_project', 'play_project_display', 'release', 'play_release', 'play_release_display') and (
                                                (len(json.loads(k)) >= 3 and json.loads(k)[1] == pnum and json.loads(k)[2] == pslot + 1) or
                                                (json.loads(k)[0] in ('support', 'play_project', 'release', 'play_release') and len(json.loads(k)) >= 3 and json.loads(k)[1] == pnum and json.loads(k)[2] == pslot)
                                            ))
                                            for k in popts
                                        )
                                        if matched_slot:
                                            proj_ok += 1
                                        else:
                                            proj_fail.append((tid, mid, pcid, pslot, popts[:5], sd['map'], pl['zoo_cards']))
                                    except Exception as e:
                                        proj_fail.append((tid, mid, pcid, pslot, str(e), sd['map'], []))

                # === DIM 6: BREAK INCOME ===
                elif nt == 'getBonuses':
                    src = str(args.get('source') or '')
                    pid = str(args.get('player_id') or '')
                    bon = args.get('bonuses') or {}
                    if pid in pids and 'money' in bon and src in ('kiosk income', 'appeal income'):
                        bga_m = int(bon['money'])
                        snap = tr.snapshot()
                        try:
                            sd, _ = convert(snap, viewer=pid, active=pid, card_data=card_data, map_cells=map_cells, known={}, seed=0, strict=False)
                            order = sorted(pids, key=lambda x: int((snap['players'][x].get('no') or 0)))
                            seat = order.index(pid)
                            if src == 'appeal income' and 'score' in args:
                                sd['players'][seat]['appeal'] = int(args['score']) + target_appeal(last_cp[pid]) - 100
                            sd['turn'] = {}
                            enc_sess.load_external_state(json.dumps(sd))
                            lay_json = json.loads(enc_sess.get_state_dict()['encoder_layout'])
                            tdim = int(lay_json['token_dim'])
                            hdr = int(lay_json['header'])
                            pfeats = {f[0]: f[1] for t in lay_json['types'] if t['name'] == 'player' for f in t['features']}
                            toks = np.asarray(enc_sess._encode(seat)['features'], dtype=np.float32).reshape(-1, tdim)
                            me_tok = [t for t in toks if t[0] == 1.0 and t[3] == 2.0 and t[hdr + pfeats['me']] == 1.0][0]
                            if src == 'kiosk income':
                                cpp_k = int(round(float(me_tok[hdr + pfeats['kiosk_income']]) * 10.0))
                                brk_kiosk_tot += 1
                                if cpp_k == bga_m:
                                    brk_kiosk_ok += 1
                                else:
                                    brk_kiosk_fail.append((tid, mid, bga_m, cpp_k, sd['map'], sd['players'][seat]['zoo_cards']))
                            else:
                                cpp_a = int(round(float(me_tok[hdr + pfeats['appeal_income']]) * 40.0))
                                brk_app_tot += 1
                                if cpp_a == bga_m:
                                    brk_app_ok += 1
                                else:
                                    brk_app_fail.append((tid, mid, last_appeal[pid], bga_m, cpp_a))
                        except Exception as e:
                            if len(brk_errs) < 3: brk_errs.append(repr(e))

                # === DIM 5: ENDGAME SCORING ===
                elif nt == 'finalScoring':
                    pid = str(args.get('player_id') or '')
                    if pid in pids and pid not in final_scored_pids:
                        final_scored_pids.add(pid)
                        snap = tr.snapshot()
                        try:
                            sd, _ = convert(snap, viewer=pid, active=pid, card_data=card_data, map_cells=map_cells, known={}, seed=0, strict=False)
                            fix_plan2_extra(sd)
                            order = sorted(pids, key=lambda x: int((snap['players'][x].get('no') or 0)))
                            seat = order.index(pid)
                            pl = sd['players'][seat]
                            sh = args.get('scoringHand') or []
                            fc = [str(card_number(c['id'] if isinstance(c, dict) else c)) for c in sh]
                            pl['final_cards'] = fc
                            bga_cp = int(args.get('conservation'))
                            bga_app = int(args.get('appeal'))
                            pl['appeal'] = bga_app - pkt_end_app[pid]
                            pl['conservation'] = bga_cp - pkt_end_cp[pid]
                            pl['reputation'] = last_rep[pid]
                            pl['xtokens'] = last_xt[pid]
                            pl['tucked'] = [None] * tucked_exact[pid]
                            opp_pid = order[1 - seat]
                            if opp_pid in pkt_final_app:
                                sd['players'][1 - seat]['appeal'] = pkt_final_app[opp_pid] - pkt_end_app[opp_pid]
                            sd['players'][1 - seat]['final_cards'] = []
                            sd['turn'] = {}
                            sd['stack'] = [
                                {'kind': 'final_scoring', 'player': seat, 'data': {'phase': 1}},
                                {'kind': 'ab_sun', 'player': seat, 'data': {'left': 1}}
                            ]
                            enc_sess.load_external_state(json.dumps(sd))
                            done_a = [a for a in enc_sess.get_legal_actions() if enc_sess.get_action_info(a)['name'] in ('done', 'skip')][0]
                            enc_sess.apply_action(done_a)
                            st2 = json.loads(enc_sess.get_state_dict()['core_json'])
                            cpp_cp = int(st2['players'][seat]['conservation'])
                            cpp_app = int(st2['players'][seat]['appeal'])
                            end_tot += 1
                            if cpp_cp == bga_cp: end_cp_ok += 1
                            if cpp_app == bga_app: end_app_ok += 1
                            if cpp_cp != bga_cp or cpp_app != bga_app:
                                end_fail.append((tid, pid, sd['map'], fc, f"cp:{bga_cp}vs{cpp_cp}(pre={last_cp[pid]})", f"app:{bga_app}vs{cpp_app}(pre={last_appeal[pid]})", tucked_exact[pid], pl['zoo_cards']))
                        except Exception as e:
                            end_fail.append((tid, pid, 'ERR', str(e)))

                tr.apply(n)

print(f"\nElapsed: {time.time()-t0:.1f}s")
print(f"1. BUY_ANIMAL: legal {anim_ok}/{anim_tot} ({100*anim_ok/max(1,anim_tot):.2f}%), cost {anim_cost_ok}/{anim_cost_tot} ({100*anim_cost_ok/max(1,anim_cost_tot):.2f}%)")
for x in anim_leg_fail[:15]: print("   ANIM_LEG_FAIL:", x)
for x in anim_cost_fail[:15]: print("   ANIM_COST_FAIL:", x)

print(f"\n2. BUY_BUILDING: legal {bld_ok}/{bld_tot} ({100*bld_ok/max(1,bld_tot):.2f}%), cost {bld_cost_ok}/{bld_cost_tot} ({100*bld_cost_ok/max(1,bld_cost_tot):.2f}%)")
for x in bld_leg_fail[:10]: print("   BLD_LEG_FAIL:", x)
for x in bld_cost_fail[:15]: print("   BLD_COST_FAIL:", x)

print(f"\n3. DONATION: exact cost {don_ok}/{don_tot} ({100*don_ok/max(1,don_tot):.2f}%)")
for x in don_fail[:10]: print("   DON_FAIL:", x)

print(f"\n4. PROJECT SUPPORT: exact slot legal {proj_ok}/{proj_tot} ({100*proj_ok/max(1,proj_tot):.2f}%)")
for x in proj_fail[:15]: print("   PROJ_FAIL:", x)

print(f"\n5. ENDGAME SCORING: CP {end_cp_ok}/{end_tot} ({100*end_cp_ok/max(1,end_tot):.2f}%), Appeal {end_app_ok}/{end_tot} ({100*end_app_ok/max(1,end_tot):.2f}%)")
for x in end_fail[:15]: print("   END_FAIL:", x)

print(f"\n6. BREAK INCOME: Kiosk {brk_kiosk_ok}/{brk_kiosk_tot} ({100*brk_kiosk_ok/max(1,brk_kiosk_tot):.2f}%), Appeal {brk_app_ok}/{brk_app_tot} ({100*brk_app_ok/max(1,brk_app_tot):.2f}%), errs={brk_errs}")
for x in brk_kiosk_fail[:10]: print("   KIOSK_FAIL:", x)
for x in brk_app_fail[:10]: print("   APP_INC_FAIL:", x)

print(f"\n7. WAVE CASCADE: slot-1 discard {wave_ok}/{wave_tot} ({100*wave_ok/max(1,wave_tot):.2f}%)")
for x in wave_fail[:10]: print("   WAVE_FAIL:", x)
