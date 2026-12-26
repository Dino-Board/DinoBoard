"""Stage 4B V2 anti-regression unit tests for Forest Shuffle 72-dim encoder & belief."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pytest
import torch
import dinoboard_engine as eng
from tests.forestshuffle.test_rules_and_scoring import KINDS, PHYS, SP_NAMES
from training.model import create_model_from_config, export_onnx

SP = {name: i for i, name in enumerate(SP_NAMES)}
SLOT_SIDE = {"top": 0, "left": 0, "bot": 1, "right": 1}


def find_cids(sp_name: str, side: int | None = None, count: int = 1, exclude=()):
    sp_id = SP[sp_name]
    out = []
    for cid, (k, is_w) in enumerate(PHYS):
        if is_w or k < 0 or cid in exclude:
            continue
        ctype, sps, _ = KINDS[k]
        if ctype == "kCardTree":
            ok = (side in (None, 0)) and sps[0] == sp_id
        else:
            ok = (sps[side] == sp_id) if side is not None else (sp_id in sps)
        if ok:
            out.append((cid, k, 0 if sps[0] == sp_id else 1))
            if len(out) == count:
                return out
    raise AssertionError(f"Not enough cards for {sp_name} side={side}")


def blank_session(seed: int = 101):
    s = eng.GameSession("forestshuffle", seed=seed)
    for p in range(2):
        s._force_write_field("hand_count", [p], 0)
        s._force_write_field("tree_count", [p], 0)
        for c in range(233):
            s._force_write_field("hand_cards", [p, c], 0)
            s._force_write_field("clearing", [c], 0)
    s._force_write_field("clearing_count", [], 0)
    return s


def add_tree(s, p: int, sp_name: str, used: set):
    t = int(s._read_field("tree_count", [p]))
    s._force_write_field("tree_count", [p], t + 1)
    if sp_name == "Tree Sapling":
        s._force_write_field("tree_species", [p, t], SP["Tree Sapling"])
        s._force_write_field("tree_faceup_card", [p, t], -1)
    else:
        cid, _, _ = find_cids(sp_name, 0, 1, used)[0]
        used.add(cid)
        s._force_write_field("tree_species", [p, t], SP[sp_name])
        s._force_write_field("tree_faceup_card", [p, t], cid)
    return t


def add_dweller(s, p: int, t: int, slot: str, sp_name: str, used: set):
    cid, _, _ = find_cids(sp_name, SLOT_SIDE[slot], 1, used)[0]
    used.add(cid)
    cnt = int(s._read_field(f"slot_{slot}_count", [p, t]))
    s._force_write_field(f"slot_{slot}_count", [p, t], cnt + 1)
    s._force_write_field(f"slot_{slot}_cards", [p, t, cnt], cid)
    return cid


def put_hand(s, p: int, cid: int):
    s._force_write_field("hand_cards", [p, cid], 1)
    s._force_write_field("hand_count", [p], int(s._read_field("hand_count", [p])) + 1)


def hand_side_feats(s, p: int, kind: int, side: int):
    toks = np.asarray(s._encode(p)["features"], dtype=np.float32).reshape(-1, 72)
    row = toks[(toks[:, 3] == 3) & (toks[:, 1] == 1 + kind)][0, 4:58]
    return row[6:28] if side == 0 else row[28:50], row


def _pick_kind_cid(sp_name: str, k_want: int, used: set):
    sp_id = SP[sp_name]
    for cid, (k, is_w) in enumerate(PHYS):
        if not is_w and k == k_want and cid not in used:
            used.add(cid)
            return cid, k, (0 if KINDS[k][1][0] == sp_id else 1)
    raise AssertionError(f"Missing kind {k_want} for {sp_name}")


def test_v2_species_valuation_and_tag_alignment():
    used = set()
    s = blank_session(201)
    t0 = add_tree(s, 0, "Tree Sapling", used)
    t1 = add_tree(s, 0, "Tree Sapling", used)
    t2 = add_tree(s, 0, "Tree Sapling", used)
    add_tree(s, 0, "Tree Sapling", used)
    add_tree(s, 1, "Tree Sapling", used)
    wolf_cid, wolf_k, wolf_sd = _pick_kind_cid("Wolf", 34, used)
    fd_cid, fd_k, fd_sd = _pick_kind_cid("Fallow Deer", 53, used)
    put_hand(s, 0, wolf_cid)
    for c, _, _ in find_cids("Birch", 0, 4, used):
        used.add(c)
        put_hand(s, 0, c)
    # 1) Non-deer cloven (Squeaker + Bison) -> Wolf VP stays 0; adding Red Deer -> Wolf > 0
    add_dweller(s, 0, t0, "left", "Squeaker", used)
    add_dweller(s, 0, t0, "right", "European Bison", used)
    assert np.isclose(hand_side_feats(s, 0, wolf_k, wolf_sd)[0][19], 0.0, atol=1e-6)
    put_hand(s, 0, fd_cid)
    fd_with_cloven = hand_side_feats(s, 0, fd_k, fd_sd)[0][19]
    assert fd_with_cloven >= 9.0 / 20.0 - 1e-5  # 3 * (2+1) = 9 VP from Cloven!
    add_dweller(s, 0, t1, "left", "Common Pipistrelle", used)  # Bat does NOT change Fallow Deer
    assert np.isclose(hand_side_feats(s, 0, fd_k, fd_sd)[0][19], fd_with_cloven, atol=1e-6)
    add_dweller(s, 0, t1, "right", "Red Deer", used)
    assert hand_side_feats(s, 0, wolf_k, wolf_sd)[0][19] >= 5.0 / 20.0 - 1e-5
    # Reverse synergy: 2 Wolves on board -> Roe Deer marginal VP increases by +10 (+0.50 norm)
    s._force_write_field("hand_cards", [0, wolf_cid], 0)
    s._force_write_field("hand_cards", [0, fd_cid], 0)
    s._force_write_field("hand_count", [0], 4)
    deer_cid, deer_k, deer_sd = _pick_kind_cid("Roe Deer", 39, used)
    put_hand(s, 0, deer_cid)
    deer_before_wolves = hand_side_feats(s, 0, deer_k, deer_sd)[0][19]
    add_dweller(s, 0, t2, "left", "Wolf", used)
    add_dweller(s, 0, t2, "right", "Wolf", used)
    assert np.isclose(hand_side_feats(s, 0, deer_k, deer_sd)[0][19] - deer_before_wolves, 10.0 / 20.0, atol=1e-5)
    # 2) Tree Ferns counts Amphibians (Mushroom adds 0 to Tree Ferns, Amphibian adds +6 = +0.30 norm)
    s._force_write_field("hand_cards", [0, deer_cid], 0)
    s._force_write_field("hand_count", [0], 4)
    fern_cid, fern_k, fern_sd = _pick_kind_cid("Tree Ferns", 94, used)
    put_hand(s, 0, fern_cid)
    fern_before_mush = hand_side_feats(s, 0, fern_k, fern_sd)[0][19]
    assert np.isclose(fern_before_mush, 1.0 / 20.0, atol=1e-6)  # +1 reverse synergy from Red Deer (Plant)!
    add_dweller(s, 0, t0, "bot", "Chanterelle", used)
    assert np.isclose(hand_side_feats(s, 0, fern_k, fern_sd)[0][19], fern_before_mush, atol=1e-6)
    add_dweller(s, 0, t1, "bot", "Pond Turtle", used)
    assert np.isclose(hand_side_feats(s, 0, fern_k, fern_sd)[0][19] - fern_before_mush, 6.0 / 20.0, atol=1e-5)
    # 4) Horse Chestnut 8th tree marginal VP == 0; 5) Butterfly/Bat new species flags & valuation
    s2, u2 = blank_session(202), set()
    for _ in range(7):
        add_tree(s2, 0, "Horse Chestnut", u2)
    hc8, hc8_k, _ = find_cids("Horse Chestnut", 0, 1, u2)[0]; u2.add(hc8); put_hand(s2, 0, hc8)
    assert np.isclose(hand_side_feats(s2, 0, hc8_k, 0)[0][19], 0.0, atol=1e-6)
    for i in range(4):
        add_tree(s2, 0, "Tree Sapling", u2); add_tree(s2, 1, "Tree Sapling", u2)
    add_dweller(s2, 0, 7, "top", "Peacock Butterfly", u2)
    add_dweller(s2, 1, 0, "top", "Purple Emperor", u2)
    add_dweller(s2, 0, 7, "left", "Barbastelle Bat", u2); add_dweller(s2, 0, 7, "right", "Bechstein", u2)
    dup_bf, dup_bf_k, dup_bf_sd = find_cids("Peacock Butterfly", 0, 1, u2)[0]; u2.add(dup_bf); put_hand(s2, 0, dup_bf)
    new_bf, new_bf_k, new_bf_sd = _pick_kind_cid("Purple Emperor", 87, u2); put_hand(s2, 0, new_bf)
    dup_bt, dup_bt_k, dup_bt_sd = find_cids("Barbastelle Bat", None, 1, u2)[0]; u2.add(dup_bt); put_hand(s2, 0, dup_bt)
    dbf, nbf = hand_side_feats(s2, 0, dup_bf_k, dup_bf_sd)[0], hand_side_feats(s2, 0, new_bf_k, new_bf_sd)[0]
    dbt = hand_side_feats(s2, 0, dup_bt_k, dup_bt_sd)[0]
    new_bt, new_bt_k, new_bt_sd = find_cids("Common Pipistrelle", None, 1, u2)[0]; u2.add(new_bt); put_hand(s2, 0, new_bt)
    nbt = hand_side_feats(s2, 0, new_bt_k, new_bt_sd)[0]
    assert (dbf[17], dbf[18], nbf[17], nbf[18]) == (0.0, 1.0, 1.0, 0.0) and nbf[19] > dbf[19] == 0.0
    assert (dbt[17], dbt[18], nbt[17], nbt[18]) == (0.0, 1.0, 1.0, 1.0) and nbt[19] > dbt[19] == 0.0
    s2._force_write_field("phase", [], 3)  # kPhasePay
    assert hand_side_feats(s2, 0, dup_bf_k, dup_bf_sd)[0][18] == 1.0


def _rel_count_matrix(toks: np.ndarray) -> np.ndarray:
    onehot = np.eye(129, dtype=np.float32); onehot[0, 0] = 0.0
    key = onehot[toks[:, 66].astype(np.int64)]
    links = np.zeros((toks.shape[0], 129), dtype=np.float32)
    for col in range(67, 72):
        np.add.at(links, (np.arange(toks.shape[0]), toks[:, col].astype(np.int64)), 1.0)
    links[:, 0] = 0.0
    c = links @ key.T
    return c + c.T


def test_v2_relation_bias_128_invariants():
    saw_bonus_pay = 0
    for seed in range(301, 309):
        s = eng.GameSession("forestshuffle", seed=seed)
        for _ in range(180):
            if s.is_terminal:
                break
            cp = s.current_player
            toks = np.asarray(s._encode(cp)["features"], dtype=np.float32).reshape(-1, 72)
            cnt = _rel_count_matrix(toks)
            tt = toks[:, 3].astype(int)
            my_mask = (tt == 3) | ((tt == 5) & (toks[:, 40] > 0)) | ((tt == 6) & (toks[:, 50] > 0))
            op_mask = ((tt == 5) & (toks[:, 40] < 0)) | ((tt == 6) & (toks[:, 50] < 0))
            if np.any(my_mask) and np.any(op_mask):
                assert np.all(cnt[np.ix_(my_mask, op_mask)] == 0.0), "Cross-camp relation leak!"
            for camp_sign in (1.0, -1.0):
                tr_idx = np.where((tt == 5) & (toks[:, 40] * camp_sign > 0))[0]
                dw_idx = np.where((tt == 6) & (toks[:, 50] * camp_sign > 0))[0]
                for di in dw_idx:
                    assert np.any(cnt[di, tr_idx] > 0.0), "Dweller disconnected from parent tree!"
            g = toks[tt == 0][0, 4:58]
            if g[8 + 3] == 1.0 and g[36] == 1.0:  # kPhasePay with true tree bonus
                saw_bonus_pay += 1
                tsym = int(np.argmax(g[25:35]))
                for hi in np.where(tt == 3)[0]:
                    k = int(toks[hi, 1]) - 1
                    if tsym in KINDS[k][2]:
                        assert cnt[0, hi] > 0.0, f"kPhasePay HandCard kind={k} missed Global link!"
            s.apply_action(s.get_heuristic_action("rule_v1", 0.05)["action"])
    # Explicit synthetic check covering Tree, Side0-only, and Side1-only matching cards in kPhasePay
    u = set(); sp_pay = blank_session(399); add_tree(sp_pay, 0, "Oak", u); add_tree(sp_pay, 0, "Beech", u)
    oak_c, oak_k, _ = find_cids("Oak", 0, 1, u)[0]; u.add(oak_c)  # cost=2, bonus=true, sym=5 (Oak)
    tr_m = next(c for c, (k, w) in enumerate(PHYS) if not w and KINDS[k][0] == "kCardTree" and KINDS[k][2][0] == 5 and c not in u); u.add(tr_m)
    s0_m = next(c for c, (k, w) in enumerate(PHYS) if not w and KINDS[k][0] != "kCardTree" and KINDS[k][2][0] == 5 and KINDS[k][2][1] != 5 and c not in u); u.add(s0_m)
    s1_m = next(c for c, (k, w) in enumerate(PHYS) if not w and KINDS[k][0] != "kCardTree" and KINDS[k][2][0] != 5 and KINDS[k][2][1] == 5 and c not in u); u.add(s1_m)
    for c in (oak_c, tr_m, s0_m, s1_m):
        put_hand(sp_pay, 0, c)
    sp_pay.apply_action(2 + 160 + oak_k)  # kActHandSide0Base + oak_k -> enters kPhasePay (3 cards left > cost 2)
    toks = np.asarray(sp_pay._encode(0)["features"], dtype=np.float32).reshape(-1, 72)
    cnt = _rel_count_matrix(toks)
    for c in (tr_m, s0_m, s1_m):
        hi = np.where((toks[:, 3] == 3) & (toks[:, 1] == 1 + PHYS[c][0]))[0][0]
        assert cnt[0, hi] > 0.0
    assert saw_bonus_pay >= 3


def test_v2_pending_card_clearing_wipe_and_playability():
    # 1) In-flight high-VP card (Capra Ibex = 10 VP, cost 3 -> PickTree then Pay) neither evaporates nor drops proj diff
    u = set(); s = blank_session(401)
    add_tree(s, 0, "Tree Sapling", u); add_tree(s, 0, "Tree Sapling", u); add_tree(s, 1, "Oak", u)
    ibex_c, ibex_k, ibex_sd = find_cids("Capra Ibex", None, 1, u)[0]; u.add(ibex_c)
    wolf_c, wolf_k, wolf_sd = find_cids("Wolf", None, 1, u)[0]; u.add(wolf_c)  # cost=3, has tree bonus
    fillers = [c for c, (k, w) in enumerate(PHYS) if not w and c not in u][:4]; u.update(fillers)
    for c in [ibex_c, wolf_c, *fillers]:
        put_hand(s, 0, c)
    g_main = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, 72)[0, 4:58]
    act_base = (2 + 160) if ibex_sd == 0 else (2 + 320)
    s.apply_action(act_base + ibex_k)  # enters kPhasePickTree (Capra Ibex has NO tree bonus -> f[36]==0)
    g_pick = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, 72)[0, 4:58]
    assert g_pick[8 + 2] == 1.0 and g_pick[35] == 1.0 and g_pick[36] == 0.0 and g_pick[40] >= 10.0 / 20.0 - 1e-5
    assert g_pick[52] >= g_main[52] - 0.03
    s.apply_action(2 + 640 + 0)  # kActPickTreeBase + 0 -> enters kPhasePay
    g_pay = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, 72)[0, 4:58]
    assert g_pay[8 + 3] == 1.0 and g_pay[35] == 1.0 and g_pay[36] == 0.0 and g_pay[52] >= g_main[52] - 0.03
    # Also verify true-bonus species sets f[36] == 1.0 in kPhasePickTree
    s_b = blank_session(402); ub = set(); add_tree(s_b, 0, "Tree Sapling", ub); add_tree(s_b, 0, "Tree Sapling", ub)
    for c in [wolf_c, *fillers]:
        put_hand(s_b, 0, c)
    s_b.apply_action(((2 + 160) if wolf_sd == 0 else (2 + 320)) + wolf_k)
    assert np.asarray(s_b._encode(0)["features"], dtype=np.float32).reshape(-1, 72)[0, 4 + 36] == 1.0
    # 2) clearing_count == 8, pending_pay_left == 1: Real Tree (8+1+1=10 wipes -> feed=0) vs Shrub (8+1+0=9 survives -> feed>0)
    for is_real, sp_nm in ((True, "Beech"), (False, "Common Hazel")):
        sw, uw = blank_session(403), set(); add_tree(sw, 1, "Tree Sapling", uw)
        card_c, card_k, _ = find_cids(sp_nm, 0, 1, uw)[0]; uw.add(card_c)
        hi_c, hi_k, _ = find_cids("Capra Ibex", None, 1, uw)[0]; uw.add(hi_c)
        low_c = next(c for c, (k, w) in enumerate(PHYS) if not w and k < hi_k and c not in uw); uw.add(low_c)
        ex_c = next(c for c, (k, w) in enumerate(PHYS) if not w and k > low_c and c not in uw); uw.add(ex_c)
        init_clr = 8 if is_real else 7
        for c in [c for c, (k, w) in enumerate(PHYS) if not w and c not in uw][:init_clr]:
            sw._force_write_field("clearing", [c], 1)
        sw._force_write_field("clearing_count", [], init_clr)
        for c in (card_c, hi_c, low_c, ex_c):
            put_hand(sw, 0, c)
        sw.apply_action(2 + 160 + card_k)
        if not is_real:  # Common Hazel cost=2: pay 1 low_c first -> clearing_count=8, pending_pay_left=1
            sw.apply_action(2 + 160 + PHYS[low_c][0])
        assert sw._read_field("clearing_count", []) == 8 and sw._read_field("pending_pay_left", []) == 1
        _, h_row = hand_side_feats(sw, 0, hi_k, 0)
        assert (h_row[53] == 0.0) if is_real else (h_row[53] > 0.0)
    # 3) Unaffordable dweller (hand_count - 1 < cost) has playable[s] == 0.0
    su, uu = blank_session(404), set(); add_tree(su, 0, "Tree Sapling", uu)
    ib_c, ib_k, ib_sd = find_cids("Capra Ibex", None, 1, uu)[0]; uu.add(ib_c); put_hand(su, 0, ib_c)
    ex1 = next(c for c, (k, w) in enumerate(PHYS) if not w and c not in uu); put_hand(su, 0, ex1)  # hand=2, cost=3
    assert hand_side_feats(su, 0, ib_k, ib_sd)[0][11] == 0.0


def test_v2_belief_posterior_events_and_onnx_roundtrip(tmp_path: Path):
    # 1) Opponent takes high-VP Capra Ibex from clearing, then plays 1 face-down sapling -> maybe_facedown non-zero!
    u = set(); s = blank_session(501); add_tree(s, 0, "Tree Sapling", u); add_tree(s, 1, "Tree Sapling", u)
    s._force_write_field("current_player", [], 1)
    ib_c, ib_k, _ = find_cids("Capra Ibex", None, 1, u)[0]; u.add(ib_c)
    s._force_write_field("clearing", [ib_c], 1); s._force_write_field("clearing_count", [], 1)
    unk = [c for c, (k, w) in enumerate(PHYS) if not w and c not in u][:3]; u.update(unk)
    for c in unk:
        put_hand(s, 1, c)
    s.apply_action(2 + ib_k)  # P1 takes Capra Ibex (known_public=1), enters kPhaseDrawSecond
    s.apply_action(1)         # P1 kActDone -> turn passes to P0
    put_hand(s, 0, next(c for c, (k, w) in enumerate(PHYS) if not w and c not in u))
    s.apply_action(1)         # P0 kActDone -> back to P1
    s.apply_action(2 + 480 + PHYS[unk[0]][0])  # P1 plays sapling -> moves known_public into hand_maybe_facedown!
    btok = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, 72)
    bf = btok[btok[:, 3] == 2][0, 4:58]
    assert bf[0] == 0.0 and bf[1] >= 0.1 - 1e-6 and bf[4] >= (10.0 * 0.25) / 50.0 - 1e-5
    # 2) Auto-pay all cards (hand_count - 1 == cost) increments paid_cards by cost; Gypaetus dest==1 cave take doesn't pollute clearing_takes
    sa, ua = blank_session(502), set(); add_tree(sa, 0, "Tree Sapling", ua)
    gyp_c, gyp_k, gyp_sd = find_cids("Gypaetus Barbatus", None, 1, ua)[0]; ua.add(gyp_c)  # cost=1, takes 2 from clearing to CAVE (dest==1)
    pay_c = next(c for c, (k, w) in enumerate(PHYS) if not w and c not in ua); ua.add(pay_c)
    cl_c = next(c for c, (k, w) in enumerate(PHYS) if not w and c not in ua); ua.add(cl_c)
    sa._force_write_field("clearing", [cl_c], 1); sa._force_write_field("clearing_count", [], 1)
    put_hand(sa, 0, gyp_c); put_hand(sa, 0, pay_c)  # hand_count=2, cost=1 -> auto-pays pay_c without kPhasePay!
    sa.apply_action(((2 + 160) if gyp_sd == 0 else (2 + 320)) + gyp_k)
    assert sa.get_belief_snapshot()["paid_cards"][0] == 1
    assert sa._read_field("phase", []) == 8 and sa._read_field("pending_take_dest", []) == 1  # kPhaseTakeClearing to cave
    sa.apply_action(2 + PHYS[cl_c][0])  # take clearing card into cave (dest==1)
    bs = sa.get_belief_snapshot()
    assert bs["clearing_takes"][0] == 0 and sum(bs["taken_tags"][:14]) == 0
    # 3) V2 72-dim TokenTransformerPVNet ONNX export & onnxruntime parity (< 1e-4)
    root = Path(__file__).resolve().parents[2]
    meta = eng.game_metadata("forestshuffle")
    cfg = json.loads((root / "games/forestshuffle/config/train.json").read_text())
    net = create_model_from_config(cfg["network"], input_dim=0, policy_dim=meta["action_space"],
                                   num_players=meta["num_players"], token_layout=meta["token_layout"]).eval()
    onnx_p = tmp_path / "fs_v2_pv.onnx"; export_onnx(net, onnx_p, 0)
    ort_sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    x = btok.reshape(1, -1)
    with torch.no_grad():
        pt_p, pt_v = net(torch.from_numpy(x))
    ort_p, ort_v = ort_sess.run(None, {"features": x})
    assert np.max(np.abs(pt_p.numpy() - ort_p)) < 1e-4 and np.max(np.abs(pt_v.numpy() - ort_v)) < 1e-4
