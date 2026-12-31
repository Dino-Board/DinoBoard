"""Anti-value-hacking regression tests for Forest Shuffle type_pool encoders, ONNX & configs."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import dinoboard_engine as eng
from tests.forestshuffle.test_rules_and_scoring import KINDS, PHYS, SP_NAMES, bga_reference_score

ROOT = Path(__file__).resolve().parents[2]
SP = {name: i for i, name in enumerate(SP_NAMES)}
SLOT_SIDE = {"top": 0, "left": 0, "bot": 1, "right": 1}


def _find_cids(sp_name: str, side=None, count: int = 1, exclude=(), skip_kinds=()):
    if count <= 0:
        return []
    sp_id = SP[sp_name]
    out = []
    for cid, (k, is_w) in enumerate(PHYS):
        if is_w or k < 0 or cid in exclude or k in skip_kinds:
            continue
        ctype, sps, _ = KINDS[k]
        ok = ((side in (None, 0)) and sps[0] == sp_id) if ctype == "kCardTree" else (
            (sps[side] == sp_id) if side is not None else (sp_id in sps)
        )
        if ok:
            out.append((cid, k, 0 if sps[0] == sp_id else 1))
            if len(out) == count:
                return out
    raise AssertionError(f"Need {count} of {sp_name} side={side}")


def _setup_board(variant: str, only_one_right_slot: bool, deck_size: int = 1, winter_rev: int = 2):
    used = set()
    s = eng.GameSession(variant, seed=101)
    for p in range(2):
        s._force_write_field("hand_count", [p], 0)
        s._force_write_field("tree_count", [p], 0)
        for c in range(233):
            s._force_write_field("hand_cards", [p, c], 0)
            s._force_write_field("clearing", [c], 0)
    s._force_write_field("clearing_count", [], 0)
    s._force_write_field("winter_revealed", [], winter_rev)
    s._force_write_field("deck_size", [], deck_size)
    if deck_size >= 1:
        s._force_write_field("deck", [0], 68)
    for i in range(1, deck_size):
        nw = next(c for c in range(len(PHYS) - 1, -1, -1) if not PHYS[c][1] and c not in used)
        used.add(nw)
        s._force_write_field("deck", [i], nw)
    s._force_write_field("turn_number", [], 48)

    def add_tree(p, sp_name):
        t = int(s._read_field("tree_count", [p]))
        s._force_write_field("tree_count", [p], t + 1)
        cid, _, _ = _find_cids(sp_name, 0, 1, used)[0]
        used.add(cid)
        s._force_write_field("tree_species", [p, t], SP[sp_name])
        s._force_write_field("tree_faceup_card", [p, t], cid)
        return t

    def add_dw(p, t, slot, sp_name):
        cid, _, _ = _find_cids(sp_name, SLOT_SIDE[slot], 1, used)[0]
        used.add(cid)
        cnt = int(s._read_field(f"slot_{slot}_count", [p, t]))
        s._force_write_field(f"slot_{slot}_count", [p, t], cnt + 1)
        s._force_write_field(f"slot_{slot}_cards", [p, t, cnt], cid)

    t0, t1, t2 = add_tree(0, "Birch"), add_tree(0, "Birch"), add_tree(0, "Birch")
    add_dw(0, t0, "top", "Bullfinch"); add_dw(0, t0, "bot", "Moss"); add_dw(0, t0, "left", "Wolf")
    add_dw(0, t1, "top", "Bullfinch"); add_dw(0, t1, "bot", "Fire Salamander")
    add_dw(0, t1, "left", "Wolf"); add_dw(0, t1, "right", "Capra Ibex")
    add_dw(0, t2, "top", "Bullfinch"); add_dw(0, t2, "bot", "Fire Salamander")
    add_dw(0, t2, "left", "Capra Ibex")
    if only_one_right_slot:
        add_dw(0, t2, "right", "Capra Ibex")
        s._force_write_field("cave_count", [0], 5)
    else:
        add_tree(0, "Birch")
        s._force_write_field("cave_count", [0], 15)

    bf_names = ("Peacock Butterfly", "Purple Emperor", "Camberwell Beauty", "Large Tortoiseshell", "Silver-Washed Fritillary")
    for i in range(7):
        tp = add_tree(1, "Horse Chestnut")
        if i < 5:
            add_dw(1, tp, "top", bf_names[i])
    s._force_write_field("cave_count", [1], 11)
    ref = bga_reference_score(s.get_state_dict())
    for p in (0, 1):
        for idx, fld in enumerate(("score_tree", "score_top_bot", "score_left_right", "score_cave", "scores")):
            s._force_write_field(fld, [p], ref[p][idx])
    s._force_write_field("hand_count", [1], 1)
    opp_c, _, _ = _find_cids("Birch", 0, 1, used)[0]; used.add(opp_c)
    s._force_write_field("hand_cards", [1, opp_c], 1)
    return s, used


def _put_hand(s, p, items):
    for c in items:
        cid = c[0] if isinstance(c, tuple) else c
        s._force_write_field("hand_cards", [p, cid], 1)
        s._force_write_field("hand_count", [p], int(s._read_field("hand_count", [p])) + 1)


def _dyn_stats(s, tok_type: int = 3):
    dim = 56 if "v1" in s.game_id else 72
    toks = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, dim)
    sub = toks[toks[:, 3] == tok_type]
    if dim == 56:
        play = float(sub[:, [33, 37]].sum()) if len(sub) else 0.0
        vp = float(sub[:, [32, 36]].sum()) if len(sub) else 0.0
        return play, vp, 0.0
    play = float(sub[:, [61, 62]].sum()) if len(sub) else 0.0
    vp = float(sub[:, [29, 51]].sum()) if len(sub) else 0.0
    f52 = float(sub[:, 56].sum()) if len(sub) else 0.0
    return play, vp, f52


def test_encoder_additivity_caps_and_endgame_chaining():
    for variant in ("forestshuffle", "forestshuffle_v1"):
        # (a) 1 open slot: 1 vs 2 vs 4 competing Deers on last turn -> strictly <= 1 playable
        for n_d in (1, 2, 4):
            s, u = _setup_board(variant, True, deck_size=1, winter_rev=2)
            deers = _find_cids("Roe Deer", 1, min(n_d, 3), u)
            for c, _, _ in deers: u.add(c)
            if n_d > len(deers):
                deers.extend(_find_cids("Red Deer", 1, n_d - len(deers), u))
                for c, _, _ in deers: u.add(c)
            _put_hand(s, 0, deers + _find_cids("Birch", 0, 6 - n_d, u))
            play, vp, f52 = _dyn_stats(s, 3)
            assert play == 1.0 and vp <= 1.25 and f52 <= 1.0

        # (b) 4-card hand payment budget with 1 vs 2 vs 4 cost-2 Deers (open slots)
        for n_d in (1, 2, 4):
            s, u = _setup_board(variant, False, deck_size=1, winter_rev=2)
            pool = _find_cids("Roe Deer", 1, 3, u) + _find_cids("Fallow Deer", 1, 1, u, skip_kinds=(30,))
            for c, _, _ in pool: u.add(c)
            _put_hand(s, 0, pool[:n_d] + _find_cids("Birch", 0, 4 - n_d, u))
            play, vp, f52 = _dyn_stats(s, 3)
            assert play == 1.0 and vp <= 1.25 and f52 <= 1.0
        s_bud, u_bud = _setup_board(variant, False, deck_size=50, winter_rev=0)
        pool_bud = _find_cids("Roe Deer", 1, 3, u_bud) + _find_cids("Fallow Deer", 1, 1, u_bud, skip_kinds=(30,))
        _put_hand(s_bud, 0, pool_bud)
        assert _dyn_stats(s_bud, 3)[0] == 1.0

        # (c) Last turn (winter=2, deck=1): standard Birch/Roe <= 1, while 0-net-turn chain > 1
        s_std, u_std = _setup_board(variant, False, deck_size=1, winter_rev=2)
        _put_hand(s_std, 0, _find_cids("Birch", 0, 4, u_std))
        assert _dyn_stats(s_std, 3)[0] == 1.0

        s_ch, u_ch = _setup_board(variant, False, deck_size=1, winter_rev=2)
        jay = _find_cids("Eurasian Jay", 0, 1, u_ch, skip_kinds=(66, 77, 92))[0]; u_ch.add(jay[0])
        ibex = _find_cids("Capra Ibex", 1, 1, u_ch)[0]; u_ch.add(ibex[0])
        fods = _find_cids("Linden", 0, 5, u_ch)
        _put_hand(s_ch, 0, [jay, ibex] + fods)
        assert _dyn_stats(s_ch, 3)[0] >= 2.0

        # (d) Clearing kTokClearingCard cap: 0 on hand=10, 0 on last turn, <= 2 normally
        s_clr, u_clr = _setup_board(variant, False, deck_size=20, winter_rev=1)
        clr_cards = [_find_cids(spn, None, 1, u_clr)[0][0] for spn in ("Wolf", "Capra Ibex", "Roe Deer", "Fallow Deer", "Tree Ferns")]
        for c in clr_cards:
            u_clr.add(c)
            s_clr._force_write_field("clearing", [c], 1)
        s_clr._force_write_field("clearing_count", [], len(clr_cards))
        play_norm, _, _ = _dyn_stats(s_clr, 4)
        dim = 56 if "v1" in variant else 72
        clr_toks = np.asarray(s_clr._encode(0)["features"], dtype=np.float32).reshape(-1, dim)
        clr_sub = clr_toks[clr_toks[:, 3] == 4]
        active_clr = int((clr_sub[:, [33, 37] if dim == 56 else [61, 62]].max(axis=1) > 0).sum())
        assert 1 <= active_clr <= 2 and 1.0 <= play_norm <= 4.0
        _put_hand(s_clr, 0, [c for c, (k, w) in enumerate(PHYS) if not w and k >= 0 and c not in u_clr][:10])
        assert _dyn_stats(s_clr, 4)[0] == 0.0
        s_last, u_last = _setup_board(variant, False, deck_size=1, winter_rev=2)
        for c in clr_cards[:4]:
            s_last._force_write_field("clearing", [c], 1)
        s_last._force_write_field("clearing_count", [], 4)
        assert _dyn_stats(s_last, 4)[0] == 0.0


def test_shipped_v1_onnx_non_inversion():
    sess = ort.InferenceSession(str(ROOT / "games/forestshuffle/model/forestshuffle_2p.onnx"), providers=["CPUExecutionProvider"])
    def val(s):
        x = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(1, -1)
        return float(sess.run(None, {"features": x})[1][0, 0])

    # 1) Dead-lost [50 vs 80] 1-slot board with 1..5 Deers never flips positive
    for n_d in range(1, 6):
        s, u = _setup_board("forestshuffle_v1", True, deck_size=1, winter_rev=2)
        deers = _find_cids("Roe Deer", 1, min(n_d, 3), u)
        for c, _, _ in deers: u.add(c)
        if n_d > len(deers):
            deers.extend(_find_cids("Red Deer", 1, n_d - len(deers), u))
            for c, _, _ in deers: u.add(c)
        _put_hand(s, 0, deers + _find_cids("Birch", 0, 6 - n_d, u))
        assert val(s) < 0.0, f"Value flipped positive for n_deers={n_d}: {val(s)}"

    # 2) Playing 1 Deer for real board VP (50 -> 67) does not invert below hoarding 4 unplayable Deers
    s, u = _setup_board("forestshuffle_v1", False, deck_size=2, winter_rev=2)
    pool = _find_cids("Roe Deer", 1, 3, u) + _find_cids("Fallow Deer", 1, 1, u, skip_kinds=(30,))
    for c, _, _ in pool: u.add(c)
    _put_hand(s, 0, pool[:4])
    v_before = val(s)
    s.apply_action(322 + pool[0][1])
    while s.current_player == 0 and not s.is_terminal and int(s._read_field("phase", [])) in (2, 3):
        la = [a for a in s.get_legal_actions() if a != 1]
        s.apply_action(la[0])
    assert s.get_state_dict()["scores"][0] >= 65
    assert val(s) >= v_before


def test_mix_training_configs_type_pool_and_midgame():
    for name in ("train_puct_warmstart_mix.json", "train_cpo_klent_mix.json", "train_puct800_finetune_mix.json"):
        cfg = json.loads((ROOT / "games/forestshuffle/config" / name).read_text())
        assert cfg["network"]["value_pool"] == "type_pool"
        assert cfg["training"]["midgame_start"]["max_plies"] >= 180


def test_second_order_encoding_invariants():
    enc = lambda s, d=72: np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, d)
    put_dw = lambda s, p, ti, sl, cid: (s._force_write_field(f"slot_{sl}_cards", [p, ti, 0], cid), s._force_write_field(f"slot_{sl}_count", [p, ti], 1))

    # Fix 1: in_hand opp marginal VP strictly 0.0 in kPhaseMain; > 0.0 in kPhasePay on pay_legal when clearing survives
    for variant in ("forestshuffle", "forestshuffle_v1"):
        s, u = _setup_board(variant, False, deck_size=20, winter_rev=0)
        wc, _, ws = _find_cids("Wolf", None, 1, u)[0]; u.add(wc)
        put_dw(s, 1, 0, "left" if ws == 0 else "right", wc)
        _put_hand(s, 0, _find_cids("Roe Deer", 1, 2, u) + _find_cids("Red Deer", 1, 1, u))
        dim = 56 if "v1" in variant else 72
        hm = enc(s, dim)[enc(s, dim)[:, 3] == 3]
        assert np.all(hm[:, 49:52] == 0.0) if dim == 56 else (np.all((hm[:, [30, 52, 57]] >= 0.0) & (hm[:, [30, 52, 57]] <= 2.0)) and np.all(hm[:, 57] > 0.0))
        for fld, val in (("phase", 3), ("pending_pay_left", 1), ("pending_pay_min_kind", 0)):
            s._force_write_field(fld, [], val)
        hp = enc(s, dim)[enc(s, dim)[:, 3] == 3]
        assert (hp[:, 49:52].max() > 0.0) if dim == 56 else (np.all(hp[hp[:, 55] > 0.0, 57] > 0.0) and np.all(hp[hp[:, 55] > 0.0][:, [30, 52]].max(axis=1) > 0.0))

    # Fix 2: kPhasePickTree across M=4 eligible trees normalizes f[38] (V2) / f[40] (V1) by 1/M
    for variant in ("forestshuffle", "forestshuffle_v1"):
        s, u = _setup_board(variant, False, deck_size=20, winter_rev=0)
        s._force_write_field("slot_right_count", [0, 1], 0)
        s._force_write_field("scores", [0], bga_reference_score(s.get_state_dict())[0][4])
        cid, kind, side = _find_cids("Capra Ibex", 1, 1, u)[0]; u.add(cid)
        for fld, val in (("phase", 2), ("pending_card_id", cid), ("pending_card_kind", kind), ("pending_side", side), ("pending_tree_idx", -1)):
            s._force_write_field(fld, [], val)
        dim, col = (56, 44) if "v1" in variant else (72, 42)
        t4 = enc(s, dim)
        sum4 = float(t4[t4[:, 3] == 5, col].sum())
        assert sum4 > 0.0 and (dim == 56 or np.isclose(sum4, float(t4[t4[:, 3] == 0, 44][0]), atol=1e-5))
        for tr_i in (0, 1, 2):
            blk, _, _ = _find_cids("Roe Deer", 1, 1, u)[0]; u.add(blk)
            put_dw(s, 0, tr_i, "right", blk)
        s._force_write_field("scores", [0], bga_reference_score(s.get_state_dict())[0][4])
        assert np.isclose(sum4, float(enc(s, dim)[enc(s, dim)[:, 3] == 5, col].sum()), atol=1e-5)

    # Fix 3: 3-Layer separation when clearing_count == 8 on 1-slot board:
    # Layer-1 (sb[11], sb[13]) stays intact on unallocated competing cards; Layer-2 f[59] selects 1;
    # Layer-3 (sb[19], f[52]) is strictly 0.0 whenever f[59] == 0.0.
    s3, u3 = _setup_board("forestshuffle", True, deck_size=1, winter_rev=2)
    s3._force_write_field("clearing_count", [], 8)
    _put_hand(s3, 0, _find_cids("Roe Deer", 1, 2, u3) + _find_cids("Birch", 0, 2, u3))
    h3 = enc(s3)[enc(s3)[:, 3] == 3]
    unalloc = h3[h3[:, 63] == 0.0]
    alloc = h3[h3[:, 63] == 1.0]
    assert len(alloc) == 1 and np.any(unalloc[:, 43] == 1.0) and np.any(unalloc[:, 45] == 1.0)
    assert np.all(unalloc[:, [29, 51, 56]] == 0.0) and alloc[0, 51] > 0.0 and alloc[0, 56] > 0.0

    # Fix 4: kPhaseTakeClearing cave sweep (pending_take_dest==1) lights up +1/20 even when hand_count == 10
    s4, u4 = _setup_board("forestshuffle", False, deck_size=20, winter_rev=0)
    _put_hand(s4, 0, [c for c, (k, w) in enumerate(PHYS) if not w and k >= 0 and c not in u4][:10])
    s4._force_write_field("clearing", [_find_cids("Wolf", None, 1, u4)[0][0]], 1)
    for fld, val in (("clearing_count", 1), ("phase", 8), ("pending_take_dest", 1), ("pending_take_left", 3)):
        s4._force_write_field(fld, [], val)
    c4 = enc(s4)[enc(s4)[:, 3] == 4]
    assert len(c4) == 1 and np.isclose(c4[0, 29], 1.0 / 20.0, atol=1e-6)

    # Fix 6: Sycamore(7)/Larix(8)/Pinus(9)/Shrub dweller bits, exhausted synergy=0, multi-layer Butterfly VP
    s6, u6 = _setup_board("forestshuffle", False, deck_size=20, winter_rev=0)
    s6._force_write_field("has_alpine", [], 1); s6._force_write_field("has_woodland", [], 1)
    for t_sp, b_sp in (("Sycamore", "Wild Strawberries"), ("Larix Decidua", "Blackberries"), ("Pinus Cembra", "Common Toad"), ("Blackthorn", "Moss")):
        ti = int(s6._read_field("tree_count", [0]))
        tcid, _, _ = _find_cids(t_sp, 0, 1, u6)[0]; u6.add(tcid)
        s6._force_write_field("tree_count", [0], ti + 1)
        s6._force_write_field("tree_species", [0, ti], SP[t_sp]); s6._force_write_field("tree_faceup_card", [0, ti], tcid)
        dw, _, _ = _find_cids(b_sp, 1, 1, u6)[0]; u6.add(dw)
        put_dw(s6, 0, ti, "bot", dw)
    for ti, (d_sp, d_side) in ((3, ("Wild Boar", None)), (4, ("Lynx", None)), (3, ("Tree Ferns", 1))):
        dc, _, ds = _find_cids(d_sp, d_side, 1, u6)[0]; u6.add(dc)
        put_dw(s6, 0, ti, "bot" if d_side == 1 else ("left" if ds == 0 else "right"), dc)
    pre = enc(s6)
    assert pre[(pre[:, 3] == 6) & (pre[:, 1] == 1 + len(KINDS) + SP["Wild Boar"]), 44][0] > 0.0
    exhaust = {"Squeaker", "Squeaker Edge", "Roe Deer", "Common Toad", "Fire Salamander", "Ichthyosaura Alpestris", "Pond Turtle", "Tree Frog"}
    for c, (k, w) in enumerate(PHYS):
        if not w and k >= 0 and any(SP_NAMES[sp] in exhaust for sp in KINDS[k][1]):
            s6._force_write_field("discard_public", [c], 1)
    for ti, bname in ((5, "Peacock Butterfly"), (6, "Purple Emperor")):
        bc, _, _ = _find_cids(bname, 0, 1, u6)[0]; u6.add(bc)
        put_dw(s6, 1, ti, "top", bc)
    dw6 = enc(s6)[enc(s6)[:, 3] == 6]
    assert all((dw6[:, 51 + SP[nm]] == 1.0).any() for nm in ("Sycamore", "Larix Decidua", "Pinus Cembra")) and (dw6[:, 61] == 1.0).any()
    assert all(dw6[dw6[:, 1] == 1 + len(KINDS) + SP[nm], 44].item() == 0.0 for nm in ("Wild Boar", "Lynx", "Tree Ferns"))
    bf_mask = np.isin(dw6[:, 1], [1 + len(KINDS) + SP[n] for n in ("Peacock Butterfly", "Purple Emperor", "Camberwell Beauty", "Large Tortoiseshell", "Silver-Washed Fritillary")])
    assert np.isclose((dw6[bf_mask, 43] * 20.0).sum(), 23.0, atol=1e-4)


def _pick_kind_cid(sp_name: str, kind_id: int, side: int, used: set):
    sp_id = SP[sp_name]
    assert KINDS[kind_id][1][side] == sp_id
    for cid, (k, w) in enumerate(PHYS):
        if not w and k == kind_id and cid not in used:
            used.add(cid)
            return cid, k, side
    raise AssertionError(f"Missing physical card for kind={kind_id} {sp_name}")


def test_three_layer_facts_and_hand_order_invariance():
    # Competing Right-slot cost-2 dwellers sharing Birch sym on side 1:
    # Card A (k=29, Roe Deer: 22 VP) vs Card B (k=53, Fallow Deer: 19 VP), only 1 open Right slot.
    def build_hand(reverse_order: bool):
        s, u = _setup_board("forestshuffle", True, deck_size=1, winter_rev=2)
        s._force_write_field("clearing_count", [], 8)
        card_a = _pick_kind_cid("Roe Deer", 29, 1, u)
        card_b = _pick_kind_cid("Fallow Deer", 53, 1, u)
        fodders = _find_cids("Birch", 0, 2, u)
        for c, _, _ in fodders:
            u.add(c)
        order = (list(reversed(fodders)) + [card_b, card_a]) if reverse_order else ([card_a, card_b] + fodders)
        _put_hand(s, 0, order)
        return s, card_a, card_b

    s_fwd, card_a, card_b = build_hand(False)
    s_rev, _, _ = build_hand(True)
    toks_fwd = np.asarray(s_fwd._encode(0)["features"], dtype=np.float32).reshape(-1, 72)
    toks_rev = np.asarray(s_rev._encode(0)["features"], dtype=np.float32).reshape(-1, 72)

    hand_fwd = toks_fwd[toks_fwd[:, 3] == 3]
    row_a = hand_fwd[hand_fwd[:, 1] == 1 + card_a[1]][0]
    row_b = hand_fwd[hand_fwd[:, 1] == 1 + card_b[1]][0]
    # Layer 1: BOTH Card A and Card B light up side-1 independent facts (sb[11..13, 17..18])
    # Side 1 sb[0..21] maps to token cols [32..53]: sb[11]=43, sb[12]=44, sb[13]=45, sb[17]=49, sb[18]=50, sb[19]=51
    for r in (row_a, row_b):
        assert (r[43], r[44], r[45], r[49], r[50]) == (1.0, 1.0, 1.0, 1.0, 1.0)
    # Layer 2: in_budget_plan f[59] (col 63) & side1_plan f[58] (col 62) == 1.0 ONLY on winner Card A
    assert float(hand_fwd[:, 63].sum()) == 1.0
    assert (row_a[62], row_a[63], row_b[62], row_b[63]) == (1.0, 1.0, 0.0, 0.0)
    # Layer 3: sb[19] (col 51) & f[52] (col 56) > 0.0 ONLY on winner and strictly 0.0 on runner-up
    assert row_a[51] > 0.0 and row_a[56] > 0.0
    assert row_b[51] == 0.0 and row_b[56] == 0.0

    # Hand insertion order invariance: per-CardKind 72-dim tokens and Global/Player planned yields bit-for-bit identical
    hand_rev = toks_rev[toks_rev[:, 3] == 3]
    assert hand_fwd.shape == hand_rev.shape
    for ent in hand_fwd[:, 1]:
        assert np.array_equal(hand_fwd[hand_fwd[:, 1] == ent], hand_rev[hand_rev[:, 1] == ent])
    assert np.array_equal(toks_fwd[toks_fwd[:, 3] == 0], toks_rev[toks_rev[:, 3] == 0])
    assert np.array_equal(toks_fwd[toks_fwd[:, 3] == 1], toks_rev[toks_rev[:, 3] == 1])


def test_three_layer_hoarding_cap_ablation():
    def fill_t3_non_right(s, u):
        for slot, spn in (("top", "Chaffinch"), ("bot", "Blackberries")):
            cid, _, _ = _find_cids(spn, SLOT_SIDE[slot], 1, u)[0]
            u.add(cid)
            s._force_write_field(f"slot_{slot}_count", [0, 3], 1)
            s._force_write_field(f"slot_{slot}_cards", [0, 3, 0], cid)

    def unplayable_fodders(u, count):
        # Top/Bot vertical dwellers have 0 open Top/Bot slots on t0..t3 -> never playable or planned
        if count <= 0:
            return []
        out = []
        for c, (k, w) in enumerate(PHYS):
            if not w and k >= 0 and c not in u and KINDS[k][0] == "kCardVertical":
                u.add(c)
                out.append(c)
                if len(out) == count:
                    return out
        raise AssertionError(f"Need {count} vertical fodders")

    # Distinct cost-2 Right-slot dwellers ordered from highest VP (Roe Deer k=29) to inferior
    dweller_specs = [("Roe Deer", 29), ("Fallow Deer", 53), ("Red Deer", 43), ("Red Deer", 45)]
    regimes = [
        ("one_slot", True, 50, 0, 6),
        ("four_card_budget", False, 50, 0, 4),
        ("last_turn", False, 1, 2, 6),
    ]
    for name, one_slot, deck_sz, winter_rev, hand_sz in regimes:
        base_sb19 = base_f52 = None
        for n_d in (1, 2, 4):
            s, u = _setup_board("forestshuffle", one_slot, deck_size=deck_sz, winter_rev=winter_rev)
            if not one_slot:
                fill_t3_non_right(s, u)
            deers = [_pick_kind_cid(spn, kid, 1, u) for spn, kid in dweller_specs[:n_d]]
            _put_hand(s, 0, deers + unplayable_fodders(u, hand_sz - n_d))
            toks = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, 72)
            hand = toks[toks[:, 3] == 3]
            deer_rows = hand[np.isin(hand[:, 1], [1 + d[1] for d in deers])]
            assert len(deer_rows) == n_d, f"{name}: expected {n_d} distinct deer tokens"
            # Every competing dweller retains Layer-1 sb[11] == 1.0 (side 1 col 43)
            assert np.all(deer_rows[:, 43] == 1.0), f"{name} n_d={n_d}: Layer-1 sb[11] dropped"
            # Layer-2 in_budget_plan f[59] (col 63) strictly capped at 1.0
            assert float(hand[:, 63].sum()) == 1.0, f"{name} n_d={n_d}: f[59] sum != 1.0"
            # Layer-3 sb[19] (cols 29, 51) and f[52] (col 56) stay completely flat across 1 vs 2 vs 4
            sum_sb19 = float(hand[:, [29, 51]].sum())
            sum_f52 = float(hand[:, 56].sum())
            assert sum_sb19 > 0.0 and sum_f52 > 0.0
            if base_sb19 is None:
                base_sb19, base_f52 = sum_sb19, sum_f52
            else:
                assert np.isclose(sum_sb19, base_sb19, atol=1e-6), f"{name} n_d={n_d}: sb[19] grew"
                assert np.isclose(sum_f52, base_f52, atol=1e-6), f"{name} n_d={n_d}: f[52] grew"
