"""3-Layer type_pool encoder guard: fact fidelity, permutation invariance & budget cap ablation."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
import dinoboard_engine as eng
from training.model import create_model_from_config, padded_token_count

ROOT = Path(__file__).resolve().parents[2]
NUM_CARDS, NUM_TAGS = 215, 12
PHASE_SETUP_PRELUDE, PHASE_BUY_CARDS, PHASE_MAIN = 2, 5, 6
PHASE_LAST_FOREST, PHASE_GAME_OVER = 16, 17
ACT_PAY_CONFIRM_MC, ACT_HEX_BASE, ACT_PLAY_BASE = 18, 73, 405

# Token header [0..6] (H=7), feature-local [0..115] -> [7..122], RelationBias [123..127]
H = 7
REL_KEY, REL_LINKS = 123, slice(124, 128)
GF_VP_DIFF = H + 72  # 79

# kTokCard / kTokPrelude (type == 3, cf::*)
CF_HAND, CF_PEEK = H + 0, H + 1
CF_AFFORD, CF_PLAY, CF_REQ_OK, CF_ACTIVE = H + 10, H + 11, H + 25, H + 30
CF_OXY, CF_OCEAN, CF_CITY = H + 53, H + 54, H + 57
CF_STAT_VP, CF_TAB_DYN_VP = H + 68, H + 69
CF_HAS_PLACE, CF_TARGET_OK, CF_SYNERGY = H + 77, H + 78, slice(H + 79, H + 83)
CF_IN_PLAN = H + 83
CF_PLAN_IMM_VP, CF_PLAN_END_VP, CF_PLAN_NPV, CF_PLAN_EV = H + 84, H + 85, H + 86, H + 87
CF_PLAN_SLICE = slice(H + 84, H + 88)

# kTokOppSuspectCard (type == 4, sf::*)
SF_OPP_PLAY, SF_STAT_VP, SF_NPV = H + 5, H + 41, H + 42

# kTokMilestoneAward (type == 6, mf::*)
MF_MS, MF_AW, MF_OPEN = H + 0, H + 1, H + 27
MF_CLAIM_FACT, MF_FUNDED_AW_DIFF = H + 35, H + 39
MF_IN_PLAN, MF_PLAN_VP, MF_PLAN_NET_VP = H + 40, H + 41, H + 42

# kTokHexCell (type == 7, hf::*)
HF_CAN_OCEAN, HF_CAN_GREEN, HF_CAN_CITY, HF_RESERVED = H + 46, H + 47, H + 48, H + 49

# kTokPlayer (type == 2, pf::*)
PF_IS_ME, PF_POT_GREEN, PF_UNFUNDED_AW = H + 0, H + 71, H + 74
PF_HSUM = slice(H + 75, H + 79)  # [planned_cnt, unplanned_cnt, planned_ev, planned_vp]
PF_PLAN_CNT, PF_UNPLAN_CNT, PF_PLAN_EV, PF_PLAN_VP = H + 75, H + 76, H + 77, H + 78
PF_PLAY_FACT_CNT, PF_AFFORD_FACT_CNT = H + 94, H + 95


def _enc(gs: eng.GameSession, p: int = 0, *, use_tracker: bool = False) -> np.ndarray:
    if use_tracker:
        try:
            raw = gs._encode(p, use_tracker=True)
        except TypeError:
            raw = gs._encode(p)
    else:
        raw = gs._encode(p)
    return np.asarray(raw["features"], dtype=np.float32).reshape(-1, 128)


def _sums(toks: np.ndarray, loc_col: int = CF_HAND) -> dict[str, float]:
    sub = toks[(toks[:, 3] == 3) & (toks[:, loc_col] > 0.5)]
    me = toks[(toks[:, 3] == 2) & (toks[:, PF_IS_ME] > 0.5)][0]
    return {
        "afford_fact": float(sub[:, CF_AFFORD].sum()),
        "play_fact": float(sub[:, CF_PLAY].sum()),
        "in_plan": float(sub[:, CF_IN_PLAN].sum()),
        "plan_imm_vp": float(sub[:, CF_PLAN_IMM_VP].sum()),
        "plan_end_vp": float(sub[:, CF_PLAN_END_VP].sum()),
        "plan_npv": float(sub[:, CF_PLAN_NPV].sum()),
        "plan_ev": float(sub[:, CF_PLAN_EV].sum()),
        "plan_abs": float(np.abs(sub[:, CF_PLAN_SLICE]).sum()),
        "active_fact": float(sub[:, CF_ACTIVE].sum()),
        "oxy_fact": float(sub[:, CF_OXY].sum()),
        "ocean_fact": float(sub[:, CF_OCEAN].sum()),
        "city_fact": float(sub[:, CF_CITY].sum()),
        "pf_plan_cnt": float(me[PF_PLAN_CNT]),
        "pf_plan_ev": float(me[PF_PLAN_EV]),
        "pf_plan_vp": float(me[PF_PLAN_VP]),
        "pf_play_cnt": float(me[PF_PLAY_FACT_CNT]),
    }


def _set_hand(gs: eng.GameSession, p: int, cards: list[int]) -> None:
    for c in range(NUM_CARDS):
        gs._force_write_field("hand", [p, c], 0)
    for c in cards:
        gs._force_write_field("hand", [p, c], 1)
    gs._force_write_field("hand_count", [p], len(cards))


def _seal_ma(gs: eng.GameSession) -> None:
    for i in range(3):
        gs._force_write_field("milestone_owner", [i], 1)
        gs._force_write_field("award_funded_by", [i], 1)
    gs._force_write_field("milestones_claimed_count", [], 3)
    gs._force_write_field("awards_funded_count", [], 3)


def _base_main(
    seed: int = 101, *, temp: int = 8, oxy: int = 13, oceans: int = 9, mc: int = 22, map_id: int = 0
) -> eng.GameSession:
    gs = eng.GameSession("terraformingmars", seed=seed, model_path="", use_filter=False)
    for f, v in [
        ("map_id", map_id), ("phase", PHASE_MAIN), ("current_player", 0), ("first_player", 0),
        ("action_step", 0), ("game_over", 0), ("gen", 9), ("temp", temp), ("oxy", oxy),
        ("oceans", oceans), ("free_card_play_flag", 0),
    ]:
        gs._force_write_field(f, [], v)
    for p in (0, 1):
        for f, v in [
            ("corp_of", 0), ("setup_done", 1), ("passed", 0),
            ("tr", 22 if p == 0 else 40), ("indentured_discount", 0), ("req_leeway_next", 0),
        ]:
            gs._force_write_field(f, [p], v)
        for r in range(6):
            gs._force_write_field("res", [p, r], mc if (p == 0 and r == 0) else 0)
            gs._force_write_field("prod", [p, r], 4 if (p == 0 and r == 4) else 0)
        for t in range(NUM_TAGS):
            gs._force_write_field("tags", [p, t], 0)
    for c in range(NUM_CARDS):
        gs._force_write_field("played_by", [c], -1)
    _set_hand(gs, 0, [])
    _set_hand(gs, 1, [])
    return gs


def _assert_hoard_cap(mk_fn, cards4: list[int], *, exact_1x: bool = True) -> None:
    stats = {k: _sums(_enc(mk_fn(cards4[:k]))) for k in (1, 2, 4)}
    for k in (1, 2, 4):
        assert stats[k]["play_fact"] == float(k) and stats[k]["afford_fact"] == float(k)
        assert abs(stats[k]["pf_play_cnt"] - 0.1 * k) < 1e-6
        assert stats[k]["in_plan"] <= 1.0 + 1e-6
    for key in ("in_plan", "plan_imm_vp", "plan_end_vp", "plan_npv", "plan_ev", "pf_plan_cnt", "pf_plan_ev", "pf_plan_vp"):
        if exact_1x:
            assert abs(stats[2][key] - stats[1][key]) < 1e-6 and abs(stats[4][key] - stats[1][key]) < 1e-6
        else:
            assert stats[2][key] <= stats[1][key] + 1e-6 and stats[4][key] <= stats[1][key] + 1e-6


def test_a1_per_card_independent_facts_unique_hex_and_scarce_mc() -> None:
    # (1) Unique remaining Mars land hex (hex 0 empty, 1..60 occupied) + Tharsis corp synergy
    gs_hex = _base_main(seed=201, temp=4, oxy=6, oceans=6, mc=80)
    gs_hex._force_write_field("corp_of", [0], 10)  # Tharsis Republic (+city synergy & rebate)
    _seal_ma(gs_hex)
    for h in range(1, 61):
        gs_hex._force_write_field("hex_tile", [h], 2)
        gs_hex._force_write_field("hex_owner", [h], 1)
    gs_hex._force_write_field("hex_tile", [0], 0)
    gs_hex._force_write_field("hex_owner", [0], -1)
    _set_hand(gs_hex, 0, [28, 15])  # Cupola City (16 MC) vs Domed Crater (24 MC)
    tok = _enc(gs_hex)
    cards = {int(r[1]) - 1: r for r in tok[(tok[:, 3] == 3) & (tok[:, CF_HAND] > 0.5)]}
    assert set(cards) == {15, 28}
    for cid, r in cards.items():
        for col in (CF_AFFORD, CF_PLAY, CF_REQ_OK, CF_HAS_PLACE, CF_TARGET_OK, CF_CITY):
            assert r[col] == 1.0, f"Card {cid} col {col} zeroed!"
        assert float(r[CF_SYNERGY].sum()) > 1.0 and float(r[REL_LINKS].sum()) > 0.0
    assert cards[28][CF_IN_PLAN] == 1.0 and cards[15][CF_IN_PLAN] == 0.0
    assert float(cards[28][CF_PLAN_SLICE].sum()) > 0.0 and float(np.abs(cards[15][CF_PLAN_SLICE]).sum()) == 0.0
    hexes = tok[tok[:, 3] == 7]
    assert hexes[0, HF_CAN_CITY] == 1.0 and hexes[0, HF_RESERVED] == 1.0 and float(hexes[:, HF_RESERVED].sum()) == 1.0

    # (2) Scarce M€ budget (20 M€: enough for either 164 or 52 alone, not both) + universal discount synergy
    gs_mc = _base_main(seed=202, temp=8, oxy=13, oceans=9, mc=20)
    gs_mc._force_write_field("played_by", [69], 0)  # Earth Catapult (-2 MC on all cards -> synergy_fact[0] > 0)
    gs_mc._force_write_field("tags", [0, 2], 4)
    gs_mc._force_write_field("tags", [0, 5], 2)
    _seal_ma(gs_mc)
    _set_hand(gs_mc, 0, [164, 52])
    tok_mc = _enc(gs_mc)
    cmc = {int(r[1]) - 1: r for r in tok_mc[(tok_mc[:, 3] == 3) & (tok_mc[:, CF_HAND] > 0.5)]}
    for cid, r in cmc.items():
        for col in (CF_AFFORD, CF_PLAY, CF_REQ_OK, CF_HAS_PLACE, CF_TARGET_OK):
            assert r[col] == 1.0
        assert float(r[CF_SYNERGY].sum()) > 0.0 and float(r[REL_LINKS].sum()) > 0.0
    assert cmc[164][CF_IN_PLAN] == 1.0 and cmc[52][CF_IN_PLAN] == 0.0
    assert float(cmc[164][CF_PLAN_SLICE].sum()) > 0.0 and float(np.abs(cmc[52][CF_PLAN_SLICE]).sum()) == 0.0


def test_a2_hand_and_slot_order_permutation_invariance() -> None:
    # 2-card swap & 4-card permutations (including 4 equal-cost 18-MC automated cards [16, 31, 52, 101])
    perms_2 = ([28, 15], [15, 28])
    perms_4 = ([16, 31, 52, 101], [101, 52, 31, 16], [52, 16, 101, 31], [31, 101, 16, 52])
    for group in (perms_2, perms_4):
        ref_cards, ref_me, ref_all = None, None, None
        for order in group:
            # Test both hand presence and physical C++ slot-indexed draft_kept[0, 0..3] under scarce budget
            gs_h = _base_main(seed=203, temp=4, oxy=8, oceans=6, mc=20)
            _seal_ma(gs_h)
            _set_hand(gs_h, 0, list(order))
            th = _enc(gs_h)

            gs_d = _base_main(seed=204, temp=4, oxy=8, oceans=6, mc=21)
            gs_d._force_write_field("phase", [], PHASE_BUY_CARDS)
            _seal_ma(gs_d)
            for i in range(4):
                gs_d._force_write_field("draft_kept", [0, i], order[i] if i < len(order) else -1)
            td = _enc(gs_d)

            by_id = {
                (m, int(r[1])): r
                for m, t, col in (("h", th, CF_HAND), ("d", td, CF_PEEK))
                for r in t[(t[:, 3] == 3) & (t[:, col] > 0.5)]
            }
            me_pair = (
                th[(th[:, 3] == 2) & (th[:, PF_IS_ME] > 0.5)][0],
                td[(td[:, 3] == 2) & (td[:, PF_IS_ME] > 0.5)][0],
            )
            if ref_cards is None:
                ref_cards, ref_me, ref_all = by_id, me_pair, (th, td)
            else:
                for k, row in by_id.items():
                    assert np.array_equal(row, ref_cards[k]), f"Permutation drift on card {k} for {order}"
                assert np.array_equal(me_pair[0], ref_me[0]) and np.array_equal(me_pair[1], ref_me[1])
                assert np.array_equal(th, ref_all[0]) and np.array_equal(td, ref_all[1])


def test_a3_milestone_and_award_contention_fact_fidelity() -> None:
    gs = _base_main(seed=205, mc=10, map_id=0)
    gs._force_write_field("tr", [0], 36)  # Milestone 0 Terraformer (>=35)
    for h in (0, 2, 4):  # Milestone 1 Mayor (>=3 cities)
        gs._force_write_field("hex_tile", [h], 3)
        gs._force_write_field("hex_owner", [h], 0)
    for m in (2, 4):
        gs._force_write_field("milestone_owner", [m], 1)
    gs._force_write_field("milestones_claimed_count", [], 2)  # Only 1 of 3 slots left + only 10 MC!
    for a in range(3):
        gs._force_write_field("award_funded_by", [a], 1)
    gs._force_write_field("awards_funded_count", [], 3)
    tok = _enc(gs)
    ms = tok[(tok[:, 3] == 6) & (tok[:, MF_MS] > 0.5)]
    assert ms[0, MF_CLAIM_FACT] == 1.0 and ms[1, MF_CLAIM_FACT] == 1.0
    assert ms[0, REL_KEY] > 0.0 and ms[1, REL_KEY] > 0.0
    assert float(ms[:, MF_IN_PLAN].sum()) == 1.0
    assert float(ms[:, MF_PLAN_VP].sum()) == 1.0 and float(ms[:, MF_PLAN_NET_VP].sum()) == 1.0
    assert float(ms[ms[:, MF_IN_PLAN] < 0.5, MF_PLAN_VP].sum()) == 0.0


def test_b1_scarce_mc_and_unique_hex_hoarding_ablation() -> None:
    # (1) Scarce M€ budget (22 M€): 1 -> 2 -> 4 competing cards [164, 80, 52, 144]
    def mk_mc(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=301, temp=8, oxy=13, oceans=9, mc=22)
        gs._force_write_field("tags", [0, 2], 4)
        gs._force_write_field("tags", [0, 5], 2)
        _seal_ma(gs)
        _set_hand(gs, 0, cards)
        return gs

    _assert_hoard_cap(mk_mc, [164, 80, 52, 144])

    # (2) Unique remaining empty Mars land hex (only hex 0 empty): 1 -> 2 -> 4 city cards [28, 7, 15, 181]
    def mk_hex(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=302, temp=4, oxy=6, oceans=6, mc=80)
        _seal_ma(gs)
        for h in range(1, 61):
            gs._force_write_field("hex_tile", [h], 2)
            gs._force_write_field("hex_owner", [h], 1)
        _set_hand(gs, 0, cards)
        return gs

    _assert_hoard_cap(mk_hex, [28, 7, 15, 181])


def test_b2_endgame_trem_countdown_and_zero_action_budget() -> None:
    # T_rem == 0 final-action budget (temp=8, oxy=14, oceans=9, mc=22): prod_npv == 0 & 1x cap across 1->2->4
    def mk_trem0(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=303, temp=8, oxy=14, oceans=9, mc=22)
        gs._force_write_field("tags", [0, 2], 4)
        gs._force_write_field("tags", [0, 5], 2)
        _seal_ma(gs)
        _set_hand(gs, 0, cards)
        return gs

    _assert_hoard_cap(mk_trem0, [164, 80, 52, 144])
    assert _sums(_enc(mk_trem0([164, 80, 52, 144])))["plan_npv"] == 0.0

    # Zero-action closed endgame phases: all planned yields and playable_now_fact strictly 0 across 1->2->4
    for phase, passed in ((PHASE_LAST_FOREST, 0), (PHASE_MAIN, 1), (PHASE_GAME_OVER, 0)):
        for k in (1, 2, 4):
            gs = _base_main(seed=304, temp=8, oxy=14, oceans=9, mc=100)
            gs._force_write_field("tags", [0, 2], 4)
            gs._force_write_field("tags", [0, 5], 2)
            gs._force_write_field("res", [0, 3], 12)
            gs._force_write_field("phase", [], phase)
            gs._force_write_field("passed", [0], passed)
            _set_hand(gs, 0, [164, 80, 52, 144][:k])
            tok = _enc(gs)
            cs = _sums(tok)
            assert cs["plan_abs"] == 0.0 and cs["in_plan"] == 0.0 and cs["play_fact"] == 0.0
            me = tok[(tok[:, 3] == 2) & (tok[:, PF_IS_ME] > 0.5)][0]
            assert float(np.abs(me[PF_HSUM][[0, 2, 3]]).sum()) == 0.0
            if phase == PHASE_GAME_OVER:
                assert me[PF_POT_GREEN] == 0.0


def test_b3_scarce_global_param_cap_ablation() -> None:
    # Only 1 ocean step remaining (oceans=8) + 15 MC across 1->2->4 pure +1 ocean cards [190, 126, 21, 160]
    def mk_ocean_15(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=305, temp=8, oxy=14, oceans=8, mc=15)
        _seal_ma(gs)
        _set_hand(gs, 0, cards)
        return gs

    _assert_hoard_cap(mk_ocean_15, [190, 126, 21, 160])

    # Even with unlimited 100 MC, planned_immediate_vp caps strictly at 1 ocean (0.2) and 1 O2 step
    for k in (1, 2, 4):
        gs_oc = _base_main(seed=306, temp=8, oxy=14, oceans=8, mc=100)
        _seal_ma(gs_oc)
        _set_hand(gs_oc, 0, [190, 126, 21, 160][:k])
        s_oc = _sums(_enc(gs_oc))
        assert s_oc["play_fact"] == float(k) and abs(s_oc["ocean_fact"] - k / 3.0) < 1e-5
        assert abs(s_oc["plan_imm_vp"] - 0.2) < 1e-6 and abs(s_oc["pf_plan_vp"] - 0.05) < 1e-6


def test_b4_ma_3slot_cap_onetime_preludes_and_hellas_6mc_fee() -> None:
    # One-time P11 (-25 MC next card, mc=0), P10 (ignore global req next card), Indentured (+8 disc, mc=12)
    def mk_p11(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=307, temp=4, oxy=8, oceans=6, mc=0)
        gs._force_write_field("free_card_play_flag", [], 2)
        gs._force_write_field("tags", [0, 2], 2)
        _seal_ma(gs)
        _set_hand(gs, 0, cards)
        return gs

    def mk_p10(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=308, temp=-24, oxy=0, oceans=0, mc=100)
        gs._force_write_field("free_card_play_flag", [], 1)
        _seal_ma(gs)
        _set_hand(gs, 0, cards)
        return gs

    def mk_ind(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=309, temp=4, oxy=8, oceans=6, mc=12)
        gs._force_write_field("indentured_discount", [0], 8)
        gs._force_write_field("tags", [0, 2], 2)
        _seal_ma(gs)
        _set_hand(gs, 0, cards)
        return gs

    def mk_hellas(cards: list[int]) -> eng.GameSession:
        gs = _base_main(seed=310, temp=0, oxy=4, oceans=4, mc=32, map_id=2)
        _seal_ma(gs)
        for h in range(61):
            if h != 58:
                gs._force_write_field("hex_tile", [h], 2)
                gs._force_write_field("hex_owner", [h], 1)
        _set_hand(gs, 0, cards)
        return gs

    _assert_hoard_cap(mk_p11, [141, 80, 52, 139])
    _assert_hoard_cap(mk_p10, [137, 113, 167, 58])
    _assert_hoard_cap(mk_ind, [141, 80, 52, 139])
    _assert_hoard_cap(mk_hellas, [28, 7, 15, 181])

    # Hellas South Pole hex 58 mandatory 6 MC fee blocks Cupola City (16 MC) at 16 MC, enables at 22 MC
    for mc, exp in ((16, 0.0), (22, 1.0)):
        gs_h = mk_hellas([28, 15])
        gs_h._force_write_field("res", [0, 0], mc)
        sh = _sums(_enc(gs_h))
        assert sh["play_fact"] == exp and sh["in_plan"] == exp

    # Milestone 3-slot cap + unfunded award zero-leakage check across 1->2->3 claimable milestones
    for n_claimable in (1, 2, 3):
        gs_ma = _base_main(seed=311, mc=40, map_id=0)
        if n_claimable >= 1:
            gs_ma._force_write_field("tr", [0], 35)
        if n_claimable >= 2:
            for h in (0, 2, 4):
                gs_ma._force_write_field("hex_tile", [h], 3)
                gs_ma._force_write_field("hex_owner", [h], 0)
        if n_claimable >= 3:
            gs_ma._force_write_field("tags", [0, 0], 8)
        for m in (2, 4):
            gs_ma._force_write_field("milestone_owner", [m], 1)
        gs_ma._force_write_field("milestones_claimed_count", [], 2)
        gs_ma._force_write_field("prod", [0, 5], 10)
        t = _enc(gs_ma)
        ma = t[t[:, 3] == 6]
        ms = ma[ma[:, MF_MS] > 0.5]
        assert float(ms[:, MF_CLAIM_FACT].sum()) == float(n_claimable)
        assert float(ms[:, MF_IN_PLAN].sum()) == 1.0 and float(ms[:, MF_PLAN_VP].sum()) == 1.0
        assert float(np.abs(ma[(ma[:, MF_AW] > 0.5) & (ma[:, MF_OPEN] > 0.5), MF_FUNDED_AW_DIFF]).sum()) == 0.0


def test_b5_opp_suspect_endgame_closed_and_peek_buy_tax() -> None:
    gt = _base_main(seed=312, temp=8, oxy=14, oceans=9, mc=40)
    gt._force_write_field("passed", [1], 1)
    gt._force_write_field("res", [1, 0], 50)
    obs = gt.extract_initial_observation(0)
    obs["tracker_init"] = {"current_gen": 9, "cohorts": [1, 1, 2, 3, 0, 1, 3, 52, 80, 144]}
    vis = eng.GameSession("terraformingmars", seed=999, model_path="", use_filter=False)
    vis.apply_initial_observation(0, obs)
    has_tracker_kw = True
    try:
        raw = vis._encode(0, use_tracker=True)
    except TypeError:
        has_tracker_kw = False
        raw = vis._encode(0)
    if has_tracker_kw:
        tok = np.asarray(raw["features"], dtype=np.float32).reshape(-1, 128)
        sus = tok[tok[:, 3] == 4]
        assert sus.shape[0] == 3 and float(sus[:, [SF_OPP_PLAY, SF_STAT_VP, SF_NPV]].sum()) == 0.0
    else:
        assert vis.get_belief_snapshot()["cohorts"] == obs["tracker_init"]["cohorts"]

    for mc, exp in ((3, 0.0), (5, 1.0)):
        gs_buy = _base_main(seed=313, mc=mc)
        gs_buy._force_write_field("phase", [], PHASE_BUY_CARDS)
        for i, c in enumerate((49, 65, 99, 104)):
            gs_buy._force_write_field("draft_kept", [0, i], c)
        sb = _sums(_enc(gs_buy), loc_col=CF_PEEK)
        assert sb["afford_fact"] == (0.0 if mc == 3 else 4.0) and sb["in_plan"] == exp


def _setup_real(k: int, *, mode: str = "s1", vp_diff: int = -18) -> eng.GameSession:
    gs = eng.GameSession("terraformingmars_base", seed=77, model_path="", use_filter=False)
    for _ in range(500):
        st0 = gs.get_state_dict()
        if gs.is_terminal or (
            st0["phase"] == PHASE_MAIN and st0["current_player"] == 0
            and st0["gen"] >= 6 and (st0["temp"] >= 2 or st0["oxy"] >= 10)
        ):
            break
        gs.apply_action(gs.get_heuristic_action("rule_v1", temperature=0.0)["action"])
    for f, v in [("phase", PHASE_MAIN), ("current_player", 0), ("action_step", 0), ("free_card_play_flag", 0)]:
        gs._force_write_field(f, [], v)
    for f, idx, v in [("passed", [0], 0), ("indentured_discount", [0], 0), ("req_leeway_next", [0], 0), ("tags", [0, 2], 4), ("tags", [0, 5], 2)]:
        gs._force_write_field(f, idx, v)
    for r in range(1, 6):
        gs._force_write_field("res", [0, r], 0)
    if mode == "s1":
        for f, v in [("temp", 8), ("oxy", 13), ("oceans", 9)]:
            gs._force_write_field(f, [], v)
        gs._force_write_field("res", [0, 0], 22)
        gs._force_write_field("prod", [0, 4], 4)
        _seal_ma(gs)
        pool = [164, 80, 52, 144, 207, 117, 168]
    else:
        for f, v in [("temp", 4), ("oxy", 6), ("oceans", 6)]:
            gs._force_write_field(f, [], v)
        gs._force_write_field("res", [0, 0], 80)
        gs._force_write_field("prod", [0, 4], 1)
        for h in range(1, 61):
            gs._force_write_field("hex_tile", [h], 2)
            gs._force_write_field("hex_owner", [h], 1)
        gs._force_write_field("hex_tile", [0], 0)
        gs._force_write_field("hex_owner", [0], -1)
        pool = [28, 15, 181, 199]
    st = gs.get_state_dict()
    delta = (st["players"][1]["vp_total"] + vp_diff) - st["players"][0]["vp_total"]
    if st["players"][0]["tr"] + delta >= 20:
        gs._force_write_field("tr", [0], st["players"][0]["tr"] + delta)
    else:
        gs._force_write_field("tr", [1], max(20, st["players"][1]["tr"] - delta))
    played = set(st["players"][0]["played_cards"]) | set(st["players"][1]["played_cards"])
    _set_hand(gs, 0, [c for c in pool if c not in played][:k])
    return gs


def test_b6_type_pool_value_head_1sim_no_hacking_or_inversion() -> None:
    cfg = json.loads((ROOT / "games/terraformingmars/config/train.json").read_text())
    assert cfg["network"]["value_pool"] == "type_pool"
    meta = eng.game_metadata("terraformingmars")
    assert meta["action_space"] == 1360
    torch.manual_seed(42)
    net_cfg = {**cfg["network"], "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128}
    net = create_model_from_config(
        net_cfg, input_dim=meta["feature_dim"], policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    ).eval()
    with torch.no_grad():
        for p in net.blocks.parameters():
            p.zero_()
        net.entity_embed.weight.zero_()
        net.type_weight.zero_()
        net.type_bias.zero_()

        def set_w(t: int, col: int, w: float) -> None:
            net.type_weight[t, col - H, 0] = w
            net.type_weight[t, col - H, 1] = -w

        set_w(0, GF_VP_DIFF, 5.0)
        for col, w in (
            (CF_IN_PLAN, 0.35), (CF_TAB_DYN_VP, 1.0),
            (CF_PLAN_IMM_VP, 1.0), (CF_PLAN_END_VP, 1.0), (CF_PLAN_NPV, 0.8), (CF_PLAN_EV, 0.4),
        ):
            set_w(3, col, w)
        set_w(2, PF_PLAN_VP, 0.35)
        set_w(2, PF_PLAN_CNT, 0.15)
        for t in range(8):
            net.type_bias[t, 2] = 3.0
            net.type_bias[t, 3] = -3.0
        d = 64
        for layer in net.readout_head.pool_proj:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
        net.readout_head.pool_proj[0].weight.fill_(1.0)
        net.readout_head.pool_proj[0].bias.zero_()
        l1, l2 = net.readout_head.pool_proj[1], net.readout_head.pool_proj[3]
        for s_idx, coef in ((1 + 0, 6.0), (1 + 2, 0.5), (1 + 3, 1.0)):
            l1.weight[0, s_idx * d + 0] = coef
            l1.weight[0, s_idx * d + 1] = -coef
            l1.weight[1, s_idx * d + 0] = -coef
            l1.weight[1, s_idx * d + 1] = coef
        l2.weight[0, 0] = 0.6
        l2.weight[1, 1] = 0.6
        vh0, vh1 = net.value_head[0], net.value_head[2]
        vh0.weight.zero_()
        vh0.bias.zero_()
        vh1.weight.zero_()
        vh1.bias.zero_()
        vh0.weight[0, 0] = 1.0
        vh0.weight[1, 1] = 1.0
        vh1.weight[0, 0] = 1.0
        vh1.weight[0, 1] = -1.0
        vh1.weight[1, 0] = -1.0
        vh1.weight[1, 1] = 1.0

    def eval_v(gs: eng.GameSession) -> float:
        r = _enc(gs, 0)
        out = torch.zeros((1, padded_token_count(r.shape[0]) * 128), dtype=torch.float32)
        out[0, : r.shape[0] * 128] = torch.from_numpy(r.reshape(-1))
        return float(net(out)[1][0, 0].item())

    with torch.no_grad():
        v_lead = eval_v(_setup_real(1, mode="s1", vp_diff=+18))
        v1 = {k: eval_v(_setup_real(k, mode="s1")) for k in (1, 3, 5)}
        g1 = _setup_real(5, mode="s1")
        hand1 = g1.get_state_dict()["players"][0]["hand"]
        g1.apply_action(ACT_PLAY_BASE + (164 if 164 in hand1 else hand1[0]))
        if ACT_PAY_CONFIRM_MC in g1.get_legal_actions():
            g1.apply_action(ACT_PAY_CONFIRM_MC)
        v1_after = eval_v(g1)
        v2 = {k: eval_v(_setup_real(k, mode="s2")) for k in (1, 2, 3, 4)}
        g2 = _setup_real(4, mode="s2")
        g2.apply_action(ACT_PLAY_BASE + g2.get_state_dict()["players"][0]["hand"][0])
        if ACT_PAY_CONFIRM_MC in g2.get_legal_actions():
            g2.apply_action(ACT_PAY_CONFIRM_MC)
        if ACT_HEX_BASE in g2.get_legal_actions():
            g2.apply_action(ACT_HEX_BASE)
        v2_after = eval_v(g2)
    assert v_lead > 0.2 and max(v1.values()) < -0.25 and (v1[5] - v1[1]) < 0.05 and v1_after < -0.25 and abs(v1_after - v1[5]) < 0.15
    assert max(v2.values()) < -0.25 and abs(v2[4] - v2[1]) < 0.05 and v2_after < -0.25 and abs(v2_after - v2[4]) < 0.15
