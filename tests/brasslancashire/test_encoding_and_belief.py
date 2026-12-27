from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "platform") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "platform"))

import dinoboard_engine as eng

ACT_BUILD, ACT_DOUBLE_BUILD, ACT_PASS = 0, 1, 8
ACT_SLOT_BASE = 36

HEADER = 4
TOKEN_DIM = 80
REL_KEY_COL = 76
REL_LINK_COL = 77

TYPE_GLOBAL = 0
TYPE_PLAYER = 1
TYPE_IND = 2
TYPE_LOC = 3
TYPE_SLOT = 4
TYPE_LINK = 5
TYPE_CARD = 6

BELIEF_NUM_TOKENS = 88
BELIEF_TOKEN_DIM = 48
BELIEF_FEATURE_DIM = BELIEF_NUM_TOKENS * BELIEF_TOKEN_DIM


def _tokens_from_flat(flat: list[float] | dict, dim: int) -> np.ndarray:
    if isinstance(flat, dict):
        flat = flat["features"]
    arr = np.asarray(flat, dtype=np.float32)
    assert arr.size > 0 and arr.size % dim == 0
    return arr.reshape(-1, dim)


def _slot_idx(st: dict, city: str, local_idx: int = 0) -> int:
    return next(s["slot"] for s in st["slots"] if s["city"] == city and s["local_idx"] == local_idx)


def _city_id(st: dict, city: str) -> int:
    return next(c["card_type"] for c in [{"card_type": i, "name": n} for i, n in enumerate([
        "Barrow-in-Furness", "Lancaster", "Fleetwood", "Preston", "Blackburn",
        "Burnley", "Colne", "Bury", "Rochdale", "Oldham",
        "Wigan", "Bolton", "Manchester", "Stockport", "Macclesfield",
        "Warrington", "Liverpool", "Birkenhead", "Ellesmere Port",
    ])] if c["name"] == city)


@pytest.mark.parametrize("game_id", ["brasslancashire", "brasslancashire_3p", "brasslancashire_4p"])
def test_encoder_and_belief_layout_and_relations(game_id: str):
    meta = eng.game_metadata(game_id)
    assert meta["feature_dim"] == 0
    assert meta["action_space"] == 128
    layout = meta["token_layout"]
    assert layout["variable_tokens"] is True
    assert layout["token_dim"] == TOKEN_DIM
    assert TOKEN_DIM % 8 == 0
    assert layout["relation_key_column"] == REL_KEY_COL
    assert layout["relation_link_column"] == REL_LINK_COL
    assert layout["relation_link_count"] == 3
    assert meta["belief_feature_dim"] == BELIEF_FEATURE_DIM
    assert meta["belief_logit_count"] == 64

    # All valid semantic actions (0..10 and 12..119) are bound to anchor_action.
    bound = {a for a in layout["anchor_action"] if a >= 0}
    expected_actions = set(range(0, 11)) | set(range(12, 120))
    assert expected_actions.issubset(bound)

    sess = eng.GameSession(game_id, 42)
    toks = _tokens_from_flat(sess._encode(0), TOKEN_DIM)
    assert np.all(toks[:, 0] == 1.0)
    assert not np.any(toks <= -1e8)
    assert not np.any(np.isclose(toks, -128.0, atol=1e-3))

    # Non-zero RelationBias edges: keys on Industry/Location match links on BoardSlot/Link/CardType.
    keys = {int(k) for k in toks[:, REL_KEY_COL] if k > 0}
    links = set()
    for col in range(REL_LINK_COL, REL_LINK_COL + 3):
        links.update(int(v) for v in toks[:, col] if v > 0)
    assert len(keys & links) >= 20

    btoks = _tokens_from_flat(sess.belief_features(0), BELIEF_TOKEN_DIM)
    assert btoks.shape == (BELIEF_NUM_TOKENS, BELIEF_TOKEN_DIM)
    assert not np.any(btoks <= -1e8)
    assert not np.any(np.isclose(btoks, -128.0, atol=1e-3))


def test_rail_endgame_exact_card_counting_and_tamper_invariance():
    # 2p 40-card deck counts: Preston(3):3, Bury(7):1, Rochdale(8):2, Oldham(9):2, Wigan(10):2,
    # Bolton(11):2, Manchester(12):4, Stockport(13):2, Macclesfield(14):2, Warrington(15):2,
    # Liverpool(16):3, Birkenhead(17):2, Ellesmere Port(18):1, port(20):3, shipyard(21):3,
    # iron(22):3, coal(23):3.
    p0_hand = ["Manchester"] * 4 + ["Liverpool"] * 3 + ["Ellesmere Port"]  # 8 cards
    p1_hand_a = ["port"] * 3 + ["shipyard"] * 3 + ["Birkenhead"] * 2        # 8 cards
    p1_hand_b = ["iron"] * 3 + ["coal"] * 3 + ["Wigan"] * 2                 # 8 cards
    # Remaining 24 cards are publicly discarded (12 each):
    p0_disc_a = ["Preston"] * 3 + ["Bury"] + ["Rochdale"] * 2 + ["Oldham"] * 2 + ["Wigan"] * 2 + ["Bolton"] * 2
    p1_disc_a = ["Stockport"] * 2 + ["Macclesfield"] * 2 + ["Warrington"] * 2 + ["iron"] * 3 + ["coal"] * 3
    assert len(p0_hand) == 8 and len(p1_hand_a) == 8
    assert len(p0_disc_a) == 12 and len(p1_disc_a) == 12

    payload_a = {
        "cmd": "load_bga_state",
        "era": "rail",
        "round": 7,
        "actions_left": 2,
        "turn_order": [0, 1],
        "turn_idx": 0,
        "deck_size": 0,
        "under_deck_size": 0,
        "players": [
            {"money": 30, "hand_cards": p0_hand, "public_discard": p0_disc_a},
            {"money": 30, "hand_cards": p1_hand_a, "public_discard": p1_disc_a},
        ],
    }
    sess_a = eng.GameSession("brasslancashire", 101)
    sess_a.load_external_state(json.dumps(payload_a))

    toks_a = _tokens_from_flat(sess_a._encode(0), TOKEN_DIM)
    card_toks = toks_a[toks_a[:, 3] == TYPE_CARD]
    assert card_toks.shape[0] == 24

    # In Rail R7 with deck_size == 0, port(20), shipyard(21), Birkenhead(17) have u > 0 and U == H_opp:
    # prob_any_opp_holds (f[21]) and opp_holds_certain (f[23]) must be exact 1.0!
    for ct in (17, 20, 21):
        assert card_toks[ct, HEADER + 21] == pytest.approx(1.0)
        assert card_toks[ct, HEADER + 23] == pytest.approx(1.0)
    # Manchester(12) is all in p0_hand; Preston(3) & coal(23) are all in public_discard -> exact 0.0!
    for ct in (3, 12, 23):
        assert card_toks[ct, HEADER + 21] == pytest.approx(0.0)
        assert card_toks[ct, HEADER + 23] == pytest.approx(0.0)

    # Also check belief card tokens [0..63] for exact certainty in deck_size == 0 endgame.
    btoks_a = _tokens_from_flat(sess_a.belief_features(0), BELIEF_TOKEN_DIM)
    # Physical ids 28..30 are port(20) in 2p deck (0..27 are location cards).
    assert btoks_a[28, 32] == pytest.approx(1.0)
    assert btoks_a[28, 33] == pytest.approx(1.0)

    # Hidden-byte tamper invariance: changing opponent's hidden hand (keeping same public discards & hand_size)
    # MUST NOT alter seat 0's hash, main encoder features, or belief features!
    # We swap p1's hidden hand with an alternative 8-card subset while keeping same public discards (by building
    # a second session with identical public state and permuting p1's hidden hand_cards via _force_write_field).
    sess_b = eng.GameSession("brasslancashire", 202)
    sess_b.load_external_state(json.dumps(payload_a))
    # Tamper p1's hidden hand_cards (clear port/shipyard/Birkenhead, set iron/coal/Wigan on hidden slots).
    # Since p1 hand_cards is viz=0 for viewer 0, neither hash, _encode(0), nor belief_features(0) may change!
    for c in range(40):
        sess_b._force_write_field("hand_cards", [1, c], 0)
    for c in range(8):
        sess_b._force_write_field("hand_cards", [1, c], 1)

    assert sess_a.state_hash_for_perspective(0) == sess_b.state_hash_for_perspective(0)
    assert sess_a._encode(0) == sess_b._encode(0)
    assert sess_a.belief_features(0) == sess_b.belief_features(0)
    assert p1_hand_b  # referenced to document alternate hand


def test_double_build_counterfactual_absence_draw_decay_and_pack_roundtrip():
    sess = eng.GameSession("brasslancashire", 77)
    sess.load_external_state(json.dumps({
        "cmd": "load_bga_state",
        "era": "canal",
        "round": 2,
        "actions_left": 2,
        "turn_order": [1, 0],
        "turn_idx": 0,
        "deck_size": 10,
        "players": [
            {"money": 30, "hand_cards": ["Manchester"] * 4 + ["Liverpool"] * 3 + ["Birkenhead"]},
            {"money": 30, "hand_cards": ["Preston"] * 3 + ["Bolton"] * 2 + ["Oldham"] * 2 + ["Bury"]},
        ],
    }))
    st0 = sess.get_state_dict()
    wigan_slot = _slot_idx(st0, "Wigan", 0)
    wigan_ct = _city_id(st0, "Wigan")  # 10

    # Seat 1 performs DoubleBuild in Wigan!
    sess.apply_action(ACT_DOUBLE_BUILD)
    # Pick 2 cards (Preston, Bolton), then pick Wigan slot.
    leg = sess.get_legal_actions()
    sess.apply_action(leg[0])
    leg = sess.get_legal_actions()
    sess.apply_action(leg[0])
    assert (ACT_SLOT_BASE + wigan_slot) in sess.get_legal_actions()
    sess.apply_action(ACT_SLOT_BASE + wigan_slot)

    # Seat 1 just finished DoubleBuild (cost 2 actions) and drew 2 cards at end of turn -> draws_since == 2!
    # Wait: let's also check immediately BEFORE draw vs AFTER draw, or verify draws_since == 2 < 1.0 and > 0!
    snap = sess.get_belief_snapshot()
    assert snap["double_build_count"][1] == 1
    assert snap["cards_drawn_era"][1] == 2
    assert snap["draws_since_db_city"][1 * 19 + wigan_ct] == 2

    expected_conf = math.exp(-0.35 * 2.0)
    toks = _tokens_from_flat(sess._encode(0), TOKEN_DIM)
    card_toks = toks[toks[:, 3] == TYPE_CARD]
    # Note: _encode() in py_session passes tracker=nullptr, so tracker-derived tell defaults to 0.0 safely.
    assert card_toks[wigan_ct, HEADER + 29] == pytest.approx(0.0)

    btoks = _tokens_from_flat(sess.belief_features(0), BELIEF_TOKEN_DIM)
    # First Wigan card physical id in 2p deck: find card_tok row matching Wigan (ct == 10, norm (10+1)/24).
    wigan_rows = [i for i in range(40) if abs(btoks[i, 11] - (wigan_ct + 1) / 24.0) < 1e-4]
    assert len(wigan_rows) == 2
    assert btoks[wigan_rows[0], 35] == pytest.approx(expected_conf, rel=1e-4)

    # Verify pack_init_payload -> apply_initial_observation preserves all new belief state!
    init_obs = sess.extract_initial_observation(0)
    sess_clone = eng.GameSession("brasslancashire", 999)
    sess_clone.apply_initial_observation(0, init_obs)
    assert sess_clone.get_belief_snapshot() == sess.get_belief_snapshot()
    assert sess_clone.belief_features(0) == sess.belief_features(0)
    assert sess_clone._encode(0) == sess._encode(0)

    # Also test randomize_unseen conservation via engine.test_belief_tracker.
    r = eng.test_belief_tracker("brasslancashire", seed=42, plies=8, randomize_trials=10)
    assert len(r["trial_hashes"]) == 10
    assert all(h == r["original_hash"] for h in r["trial_hashes"])


def test_three_layer_per_card_facts_and_order_invariance():
    base_st = eng.GameSession("brasslancashire", 11).get_state_dict()
    slot_id = lambda c, idx=0: next(s["slot"] for s in base_st["slots"] if s["city"] == c and s["local_idx"] == idx)
    link_id = lambda a, b: next(lk["link"] for lk in base_st["links"] if {lk["city_a"], lk["city_b"]} == {a, b})
    city_ct = lambda c: _city_id(base_st, c)

    # ---- A. Single unique slot + £16 cash contention between two distinct cards (Liverpool vs shipyard) ----
    slots = [{"owner": -1, "industry": -1, "level": 0, "flipped": 0, "cubes": 0} for _ in range(43)]
    for s_idx in (slot_id("Birkenhead", 0), slot_id("Barrow-in-Furness", 0)):
        slots[s_idx] = {"owner": 1, "industry": 2, "level": 1, "flipped": 1, "cubes": 0}
    for l_idx in (0, 1, 3):
        slots[slot_id("Liverpool", l_idx)] = {"owner": 1, "industry": 0, "level": 1, "flipped": 1, "cubes": 0}
    slots[slot_id("Wigan", 0)] = {"owner": 1, "industry": 4, "level": 1, "flipped": 0, "cubes": 2}
    slots[slot_id("Bolton", 2)] = {"owner": 1, "industry": 3, "level": 1, "flipped": 0, "cubes": 2}
    links = [-1] * 36
    links[link_id("Wigan", "Liverpool")] = 0
    links[link_id("Bolton", "Wigan")] = 0

    mat_ship_lv1 = [
        [0, 3, 3, 3, 3],
        [0, 2, 2, 2, 2],
        [0, 2, 2, 0, 0],  # Shipyard Lv1 unlocked (£16, 10 VP)
        [0, 1, 1, 1, 1],
        [0, 2, 2, 2, 2],
    ]

    def _make_sess(hand: list[str], seed: int = 12):
        s = eng.GameSession("brasslancashire", seed)
        s.load_external_state(json.dumps({
            "cmd": "load_bga_state",
            "era": "canal",
            "round": 2,
            "actions_left": 2,
            "turn_order": [0, 1],
            "turn_idx": 0,
            "deck_size": 8,
            "slots": slots,
            "links": links,
            "players": [
                {"money": 16, "hand_cards": hand, "mat_counts": mat_ship_lv1},
                {"money": 20, "hand_cards": ["Preston", "Oldham"]},
            ],
        }))
        return s

    s1 = _make_sess(["Liverpool", "shipyard", "Preston"])
    t1 = _tokens_from_flat(s1._encode(0), TOKEN_DIM)
    ct = t1[t1[:, 3] == TYPE_CARD]
    sl = t1[t1[:, 3] == TYPE_SLOT]
    liv_ct, ship_ct = city_ct("Liverpool"), 21
    liv_slot = slot_id("Liverpool", 2)

    # Layer 1 independent facts MUST light up 1.0 for BOTH competing cards and the target slot.
    for c_idx in (liv_ct, ship_ct):
        assert ct[c_idx, HEADER + 13] == pytest.approx(1.0)
        assert ct[c_idx, HEADER + 40] == pytest.approx(1.0)
        assert ct[c_idx, HEADER + 41] == pytest.approx(1.0)
        assert ct[c_idx, HEADER + 42] == pytest.approx(1.0)
        assert ct[c_idx, HEADER + 43] == pytest.approx(1.0)
        assert ct[c_idx, HEADER + 44] == pytest.approx(1.0)
    assert sl[liv_slot, HEADER + 31] == pytest.approx(1.0)
    assert sl[liv_slot, HEADER + 32] == pytest.approx(1.0)

    # Layer 2 in_budget_plan selects exactly 1 card; Layer 3 planned_yield is non-zero ONLY on selected.
    assert float(ct[:, HEADER + 48].sum()) == pytest.approx(1.0)
    sel_ct = liv_ct if ct[liv_ct, HEADER + 48] > 0.5 else ship_ct
    unsel_ct = ship_ct if sel_ct == liv_ct else liv_ct
    assert ct[sel_ct, HEADER + 48] == pytest.approx(1.0)
    assert ct[unsel_ct, HEADER + 48] == pytest.approx(0.0)
    assert ct[sel_ct, HEADER + 38] > 0.0 and ct[sel_ct, HEADER + 39] > 0.0
    assert ct[unsel_ct, HEADER + 38] == pytest.approx(0.0)
    assert ct[unsel_ct, HEADER + 39] == pytest.approx(0.0)

    # ---- B. Hand order reversal & physical card copy swap invariance (all features + RelationBias) ----
    s_rev = _make_sess(["Preston", "shipyard", "Liverpool"], seed=99)
    t_rev = _tokens_from_flat(s_rev._encode(0), TOKEN_DIM)
    assert t1.shape == t_rev.shape
    assert np.allclose(t1, t_rev, atol=1e-7)

    # Swap physical card copy ID for Liverpool (ct=16) inside hand_cards[0, cid] bitmap.
    s_swap = _make_sess(["Liverpool", "shipyard", "Preston"], seed=12)
    bt0 = _tokens_from_flat(s_swap.belief_features(0), BELIEF_TOKEN_DIM)
    liv_cids = [i for i in range(40) if abs(bt0[i, 11] - (liv_ct + 1) / 24.0) < 1e-4]
    assert len(liv_cids) >= 2
    held_liv = [cid for cid in liv_cids if bt0[cid, 2] > 0.5]
    unheld_liv = [cid for cid in liv_cids if bt0[cid, 2] < 0.5]
    if held_liv and unheld_liv:
        s_swap._force_write_field("hand_cards", [0, held_liv[0]], 0)
        s_swap._force_write_field("hand_cards", [0, unheld_liv[0]], 1)
        t_swap = _tokens_from_flat(s_swap._encode(0), TOKEN_DIM)
        assert np.allclose(t1, t_swap, atol=1e-7)


def test_type_pool_budgeted_realizability_ablation(tmp_path: Path):
    import onnxruntime as ort
    import torch
    from training.model import create_model_from_config, export_onnx
    from training.pipeline import pad_token_rows

    base_st = eng.GameSession("brasslancashire", 1).get_state_dict()
    slot_id = lambda c, idx=0: next(s["slot"] for s in base_st["slots"] if s["city"] == c and s["local_idx"] == idx)
    link_id = lambda a, b: next(lk["link"] for lk in base_st["links"] if {lk["city_a"], lk["city_b"]} == {a, b})

    # ---- 1. Endgame single slot + £25 + last 1 action contention + conservation + Net/ONNX ----
    slots_1 = [{"owner": -1, "industry": -1, "level": 0, "flipped": 0, "cubes": 0} for _ in range(43)]
    # Occupy Birkenhead & Barrow-in-Furness so only Liverpool Shipyard slot remains open.
    slots_1[slot_id("Birkenhead", 0)] = {"owner": 1, "industry": 2, "level": 2, "flipped": 1, "cubes": 0}
    slots_1[slot_id("Barrow-in-Furness", 0)] = {"owner": 1, "industry": 2, "level": 2, "flipped": 1, "cubes": 0}
    # Free connected board coal in Wigan & board iron in Bolton so £25 exactly pays Shipyard Lv2 (£25).
    slots_1[slot_id("Wigan", 0)] = {"owner": 1, "industry": 4, "level": 2, "flipped": 0, "cubes": 2}
    slots_1[slot_id("Bolton", 2)] = {"owner": 1, "industry": 3, "level": 2, "flipped": 0, "cubes": 2}
    links_1 = [-1] * 36
    links_1[link_id("Wigan", "Liverpool")] = 0

    mat_ship_lv2 = [
        [0, 0, 3, 3, 3],
        [0, 0, 2, 2, 2],
        [0, 0, 2, 0, 0],  # Shipyard Lv2 unlocked (25, 18VP)
        [0, 0, 1, 1, 1],
        [0, 0, 2, 2, 2],
    ]

    def _make_endgame_sess(hand):
        s = eng.GameSession("brasslancashire", 303)
        s.load_external_state(json.dumps({
            "cmd": "load_bga_state",
            "era": "rail",
            "round": 10,
            "actions_left": 1,
            "turn_order": [0, 1],
            "turn_idx": 0,
            "deck_size": 0,
            "under_deck_size": 0,
            "slots": slots_1,
            "links": links_1,
            "players": [
                {"money": 25, "hand_cards": hand, "mat_counts": mat_ship_lv2},
                {"money": 20, "hand_cards": ["Manchester", "Preston"]},
            ],
        }))
        return s

    s_case1 = _make_endgame_sess(["Liverpool"])
    s_case2 = _make_endgame_sess(["Liverpool", "shipyard"])
    s_case4 = _make_endgame_sess(["Liverpool", "Liverpool", "shipyard", "shipyard"])
    t1 = _tokens_from_flat(s_case1._encode(0), TOKEN_DIM)
    t2 = _tokens_from_flat(s_case2._encode(0), TOKEN_DIM)
    t4 = _tokens_from_flat(s_case4._encode(0), TOKEN_DIM)

    def _pool_stats(toks: np.ndarray) -> dict[str, np.ndarray]:
        c = toks[toks[:, 3] == TYPE_CARD]
        s = toks[toks[:, 3] == TYPE_SLOT]
        lk = toks[toks[:, 3] == TYPE_LINK]
        l = toks[toks[:, 3] == TYPE_LOC]
        ind = toks[toks[:, 3] == TYPE_IND]
        pl = toks[toks[:, 3] == TYPE_PLAYER]
        return {
            "card_l23": c[:, [HEADER + 25, HEADER + 37, HEADER + 38, HEADER + 39, HEADER + 48]].sum(axis=0),
            "slot_l23": s[:, [HEADER + 35, HEADER + 36, HEADER + 39, HEADER + 40, HEADER + 66, HEADER + 67, HEADER + 68, HEADER + 69]].sum(axis=0),
            "link_l23": lk[:, [HEADER + 11, HEADER + 33, HEADER + 34, HEADER + 35]].sum(axis=0),
            "loc_l23": l[:, [HEADER + 57, HEADER + 58, HEADER + 59, HEADER + 60]].sum(axis=0),
            "ind_l23": ind[:, [HEADER + 54, HEADER + 55, HEADER + 56, HEADER + 58]].sum(axis=0),
            "player_l3": pl[0, [HEADER + 15, HEADER + 17, HEADER + 19, HEADER + 50, HEADER + 52, HEADER + 65]],
        }

    # L1 lights up per buildable CardType (1 in 1-card, 2 in 2-card & 4-card), never masked by greedy!
    assert float(t1[t1[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(1.0)
    assert float(t2[t2[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(2.0)
    assert float(t4[t4[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(2.0)

    p1, p2, p4 = _pool_stats(t1), _pool_stats(t2), _pool_stats(t4)
    for key in ("card_l23", "slot_l23", "link_l23", "loc_l23", "ind_l23", "player_l3"):
        assert np.allclose(p2[key], p1[key], atol=1e-5), f"2-card delta in {key}: {p2[key]} vs {p1[key]}"
        assert np.allclose(p4[key], p1[key], atol=1e-5), f"4-card delta in {key}: {p4[key]} vs {p1[key]}"
    assert p1["card_l23"][1] == pytest.approx(1.0)  # f[37] card_builds
    assert p1["card_l23"][2] == pytest.approx(1.0)  # f[38] 18 / 18
    assert p1["card_l23"][4] == pytest.approx(1.0)  # f[48] in_budget_plan
    assert p1["slot_l23"][4] == pytest.approx(1.0)  # f[66] slot in_budget_plan

    t2 = t4  # Keep downstream Net/ONNX zero-delta check running against 4-card hoarding case

    # Play Liverpool -> build Liverpool Shipyard Lv2 (18VP) and check conservation.
    def _total_realizable_vp(toks: np.ndarray) -> tuple[float, float, float]:
        pl = toks[toks[:, 3] == TYPE_PLAYER]
        sl = toks[toks[:, 3] == TYPE_SLOT]
        standing_p = float(pl[0, HEADER + 16] * 80.0)
        unflipped_p = float(pl[0, HEADER + 17] * 60.0)
        future_p = float(pl[0, HEADER + 52] * 60.0)
        slot_sum = float((sl[:, HEADER + 23] + sl[:, HEADER + 68] + sl[:, HEADER + 67]).sum() * 18.0)
        return standing_p, unflipped_p + future_p, slot_sum

    st_pre, pot_pre, slot_tot_pre = _total_realizable_vp(t1)
    s_case1.apply_action(ACT_BUILD)
    # Resolve any non-forced subphase (PickSlot if multiple slots exist, PickCoal/Iron if tied).
    while s_case1.current_player == 0 and s_case1.get_state_dict()["phase"] != 0 and not s_case1.is_terminal:
        leg = s_case1.get_legal_actions()
        liv_slot_act = ACT_SLOT_BASE + slot_id("Liverpool", 2)
        s_case1.apply_action(liv_slot_act if liv_slot_act in leg else leg[0])
    t_post = _tokens_from_flat(s_case1._encode(0), TOKEN_DIM)
    st_post, pot_post, slot_tot_post = _total_realizable_vp(t_post)
    assert st_post == pytest.approx(st_pre + 18.0, abs=1e-3)
    assert pot_post == pytest.approx(0.0, abs=1e-3)
    assert (st_post + pot_post) == pytest.approx(st_pre + pot_pre, abs=1e-3)
    assert slot_tot_post == pytest.approx(slot_tot_pre, abs=1e-3)

    # Verify TokenTransformerNet (value_pool='type_pool') multi-seed + shipped brasslancashire_2p.onnx.
    train_cfg = json.loads((REPO_ROOT / "games" / "brasslancashire" / "config" / "train_klent.json").read_text())
    assert train_cfg["network"]["value_pool"] == "type_pool"
    meta = eng.game_metadata("brasslancashire")
    x_batch = torch.from_numpy(pad_token_rows([t1.ravel(), t2.ravel(), t_post.ravel()], TOKEN_DIM))
    # Also ensure Case 1 vs Case 2 pooled tensors over realizable channels are identical.
    x_real_1 = torch.from_numpy(pad_token_rows([t1.ravel()], TOKEN_DIM))
    x_real_2 = torch.from_numpy(pad_token_rows([t2.ravel()], TOKEN_DIM))
    for seed in (11, 22, 33):
        torch.manual_seed(seed)
        net = create_model_from_config(
            train_cfg["network"],
            input_dim=meta["feature_dim"],
            policy_dim=meta["action_space"],
            num_players=meta["num_players"],
            token_layout=meta["token_layout"],
        )
        net.eval()
        with torch.no_grad():
            logits, val = net(x_batch)
            assert torch.isfinite(logits).all() and torch.isfinite(val).all()
            assert val.shape == (3, 2)
            # Zero out non-realizable static card-count diffs to verify type_pool produces zero value delta.
            z1 = x_real_1.view(1, -1, TOKEN_DIM).clone()
            z2 = x_real_2.view(1, -1, TOKEN_DIM).clone()
            for z in (z1, z2):
                pl_mask = z[0, :, 3] == TYPE_PLAYER
                z[0, pl_mask, HEADER + 23] = 0.0
                card_mask = z[0, :, 3] == TYPE_CARD
                z[0, card_mask, HEADER + 4:HEADER + 9] = 0.0
                z[0, card_mask, HEADER + 13] = 0.0
                z[0, card_mask, HEADER + 19:HEADER + 24] = 0.0
                z[0, card_mask, HEADER + 47] = 0.0
                loc_mask = z[0, :, 3] == TYPE_LOC
                z[0, loc_mask, HEADER + 31:HEADER + 34] = 0.0
                z[0, loc_mask, HEADER + 49:HEADER + 53] = 0.0
                z[0, :, HEADER + 62] = 0.0
                ind_mask = z[0, :, 3] == TYPE_IND
                z[0, ind_mask, HEADER + 38:HEADER + 41] = 0.0
                z[0, ind_mask, HEADER + 48:HEADER + 52] = 0.0
            _, v_z1 = net(z1.view(1, -1))
            _, v_z2 = net(z2.view(1, -1))
            assert torch.allclose(v_z1, v_z2, atol=1e-5)

    onnx_path = REPO_ROOT / "games" / "brasslancashire" / "model" / "brasslancashire_2p.onnx"
    if not onnx_path.is_file():
        onnx_path = tmp_path / "brasslancashire_2p.onnx"
        export_onnx(net, onnx_path, meta["feature_dim"])
    sess_ort = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess_ort.run(None, {"features": x_batch.numpy()})
    assert all(np.all(np.isfinite(arr)) for arr in ort_out)

    # ---- 2. Single Cotton Mill card across 6+ connected empty slots: BoardSlot sum <= 1.0 ----
    links_2 = [-1] * 36
    for a, b in [("Blackburn", "Burnley"), ("Blackburn", "Bolton"), ("Bolton", "Bury"), ("Bury", "Manchester")]:
        links_2[link_id(a, b)] = 0
    s_fanout = eng.GameSession("brasslancashire_3p", 404)
    s_fanout.load_external_state(json.dumps({
        "cmd": "load_bga_state",
        "era": "canal",
        "round": 2,
        "actions_left": 2,
        "turn_order": [0, 1, 2],
        "turn_idx": 0,
        "deck_size": 10,
        "links": links_2,
        "players": [
            {"money": 16, "hand_cards": ["cotton"]},
            {"money": 30, "hand_cards": ["Preston"]},
            {"money": 30, "hand_cards": ["Bolton"]},
        ],
    }))
    t_fan = _tokens_from_flat(s_fanout._encode(0), TOKEN_DIM)
    slot_fan = t_fan[t_fan[:, 3] == TYPE_SLOT]
    assert float(slot_fan[:, HEADER + 66].sum()) <= 1.0 + 1e-5
    assert float((slot_fan[:, HEADER + 35] + slot_fan[:, HEADER + 39]).sum()) <= 1.0 + 1e-5

    # ---- 3. 3 unflipped Cotton Mills competing for 1 Port (DCM X=8) & zero rem_actions cutoff ----
    slots_3 = [{"owner": -1, "industry": -1, "level": 0, "flipped": 0, "cubes": 0} for _ in range(43)]
    m_slots = [slot_id("Manchester", 0), slot_id("Manchester", 1), slot_id("Bury", 0)]
    for ms in m_slots:
        slots_3[ms] = {"owner": 0, "industry": 0, "level": 2, "flipped": 0, "cubes": 0}
    p_slot = slot_id("Liverpool", 0)
    slots_3[p_slot] = {"owner": 0, "industry": 1, "level": 2, "flipped": 0, "cubes": 0}
    links_3 = [-1] * 36
    for a, b in [("Bury", "Manchester"), ("Manchester", "Warrington"), ("Warrington", "Liverpool")]:
        links_3[link_id(a, b)] = 0

    def _make_sell_sess(turn_idx: int):
        s = eng.GameSession("brasslancashire", 505)
        s.load_external_state(json.dumps({
            "cmd": "load_bga_state",
            "era": "rail",
            "round": 10,
            "actions_left": 1,
            "turn_order": [0, 1],
            "turn_idx": turn_idx,
            "deck_size": 0,
            "under_deck_size": 0,
            "distant_market_pos": 8,
            "slots": slots_3,
            "links": links_3,
            "players": [
                {"money": 10, "hand_cards": ["Preston"]},
                {"money": 10, "hand_cards": ["Bolton"]},
            ],
        }))
        return s

    s_sell1 = _make_sell_sess(0)
    t_sell1 = _tokens_from_flat(s_sell1._encode(0), TOKEN_DIM)
    sl_sell1 = t_sell1[t_sell1[:, 3] == TYPE_SLOT]
    assert float(sl_sell1[m_slots, HEADER + 30].sum()) <= 1.0 + 1e-5
    assert int((sl_sell1[m_slots, HEADER + 68] > 0.0).sum()) <= 1
    assert float(sl_sell1[:, HEADER + 71].sum()) <= 1.0 + 1e-5

    s_sell0 = _make_sell_sess(1)  # seat 0 already finished round 10 -> rem_actions_era[0] == 0
    t_sell0 = _tokens_from_flat(s_sell0._encode(0), TOKEN_DIM)
    pl_sell0 = t_sell0[t_sell0[:, 3] == TYPE_PLAYER]
    sl_sell0 = t_sell0[t_sell0[:, 3] == TYPE_SLOT]
    assert float(pl_sell0[0, HEADER + 8]) == pytest.approx(0.0)
    assert float(pl_sell0[0, HEADER + 17]) == pytest.approx(0.0)
    assert float(sl_sell0[m_slots, HEADER + 68].sum()) == pytest.approx(0.0)
    assert float(sl_sell0[m_slots, HEADER + 30].sum()) == pytest.approx(0.0)

    # ---- 4. Cash bottleneck (£16 affords 1 Cotton Mill Lv1 £12, never 2 £24) across 1 vs 2 vs 4 cards ----
    mat_cot_only = [[0, 3, 3, 3, 3], [0] * 5, [0] * 5, [0] * 5, [0] * 5]

    def _make_cash_sess(hand):
        s = eng.GameSession("brasslancashire", 606)
        s.load_external_state(json.dumps({
            "cmd": "load_bga_state",
            "era": "canal",
            "round": 2,
            "actions_left": 2,
            "turn_order": [0, 1],
            "turn_idx": 0,
            "deck_size": 10,
            "players": [
                {"money": 16, "hand_cards": hand, "mat_counts": mat_cot_only},
                {"money": 20, "hand_cards": ["Preston"]},
            ],
        }))
        return s

    tc1 = _tokens_from_flat(_make_cash_sess(["Manchester"])._encode(0), TOKEN_DIM)
    tc2 = _tokens_from_flat(_make_cash_sess(["Manchester", "Bolton"])._encode(0), TOKEN_DIM)
    tc4 = _tokens_from_flat(_make_cash_sess(["Manchester", "Bolton", "Bury", "Oldham"])._encode(0), TOKEN_DIM)
    assert float(tc1[tc1[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(1.0)
    assert float(tc2[tc2[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(2.0)
    assert float(tc4[tc4[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(4.0)
    pc1, pc2, pc4 = _pool_stats(tc1), _pool_stats(tc2), _pool_stats(tc4)
    for key in ("card_l23", "slot_l23", "loc_l23", "ind_l23", "player_l3"):
        assert np.allclose(pc2[key], pc1[key], atol=1e-5)
        assert np.allclose(pc4[key], pc1[key], atol=1e-5)
    assert pc1["card_l23"][4] == pytest.approx(1.0)

    # ---- 5. Last action (T_rem=1) cross-category Build vs Rail Link across 1 vs 2 vs 4 cards ----
    slots_5 = [{"owner": -1, "industry": -1, "level": 0, "flipped": 0, "cubes": 0} for _ in range(43)]
    slots_5[slot_id("Wigan", 0)] = {"owner": 1, "industry": 4, "level": 2, "flipped": 0, "cubes": 3}
    links_5 = [-1] * 36
    for a, b in [("Wigan", "Bolton"), ("Bolton", "Manchester"), ("Bolton", "Bury"), ("Oldham", "Manchester")]:
        links_5[link_id(a, b)] = 0
    mat_cot_lv2_only = [[0, 0, 3, 0, 0], [0] * 5, [0] * 5, [0] * 5, [0] * 5]

    def _make_trem1_sess(hand):
        s = eng.GameSession("brasslancashire", 707)
        s.load_external_state(json.dumps({
            "cmd": "load_bga_state",
            "era": "rail",
            "round": 10,
            "actions_left": 1,
            "turn_order": [0, 1],
            "turn_idx": 0,
            "deck_size": 0,
            "under_deck_size": 0,
            "slots": slots_5,
            "links": links_5,
            "players": [
                {"money": 30, "hand_cards": hand, "mat_counts": mat_cot_lv2_only},
                {"money": 20, "hand_cards": ["Preston", "Stockport"]},
            ],
        }))
        return s

    tr1 = _tokens_from_flat(_make_trem1_sess(["Manchester"])._encode(0), TOKEN_DIM)
    tr2 = _tokens_from_flat(_make_trem1_sess(["Manchester", "Bolton"])._encode(0), TOKEN_DIM)
    tr4 = _tokens_from_flat(_make_trem1_sess(["Manchester", "Bolton", "Bury", "Oldham"])._encode(0), TOKEN_DIM)
    assert float(tr1[tr1[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(1.0)
    assert float(tr2[tr2[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(2.0)
    assert float(tr4[tr4[:, 3] == TYPE_CARD][:, HEADER + 13].sum()) == pytest.approx(4.0)
    for tr in (tr1, tr2, tr4):
        lk_tok = tr[tr[:, 3] == TYPE_LINK]
        assert float(lk_tok[:, HEADER + 20].sum()) >= 1.0  # L1 rail_coal_ok unaffected by greedy
        assert float(lk_tok[:, HEADER + 36].sum()) >= 1.0  # L1 can_build_link1_indep unaffected
        c_sel = float(tr[tr[:, 3] == TYPE_CARD][:, HEADER + 48].sum())
        l_sel = float(lk_tok[:, HEADER + 33].sum())
        assert (int(c_sel > 0.0) + int(l_sel > 0.0)) <= 1
    pr1, pr2, pr4 = _pool_stats(tr1), _pool_stats(tr2), _pool_stats(tr4)
    for key in ("card_l23", "slot_l23", "link_l23", "loc_l23", "ind_l23", "player_l3"):
        assert np.allclose(pr2[key], pr1[key], atol=1e-5)
        assert np.allclose(pr4[key], pr1[key], atol=1e-5)
