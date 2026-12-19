"""Focused unit tests for Phase AN-3 (256-dim Ark Nova token encoder upgrades)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

import dinoboard_engine as engine

sys.path.insert(0, str(Path(__file__).parent))
import arknova_checks as checks  # noqa: E402
from arknova_reference import GAME, card_index, cards, decode, layout, zoo_map  # noqa: E402


def _mw_turn_state(seed: int = 7, map_key: str = "plan1a") -> dict:
    host = engine.ExternalHost("arknova_mw", seed, map_key)
    rng = random.Random(seed)
    while not host.is_terminal:
        st = json.loads(host.state_json())
        if st["stack"] and st["stack"][-1]["kind"] == "turn":
            return st
        host.step(rng.choice(host.options())[0])
    raise AssertionError("failed to reach turn in arknova_mw")


def _encode(st: dict, game_id: str = GAME, p: int | None = None):
    gs = engine.GameSession(game_id, 0, "")
    gs.load_external_state(json.dumps(st))
    me = st["current"] if p is None else p
    return decode(gs._encode(me)["features"]), gs


def _by_type(toks, name: str):
    return [t for t in toks if t.type == name]


def test_token_dim_256_aligned():
    meta = engine.game_metadata(GAME)
    tl = meta["token_layout"]
    lay = layout()
    assert tl["token_dim"] == lay.token_dim == 256
    assert tl["token_dim"] % 8 == 0
    assert lay.header == 7
    assert lay.rel_key == 250 and lay.rel_link == 251 and lay.rel_count == 4
    assert max(o + w for feats in lay.features.values() for o, w in feats.values()) == 243


def test_linked_slots_hand_boost_and_snapping_abilities():
    # Map 11: 3 non-null linked slots; Token 0 has SNAPPING_1
    host11 = engine.ExternalHost(GAME, 6, "plan11")
    st11 = json.loads(host11.state_json())
    st11["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    zm11 = zoo_map("plan11")
    exp_linked = [v for sl in zm11["linked_slots"] for v in checks.side_effect_vector(sl)]

    for pairs in range(4):
        st = json.loads(json.dumps(st11))
        st["players"][0]["partner_zoos"] = ["africa", "americas", "asia"][:pairs]
        st["players"][0]["universities"] = ["hand", "science2", "science_rep"][:pairs]
        toks, _ = _encode(st, GAME, 0)
        g = _by_type(toks, "global")[0]
        me = _by_type(toks, "player")[0]
        assert np.allclose(g["linked_slots"], exp_linked)
        assert np.isclose(me["linked_pairs"], pairs / 3.0)
        assert np.allclose(me["linked_claimed"], [float(k < pairs) for k in range(3)])
        assert np.allclose(me["linked_available"], [float(k >= pairs and zm11["linked_slots"][k] is not None) for k in range(3)])
        exp_next = checks.side_effect_vector(zm11["linked_slots"][pairs] if pairs < 3 else None)
        assert np.allclose(me["next_linked"], exp_next)
        assert me["hand_boost_map"] == 0.0
        assert me["snapping_available"] == 1.0 and me["snapping_active"] == 0.0

    # Take token 0 (SNAPPING_1) on plan11: snapping_available -> 0, snapping_active -> 1
    st_snap = json.loads(json.dumps(st11))
    st_snap["players"][0]["tokens"][0] = False
    toks_s, _ = _encode(st_snap, GAME, 0)
    me_s = _by_type(toks_s, "player")[0]
    assert me_s["snapping_available"] == 0.0 and me_s["snapping_active"] == 1.0

    # Token abilities on plan1a (SNAPPING_1), plan3a (DETERMINATION), plan7a (POUCH 2)
    for mkey, tidx, flags in (
        ("plan1a", 0, dict(has=1.0, snap=1.0, det=0.0, pouch=0.0)),
        ("plan3a", 3, dict(has=1.0, snap=0.0, det=1.0, pouch=0.0)),
        ("plan7a", 3, dict(has=1.0, snap=0.0, det=0.0, pouch=2.0 / 3.0)),
    ):
        st_m = json.loads(engine.ExternalHost(GAME, 1, mkey).state_json())
        st_m["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
        toks_m, _ = _encode(st_m, GAME, 0)
        rw = _by_type(toks_m, "reward")[tidx]
        assert rw["has_ability"] == flags["has"]
        assert rw["snapping"] == flags["snap"]
        assert rw["determination"] == flags["det"]
        assert np.isclose(rw["pouch"], flags["pouch"])
        assert rw["triggers_hand_boost"] == 0.0

    # Tournament 1 (plant1): hand_boost states + reward[0].triggers_hand_boost
    st_t1 = json.loads(engine.ExternalHost(GAME, 12, "plant1").state_json())
    st_t1["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    for tok0, hb_state, exp_open, exp_free, exp_pend, exp_used in (
        (True, "free", 0.0, 1.0, 0.0, 0.0),
        (False, "free", 1.0, 1.0, 0.0, 0.0),
        (False, "pending", 0.0, 0.0, 1.0, 0.0),
        (False, "used", 0.0, 0.0, 0.0, 1.0),
    ):
        st = json.loads(json.dumps(st_t1))
        st["players"][0]["tokens"][0] = tok0
        st["players"][0]["map_pack"]["hand_boost"] = hb_state
        toks_t1, _ = _encode(st, GAME, 0)
        me_t1 = _by_type(toks_t1, "player")[0]
        r0 = _by_type(toks_t1, "reward")[0]
        assert me_t1["hand_boost_map"] == 1.0
        assert me_t1["hand_boost"] == exp_open
        assert me_t1["hand_boost_free"] == exp_free
        assert me_t1["hand_boost_pending"] == exp_pend
        assert me_t1["hand_boost_used"] == exp_used
        assert r0["triggers_hand_boost"] == 1.0
        assert r0["has_ability"] == 0.0


def test_decision_token_subframes():
    ck = checks.Checker()

    # 1. ab_dig (dig_rescue=1 vs 0) + no_multiplier (turn_end / extra_end)
    base = json.loads(engine.ExternalHost(GAME, 0, "plan10").state_json())
    for rescue, no_mult in ((True, True), (False, False)):
        st = json.loads(json.dumps(base))
        st["stack"] = [
            {"kind": "turn_end", "player": 0, "data": {"phase": 0, "no_multiplier": no_mult}},
            {"kind": "ab_dig", "player": 0, "data": {"left": 2, "rescue": rescue}},
        ]
        toks, gs = _encode(st, GAME, 0)
        d = _by_type(toks, "decision")[0]
        assert d["dig_rescue"] == float(rescue)
        assert d["no_multiplier"] == float(no_mult)
        assert np.isclose(d["remaining"], 2.0 / 5.0)
        core = json.loads(gs.get_state_dict()["core_json"])
        own = {0: checks.own_slots(gs, 0), 1: checks.own_slots(gs, 1)}
        checks.check_state(ck, toks, 0, core, own, gs.get_state_dict(),
                           checks.HandTracker(own),
                           [checks.atom_names()[a] for a in gs.get_legal_actions()])

    # Innermost extra_end overrides outer turn_end for no_multiplie
    st_nested = json.loads(json.dumps(base))
    st_nested["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 0, "no_multiplier": True}},
        {"kind": "extra_end", "player": 0, "data": {"phase": 0, "owner": 0, "no_multiplier": False}},
        {"kind": "ab_dig", "player": 0, "data": {"left": 1, "rescue": False}},
    ]
    assert _by_type(_encode(st_nested, GAME, 0)[0], "decision")[0]["no_multiplier"] == 0.0

    # 2. ab_shark (appeal & odd/even parity)
    st_mw = _mw_turn_state(7, "plan1a")
    for app in (15, 14):
        st = json.loads(json.dumps(st_mw))
        st["stack"] = [
            {"kind": "turn", "player": 0, "data": {}},
            {"kind": "ab_shark", "player": 0, "data": {"left": 1, "appeal": app}},
        ]
        d = _by_type(_encode(st, "arknova_mw", 0)[0], "decision")[0]
        assert d["shark_active"] == 1.0
        assert np.isclose(d["shark_appeal"], app / 20.0)
        assert d["shark_appeal_odd"] == float(app & 1)

    # 3. continent_marke
    st_geo = json.loads(engine.ExternalHost(GAME, 9, "plan9").state_json())
    st_geo["stack"] = [
        {"kind": "turn", "player": 0, "data": {}},
        {"kind": "continent_marker", "player": 0, "data": {"any": True, "areas": 0b10101}},
    ]
    d_geo = _by_type(_encode(st_geo, GAME, 0)[0], "decision")[0]
    assert d_geo["marker_any"] == 1.0
    assert np.allclose(d_geo["marker_areas"], [1.0, 0.0, 1.0, 0.0, 1.0])

    # 4. ab_hypnosis_pick
    st_hyp = json.loads(json.dumps(base))
    st_hyp["stack"] = [
        {"kind": "turn", "player": 0, "data": {}},
        {"kind": "ab_hypnosis_pick", "player": 0, "data": {"candidates": [1], "reach": 4}},
    ]
    d_hyp = _by_type(_encode(st_hyp, GAME, 0)[0], "decision")[0]
    assert np.isclose(d_hyp["list_len"], 0.1)
    assert np.isclose(d_hyp["hypnosis_reach"], 4.0 / 5.0)

    # 5. free_build_extra_appeal (live Landscape Gardener 276 in arknova_mw + direct frame check)
    st_lg = json.loads(json.dumps(st_mw))
    p = st_lg["current"]
    pl = st_lg["players"][p]
    if "276" not in pl["hand"]:
        for z in ("deck", "discard"):
            if "276" in st_lg[z]:
                st_lg[z].remove("276")
        pl["hand"] = ["276"] + pl["hand"][:3]
    pl["slots"] = ["animals", "build", "cards", "association", "sponsors"]
    pl["money"] = 30
    pl["xtokens"] = 1
    _, gs_lg = _encode(st_lg, "arknova_mw", p)
    opts = dict(gs_lg.external_options())
    gs_lg.apply_action(opts['["act","sponsors",1]'][0])
    opts2 = dict(gs_lg.external_options())
    play_276 = next(a for k, a in opts2.items() if json.loads(k)[:2] == ["play", "276"])
    for atom in play_276:
        if atom in gs_lg.get_legal_actions():
            gs_lg.apply_action(atom)
    core_lg = json.loads(gs_lg.get_state_dict()["core_json"])
    assert core_lg["stack"][-1]["kind"] == "free_build"
    assert core_lg["stack"][-1]["data"].get("extra_appeal") is True
    toks_lg = decode(gs_lg._encode(p)["features"])
    assert _by_type(toks_lg, "decision")[0]["free_build_extra_appeal"] == 1.0

    # 6. paid_sponsor (from_gray=True via live gray_tile:0 flip vs from_gray=False)
    st_gray = json.loads(json.dumps(st_mw))
    p = st_gray["current"]
    pl = st_gray["players"][p]
    pl["marine_worlds"]["gray_tiles"] = 1  # kGraySponso
    pl["money"] = 30
    # Ensure a playable level<=6 sponsor with no unmet requirements is in hand
    sp = next(c["id_str"] for c in cards() if c["type"] == "sponsor" and not any(c["req"].values())
              and not c["building"] and c["id"] != 276)
    for z in ("deck", "discard"):
        if sp in st_gray[z]:
            st_gray[z].remove(sp)
    pl["hand"] = [sp]
    _, gs_g = _encode(st_gray, "arknova_mw", p)
    gray_atom = next(a for a in gs_g.get_legal_actions() if checks.atom_names()[a] == "gray_tile:0")
    gs_g.apply_action(gray_atom)
    toks_g = decode(gs_g._encode(p)["features"])
    assert _by_type(toks_g, "decision")[0]["from_gray"] == 1.0

    st_ng = json.loads(json.dumps(st_mw))
    st_ng["stack"] = [
        {"kind": "turn", "player": p, "data": {}},
        {"kind": "paid_sponsor", "player": p, "data": {"from_gray": False}},
    ]
    assert _by_type(_encode(st_ng, "arknova_mw", p)[0], "decision")[0]["from_gray"] == 0.0


def test_unflipped_mw_gray_tiles_lookahead():
    table = cards()
    st_base = _mw_turn_state(7, "plan1a")
    p = st_base["current"]

    # Two animals each with 1 unmet icon requirement (no other reqs), fitting standard <= 4:
    # kGrayIgnore3 lets EITHER be played (req_ok=1 on both), but best_animals can only use ignore3 ONCE!
    reqs = [c for c in table if c["type"] == "animal" and not c["marine_world"]
            and sum(c["req"].values()) == 1 and c["min_reputation"] < 0 and c["max_appeal"] < 0
            and 1 <= c["enc_standard"] <= 4 and not c["enc_rock"] and not c["enc_water"]
            and c["appeal"] > 0]
    reqs.sort(key=lambda c: -c["appeal"])
    one_req, second_req = reqs[0], reqs[1]

    def setup_animal_pos(gray_tiles: int):
        st = json.loads(json.dumps(st_base))
        pl = st["players"][p]
        pl["zoo_cards"] = []
        pl["partner_zoos"] = []
        pl["universities"] = []
        pl["reputation"] = 0
        pl["appeal"] = 98
        pl["conservation"] = 7  # target_appeal(7) = 100 -> vp = -2; +appeal >= 2 closes
        pl["money"] = 80
        pl["slots"] = ["build", "cards", "association", "sponsors", "animals"]  # Animals 5: up to 2 animals
        pl["buildings"] = [
            {
                "id": 0, "kind": "enclosure", "size": 4,
                "cells": [[0, 2], [0, 3], [1, 2], [1, 3]],
                "occupied": False, "used": 0, "name": None, "extra_size": 0,
            },
            {
                "id": 1, "kind": "enclosure", "size": 4,
                "cells": [[2, 1], [2, 2], [3, 1], [3, 2]],
                "occupied": False, "used": 0, "name": None, "extra_size": 0,
            },
        ]
        pl["housing"] = {}
        pl["marine_worlds"]["gray_tiles"] = gray_tiles
        for cid in (one_req["id_str"], second_req["id_str"]):
            for z in ("deck", "discard"):
                if cid in st[z]:
                    st[z].remove(cid)
            for i in range(6):
                if st["display"][i] == cid:
                    st["display"][i] = None
        pl["hand"] = [one_req["id_str"], second_req["id_str"]]
        return st

    toks0, _ = _encode(setup_animal_pos(0), "arknova_mw", p)
    toks_ign3, _ = _encode(setup_animal_pos(1 << 1), "arknova_mw", p)  # unflipped kGrayIgnore3

    c1_0 = next(t for t in _by_type(toks0, "card") if t.card() == card_index()[one_req["id_str"]])
    c1_g = next(t for t in _by_type(toks_ign3, "card") if t.card() == card_index()[one_req["id_str"]])
    c2_g = next(t for t in _by_type(toks_ign3, "card") if t.card() == card_index()[second_req["id_str"]])
    enc0 = next(t for t in _by_type(toks0, "enclosure") if t["mine"] == 1.0)
    enc_g = next(t for t in _by_type(toks_ign3, "enclosure") if t["mine"] == 1.0)
    me0 = _by_type(toks0, "player")[0]
    meg = _by_type(toks_ign3, "player")[0]

    assert c1_0["req_ok"] == 0.0 and c1_0["can_build_and_play"] == 0.0
    assert c1_g["req_ok"] == 1.0 and c1_g["can_build_and_play"] == 1.0
    assert c2_g["req_ok"] == 1.0
    assert enc0["matches_hand_animal"] == 0.0 and enc_g["matches_hand_animal"] == 1.0
    assert me0["best_animals"] == 0.0
    assert round(meg["best_animals"] * 15) == one_req["appeal"]  # only ONE animal can consume ignore3
    assert me0["can_close_now"] == 0.0 and meg["can_close_now"] == 1.0

    # Unflipped kGrayWildIcon: a project 1 icon short on level 1 flips can_me[0], best_project, can_close_now
    def setup_project_pos(gray_tiles: int):
        st = json.loads(json.dumps(st_base))
        pl = st["players"][p]
        pl["zoo_cards"] = []
        pl["partner_zoos"] = []
        pl["universities"] = []
        pl["workers"] = 2
        pl["workers_out"] = {}
        pl["slots"] = ["animals", "build", "cards", "sponsors", "association"]
        # Give enough icons so deficit on slot 2 is 1 (Africa base project 103: slots [5, 4, 2])
        pl["appeal"] = 99
        pl["conservation"] = 7  # target_appeal(7) = 100 -> vp = -1; +2 CP -> target_appeal(9)=96 -> closes!
        pl["marine_worlds"]["gray_tiles"] = gray_tiles
        st["base_projects"] = ["103"]
        st["projects"] = []
        st["project_tokens"] = {"103": {}}
        # Give 1 Africa partner zoo so count_me("africa") == 1 while slot 2 requires 2!
        pl["partner_zoos"] = ["africa"]
        for z in ("deck", "discard", "base_project_deck"):
            if "103" in st[z]:
                st[z].remove("103")
        for i in range(6):
            if st["display"][i] == "103":
                st["display"][i] = None
        return st

    pt0, _ = _encode(setup_project_pos(0), "arknova_mw", p)
    ptw, _ = _encode(setup_project_pos(1 << 3), "arknova_mw", p)  # unflipped kGrayWildIcon
    j0 = next(t for t in _by_type(pt0, "project") if t.card() == card_index()["103"])
    jw = next(t for t in _by_type(ptw, "project") if t.card() == card_index()["103"])
    assert list(j0["can_me"]) == [0.0, 0.0, 0.0]
    assert list(jw["can_me"]) == [0.0, 0.0, 1.0]
    p0_tok = _by_type(pt0, "player")[0]
    pw_tok = _by_type(ptw, "player")[0]
    assert p0_tok["best_project"] == 0.0 and pw_tok["best_project"] > 0.0
    assert p0_tok["can_close_now"] == 0.0 and pw_tok["can_close_now"] == 1.0


def test_project_deficits_opp_readiness_display_opp_bnp_and_human():
    table, idx = cards(), card_index()
    # 1. Project continuous deficits & opp readiness
    st = _mw_turn_state(7, "plan1a")
    me = st["current"]
    opp = 1 - me
    st["projects"] = ["131"]  # Large Animals (MW slots: 3/2/1 -> base 4/3/2, MW 3/2/1)
    st["project_tokens"]["131"] = {}
    st["players"][me]["zoo_cards"] = []
    # Give opponent 1 large animal -> count_opp = 1; reqs in MW are 3, 2, 1
    large_a = next(c for c in table if c["type"] == "animal" and c["size"] >= 4 and not c["marine_world"])
    st["players"][opp]["zoo_cards"] = [large_a["id_str"]]
    st["players"][opp]["workers"] = 2
    st["players"][opp]["workers_out"] = {}
    st["players"][opp]["xtokens"] = 1
    st["players"][opp]["slots"] = ["animals", "build", "cards", "association", "sponsors"]  # Assoc str 4 + 1 xtoken = 5
    toks, _ = _encode(st, "arknova_mw", me)
    j131 = next(t for t in _by_type(toks, "project") if t.card() == idx["131"])
    assert np.allclose(j131["deficit_me"], [3 / 5, 2 / 5, 1 / 5])
    assert np.allclose(j131["deficit_opp"], [2 / 5, 1 / 5, 0.0])
    assert j131["opp_affordable"] == 1.0
    assert np.isclose(j131["opp_assoc_strength"], 4 / 5)
    assert np.isclose(j131["opp_strength_short"], 1 / 5)
    assert np.isclose(j131["opp_active_workers"], 2 / 4)
    assert j131["opp_project_ready"] == 1.0

    # Remove opponent's xtoken -> strength 4 < 5 -> opp_project_ready == 0
    st["players"][opp]["xtokens"] = 0
    toks2, _ = _encode(st, "arknova_mw", me)
    j131_2 = next(t for t in _by_type(toks2, "project") if t.card() == idx["131"])
    assert j131_2["opp_project_ready"] == 0.0

    # 2. Display opp_build_and_play_cost / opp_can_build_and_play & invariance to opponent hidden hand
    plain_a = next(c for c in table if c["type"] == "animal" and not c["marine_world"]
                   and not any(c["req"].values()) and c["min_reputation"] < 0 and c["max_appeal"] < 0
                   and 1 <= c["enc_standard"] <= 4 and not c["enc_rock"] and not c["enc_water"])
    st_d = json.loads(engine.ExternalHost(GAME, 3, "map0").state_json())
    st_d["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    st_d["display"][2] = plain_a["id_str"]  # folder 3 -> +3 money
    st_d["players"][1]["zoo_cards"] = []
    st_d["players"][1]["partner_zoos"] = []
    st_d["players"][1]["buildings"] = []
    expected_cost = 2 * plain_a["enc_standard"] + 3 + plain_a["cost"]
    st_d["players"][1]["money"] = expected_cost
    toks_d, gs_d = _encode(st_d, GAME, 0)
    disp_tok = next(t for t in _by_type(toks_d, "card") if t["display"] == 1.0 and t.card() == idx[plain_a["id_str"]])
    assert np.isclose(disp_tok["opp_build_and_play_cost"], min(expected_cost, 80) / 40.0)
    assert disp_tok["opp_can_build_and_play"] == 1.0

    # Randomize opponent's hidden hand slots in gs_d: opp_can_build_and_play must NOT change!
    rng = random.Random(123)
    pool = [i for i, c in enumerate(table) if c["type"] == "animal" and not c["marine_world"]
            and i != idx[plain_a["id_str"]]]
    for c in range(len(table)):
        gs_d._force_write_field("hand", [1, c], 0)
    for c in rng.sample(pool, 4):
        gs_d._force_write_field("hand", [1, c], 1)
    assert np.array_equal(toks_d[0].f, decode(gs_d._encode(0)["features"])[0].f)
    disp_tok2 = next(t for t in _by_type(decode(gs_d._encode(0)["features"]), "card")
                     if t["display"] == 1.0 and t.card() == idx[plain_a["id_str"]])
    assert disp_tok2["opp_can_build_and_play"] == 1.0
    assert disp_tok2["opp_build_and_play_cost"] == disp_tok["opp_build_and_play_cost"]

    # 3. cf::human on person sponsors vs non-human cards
    human_sp = next(c for c in table if c["type"] == "sponsor" and c["human"] and not c["marine_world"])
    nonhuman_sp = next(c for c in table if c["type"] == "sponsor" and not c["human"] and not c["marine_world"])
    st_h = json.loads(engine.ExternalHost(GAME, 3, "map0").state_json())
    st_h["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    st_h["display"][0] = human_sp["id_str"]
    st_h["display"][1] = nonhuman_sp["id_str"]
    st_h["display"][2] = plain_a["id_str"]
    toks_h, _ = _encode(st_h, GAME, 0)
    by_c = {t.card(): t for t in _by_type(toks_h, "card") if t["display"] == 1.0}
    assert by_c[idx[human_sp["id_str"]]]["human"] == 1.0
    assert by_c[idx[nonhuman_sp["id_str"]]]["human"] == 0.0
    assert by_c[idx[plain_a["id_str"]]]["human"] == 0.0
