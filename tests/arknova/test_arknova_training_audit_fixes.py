"""Regression tests for Ark Nova training correctness audit fixes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import dinoboard_engine as engine
from conftest import get_test_model

sys.path.insert(0, str(Path(__file__).parent))
from arknova_reference import BGA_PROMOS, GAME, card_index, cards, decode, layout, zoo_map  # noqa: E402

CLASSES = 304
NUM_TOKENS = 308
TOKEN_DIM = 64


def _base_mw_state(seed: int = 11, map_key: str = "map0") -> dict:
    host = engine.ExternalHost(GAME, seed, map_key)
    st = json.loads(host.state_json())
    st["current"] = 0
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    for p in (0, 1):
        st["players"][p]["slots"] = ["build", "cards", "sponsors", "association", "animals"]
        if len(st["players"][p]["final_cards"]) > 2:
            st["final_deck"].extend(st["players"][p]["final_cards"][2:])
            st["players"][p]["final_cards"] = st["players"][p]["final_cards"][:2]
    return st


def _bldg(bid: int, kind: str, size: int, cell_indices: list[int], name: str | None = None) -> dict:
    order = zoo_map("map0")["order"]
    return {
        "id": bid,
        "kind": kind,
        "size": size,
        "cells": [list(order[i]) for i in cell_indices],
        "occupied": False,
        "used": 0,
        "name": name,
        "extra_size": 0,
    }


def _sync_pair(st: dict, seed: int = 11, model: str = ""):
    raw = json.dumps(st)
    truths = [engine.GameSession(GAME, seed=seed, model_path=model) for _ in (0, 1)]
    obs = [engine.GameSession(GAME, seed=seed + 20 + p, model_path=model) for p in (0, 1)]
    for p in (0, 1):
        truths[p].load_external_state(raw)
        obs[p].apply_initial_observation(p, truths[p].extract_initial_observation(p))
    return truths, obs


def _step_pair(truths, obs, action: int) -> None:
    for p in (0, 1):
        tr = truths[p].apply_action_with_trace(action, p)
        obs[p].apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])


def _step_key(gs: engine.GameSession, key: str) -> None:
    opts = dict(gs.external_options())
    assert key in opts, f"key {key} not in legal options: {list(opts)[:10]}"
    for a in opts[key]:
        if gs.is_terminal:
            break
        if a in gs.get_legal_actions():
            gs.apply_action(a)


def test_encoder_synced_core_updates_discard_and_search_pet():
    """encode_features reads synced_core() so unpacked discard & ab_search_pet candidates encode accurately."""
    st = _base_mw_state(seed=13)
    pet_id = "519"
    for loc in ("deck", "display"):
        if pet_id in st[loc]:
            st[loc].remove(pet_id)
    for p in (0, 1):
        if pet_id in st["players"][p]["hand"]:
            st["players"][p]["hand"].remove(pet_id)
    st["discard"] = [pet_id]
    st["stack"] = [
        {"kind": "turn", "player": 0, "data": {}},
        {"kind": "ab_search_pet", "player": 0, "data": {}},
    ]

    truths, obs = _sync_pair(st, seed=13, model=get_test_model(GAME))
    res = obs[0].get_ai_action(simulations=16, world_cap=8, temperature=0.0, opponent_selection="prior")
    assert res["action"] in obs[0].get_legal_actions()

    toks = decode(obs[0]._encode(0)["features"])
    pub_tokens = [t for t in toks if t.type == "card" and t["public_list"] > 0.5]
    assert [t.card() for t in pub_tokens] == [card_index()[pet_id]]
    assert toks[0]["discard_type"][0] > 0.0
    assert np.isfinite(obs[0]._encode(0)["features"]).all()


def test_ab_scuba_hidden_from_opponent_encoded_for_owner_and_belief_pool():
    """ab_scuba hides cards from opponent, encodes public_list for owner, and preserves unseen pool."""
    st = _base_mw_state(seed=19)
    tbl = {str(c["id"]): c for c in cards()}
    sponsor_id = next(c for c in st["deck"] if tbl[c]["type"] == "sponsor" and not tbl[c]["marine_world"])
    others = [c for c in st["deck"] if c != sponsor_id and not tbl[c]["marine_world"]][:3]
    scuba_cards = [sponsor_id] + others
    for c in scuba_cards:
        st["deck"].remove(c)
    st["current"] = 1
    st["stack"] = [
        {"kind": "turn", "player": 1, "data": {}},
        {"kind": "ab_scuba", "player": 0, "data": {"cards": scuba_cards}},
    ]

    model = get_test_model(GAME)
    truths, obs = _sync_pair(st, seed=19, model=model)
    truth = truths[0]
    idx = card_index()

    assert not any(t.type == "card" and t["public_list"] > 0.5 for t in decode(truth._encode(1)["features"]))
    owner_pub = [t for t in decode(truth._encode(0)["features"]) if t.type == "card" and t["public_list"] > 0.5]
    assert [t.card() for t in owner_pub] == [idx[c] for c in scuba_cards]
    assert owner_pub[0].anchor == layout().anchors["public_list"][0]
    take_key = json.dumps(["take", sponsor_id], separators=(",", ":"))
    take_atom = dict(truth.external_options())[take_key][0]
    assert take_atom in truth.get_legal_actions()

    bf1 = np.asarray(obs[1].belief_features(1), dtype=np.float32)
    assert bf1.shape == (NUM_TOKENS * TOKEN_DIM,) and np.all(np.isfinite(bf1))
    _step_pair(truths, obs, take_atom)

    # After resolving ab_scuba, opponent perspective belief + encoder conserve all regular cards.
    res1 = obs[1].get_ai_action(simulations=16, world_cap=8, temperature=0.0, opponent_selection="prior")
    assert res1["action"] in obs[1].get_legal_actions()
    toks1 = decode(obs[1]._encode(1)["features"])
    table = cards()
    promos = bool(st.get("promos"))
    regular_totals = np.array([
        sum(not c["marine_world"] and c["type"] == t and (promos or c["id"] not in BGA_PROMOS) for c in table)
        for t in ("animal", "sponsor", "project")
    ])
    in_game_totals = np.array([sum(not c["marine_world"] and c["type"] == t for c in table)
                               for t in ("animal", "sponsor", "project")])
    from_enc = np.rint((toks1[0]["discard_type"] + toks1[2]["unseen_type"]) * in_game_totals).astype(int)
    core = json.loads(truth.get_state_dict()["core_json"])
    vis = [idx[c] for c in ([x for x in core["display"] if x] + core["base_projects"] +
                            core["base_project_deck"] + core["projects"] +
                            core["players"][0]["public_hand"] + st["players"][1]["hand"])]
    vis_counts = np.array([sum(table[i]["type"] == t for i in vis) for t in ("animal", "sponsor", "project")])
    assert (from_enc + vis_counts == regular_totals).all()


def test_khand_discard_prefix_preserves_owner_hash_and_masks_opponent():
    """kHandDiscard prefix remains visible in owner hash/roundtrip and masked in opponent hash."""
    st = _base_mw_state(seed=23)
    hand = st["players"][0]["hand"][:3]
    assert len(hand) >= 2
    st["stack"] = [
        {"kind": "turn", "player": 0, "data": {}},
        {"kind": "discard_hand", "player": 0, "data": {"count": 2, "limit": None}},
    ]

    truths_a, obs_a = _sync_pair(st, seed=23)
    truths_b, obs_b = _sync_pair(st, seed=23)
    opts_a = {json.loads(k)[1]: atoms[0] for k, atoms in truths_a[0].external_options()
              if json.loads(k)[0] == "discard"}
    opts_b = {json.loads(k)[1]: atoms[0] for k, atoms in truths_b[0].external_options()
              if json.loads(k)[0] == "discard"}
    _step_pair(truths_a, obs_a, opts_a[hand[0]])
    _step_pair(truths_b, obs_b, opts_b[hand[1]])

    assert truths_a[0].state_hash_for_perspective(0) != truths_b[0].state_hash_for_perspective(0)
    assert truths_a[1].state_hash_for_perspective(1) == truths_b[1].state_hash_for_perspective(1)
    assert obs_a[0].state_hash_for_perspective(0) != obs_b[0].state_hash_for_perspective(0)

    rt_a = engine.GameSession(GAME, seed=99, model_path="")
    rt_b = engine.GameSession(GAME, seed=99, model_path="")
    rt_a.apply_initial_observation(0, obs_a[0].extract_initial_observation(0))
    rt_b.apply_initial_observation(0, obs_b[0].extract_initial_observation(0))
    assert rt_a.state_hash_for_perspective(0) != rt_b.state_hash_for_perspective(0)
    assert rt_a.get_legal_actions() == obs_a[0].get_legal_actions()


def test_json_import_null_hand_slots_and_hand_size():
    """Importing JSON with null entries in hand and explicit hand_size preserves hand size safely."""
    st = _base_mw_state(seed=29)
    tbl = {str(c["id"]): c for c in cards()}
    reg0 = next(c for c in st["players"][0]["hand"] if not tbl[c]["marine_world"])
    reg1 = next(c for c in st["players"][1]["hand"] if not tbl[c]["marine_world"])
    st["players"][0]["hand"].remove(reg0)
    st["players"][1]["hand"].remove(reg1)
    st["players"][0]["hand"] = [None] + st["players"][0]["hand"]
    st["players"][1]["hand"] = [None, None, reg1]
    st["players"][1]["hand_size"] = 8
    st["deck"].append(reg0)

    gs = engine.GameSession(GAME, seed=29, model_path=get_test_model(GAME))
    gs.load_external_state(json.dumps(st))
    opp_tok = next(t for t in decode(gs._encode(0)["features"]) if t.type == "player" and t["opponent"] > 0.5)
    assert round(opp_tok["hand_size"] * 20) == 8
    res = gs.get_ai_action(simulations=16, world_cap=8, temperature=0.0, opponent_selection="prior")
    assert res["action"] in gs.get_legal_actions()


def test_ab_recon_place_json_roundtrip():
    """ab_recon_place stack frame round-trips through JSON without losing placement state."""
    st = _base_mw_state(seed=31)
    st["players"][0]["money"] = 60
    st["players"][0]["upgraded"] = ["build", "sponsors"]
    st["players"][0]["hand"] = ["280"]
    st["players"][0]["buildings"] = [
        _bldg(0, "enclosure", 2, [3, 9]),
        _bldg(1, "small_aquarium", 2, [4, 7]),
    ]

    gs = engine.GameSession(GAME, seed=31, model_path="")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["act","sponsors",0]')
    _step_key(gs, '["play","280"]')
    while json.loads(gs.get_state_dict()["core_json"])["stack"][-1]["kind"] == "ab_recon_remove":
        _step_key(gs, '["recon_remove",0]')

    mid_json = gs.get_state_dict()["core_json"]
    mid = json.loads(mid_json)
    assert mid["stack"][-1]["kind"] == "ab_recon_place"

    rt = engine.GameSession(GAME, seed=31, model_path="")
    rt.load_external_state(mid_json)
    assert json.loads(rt.get_state_dict()["core_json"])["stack"] == mid["stack"]
    for _ in range(10):
        c = json.loads(rt.get_state_dict()["core_json"])
        if c["stack"] and c["stack"][-1]["kind"] == "turn":
            break
        opts = [k for k, _ in rt.external_options()]
        _step_key(rt, '["skip"]' if '["skip"]' in opts else opts[0])
    assert json.loads(rt.get_state_dict()["core_json"])["stack"][-1]["kind"] == "turn"


def test_three_aquarium_play_split_preserves_three_parts():
    """play_split across 3 aquariums keeps all 3 (building, spaces) pairs in options and housing."""
    st = _base_mw_state(seed=37)
    st["players"][0]["money"] = 60
    st["players"][0]["upgraded"] = ["animals"]
    st["players"][0]["hand"] = ["543"]  # Coastal Manta Ray: kAquarium=4, kReqAnimalsII
    st["players"][0]["buildings"] = [
        _bldg(0, "small_aquarium", 2, [4, 7]),
        _bldg(1, "small_aquarium", 2, [14, 21]),
        _bldg(2, "unique", 2, [29, 30], "279"),
    ]

    gs = engine.GameSession(GAME, seed=37, model_path="")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["act","animals",0]')
    split_keys = [k for k, _ in gs.external_options()
                  if json.loads(k)[0] == "play_split" and json.loads(k)[1] == "543"]
    assert any(len(json.loads(k)) == 8 for k in split_keys), split_keys
    k3 = next(k for k in split_keys if len(json.loads(k)) == 8)
    _step_key(gs, k3)

    after = json.loads(gs.get_state_dict()["core_json"])
    used_list = [b["used"] for b in after["players"][0]["buildings"]]
    assert sum(used_list) == 4 and all(u > 0 for u in used_list), used_list
    assert "543" in after["players"][0]["zoo_cards"]


def test_s279_underwater_tunnel_grants_water_adjacency():
    """S279 Underwater Tunnel satisfies water adjacency even on cells with 0 map water neighbors."""
    st = _base_mw_state(seed=41)
    st["players"][0]["money"] = 60
    st["players"][0]["upgraded"] = ["animals"]
    st["players"][0]["hand"] = ["554"]  # African Penguin: kAquarium=2, enc_water=1, enc_rock=1
    st["players"][0]["buildings"] = [
        _bldg(0, "unique", 2, [29, 30], "279"),  # rock neighbor only, 0 water neighbors
    ]

    gs = engine.GameSession(GAME, seed=41, model_path="")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["act","animals",0]')
    while json.loads(gs.get_state_dict()["core_json"])["stack"][-1]["kind"] != "turn":
        _step_key(gs, next(k for k, _ in gs.external_options()))
    after = json.loads(gs.get_state_dict()["core_json"])
    assert "554" in after["players"][0]["zoo_cards"]


def test_venom_low_money_does_not_block_and_extra_action_charges_once():
    """Venom with <2 money does not block actions, and an extra_action in the same turn is not double-charged."""
    st = _base_mw_state(seed=43)
    st["players"][0]["slots"] = ["sponsors", "cards", "build", "association", "animals"]
    st["players"][0]["money"] = 1
    st["players"][0]["action_tokens"] = {"cards": ["venom"]}
    gs = engine.GameSession(GAME, seed=43, model_path="")
    gs.load_external_state(json.dumps(st))
    opts = {k for k, _ in gs.external_options()}
    assert '["act","cards",0]' in opts and '["act","sponsors",0]' in opts

    st["players"][0]["money"] = 5
    st["stack"] = [
        {"kind": "turn_end", "player": 0, "data": {"phase": 1}},
        {"kind": "extra_action", "player": 0, "data": {"actions": ["sponsors"], "optional": False, "owner": 0}},
    ]
    st["turn"] = {"action": "association", "xtoken": False, "strength": 1, "base_strength": 1, "after": [], "outer": None}
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["act","sponsors",0]')
    while json.loads(gs.get_state_dict()["core_json"])["stack"][-1]["kind"] != "turn":
        _step_key(gs, next(k for k, _ in gs.external_options()))
    after = json.loads(gs.get_state_dict()["core_json"])
    assert after["players"][0]["money"] == 4, f"Expected single 2-coin Venom fee, got {after['players'][0]['money']}"
