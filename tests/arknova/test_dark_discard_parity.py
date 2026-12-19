from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import dinoboard_engine as engine
from conftest import get_test_model

sys.path.insert(0, str(Path(__file__).parent))
from arknova_checks import own_slots  # noqa: E402
from arknova_reference import BGA_PROMOS, GAME, card_index, cards, decode  # noqa: E402

CLASSES = 304
NUM_TOKENS = 308
TOKEN_DIM = 64
TOK_TRK = 307


def _setup_snap_pouch_discard(seed: int = 9):
    host = engine.ExternalHost(GAME, seed, "map0")
    st = json.loads(host.state_json())
    st["current"] = 1
    st["stack"] = [
        {"kind": "turn", "player": 1, "data": {}},
        {"kind": "discard_hand", "player": 0, "data": {"count": 1, "limit": None}},
        {"kind": "ab_pouch", "player": 0, "data": {"left": 1}},
        {"kind": "ab_snap", "player": 0, "data": {"left": 1}},
    ]
    raw = json.dumps(st)
    model = get_test_model(GAME)
    truths = [engine.GameSession(GAME, seed=seed, model_path=model) for _ in (0, 1)]
    for t in truths:
        t.load_external_state(raw)
    obs = [engine.GameSession(GAME, seed=seed + 10 + p, model_path=model) for p in (0, 1)]
    for p in (0, 1):
        obs[p].apply_initial_observation(p, truths[p].extract_initial_observation(p))
    return truths, obs


def _step(truths, obs, action: int):
    for p in (0, 1):
        trace = truths[p].apply_action_with_trace(action, p)
        obs[p].apply_observation(trace["action"], events=trace["events"], public_snapshot=trace["public_snapshot"])


def test_display_take_pouch_and_dark_discard_visibility_and_worlds():
    truths, obs = _setup_snap_pouch_discard(9)
    truth = truths[0]
    idx, table = card_index(), cards()
    core0 = json.loads(truth.get_state_dict()["core_json"])

    # 1. Face-up Display take (viz=1)
    take_opts = [(json.loads(k), atoms) for k, atoms in truth.external_options() if json.loads(k)[0] == "take"]
    taken_cid = core0["display"][take_opts[0][0][1]]
    taken_idx = idx[taken_cid]
    _step(truths, obs, take_opts[0][1][0])
    core = json.loads(truth.get_state_dict()["core_json"])
    assert taken_cid in core["players"][0]["public_hand"]
    assert ("hand", [0, taken_idx]) not in truth._hidden_slots(1)

    # 2. Secret Pouch tuck of another hand card -> taken_idx becomes maybe_tucked
    tuck_opts = [(json.loads(k), atoms) for k, atoms in truth.external_options() if json.loads(k)[0] == "tuck"]
    tuck_other = next(atoms[0] for key, atoms in tuck_opts if key[1] != taken_cid)
    _step(truths, obs, tuck_other)
    assert np.asarray(obs[1].belief_features(1), dtype=np.float32).reshape(NUM_TOKENS, TOKEN_DIM)[:CLASSES, 37].sum() > 0

    # 3. Dark hand discard of a third hand card -> hand_known & maybe_tucked cleared, discard slot owner-only
    disc_opts = [(json.loads(k), atoms) for k, atoms in truth.external_options() if json.loads(k)[0] == "discard"]
    disc_other = next(atoms[0] for key, atoms in disc_opts if key[1] != taken_cid)
    _step(truths, obs, disc_other)
    core = json.loads(truth.get_state_dict()["core_json"])
    assert core["players"][0]["public_hand"] == []
    assert ("hand", [0, taken_idx]) in truth._hidden_slots(1)
    assert np.asarray(obs[1].belief_features(1), dtype=np.float32).reshape(NUM_TOKENS, TOKEN_DIM)[:CLASSES, 37].sum() == 0.0

    d_slot = len(core["discard"]) - 1
    assert ("discard", [d_slot]) not in truth._hidden_slots(0)
    assert ("discard", [d_slot]) in truth._hidden_slots(1)

    # 4. 100 randomize_unseen worlds from opponent seat 1 & encoder regular-card conservation
    assert obs[1].current_player == 1
    res = obs[1].get_ai_action(simulations=100, world_cap=100, temperature=0.0, opponent_selection="prior")
    assert res["action"] in obs[1].get_legal_actions()
    toks = decode(obs[1]._encode(1)["features"])
    promos = bool(core.get("promos"))
    regular_totals = np.array([
        sum(not c["marine_world"] and c["type"] == t and (promos or c["id"] not in BGA_PROMOS) for c in table)
        for t in ("animal", "sponsor", "project")
    ])
    in_game_totals = np.array([sum(not c["marine_world"] and c["type"] == t for c in table)
                               for t in ("animal", "sponsor", "project")])
    from_enc = np.rint((toks[0]["discard_type"] + toks[2]["unseen_type"]) * in_game_totals).astype(int)
    vis = [idx[c] for c in ([x for x in core["display"] if x] + core["base_projects"] +
                            core["base_project_deck"] + core["projects"])] + list(own_slots(truth, 1)["hand"])
    vis_counts = np.array([sum(table[i]["type"] == t for i in vis) for t in ("animal", "sponsor", "project")])
    assert (from_enc + vis_counts == regular_totals).all()


def test_public_memory_dark_discard_and_roundtrip():
    truths, obs = _setup_snap_pouch_discard(14)
    truth = truths[0]
    idx = card_index()
    core0 = json.loads(truth.get_state_dict()["core_json"])
    take_opts = [(json.loads(k), atoms) for k, atoms in truth.external_options() if json.loads(k)[0] == "take"]
    taken_idx = idx[core0["display"][take_opts[0][0][1]]]
    _step(truths, obs, take_opts[0][1][0])

    tuck_opts = [atoms[0] for k, atoms in truth.external_options() if json.loads(k)[0] == "tuck"]
    _step(truths, obs, tuck_opts[0])

    hand_before = len(own_slots(truth, 0)["hand"])
    disc_opts = [atoms[0] for k, atoms in truth.external_options() if json.loads(k)[0] == "discard"]
    _step(truths, obs, disc_opts[0])

    snap0, snap1 = obs[0].get_belief_snapshot(), obs[1].get_belief_snapshot()
    assert snap0 == snap1
    assert snap0["dark_discards"] == [1, 0]
    assert snap0["last_dark_hand_before"] == [hand_before, 0]
    assert snap0["take_clock"] == 1
    assert snap0["public_take_dark_epoch"][taken_idx] == 1
    assert snap0["public_take_seq"][taken_idx] == 1
    tok1 = np.asarray(obs[1].belief_features(1), dtype=np.float32).reshape(NUM_TOKENS, TOKEN_DIM)
    assert float(tok1[TOK_TRK, 0]) == np.float32(1.0 / 15.0)
    assert float(tok1[TOK_TRK, 10:13].sum()) == 0.0
    assert float(tok1[TOK_TRK, 32:48].sum()) == 0.0

    # Round-trip via apply_initial_observation preserves PublicMemory
    rt = engine.GameSession(GAME, seed=77, model_path="")
    init_obs = truth.extract_initial_observation(0)
    init_obs.update(snap0)
    rt.apply_initial_observation(0, init_obs)
    assert rt.get_belief_snapshot() == snap0


def test_load_external_state_unknown_discard():
    host = engine.ExternalHost(GAME, 15, "map0")
    st = json.loads(host.state_json())
    known = [st["deck"].pop(), st["deck"].pop()]
    st["discard"] = known
    st["unknown_discard"] = 5
    st["current"] = 0
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]

    gs = engine.GameSession(GAME, seed=15, model_path=get_test_model(GAME))
    gs.load_external_state(json.dumps(st))
    core = json.loads(gs.get_state_dict()["core_json"])
    assert len(core["discard"]) == len(known) + 5
    h0 = {tuple(i) for name, i in gs._hidden_slots(0) if name == "discard"}
    h1 = {tuple(i) for name, i in gs._hidden_slots(1) if name == "discard"}
    assert len(h0) == 5 and h0 == h1
    res = gs.get_ai_action(simulations=100, world_cap=100, temperature=0.0, opponent_selection="prior")
    assert res["action"] in gs.get_legal_actions()
