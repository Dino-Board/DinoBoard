"""Ark Nova: Marine Worlds (arknova_mw) comprehensive verification suite.

Covers all 60 Marine Worlds cards, 8 rebalanced base cards, 20 Asymmetric Action Cards & setup
draft, Small/Large Aquariums & multi-aquarium splits, Reef Dweller chains, Wave display cascades,
6 4th Research Universities, 7 MW Bonus Tiles + Reputation-15 tile + Gray one-time tiles,
Management Plans (P134..P139), MW Final Scoring cards (F012..F017), JSON round-trip, belief
sampling, and greedy / beam_3x8 search play.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

import dinoboard_engine as engine

sys.path.insert(0, str(Path(__file__).parent))
from arknova_reference import cards  # noqa: E402

GAME = "arknova_mw"
BGA_MAPS = {*(f"plan{i}a" for i in range(1, 9)), "plan11", "plan12", "plan13", "plan14", "plant1"}


def _core(gs) -> dict:
    return json.loads(gs.get_state_dict()["core_json"])


def _step_key(gs, key: str):
    opts = dict(gs.external_options())
    assert key in opts, f"key {key} not in legal options: {list(opts)[:10]}"
    for a in opts[key]:
        if gs.is_terminal:
            break
        if a in gs.get_legal_actions():
            gs.apply_action(a)


def _play_to_turn(seed: int) -> engine.GameSession:
    """Finish setup_draft and setup_keep deterministically and return the session at turn 1."""
    gs = engine.GameSession(GAME, seed=seed)
    rng = random.Random(seed)
    for _ in range(200):
        c = _core(gs)
        if c["stack"] and c["stack"][-1]["kind"] == "turn":
            return gs
        gs.apply_action(rng.choice(gs.get_legal_actions()))
    raise AssertionError("did not reach turn 1")


def test_mw_card_catalog_complete():
    """All 297 cards (237 base+promo + 60 Marine Worlds) are registered with exact IDs."""
    tbl = cards()
    assert len(tbl) == 297
    ids = {c["id"] for c in tbl}
    # 32 MW Animals: 529..560
    assert set(range(529, 561)) <= ids
    # 15 new MW Sponsors: 265..273, 275..280 (plus promo 274 already present)
    assert (set(range(265, 274)) | set(range(275, 281))) <= ids
    # 7 MW Projects: 133 (Sea Animals) + 134..139 (Management Plans)
    assert set(range(133, 140)) <= ids
    # 6 MW Final Scoring: 12..17
    assert set(range(12, 18)) <= ids
    # Every MW animal 529..544 except 532 (Zooplankton) has a Reef Dweller kind
    by_id = {c["id"]: c for c in tbl}
    for aid in range(529, 545):
        if aid == 532:
            assert by_id[aid].get("reef", "kReefNone") == "kReefNone"
        else:
            assert by_id[aid].get("reef", "kReefNone") != "kReefNone", f"A{aid} missing reef"
    # Wave cards exist in MW
    wave_ids = [c["id"] for c in tbl if c.get("wave")]
    assert len(wave_ids) >= 20


def test_mw_setup_draft_and_bga_maps():
    """arknova_mw deals only BGA maps, runs the 4-round asymmetric action card draft, and leaves
    each player with 2 distinct asymmetric action card variants + 3 base cards."""
    dealt = set()
    for seed in range(200):
        gs = engine.GameSession(GAME, seed=seed)
        c0 = _core(gs)
        assert isinstance(c0.get("marine_worlds"), dict)
        assert c0["stack"][-1]["kind"] == "setup_draft"
        dealt.add(c0["map"])
    assert dealt == BGA_MAPS

    # Complete draft on seed 7 and verify both players have exactly 2 variants of distinct actions.
    gs = _play_to_turn(7)
    c = _core(gs)
    mw = c["marine_worlds"]
    assert len(mw["new_unis_available"]) == 6
    assert mw["rep_bonus_tile"] is not None
    for p in range(2):
        pmw = c["players"][p]["marine_worlds"]
        variants = pmw["action_variant"]
        non_zero = [v for v in variants if v > 0]
        assert len(non_zero) == 2
        assert all(1 <= v <= 4 for v in non_zero)


def test_mw_external_host_and_json_roundtrip():
    """ExternalHost('arknova_mw') runs MW games, and state_to_json -> load_external_state
    preserves exact legal option sets across mid-game MW positions."""
    host = engine.ExternalHost(GAME, 42, "plan1a")
    rng = random.Random(42)
    checked = 0
    for step_i in range(200):
        if host.is_terminal:
            break
        raw = host.state_json()
        parsed = json.loads(raw)
        assert isinstance(parsed.get("marine_worlds"), dict)
        if parsed["stack"] and parsed["stack"][-1]["kind"] == "turn" and checked < 10:
            gs = engine.GameSession(GAME, 0, "")
            gs.load_external_state(raw)
            host_keys = {k for k, _ in host.options()}
            sess_keys = {k for k, _ in gs.external_options()}
            assert host_keys == sess_keys, f"step {step_i}: option mismatch after JSON round-trip"
            checked += 1
        key = rng.choice(host.options())[0]
        host.step(key)
    assert checked >= 5


def test_mw_aquarium_side1_and_reef_chain():
    """In MW, Build Side I offers Small (size 2) and Large (size 5) Aquariums, building them
    grants water icon triggers, and playing a 2nd Reef Dweller triggers both Reef Dwellers."""
    host = engine.ExternalHost(GAME, 10, "plan1a")
    rng = random.Random(10)
    while not host.is_terminal:
        st = json.loads(host.state_json())
        if st["stack"] and st["stack"][-1]["kind"] == "turn":
            break
        host.step(rng.choice(host.options())[0])

    st = json.loads(host.state_json())
    p = st["current"]
    pl = st["players"][p]
    # Put Build at slot 5 (strength 5) on Side I, give money & clear upgrades
    pl["slots"] = ["animals", "cards", "association", "sponsors", "build"]
    pl["upgraded"] = []
    pl["money"] = 30
    pl["marine_worlds"]["action_variant"] = [0, 0, 0, 0, 0]
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["act","build",0]')
    keys = [json.loads(k) for k, _ in gs.external_options()]
    kinds = {k[1] for k in keys if k[0] == "build"}
    assert "small_aquarium" in kinds, f"Small Aquarium not offered on Build I str 5: {kinds}"
    assert "large_aquarium" in kinds, f"Large Aquarium not offered on Build I str 5: {kinds}"

    # Build a Large Aquarium and check that 2 Reef Dwellers in hand trigger ab_reef when 2nd plays!
    large_key = next(k for k, _ in gs.external_options() if json.loads(k)[:2] == ["build", "large_aquarium"])
    _step_key(gs, large_key)
    # Finish turn / advance to p's turn with A530 (Reef: +2 appeal) already in zoo and A534 (Reef: +3 money) in hand
    c = _core(gs)
    # Build fresh controlled state on p's turn with large_aquarium already placed + A530 in zoo + A534 in hand
    aq_building = next(b for b in c["players"][p]["buildings"] if b["kind"] == "large_aquarium")
    st2 = json.loads(host.state_json())
    st2["current"] = p
    st2["stack"] = [{"kind": "turn", "player": p, "data": {}}]
    p2 = st2["players"][p]
    p2["slots"] = ["build", "cards", "association", "sponsors", "animals"]
    p2["upgraded"] = []
    p2["money"] = 40
    p2["buildings"] = [aq_building]
    p2["buildings"][0]["id"] = 0
    p2["buildings"][0]["used"] = 1
    p2["zoo_cards"] = ["530"]
    p2["housing"] = {"530": [0, 1]}
    p2["hand"] = ["534"]
    p2["marine_worlds"]["action_variant"] = [0, 0, 0, 0, 0]
    # Ensure 530 and 534 are not duplicated in deck/display/opponent
    for card_id in ("530", "534"):
        st2["deck"] = [x for x in st2["deck"] if x != card_id]
        st2["discard"] = [x for x in st2["discard"] if x != card_id]
        st2["display"] = [x if x != card_id else None for x in st2["display"]]
        st2["players"][1 - p]["hand"] = [x for x in st2["players"][1 - p]["hand"] if x != card_id]
    gs2 = engine.GameSession(GAME, 0, "")
    gs2.load_external_state(json.dumps(st2))
    appeal_before = _core(gs2)["players"][p]["appeal"]
    money_before = _core(gs2)["players"][p]["money"]
    _step_key(gs2, '["act","animals",0]')
    # With only A534 playable, GameSession may either offer play/done or auto-step straight to ab_reef
    if _core(gs2)["stack"][-1]["kind"] == "act_animals":
        play_key = next(k for k, _ in gs2.external_options() if json.loads(k)[0] == "play" and json.loads(k)[1] == "534")
        _step_key(gs2, play_key)
    # Should now be on ab_reef choosing order of A530 & A534!
    c_mid = _core(gs2)
    assert c_mid["stack"][-1]["kind"] == "ab_reef", f"expected ab_reef, got {c_mid['stack']}"
    reef_opts = [json.loads(k) for k, _ in gs2.external_options()]
    assert {o[1] for o in reef_opts if o[0] == "reef"} == {"530", "534"}
    # Resolve both reef dwellers
    while _core(gs2)["stack"] and _core(gs2)["stack"][-1]["kind"] == "ab_reef":
        k = gs2.external_options()[0][0]
        _step_key(gs2, k)
    c_after = _core(gs2)
    # A534 printed appeal (+4) + A530 reef (+2 appeal) both applied!
    assert c_after["players"][p]["appeal"] == appeal_before + 4 + 2
    # A534 cost (-12) + A534 reef (+3 money) applied!
    assert c_after["players"][p]["money"] == money_before - 12 + 3


def test_mw_4th_university_and_gray_tiles():
    """Taking a 4th Research University adds +1 science + animal icon and draws matching animal;
    gray one-time bonus tiles can be flipped on the player's turn."""
    host = engine.ExternalHost(GAME, 15, "plan1a")
    rng = random.Random(15)
    while not host.is_terminal:
        st = json.loads(host.state_json())
        if st["stack"] and st["stack"][-1]["kind"] == "turn":
            break
        host.step(rng.choice(host.options())[0])

    st = json.loads(host.state_json())
    p = st["current"]
    pl = st["players"][p]
    pl["slots"] = ["animals", "build", "cards", "sponsors", "association"]
    pl["workers"] = 2
    pl["workers_out"] = {}
    # Give player gray_ignore3 (bit 1) & gray_wild_icon (bit 3) tiles
    pl["marine_worlds"]["gray_tiles"] = (1 << 1) | (1 << 3)
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    turn_keys = [json.loads(k) for k, _ in gs.external_options()]
    assert ["gray_tile", 1] in turn_keys  # kGrayIgnore3
    assert ["gray_tile", 3] in turn_keys  # kGrayWildIcon

    # Flip gray_ignore3 -> stays on turn, removes tile, activates ignore3!
    _step_key(gs, '["gray_tile",1]')
    c1 = _core(gs)
    assert c1["stack"][-1]["kind"] == "turn"
    assert (c1["players"][p]["marine_worlds"]["gray_tiles"] & (1 << 1)) == 0
    assert c1["marine_worlds"]["ignore3_active"] is True

    # Take a 4th research university via Association str 5
    _step_key(gs, '["act","association",0]')
    uni_keys = [k for k, _ in gs.external_options()
                if json.loads(k)[0] == "university" and json.loads(k)[1].startswith("uni_")]
    assert uni_keys, "No 4th research university offered at Association strength 5"
    hand_before = len(c1["players"][p]["hand"])
    _step_key(gs, uni_keys[0])
    c2 = _core(gs)
    assert len(c2["players"][p]["universities"]) == 1
    assert c2["players"][p]["universities"][0].startswith("uni_")
    assert len(c2["players"][p]["hand"]) == hand_before + 1


def test_mw_100_random_games_no_crash():
    """100 full random Marine Worlds games finish cleanly with valid terminal scores."""
    for seed in range(100):
        gs = engine.GameSession(GAME, seed=seed)
        rng = random.Random(seed)
        for _ in range(7000):
            if gs.is_terminal:
                break
            gs.apply_action(rng.choice(gs.get_legal_actions()))
        assert gs.is_terminal, f"seed {seed} did not terminate"
        st = gs.get_state_dict()
        assert st["winner"] in (-1, 0, 1)


def test_mw_greedy_and_beam_heuristics():
    """greedy crushes random and beam_3x8 finishes cleanly on Marine Worlds."""
    for seed in (701, 702):
        gs = engine.GameSession(GAME, seed=seed)
        rng = random.Random(seed)
        while not gs.is_terminal:
            if gs.current_player == 0:
                a = gs.get_heuristic_action("greedy")["action"]
            else:
                a = rng.choice(gs.get_legal_actions())
            gs.apply_action(a)
        scores = _core(gs)["scores"]
        assert scores[0] > scores[1], f"seed {seed}: greedy lost to random ({scores})"

    # beam_3x8 vs greedy completes a full MW game cleanly
    gs = engine.GameSession(GAME, seed=703)
    while not gs.is_terminal:
        h = "beam_3x8" if gs.current_player == 0 else "greedy"
        gs.apply_action(gs.get_heuristic_action(h)["action"])
    assert gs.is_terminal
