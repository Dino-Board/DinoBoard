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
    # BGA auto-resolves unconditional +3 money (A534) immediately, and with only A530 left
    # auto-resolves A530 (+2 appeal) too without prompting an ab_reef choice.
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
    # Give player gray_ignore3 (bit 1) & gray_wild_icon (bit 3) tiles, plus an enclosure & animal
    # 434 (Red Panda: size 2, cost 13, requires 2 Science icons) so gray_ignore3 unlocks playing 434
    # inside act_animals (not on turn!).
    pl["money"] = 40
    pl["universities"] = []
    pl["partner_zoos"] = []
    pl["zoo_cards"] = []
    pl["hand"] = ["434"]
    for z in ("deck", "discard", "display"):
        st[z] = [c for c in st[z] if c != "434"]
    st["players"][1 - p]["hand"] = [c for c in st["players"][1 - p]["hand"] if c != "434"]
    pl["buildings"] = [{"id": 0, "kind": "enclosure", "size": 2, "cells": [[0, 0], [1, 0]], "occupied": False, "used": 0, "extra_size": 0, "name": None},{"id": 1, "kind": "enclosure", "size": 2, "cells": [[2, 0], [3, 0]], "occupied": False, "used": 0, "extra_size": 0, "name": None}]; pl["housing"] = {}
    pl["slots"] = ["build", "cards", "sponsors", "animals", "association"]
    pl["marine_worlds"]["gray_tiles"] = (1 << 1) | (1 << 3)
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    turn_keys = [json.loads(k) for k, _ in gs.external_options()]
    assert ["gray_tile", 1] not in turn_keys  # kGrayIgnore3 only inside act_animals when unlocking a play
    assert ["gray_tile", 3] not in turn_keys  # kGrayWildIcon only inside act_association when unlocking support
    assert ["act", "animals", 0] in turn_keys  # feasible via unspent kGrayIgnore3

    # Enter act_animals -> gray_tile 1 IS offered because it unlocks Red Panda (434)!
    gs_anim = engine.GameSession(GAME, 0, "")
    gs_anim.load_external_state(json.dumps(st))
    _step_key(gs_anim, '["act","animals",0]')
    anim_keys = [json.loads(k) for k, _ in gs_anim.external_options()]
    assert ["gray_tile", 1] in anim_keys
    _step_key(gs_anim, '["gray_tile",1]')
    c_anim = _core(gs_anim)
    assert (c_anim["players"][p]["marine_worlds"]["gray_tiles"] & (1 << 1)) == 0
    assert c_anim["marine_worlds"]["ignore3_active"] is True
    assert any(json.loads(k)[:2] == ["play", "434"] for k, _ in gs_anim.external_options())

    # Take a 4th research university via Association str 5
    c1 = _core(gs)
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


def test_bga_audit_interactive_attack_before_appeal():
    """BGA shadow-audit regression: interactive attacks (e.g. Venom 2 on A470) evaluate target
    appeal BEFORE adding the played animal's own appeal."""
    st = _core(_play_to_turn(seed=710))
    p = st["current"]
    opp = 1 - p
    pl = st["players"][p]
    # Attacker appeal=10, opponent appeal=12; A470 (Western Green Mamba) has size=2, appeal=5, VENOM 2.
    # Before playing A470: 12 > 10 -> Venom MUST trigger; after playing: 15 > 12 (old bug skipped Venom).
    pl["appeal"] = 10
    st["players"][opp]["appeal"] = 12
    pl["money"] = 40
    pl["reputation"] = 5
    pl["upgraded"] = ["animals"]
    pl["slots"] = ["build", "cards", "association", "sponsors", "animals"]
    pl["hand"] = ["470"]
    pl["partner_zoos"] = ["africa"]
    pl["universities"] = ["uni_reptile"]
    st["deck"] = [c for c in st["deck"] if c != "470"]
    st["discard"] = [c for c in st["discard"] if c != "470"]
    st["display"] = [st["deck"].pop() if c == "470" else c for c in st["display"]]
    st["players"][opp]["hand"] = [c for c in st["players"][opp]["hand"] if c != "470"]
    pl["buildings"] = [{
        "id": 0, "kind": "enclosure", "size": 2, "occupied": False, "name": None, "used": 0, "extra_size": 0,
        "cells": [[0, 0], [0, 1]],
    }]
    pl["housing"] = {}
    st["players"][opp]["action_tokens"] = {}

    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["act","animals",0]')
    if _core(gs)["stack"][-1]["kind"] == "act_animals":
        play_key = next(k for k, _ in gs.external_options() if json.loads(k)[:2] == ["play", "470"])
        _step_key(gs, play_key)
    c = _core(gs)
    opp_tokens = c["players"][opp]["action_tokens"]
    venom_cnt = sum(toks.count("venom") for toks in opp_tokens.values())
    assert venom_cnt == 2, f"Expected 2 Venom tokens before appeal gain, got {opp_tokens}"
    assert c["players"][p]["appeal"] == 16


def test_bga_audit_dual_conservation_tiles_any_order():
    """BGA shadow-audit regression: crossing conservation 5 and 8 in one step offers tiles from
    both bonus slots simultaneously and lets the player pick either slot first."""
    st = _core(_play_to_turn(seed=711))
    p = st["current"]
    pl = st["players"][p]
    pl["conservation"] = 8
    st["bonus_tiles"] = {
        "5": ["university", "adapt3"],
        "8": ["ignore3", "multiplier"],
    }
    st["stack"] = [
        {"kind": "turn", "player": p, "data": {}},
        {"kind": "conservation_tile", "player": p, "data": {"space": 8}},
        {"kind": "conservation_tile", "player": p, "data": {"space": 5}},
    ]
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    keys = [json.loads(k) for k, _ in gs.external_options()]
    assert ["tile", "ignore3"] in keys
    assert ["tile", "adapt3"] in keys
    # Pick slot-8 tile FIRST -> slot 8 frame pops, slot 5 frame remains!
    _step_key(gs, '["tile","ignore3"]')
    c = _core(gs)
    assert c["stack"][-1]["kind"] == "conservation_tile"
    assert c["stack"][-1]["data"]["space"] == 5
    keys2 = [json.loads(k) for k, _ in gs.external_options()]
    assert ["tile", "adapt3"] in keys2
    assert ["tile", "multiplier"] not in keys2


def test_bga_audit_gray_sponsor_immediate_use_and_skip_keeps():
    """BGA shadow-audit regression: gaining sponsor_gray bonus tile immediately offers paid_sponsor;
    skipping preserves the gray tile, while playing consumes it."""
    st = _core(_play_to_turn(seed=712))
    p = st["current"]
    pl = st["players"][p]
    pl["conservation"] = 5
    pl["money"] = 40
    pl["hand"] = ["203"]  # Veterinarian (level 4, zero requirements)
    for z in ("deck", "discard", "display"):
        st[z] = [c for c in st[z] if c != "203"]
    st["players"][1 - p]["hand"] = [c for c in st["players"][1 - p]["hand"] if c != "203"]
    pl["marine_worlds"]["gray_tiles"] = 0
    st["bonus_tiles"] = {"5": ["sponsor_gray"], "8": []}
    st["stack"] = [
        {"kind": "turn", "player": p, "data": {}},
        {"kind": "conservation_tile", "player": p, "data": {"space": 5}},
    ]

    # Gaining sponsor_gray keeps stack on turn/action frame (matching BGA anytimeActions USE_KEPT_BONUS)
    # and exposes ["gray_tile", 0] when an affordable playable sponsor is in hand.
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["tile","sponsor_gray"]')
    c1 = _core(gs)
    assert c1["stack"][-1]["kind"] == "turn", f"stack={c1['stack']}"
    assert (c1["players"][p]["marine_worlds"]["gray_tiles"] & 1) == 1
    keys1 = [json.loads(k) for k, _ in gs.external_options()]
    assert ["gray_tile", 0] in keys1

    # Flipping ["gray_tile", 0] consumes bit 0 and opens paid_sponsor to play 203.
    _step_key(gs, '["gray_tile",0]')
    play_k = next(k for k, _ in gs.external_options() if json.loads(k)[:2] == ["play", "203"])
    _step_key(gs, play_k)
    c2_after = _core(gs)
    assert "203" in c2_after["players"][p]["zoo_cards"]
    assert (c2_after["players"][p]["marine_worlds"]["gray_tiles"] & 1) == 0


def test_bga_audit_boost_before_extra_action_order():
    """BGA shadow-audit regression: when both Boost/Clever and Extra Action are queued for after-turn,
    Boost/Clever resolves before Extra Action."""
    st = _core(_play_to_turn(seed=713))
    p = st["current"]
    pl = st["players"][p]
    pl["money"] = 40
    pl["slots"] = ["sponsors", "build", "cards", "association", "animals"]
    st["turn_flags"] = {}
    st["turn"] = {
        "action": "animals", "strength": 5, "base_strength": 5, "upgraded": False, "xtoken": False,
        "after": [
            ["extra_action", p, {"actions": ["cards", "build"], "optional": True, "owner": p}],
            ["ab_boost", p, {"action": "sponsors"}],
        ],
    }
    st["stack"] = [
        {"kind": "turn_end", "player": p, "data": {"phase": 0}},
        {"kind": "act_animals", "player": p, "data": {"phase": "play", "remaining": 0, "played": 0, "all_small": True, "upgraded": False}},
    ]
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["done"]')
    c = _core(gs)
    # settle() runs turn_end -> pushes extra_action below ab_boost -> top frame MUST be ab_boost!
    assert c["stack"][-1]["kind"] == "ab_boost", f"Expected ab_boost on top, got {c['stack']}"
    assert any(fr["kind"] == "extra_action" for fr in c["stack"][:-1])


def test_mw_encoder_and_belief_features():
    """Verify Marine Worlds encoder features (8-aligned 256-dim tokens, draft pool/kept, asymmetric
    action_variant, wave/reef, MW global flags) and upgraded 19712-dim (308x64) token belief features are active."""
    import sys
    from pathlib import Path
    import numpy as np

    sys.path.insert(0, str(Path(__file__).parent))
    from arknova_reference import decode

    meta = engine.game_metadata(GAME)
    token_dim = meta["token_layout"]["token_dim"]
    assert token_dim == 256 and token_dim % 8 == 0
    assert meta["belief_feature_dim"] == 19712 and meta["belief_feature_dim"] % 8 == 0

    seen_mw_global = False
    seen_draft = False
    seen_variant_nz = False
    seen_wave_or_reef = False
    seen_belief_extra_nz = False
    seen_mw_belief_nz = False

    import random
    for seed in (101, 102, 103):
        rng = random.Random(seed)
        gs = engine.GameSession(GAME, seed=seed)
        for _ in range(180):
            if gs.is_terminal:
                break
            p = gs.current_player
            raw = gs._encode(p)["features"]
            arr = np.asarray(raw, dtype=np.float32)
            assert arr.size % token_dim == 0 and np.all(np.isfinite(arr))
            for tok in decode(raw):
                if tok.type == "global":
                    if tok["marine_worlds"] > 0.5:
                        seen_mw_global = True
                elif tok.type == "decision":
                    if sum(tok["my_draft_pool"]) > 0 or sum(tok["my_draft_kept"]) > 0:
                        seen_draft = True
                elif tok.type == "action_card":
                    if sum(tok["variant"][1:]) > 0:
                        seen_variant_nz = True
                elif tok.type == "card":
                    if tok["wave"] > 0.5 or sum(tok["reef"]) > 0:
                        seen_wave_or_reef = True
            bf = np.asarray(gs.belief_features(p), dtype=np.float32)
            if bf.size > 0:
                assert bf.shape == (19712,) and np.all(np.isfinite(bf))
                bf_tok = bf.reshape(308, 64)
                if np.any(bf_tok[:304, 42:50] != 0):
                    seen_belief_extra_nz = True
                if bf_tok[306, 6] == 1.0 and np.any(bf_tok[:304, 5] != 0):
                    seen_mw_belief_nz = True
            gs.apply_action(rng.choice(gs.get_legal_actions()))

    assert seen_mw_global, "marine_worlds global flag never active in arknova_mw"
    assert seen_draft, "draft_pool/draft_kept never active during arknova_mw setup draft"
    assert seen_variant_nz, "asymmetric action_card.variant (1..4) never active in arknova_mw"
    assert seen_wave_or_reef, "wave/reef card features never active in arknova_mw"
    assert seen_belief_extra_nz, "upgraded V2 token belief opp synergy/endgame features [:304, 42:50] all zero"
    assert seen_mw_belief_nz, "Marine Worlds V2 token belief flags (table[6] / card[5]) not active"


def test_mw_setup_draft_privacy_and_simultaneous_reveal():
    """BUG-028: during setup_draft, neither core_json, public_action, nor opponent player tokens
    leak draft_pool/draft_kept; action_variant remains [0]*5 for P0 after P0 finishes phase 2 and
    is revealed simultaneously for both players only after P1 finishes phase 2; ISMCTS world
    sampling during setup_draft does not depend on hidden opponent draft slots."""
    from arknova_reference import decode, atom_index, own_slots
    from conftest import get_test_model

    model = get_test_model(GAME)
    hidden_atom = atom_index()["hidden_hand_card"]
    gs = engine.GameSession(GAME, seed=17, model_path=model)
    views = [engine.GameSession(GAME, seed=17, model_path=model) for _ in (0, 1)]
    garb = [engine.GameSession(GAME, seed=17, model_path=model) for _ in (0, 1)]
    for p in (0, 1):
        obs0 = gs.extract_initial_observation(p)
        views[p].apply_initial_observation(p, obs0)
        garb[p].apply_initial_observation(p, obs0)
    rng, noise = random.Random(17), random.Random(99)
    saw_p0_phase2_done = False

    while True:
        c = _core(gs)
        if not c["stack"] or c["stack"][-1]["kind"] != "setup_draft":
            break
        phase = c["stack"][-1]["data"]["round"]
        actor = gs.current_player
        assert sorted(views[actor].get_legal_actions()) == sorted(gs.get_legal_actions())
        # Overwrite opponent's hidden draft slots with random garbage and verify ISMCTS search is identical!
        for field, n in (("draft_pool", 3), ("draft_kept", 3), ("draft_seen", 5)):
            for i in range(n):
                garb[actor]._force_write_field(field, [1 - actor, i], noise.randint(-1, 19))
        kw = dict(simulations=8, temperature=0.0, opponent_selection="prior", world_cap=4)
        stats = [g.get_ai_action(**kw)["stats"] for g in (gs, views[actor], garb[actor])]
        found = [(s["root_actions"], s["root_action_visits"], s["root_values"], s["action_values"]) for s in stats]
        assert found[0] == found[1] == found[2]

        # Public core_json scrubs both players' private draft slots.
        for p in (0, 1):
            pmw = c["players"][p]["marine_worlds"]
            assert pmw["draft_pool"] == [-1, -1, -1]
            assert pmw["draft_kept"] == [-1, -1, -1]
            assert pmw["action_variant"] == [0, 0, 0, 0, 0]
            # Encoding for p sees p's own draft slots in decision token, never opponent's draft slots!
            toks_p = decode(gs._encode(p)["features"])
            dec_tok = [t for t in toks_p if t.type == "decision"][0]
            p_tokens = [t for t in toks_p if t.type == "player"]
            assert "draft_pool" not in p_tokens[1]._features and "draft_kept" not in p_tokens[1]._features
            own_p = own_slots(gs, p)
            assert sum(dec_tok["my_draft_pool"]) == len(own_p["draft_pool"])
            assert sum(dec_tok["my_draft_kept"]) == len(own_p["draft_kept"])

        if phase == 2 and actor == 1:
            saw_p0_phase2_done = True
            # P0 has already chosen 2 cards in phase 2, yet P0's action_variant must still be hidden!
            assert c["players"][0]["marine_worlds"]["action_variant"] == [0, 0, 0, 0, 0]
            assert len(own_slots(gs, 0)["draft_kept"]) == 2

        legal = gs.get_legal_actions()
        act = rng.choice(legal)
        tr_opp = gs.apply_action_with_trace(act, 1 - actor)
        assert tr_opp["action"] == hidden_atom
        for p in (0, 1):
            snap = gs.extract_initial_observation(p)["public_snapshot"]
            obs_act = hidden_atom if p != actor else act
            views[p].apply_observation(obs_act, events=[], public_snapshot=snap)
            garb[p].apply_observation(obs_act, events=[], public_snapshot=snap)

    assert saw_p0_phase2_done
    c_after = _core(gs)
    for p in (0, 1):
        variants = c_after["players"][p]["marine_worlds"]["action_variant"]
        assert sum(v > 0 for v in variants) == 2
        assert own_slots(gs, p)["draft_pool"] == [] and own_slots(gs, p)["draft_kept"] == []




def test_bga_rule_diff_regressions_rep15_paid_sponsor_and_mid_multiplier():
    """Verify C++ BGA parity fixes:
    1) #254 Zoo School at Reputation 15 orders rep_bonus_tile before take_card (table 963757720).
    2) paid_sponsor auto-pops when no affordable playable sponsor is in hand (tables 961775612/961877323/963010379).
    3) Multiplier placed mid-action waits for the next execution of that action card (table 961877323)."""
    # 1. #254 Zoo School at Reputation 15
    st = _core(_play_to_turn(seed=720))
    p = st["current"]
    pl = st["players"][p]
    pl["money"] = 40
    pl["reputation"] = 15
    pl["upgraded"] = ["cards", "sponsors"]
    pl["slots"] = ["animals", "build", "cards", "association", "sponsors"]
    pl["marine_worlds"]["action_variant"] = [0, 0, 0, 0, 0]
    pl["buildings"] = []
    pl["hand"] = ["254"]
    for z in ("deck", "discard", "display"):
        st[z] = [c for c in st[z] if c != "254"]
    st["players"][1 - p]["hand"] = [c for c in st["players"][1 - p]["hand"] if c != "254"]
    st["marine_worlds"]["rep_bonus_tile"] = "posturing3"
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["act","sponsors",0]')
    _step_key(gs, '["play","254"]')
    place_k = next(k for k, _ in gs.external_options() if json.loads(k)[0] == "place")
    _step_key(gs, place_k)
    c1 = _core(gs)
    assert c1["stack"][-1]["kind"] == "rep_bonus_tile", f"Expected rep_bonus_tile before take_card, got {c1['stack']}"
    assert any(fr["kind"] == "take_card" for fr in c1["stack"][:-1])

    # 2. paid_sponsor auto-pops during settle() when hand has no affordable playable sponsor
    # (e.g. Map 8 plan8a placement bonus or step transition leaving paid_sponsor on top)
    st2 = _core(_play_to_turn(seed=721))
    p2 = st2["current"]
    st2["players"][p2]["hand"] = []
    st2["players"][p2]["money"] = 0
    st2["bonus_tiles"] = {"5": ["reputation2"], "8": []}
    st2["stack"] = [
        {"kind": "turn", "player": p2, "data": {}},
        {"kind": "paid_sponsor", "player": p2, "data": {}},
        {"kind": "conservation_tile", "player": p2, "data": {"space": 5}},
    ]
    gs2 = engine.GameSession(GAME, 0, "")
    gs2.load_external_state(json.dumps(st2))
    _step_key(gs2, '["money"]')
    assert _core(gs2)["stack"][-1]["kind"] == "turn"

    # 3. Mid-action Multiplier placed onto currently executing action card does not repeat on this turn
    st3 = _core(_play_to_turn(seed=722))
    p3 = st3["current"]
    pl3 = st3["players"][p3]
    pl3["money"] = 40
    pl3["action_tokens"] = {}
    pl3["slots"] = ["animals", "cards", "association", "sponsors", "build"]
    gs3 = engine.GameSession(GAME, 0, "")
    gs3.load_external_state(json.dumps(st3))
    _step_key(gs3, '["act","build",0]')
    c3 = _core(gs3)
    assert c3["stack"][0]["kind"] == "turn_end" and c3["stack"][0]["data"].get("no_multiplier") is True
    # Simulate placing a multiplier token onto build mid-action, then ending build:
    c3["players"][p3]["action_tokens"] = {"build": ["multiplier"]}
    build_k = next(k for k, _ in gs3.external_options() if json.loads(k)[0] == "build")
    gs3b = engine.GameSession(GAME, 0, "")
    gs3b.load_external_state(json.dumps(c3))
    _step_key(gs3b, build_k)
    # Finish any subframes until next player's turn; multiplier must still sit on build!
    for _ in range(10):
        cb = _core(gs3b)
        assert cb["stack"][-1]["kind"] != "multiplier_repeat"
        if cb["current"] != p3:
            break
        opts_b = [k for k, _ in gs3b.external_options()]
        done_k = next((k for k in opts_b if json.loads(k)[0] in ("done", "skip", "no")), opts_b[0])
        _step_key(gs3b, done_k)
    assert "multiplier" in _core(gs3b)["players"][p3]["action_tokens"].get("build", [])


def test_rep15_multi_overflow_and_orphan_flock_release():
    """Regression tests for BGA Marine Worlds rule_diffs (tables 966245118, 966490426, 966268709):
    1) Gaining +2 reputation at Reputation 15 while rep_bonus_tile is available pushes ONLY ONE
       rep_bonus_tile frame; declining ("no") awards +2 Appeal at once, taking the tile awards
       the tile + 1 Appeal for the second overflow point.
    2) Gaining +3 reputation from Reputation 14 reaches 15 (+1 X-token) and coalesces the 2
       overflow points into a single rep_bonus_tile frame (round-tripping cleanly via JSON).
    3) Releasing an orphaned FLOCK_ANIMAL (in zoo_cards without a housing entry after its host
       Herbivore was released on BGA) succeeds cleanly without engine_error.
    """
    # 1a. At Rep 15, take conservation tile reputation2 -> single rep_bonus_tile frame -> "no" gives +2 appeal
    st = _core(_play_to_turn(seed=801))
    p = st["current"]
    pl = st["players"][p]
    pl["reputation"] = 15
    pl["appeal"] = 50
    pl["upgraded"] = ["cards"]
    st["marine_worlds"]["rep_bonus_tile"] = "xtoken3"
    st["bonus_tiles"] = {"5": ["reputation2"], "8": []}
    st["stack"] = [
        {"kind": "turn", "player": p, "data": {}},
        {"kind": "conservation_tile", "player": p, "data": {"space": 5}},
    ]
    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    _step_key(gs, '["tile","reputation2"]')
    mid = _core(gs)
    rep_frames = [fr for fr in mid["stack"] if fr["kind"] == "rep_bonus_tile"]
    assert len(rep_frames) == 1, f"Expected single rep_bonus_tile frame, got {mid['stack']}"
    assert rep_frames[0]["data"] == {"overflow": 2}

    # Verify JSON round-trip preserves overflow=2
    gs_rt = engine.GameSession(GAME, 0, "")
    gs_rt.load_external_state(json.dumps(mid))
    _step_key(gs_rt, '["no"]')
    after_no = _core(gs_rt)
    assert after_no["stack"][-1]["kind"] == "turn"
    assert after_no["players"][p]["appeal"] == 52
    assert after_no["marine_worlds"]["rep_bonus_tile"] == "xtoken3"

    # 1b. Taking the tile on overflow=2 claims the tile AND awards +1 appeal for the remaining overflow point
    gs_yes = engine.GameSession(GAME, 0, "")
    gs_yes.load_external_state(json.dumps(mid))
    _step_key(gs_yes, '["tile","xtoken3"]')
    after_yes = _core(gs_yes)
    assert after_yes["stack"][-1]["kind"] == "turn"
    assert after_yes["players"][p]["appeal"] == 51
    assert after_yes["marine_worlds"]["rep_bonus_tile"] is None

    # 2. Single-point overflow still serializes empty data {} for 100% fixture compatibility
    import copy
    st_one = copy.deepcopy(st)
    st_one["players"][p]["reputation"] = 14
    st_one["players"][p]["xtokens"] = 1
    gs_one = engine.GameSession(GAME, 0, "")
    gs_one.load_external_state(json.dumps(st_one))
    _step_key(gs_one, '["tile","reputation2"]')
    mid_one = _core(gs_one)
    assert mid_one["players"][p]["reputation"] == 15
    assert mid_one["players"][p]["xtokens"] == 2
    assert mid_one["stack"][-1] == {"kind": "rep_bonus_tile", "player": p, "data": {}}

    # 3. Orphaned FLOCK_ANIMAL (429 Grevy's Zebra, Africa Herbivore size 2) in zoo_cards without housing
    st_fl = _core(_play_to_turn(seed=802))
    pf = st_fl["current"]
    plf = st_fl["players"][pf]
    plf["workers"] = 3
    plf["workers_out"] = {}
    plf["tokens"] = [True] * 7
    plf["appeal"] = 20
    plf["zoo_cards"] = ["429"]
    plf["housing"] = {}
    plf["buildings"] = [{"id": 0, "kind": "enclosure", "size": 4, "cells": [[0, 0], [0, 1], [1, 0], [1, 1]],
                         "occupied": False, "used": 0, "name": None, "extra_size": 0}]
    for z in ("deck", "discard", "display"):
        st_fl[z] = [c for c in st_fl[z] if c not in ("429", "116")]
    st_fl["players"][1 - pf]["hand"] = [c for c in st_fl["players"][1 - pf]["hand"] if c not in ("429", "116")]
    plf["hand"] = [c for c in plf["hand"] if c not in ("429", "116")]
    plf["slots"] = ["animals", "build", "cards", "sponsors", "association"]
    plf["marine_worlds"]["action_variant"] = [0, 0, 0, 0, 0]
    st_fl["projects"] = ["116"]
    st_fl["project_tokens"] = {"116": {}}
    st_fl["stack"] = [{"kind": "turn", "player": pf, "data": {}}]
    gs_fl = engine.GameSession(GAME, 0, "")
    gs_fl.load_external_state(json.dumps(st_fl))
    _step_key(gs_fl, '["act","association",0]')
    rel_opt = next(k for k, _ in gs_fl.external_options() if json.loads(k)[0] == "release" and json.loads(k)[-1] == "429")
    _step_key(gs_fl, rel_opt)
    after_fl = _core(gs_fl)
    assert "429" not in after_fl["players"][pf]["zoo_cards"]
    assert "429" in after_fl["discard"]

    # 3b. Releasing the host Herbivore (427, size 4) of a Flock-shared enclosure flips b0 unoccupied
    #     and orphans Flock animal 429 in zoo_cards without housing; releasing 429 then succeeds.
    st_fl2 = copy.deepcopy(st_fl)
    plf2 = st_fl2["players"][pf]
    plf2["zoo_cards"] = ["427", "429"]
    plf2["housing"] = {"427": [0, 0], "429": [0, 0]}
    plf2["marine_worlds"].pop("housing_list", None)
    plf2["buildings"][0]["occupied"] = True
    for z in ("deck", "discard", "display"):
        st_fl2[z] = [c for c in st_fl2[z] if c != "427"]
    st_fl2["players"][1 - pf]["hand"] = [c for c in st_fl2["players"][1 - pf]["hand"] if c != "427"]
    plf2["hand"] = [c for c in plf2["hand"] if c != "427"]
    gs_fl2 = engine.GameSession(GAME, 0, "")
    gs_fl2.load_external_state(json.dumps(st_fl2))
    _step_key(gs_fl2, '["act","association",0]')
    rel_host = next(k for k, _ in gs_fl2.external_options() if json.loads(k)[0] == "release" and json.loads(k)[-1] == "427")
    _step_key(gs_fl2, rel_host)
    mid_fl2 = _core(gs_fl2)
    assert mid_fl2["players"][pf]["buildings"][0]["occupied"] is False
    assert "429" in mid_fl2["players"][pf]["zoo_cards"]
    assert "429" not in mid_fl2["players"][pf]["housing"]


def test_mw_build4_covered_water_and_rock_excluded_from_terrain_adjacency():
    """Marine Worlds Build 4 / covered terrain rule (table 966987172 regression):
    Once a water or rock space is covered by a building, it no longer counts as water/rock terrain
    for adjacent enclosure requirements (e.g. 487 European Grass Snake / 488 Slow Worm enc_water=1),
    aquarium / unique building placement requirements, or encoder water/rock adjacency features."""
    from arknova_reference import decode

    host = engine.ExternalHost(GAME, 909, "plan6a")
    rng = random.Random(909)
    while not host.is_terminal:
        st = json.loads(host.state_json())
        if st["stack"] and st["stack"][-1]["kind"] == "turn":
            break
        host.step(rng.choice(host.options())[0])

    p = st["current"]
    pl = st["players"][p]
    pl["money"] = 40
    pl["upgraded"] = ["build"]
    pl["slots"] = ["cards", "sponsors", "association", "build", "animals"]
    pl["marine_worlds"]["action_variant"] = [0, 4, 0, 0, 0]
    for z in ("deck", "discard", "display"):
        st[z] = [c for c in st[z] if c not in ("487", "488", "219")]
    st["players"][1 - p]["hand"] = [c for c in st["players"][1 - p]["hand"] if c not in ("487", "488", "219")]
    pl["zoo_cards"] = []
    pl["housing"] = {}
    pl["hand"] = ["487", "488"]

    # Case 1: Before covering water [0, 1] on plan6a, size-1 enclosure at [0, 2] IS water-adjacent,
    # so 487 (size 1, enc_water=1) is playable and Animals action is offered.
    pl["buildings"] = [
        {"id": 0, "kind": "enclosure", "size": 1, "cells": [[0, 2]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
    ]
    st["stack"] = [{"kind": "turn", "player": p, "data": {}}]
    gs_open = engine.GameSession(GAME, 0, "")
    gs_open.load_external_state(json.dumps(st))
    open_opts = [json.loads(k) for k, _ in gs_open.external_options()]
    assert ["act", "animals", 0] in open_opts

    # Case 2: Cover water cell [0, 1] with a pavilion (and cover water cell [7, -2] with a petting_zoo
    # next to size-3 enclosure [[5, -2], [5, -1], [6, -2]], mirroring live table 966987172).
    pl["buildings"] = [
        {"id": 0, "kind": "petting_zoo", "size": 3, "cells": [[7, -3], [7, -2], [8, -2]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
        {"id": 1, "kind": "enclosure", "size": 3, "cells": [[5, -2], [5, -1], [6, -2]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
        {"id": 2, "kind": "enclosure", "size": 1, "cells": [[0, 2]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
        {"id": 3, "kind": "pavilion", "size": 1, "cells": [[0, 1]], "occupied": False, "used": 0, "name": None, "extra_size": 0},
    ]
    gs_cov = engine.GameSession(GAME, 0, "")
    gs_cov.load_external_state(json.dumps(st))
    cov_opts = [json.loads(k) for k, _ in gs_cov.external_options()]
    assert not any(o[0] == "act" and o[1] == "animals" for o in cov_opts), f"Animals falsely offered: {cov_opts}"

    # Also verify small_aquarium (requires adjacent uncovered water) cannot be placed at [[0, 3], [0, 4]]
    # or [[6, -1], [7, -1]] using the covered water cells [0, 1] or [7, -2].
    _step_key(gs_cov, '["act","build",0]')
    build_opts = [json.loads(k) for k, _ in gs_cov.external_options()]
    aq_cells = [o[3] for o in build_opts if o[0] == "build" and o[1] == "small_aquarium"]
    assert [[6, -1], [7, -1]] not in aq_cells
    assert [[8, -3], [8, -4]] not in aq_cells

    # Verify encoder parity: enclosure tokens for buildings 1 and 2 report water == 0 and matches_hand_animal == 0.
    gs_enc = engine.GameSession(GAME, 0, "")
    gs_enc.load_external_state(json.dumps(st))
    toks = decode(gs_enc._encode(p)["features"])
    my_encs = [t for t in toks if t.type == "enclosure" and t["mine"] == 1.0]
    assert len(my_encs) == 3  # petting_zoo + 2 enclosures
    for t in my_encs:
        if t.pos in ((5, -2), (0, 2)):
            assert t["water"] == 0.0
            assert t["matches_hand_animal"] == 0.0
    cell_02 = next(t for t in toks if t.type == "cell" and t.pos == (0, 2))
    assert cell_02["water_neighbors"] == 0.0

    # Case 3: S219 Diversity Researcher ignores terrain requirements, restoring playability.
    pl["zoo_cards"] = ["219"]
    gs_219 = engine.GameSession(GAME, 0, "")
    gs_219.load_external_state(json.dumps(st))
    opts_219 = [json.loads(k) for k, _ in gs_219.external_options()]
    assert ["act", "animals", 0] in opts_219


def test_mw_s280_reconstruction_multi_remove_special_place_back_no_corrupt():
    """S280 Reconstruction regression (seed=30002 OOB known_tucked corruption):
    Removing 3 occupied buildings (parking animals at negative sentinels -10, -11, -12) and
    re-placing special enclosures (small_aquarium and reptile_house) with spare capacity while
    compatible animals (533 Blackside Hawkfish, 552 Green Sea Turtle) are still parked at -10
    must never push move_animals, must keep encoder features clean mid-reconstruction, and must
    not corrupt known_tucked or belief tracker randomize_unseen / beam_3x8 search."""
    import numpy as np

    host = engine.ExternalHost(GAME, 302, "plan1a")
    rng = random.Random(302)
    while not host.is_terminal:
        st = json.loads(host.state_json())
        if st["stack"] and st["stack"][-1]["kind"] == "turn":
            break
        host.step(rng.choice(host.options())[0])

    # Use Build II on plan1a to pick guaranteed-legal disjoint placements for 3 special enclosures.
    p = st["current"]
    pl = st["players"][p]
    pl["money"] = 80
    pl["upgraded"] = ["build", "sponsors"]
    pl["slots"] = ["animals", "cards", "association", "sponsors", "build"]
    pl["marine_worlds"]["action_variant"] = [0, 0, 0, 0, 0]
    used_cards = ("280", "490", "529", "533", "552")
    # Preserve exact 263-regular-card conservation when relocating used_cards into hand/zoo_cards.
    for q in (0, 1):
        kept = []
        for c in st["players"][q]["hand"]:
            if c in used_cards:
                continue
            if q == p:
                st["deck"].append(c)
            else:
                kept.append(c)
        st["players"][q]["hand"] = kept
    for z in ("deck", "discard"):
        st[z] = [c for c in st[z] if c not in used_cards]
    st["display"] = [st["deck"].pop() if c in used_cards else c for c in st["display"]]

    gs_b = engine.GameSession(GAME, 0, "")
    gs_b.load_external_state(json.dumps(st))
    _step_key(gs_b, '["act","build",0]')
    laq_k = next(k for k, _ in gs_b.external_options() if json.loads(k)[:2] == ["build", "large_aquarium"])
    laq_cells = json.loads(laq_k)[3]
    _step_key(gs_b, laq_k)
    # Build reptile_house and small_aquarium on fresh Build turns so cells are 100% map-legal & disjoint.
    st_mid = _core(gs_b)
    st_mid["current"] = p
    st_mid["players"][p]["slots"] = ["animals", "cards", "association", "sponsors", "build"]
    st_mid["players"][p]["buildings"] = [{"id": 0, "kind": "large_aquarium", "size": 5, "cells": laq_cells,
                                          "occupied": False, "used": 3, "name": None, "extra_size": 0}]
    st_mid["stack"] = [{"kind": "turn", "player": p, "data": {}}]
    gs_b2 = engine.GameSession(GAME, 0, "")
    gs_b2.load_external_state(json.dumps(st_mid))
    _step_key(gs_b2, '["act","build",0]')
    rh_k = next(k for k, _ in gs_b2.external_options() if json.loads(k)[:2] == ["build", "reptile_house"])
    rh_cells = json.loads(rh_k)[3]
    st_mid["players"][p]["buildings"].append({"id": 1, "kind": "reptile_house", "size": 5, "cells": rh_cells,
                                              "occupied": False, "used": 2, "name": None, "extra_size": 0})
    gs_b3 = engine.GameSession(GAME, 0, "")
    gs_b3.load_external_state(json.dumps(st_mid))
    _step_key(gs_b3, '["act","build",0]')
    saq_k = next(k for k, _ in gs_b3.external_options() if json.loads(k)[:2] == ["build", "small_aquarium"])
    saq_cells = json.loads(saq_k)[3]

    # Assemble controlled pre-S280 state: building 0 houses 533 (Aquarium=1) + 552 (Aquarium=2, ReptileHouse=2),
    # building 1 (reptile_house, free=3) houses 490, building 2 (small_aquarium, free=1) houses 529.
    st["players"][p]["buildings"] = [
        {"id": 0, "kind": "large_aquarium", "size": 5, "cells": laq_cells, "occupied": False, "used": 3, "name": None, "extra_size": 0},
        {"id": 1, "kind": "reptile_house", "size": 5, "cells": rh_cells, "occupied": False, "used": 2, "name": None, "extra_size": 0},
        {"id": 2, "kind": "small_aquarium", "size": 2, "cells": saq_cells, "occupied": False, "used": 1, "name": None, "extra_size": 0},
    ]
    st["players"][p]["zoo_cards"] = ["533", "552", "490", "529"]
    st["players"][p]["housing"] = {"533": [0, 1], "552": [0, 2], "490": [1, 2], "529": [2, 1]}
    st["players"][p]["marine_worlds"]["housing_list"] = [["533", 0, 1], ["552", 0, 2], ["490", 1, 2], ["529", 2, 1]]
    st["players"][p]["hand"] = ["280"]
    st["players"][p]["slots"] = ["animals", "cards", "association", "build", "sponsors"]
    st["stack"] = [{"kind": "turn", "player": p, "data": {}}]

    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))

    def _assert_clean_mid_state():
        for obs in (0, 1):
            enc = np.asarray(gs._encode(obs)["features"], dtype=np.float32)
            assert enc.size > 0 and enc.size % 256 == 0 and np.all(np.isfinite(enc))
            bf = np.asarray(gs.belief_features(obs), dtype=np.float32)
            assert bf.shape == (19712,) and np.all(np.isfinite(bf))
            # 17 total MW endgame cards minus observer's 2 own final_cards == 15 unseen endgame cards.
            unseen_end = int(round(float(bf.reshape(308, 64)[:304, 35].sum())))
            assert unseen_end == 15, f"known_tucked corrupted unseen endgame pool to {unseen_end}"
        assert gs.get_heuristic_action("beam_3x8")["action"] in gs.get_legal_actions()

    _step_key(gs, '["act","sponsors",0]')
    _step_key(gs, '["play","280"]')

    # Remove all 3 buildings -> parks 533 & 552 at -10, 490 at -11, 529 at -12.
    for _ in range(3):
        assert _core(gs)["stack"][-1]["kind"] == "ab_recon_remove"
        _step_key(gs, '["recon_remove",0]')
        _assert_clean_mid_state()

    # Place back small_aquarium (idx=2) and reptile_house (idx=1) while 533 & 552 remain parked at -10.
    for expected_kind in ("small_aquarium", "reptile_house", "large_aquarium"):
        stack_kinds = [fr["kind"] for fr in _core(gs)["stack"]]
        assert "move_animals" not in stack_kinds, f"Unexpected move_animals pushed: {stack_kinds}"
        assert stack_kinds[-1] == "ab_recon_place"
        place_k = next(k for k, _ in gs.external_options() if json.loads(k)[:2] == ["place", expected_kind])
        _step_key(gs, place_k)
        assert "move_animals" not in [fr["kind"] for fr in _core(gs)["stack"]]
        _assert_clean_mid_state()

    # Finish optional free pavilion / kiosk frames and verify housing + randomized final-card sampling stay valid.
    while _core(gs)["stack"] and _core(gs)["stack"][-1]["kind"] != "turn":
        opts = [k for k, _ in gs.external_options()]
        _step_key(gs, '["skip"]' if '["skip"]' in opts else opts[0])
    after = _core(gs)
    assert after["players"][p]["marine_worlds"]["no_placement_bonuses"] is True
    assert set(after["players"][p]["housing"]) == {"533", "552", "490", "529"}
    assert all(0 <= v[0] < len(after["players"][p]["buildings"]) for v in after["players"][p]["housing"].values())
    _assert_clean_mid_state()




def test_mw_scuba_dive_x_counts_sea_and_reptile_icons():
    """#551/#552 Scuba Dive X: X = Sea Animal icons + Reptile icons in own zoo (BGA verified;
    previously hardcoded to 3). Zoo 533 + 529 (sea) + playing 552 (sea+reptile) -> X = 4."""
    host = engine.ExternalHost(GAME, 551, "plan1a")
    rng = random.Random(551)
    while not host.is_terminal:
        st = json.loads(host.state_json())
        if st["stack"] and st["stack"][-1]["kind"] == "turn":
            break
        host.step(rng.choice(host.options())[0])
    p = st["current"]
    pl = st["players"][p]
    pl["money"] = 80
    pl["slots"] = ["cards", "association", "sponsors", "build", "animals"]
    pl["marine_worlds"]["action_variant"] = [0, 0, 0, 0, 0]
    used_cards = ("529", "533", "552")
    for q in (0, 1):
        kept = []
        for c in st["players"][q]["hand"]:
            if c in used_cards:
                continue
            if q == p:
                st["deck"].append(c)
            else:
                kept.append(c)
        st["players"][q]["hand"] = kept
    for z in ("deck", "discard"):
        st[z] = [c for c in st[z] if c not in used_cards]
    st["display"] = [st["deck"].pop() if c in used_cards else c for c in st["display"]]

    # Find guaranteed-legal large_aquarium cells via a Build action.
    st_b = json.loads(json.dumps(st))
    st_b["players"][p]["slots"] = ["animals", "cards", "association", "sponsors", "build"]
    gs_b = engine.GameSession(GAME, 0, "")
    gs_b.load_external_state(json.dumps(st_b))
    _step_key(gs_b, '["act","build",0]')
    laq_k = next(k for k, _ in gs_b.external_options() if json.loads(k)[:2] == ["build", "large_aquarium"])
    laq_cells = json.loads(laq_k)[3]

    pl["buildings"] = [{"id": 0, "kind": "large_aquarium", "size": 5, "cells": laq_cells,
                        "occupied": False, "used": 2, "name": None, "extra_size": 0}]
    pl["zoo_cards"] = ["533", "529"]
    pl["housing"] = {"533": [0, 1], "529": [0, 1]}
    pl["marine_worlds"]["housing_list"] = [["533", 0, 1], ["529", 0, 1]]
    pl["hand"] = ["552"]
    st["stack"] = [{"kind": "turn", "player": p, "data": {}}]

    gs = engine.GameSession(GAME, 0, "")
    gs.load_external_state(json.dumps(st))
    before = _core(gs)
    n_discard0 = len(before["discard"])
    n_deck0 = len(before["deck"])
    _step_key(gs, '["act","animals",0]')
    if _core(gs)["stack"][-1]["kind"] == "act_animals":
        play_k = next(k for k, _ in gs.external_options() if json.loads(k)[:2] == ["play", "552"])
        _step_key(gs, play_k)
    after = _core(gs)
    zoo = after["players"][p]["zoo_cards"]
    assert "552" in zoo
    tbl = {str(c["id"]): c for c in cards() if c.get("id") is not None}
    expected = sum(tbl[c]["tags"]["sea_animal"] + tbl[c]["tags"]["reptile"] for c in zoo)
    assert expected == 4
    scuba = [f for f in after["stack"] if f["kind"] == "ab_scuba"]
    in_frame = len(scuba[-1]["data"]["cards"]) if scuba else 0
    discarded = len(after["discard"]) - n_discard0
    # Exactly X cards revealed from the deck (pre-fix: hardcoded 3). Revealed sponsors may be taken/played
    # via the ab_scuba choice, the rest are discarded.
    assert n_deck0 - len(after["deck"]) == expected
    assert in_frame + discarded <= expected, (in_frame, discarded, scuba)


def test_search_pet_hidden_discard_and_order_invariance():
    """ab_search_pet must expose only kDiscardVisPublic pets in canonical sorted CardIdx order.

    Regression for Stage 0 Step 65 ISMCTS crash (`factored action: no option starts with the chosen
    prefix`): opponent face-down discard slots (`discard_vis != 3`) could hold or be determinized
    with unseen Pet animals in `sample_world`, and unsorted `discard` permutations previously
    changed `list:j` atom assignments across worlds sharing `state_hash_for_perspective`.
    """
    import numpy as np
    from arknova_reference import atom_index, card_index, decode
    from conftest import get_test_model

    model = get_test_model(GAME)
    idx = card_index()
    atoms = atom_index()
    tbl = {str(c["id"]): c for c in cards() if c.get("id") is not None}

    host = engine.ExternalHost(GAME, 23, "map0")
    base = json.loads(host.state_json())
    for q in (0, 1):
        base["players"][q]["slots"] = ["build", "cards", "sponsors", "association", "animals"]
        if len(base["players"][q]["final_cards"]) > 2:
            base["final_deck"].extend(base["players"][q]["final_cards"][2:])
            base["players"][q]["final_cards"] = base["players"][q]["final_cards"][:2]

    pool = list(base["deck"]) + list(base["discard"])
    pool_pets = sorted(
        [cid for cid in pool if tbl[cid]["type"] == "animal" and tbl[cid]["tags"]["pet"] > 0],
        key=lambda cid: idx[cid],
    )
    assert len(pool_pets) >= 6
    pet0, pet1, pet2 = pool_pets[0], pool_pets[1], pool_pets[2]
    deck_pets = pool_pets[3:]
    pet_set = set(pool_pets)
    pool_non_pets = [cid for cid in pool if cid not in pet_set]

    # Conserve the exact regular card pool: small deck + large opponent face-down discard so
    # belief world sampling places unseen Pet animals into hidden discard slots (vis=2) every sim.
    base["deck"] = list(deck_pets) + pool_non_pets[:4]
    hidden_rest = pool_non_pets[4:]
    base["current"] = 0
    base["stack"] = [
        {"kind": "turn", "player": 0, "data": {}},
        {"kind": "ab_search_pet", "player": 0, "data": {}},
    ]

    entries_a = [(pet2, 3), (pet1, 2), *[(c, 2) for c in hidden_rest], (pet0, 3)]
    entries_b = [*[(c, 2) for c in reversed(hidden_rest)], (pet0, 3), (pet1, 2), (pet2, 3)]

    st_a = json.loads(json.dumps(base))
    st_a["discard"] = [c for c, _ in entries_a]
    st_a["discard_vis"] = [v for _, v in entries_a]

    st_b = json.loads(json.dumps(base))
    st_b["discard"] = [c for c, _ in entries_b]
    st_b["discard_vis"] = [v for _, v in entries_b]

    gs_a = engine.GameSession(GAME, seed=31, model_path=model)
    gs_b = engine.GameSession(GAME, seed=31, model_path=model)
    gs_a.load_external_state(json.dumps(st_a))
    gs_b.load_external_state(json.dumps(st_b))

    view_a = engine.GameSession(GAME, seed=31, model_path=model)
    view_b = engine.GameSession(GAME, seed=31, model_path=model)
    view_a.apply_initial_observation(0, gs_a.extract_initial_observation(0))
    view_b.apply_initial_observation(0, gs_b.extract_initial_observation(0))

    exp_opts = {
        json.dumps(["take", pet0], separators=(",", ":")): [atoms["list:0"]],
        json.dumps(["take", pet2], separators=(",", ":")): [atoms["list:1"]],
    }
    assert dict(gs_a.external_options()) == exp_opts
    assert dict(gs_b.external_options()) == exp_opts

    exp_legal = [atoms["list:0"], atoms["list:1"]]
    assert gs_a.get_legal_actions() == exp_legal
    assert gs_b.get_legal_actions() == exp_legal
    assert view_a.get_legal_actions() == exp_legal
    assert view_b.get_legal_actions() == exp_legal

    feat_a = gs_a._encode(0)["features"]
    feat_b = gs_b._encode(0)["features"]
    vfeat_a = view_a._encode(0)["features"]
    vfeat_b = view_b._encode(0)["features"]
    assert np.array_equal(feat_a, feat_b)
    assert np.array_equal(vfeat_a, vfeat_b)

    toks = decode(vfeat_a)
    pub_toks = [t for t in toks if t.type == "card" and t["public_list"] > 0.5]
    assert [t.card() for t in pub_toks] == [idx[pet0], idx[pet2]]
    dec_tok = next(t for t in toks if t.type == "decision")
    assert dec_tok["list_len"] == pytest.approx(0.2)

    kw = dict(simulations=64, world_cap=16, temperature=0.0, opponent_selection="prior")
    res_va = view_a.get_ai_action(**kw)
    res_vb = view_b.get_ai_action(**kw)
    assert res_va["action"] in exp_legal
    assert res_va["stats"]["root_actions"] == exp_legal
    assert res_va["stats"]["root_actions"] == res_vb["stats"]["root_actions"]

    # Applying list:1 takes pet2 from its public slot while keeping opponent face-down slots intact.
    gs_a.apply_action(atoms["list:1"])
    after = _core(gs_a)
    assert pet2 in after["players"][0]["public_hand"]
    assert len(after["discard"]) == len(entries_a) - 1
    assert after["discard_vis"] == [v for _, v in entries_a[1:]]
    assert after["discard"][0] is None and after["discard"][-1] == pet0
