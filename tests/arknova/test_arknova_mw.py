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
