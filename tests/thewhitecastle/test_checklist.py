"""Acceptance checklist, boundary rules, encoder RelationBias, and belief tests for The White Castle."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from tests.conftest import assert_api_belief_matches_selfplay
from training.model import (
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
)

VARIANTS = (
    ("thewhitecastle", 2),
    ("thewhitecastle_2p", 2),
    ("thewhitecastle_3p", 3),
    ("thewhitecastle_4p", 4),
)

TOKEN_DIM = 96
BELIEF_CLASSES = 38
BELIEF_SEGMENTS = 16
BELIEF_GROUPS = 6
BELIEF_FEAT_DIM = 2240

# Card static tables matching thewhitecastle_data.cpp
DIAMOND_STEWARDS_2P = {1, 3, 6, 8, 11, 14}
DIAMOND_DIPLOMATS_2P = {1, 9, 12}

# Dark clan per Steward (#1..#15): 0=Courtier, 1=Gardener, 2=Warrior
STEWARD_DARK_CLAN = {
    1: 0, 2: 0, 3: 0, 4: 2, 5: 2,
    6: 1, 7: 1, 8: 1, 9: 0, 10: 0,
    11: 2, 12: 1, 13: 1, 14: 2, 15: 2,
}
# Dark clan per Diplomat (#1..#12): 0=Courtier, 1=Gardener, 2=Warrior
DIPLOMAT_DARK_CLAN = {
    1: 0, 2: 0, 3: 0, 4: 0, 5: 2, 6: 2,
    7: 1, 8: 1, 9: 2, 10: 2, 11: 1, 12: 1,
}

# Die tile slot index -> room ID (1..5): 1..3=Steward0..2, 4..5=Diplomat0..1
ROOM_DIE_SLOTS = {
    "steward0": (0, 5, 10),
    "steward1": (1, 6, 11),
    "steward2": (2, 7, 12),
    "diplomat0": (3, 8),
    "diplomat1": (4, 9),
}

# Action space constants
ACT_DRAFT_BASE = 0
ACT_GAIN_FOOD = 5
ACT_GAIN_IRON = 6
ACT_GAIN_PEARL = 7
ACT_PLACE_DIE_BASE = 8
ACT_CHOOSE_COURTIER = 77
ACT_CHOOSE_WARRIOR = 78
ACT_CHOOSE_GARDENER = 79
ACT_COURTIER_ENTER_GATE = 82
ACT_COURTIER_GATE_TO_S0 = 83
ACT_COURTIER_GATE_TO_D0 = 86
ACT_COURTIER_S0_TO_DAIMYO = 90
ACT_CHOOSE_LIGHT_BLOCK_BASE = 99
ACT_CHOOSE_DAIMYO_BASE = 102
ACT_ASSIGN_WARRIOR_BASE = 105
ACT_ASSIGN_GARDENER_BASE = 108
ACT_PLANT_SKIP = 115
ACT_BONUS_DOMAIN_BASE = 116
ACT_PASSAGE_STOP = 140
ACT_PASSAGE_PAY1 = 141
ACT_PASSAGE_PAY2 = 142
ACT_PASSAGE_PAY3 = 143
ACT_SEAL_TO_COIN = 144
ACT_SEALS_TO_FOOD = 145
ACT_SEALS_TO_IRON = 146
ACT_SEALS_TO_PEARL = 147
ACT_CONFIRM_SEAL_END = 148
ACT_SKIP_SEAL_ACTION = 149
ACT_PAY_SEAL_ACTION = 150

# Phase & PendingKind enums
PHASE_DRAFT = 0
PHASE_MAIN = 1
PHASE_EOR = 2
PHASE_GAMEOVER = 3

PEND_GAIN_ANY_RES = 2
PEND_TURN_PRE_SEAL = 3
PEND_MAIN_PLACE_DIE = 4
PEND_ACT_COURTIER = 11
PEND_BONUS_DOMAIN = 19
PEND_PASSAGE_CKPT = 22
PEND_TURN_END_SEAL = 23


def encode_place_die(bridge: int, end_right: int, space: int) -> int:
    return ACT_PLACE_DIE_BASE + ((bridge * 2 + end_right) * 11 + space)


def encode_die(color: int, val: int) -> int:
    return color * 6 + (val - 1)


def _base_main_snapshot(num_players: int = 2, round_num: int = 1) -> dict:
    """Clean, minimal mid-game main-turn snapshot for deterministic boundary tests."""
    # Standard non-monochrome die tiles:
    # Top (-3,-2,-1): Red#1, Black#6, White#11
    # S0(0,5,10): 1(R), 7(B), 12(W); S1(1,6,11): 6(B), 13(W), 2(R); S2(2,7,12): 11(W), 3(R), 8(B)
    # D0(3,8): 4(R), 9(B); D1(4,9): 10(B), 14(W); Well(13,14): 5(R), 15(W)
    die_tiles = [1, 6, 11, 4, 10, 7, 13, 3, 9, 14, 12, 2, 8, 5, 15]
    players = []
    for p in range(num_players):
        players.append({
            "food": 0,
            "iron": 0,
            "pearl": 0,
            "seals": 0,
            "coins": 5,
            "vp_during_game": 0,
            "courtiers_supply": 5,
            "gardeners_supply": 5,
            "warriors_supply": 5,
            "action_card_kind": 1,   # kStartingAction
            "action_card_id": (p % 3) + 1,
            "decree_mask": 0,
            "lantern_counts": [0, 0, 0, 0, 0, 0, 0],
            "lantern_card_count": 0,
            "unknown_lantern_by_group": [0, 0, 0, 0, 0, 0],
            "lantern_public_cards": [-1] * 16,
            "domain_dice": [-1, -1, -1],
            "domain_row_used_die": [0, 0, 0],
            "domain_row_used_bonus": [0, 0, 0],
            "passage_pos": 0,
            "passage_prio": num_players - p,
            "seal_exchange_flags": 0,
            "seals_exchanged_this_turn": 0,
        })
    return {
        "num_players": num_players,
        "restrict_res4": True,
        "phase": PHASE_MAIN,
        "round": round_num,
        "turns_taken_in_round": 0,
        "current_player": 0,
        "game_first_player": 0,
        "terminal": False,
        "turn_order": list(range(num_players)) + [0] * (4 - num_players),
        "draft_pairs": [
            {"res_card_id": 1, "act_card_id": 1, "taken_by": 0},
            {"res_card_id": 2, "act_card_id": 2, "taken_by": 1},
            {"res_card_id": 3, "act_card_id": 3, "taken_by": -1},
            {"res_card_id": 5, "act_card_id": 1, "taken_by": -1},
            {"res_card_id": 6, "act_card_id": 2, "taken_by": -1},
        ],
        "draft_step": num_players,
        "bridge_dice": [[3, 5], [2, 6], [1, 4]],
        "action_space_dice": [[] for _ in range(7)],
        "well_dice": [],
        "steward_slots": [2, 4, 7],   # dark clans: 0(C), 2(W), 1(G)
        "steward_deck_len": 6,
        "diplomat_slots": [2, 7],     # dark clans: 0(C), 1(G)
        "diplomat_deck_len": 7,
        "daimyo_card_id": 5,          # slots: AnyLightBlock, 2 Pearl, 2 VP
        "daimyo_slot_owner": [-1, -1, -1],
        "courtiers_in_room": [[0] * 4 for _ in range(7)],
        "die_tile_ids": die_tiles,
        "yard_tile_ids": [1, 2, 3, 8],
        "yard_tile_sides": [0, 1, 0, 1],
        "yard_warriors": [[0] * 4 for _ in range(3)],
        "garden_card_ids": [6, 1, 7, 2, 8, 3],
        "garden_occupants": [0] * 6,
        "players": players,
        "pending": [{"kind": PEND_MAIN_PLACE_DIE, "player": 0, "params": [0, 0, 0]}],
        "eor_bridge_idx": 0,
        "eor_garden_sub": 0,
        "eor_turn_idx": 0,
        "hidden_fill_seed": 12345,
    }


def _make_test_models(tmp_path: Path):
    meta = eng.game_metadata("thewhitecastle")
    tl = meta["token_layout"]
    main_cfg = {
        "type": "token_transformer",
        "d_model": 128,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 256,
        "attention": "fused",
        "value_pool": "type_pool",
        "anchor_embedding": False,
    }
    belief_cfg = {
        "type": "autoregressive",
        "backbone": "token_transformer",
        "num_tokens": 56,
        "token_dim": 40,
        "card_tokens": BELIEF_CLASSES,
        "prefix_card_pool": True,
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 128,
        "head": [64, 64],
        "activation": "relu",
        "training": {"loss": "sequence_nll"},
    }
    torch.manual_seed(7)
    main_net = create_model_from_config(
        main_cfg,
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=tl,
    ).eval()
    belief_net = create_belief_model_from_config(
        belief_cfg,
        input_dim=meta["belief_feature_dim"],
        output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    ).eval()
    torch.nn.init.normal_(belief_net.head[-1].weight, std=0.25)
    main_onnx = tmp_path / "twc_main.onnx"
    belief_onnx = tmp_path / "twc_belief.onnx"
    export_onnx(main_net, main_onnx, 0)
    export_belief_onnx(belief_net, belief_onnx, meta["belief_feature_dim"])
    return main_net, belief_net, main_onnx, belief_onnx


# ==============================================================================
# 1. Framework Acceptance: Variants, Seed Determinism, Snapshot Roundtrip, Visibility
# ==============================================================================

def test_01_variants_seed_determinism_and_snapshot_roundtrip() -> None:
    avail = set(eng.available_games())
    for gid, n_players in VARIANTS:
        assert gid in avail
        meta = eng.game_metadata(gid)
        assert meta["num_players"] == n_players
        assert meta["action_space"] == 256
        assert meta["feature_dim"] == 0
        assert meta["score_breakdown_categories"] == 6
        assert meta["has_belief_extractor"] is True
        assert meta["has_final_score_extractor"] is True
        assert meta["has_public_state_applier"] is True
        assert meta["belief_feature_dim"] == BELIEF_FEAT_DIM
        assert meta["belief_logit_count"] == BELIEF_CLASSES

        # Seed determinism across full trajectory + terminal score & hash
        s1 = eng.GameSession(gid, seed=20261225, model_path="", use_filter=False)
        s2 = eng.GameSession(gid, seed=20261225, model_path="", use_filter=False)
        assert s1.get_state_dict() == s2.get_state_dict()
        assert s1.state_hash_for_perspective(0) == s2.state_hash_for_perspective(0)

        rng = np.random.default_rng(700 + n_players)
        for _ in range(250):
            if s1.is_terminal:
                break
            assert s1.current_player == s2.current_player
            leg1 = s1.get_legal_actions()
            leg2 = s2.get_legal_actions()
            assert leg1 == leg2 and len(leg1) > 0
            act = int(leg1[int(rng.integers(0, len(leg1)))])
            s1.apply_action(act)
            s2.apply_action(act)
        assert s1.is_terminal and s2.is_terminal
        assert s1.winner == s2.winner
        assert s1.state_hash_for_perspective(0) == s2.state_hash_for_perspective(0)
        assert s1.get_state_dict() == s2.get_state_dict()

        # Snapshot export -> apply roundtrip mid-game & search non-mutation
        mid = eng.GameSession(gid, seed=999 + n_players, model_path="", use_filter=False)
        for _ in range(8):
            if mid.is_terminal:
                break
            mid.apply_action(int(mid.get_heuristic_action("rule_v1", temperature=0.0)["action"]))
        sd_pre = mid.get_state_dict()
        h_pre = mid.state_hash_for_perspective(0)
        leg_pre = mid.get_legal_actions()
        enc_pre = mid._encode(mid.current_player)["features"]

        # Heuristic evaluation must not mutate session state
        _ = mid.get_heuristic_action("rule_v1", temperature=0.0)
        assert mid.state_hash_for_perspective(0) == h_pre
        assert mid.get_legal_actions() == leg_pre

        restored = eng.GameSession(gid, seed=1, model_path="", use_filter=False)
        restored.load_external_state(json.dumps(sd_pre))
        restored2 = eng.GameSession(gid, seed=2, model_path="", use_filter=False)
        sd_pre_alt = dict(sd_pre)
        sd_pre_alt["hidden_fill_seed"] = 987654321
        restored2.load_external_state(json.dumps(sd_pre_alt))
        assert restored.state_hash_for_perspective(0) == restored2.state_hash_for_perspective(0)
        assert restored.get_public_state_dict(0) == mid.get_public_state_dict(0)
        assert restored.get_legal_actions() == leg_pre
        assert restored._encode(restored.current_player)["features"] == enc_pre


def test_02_visibility_schema_isolation_and_api_belief_equivalence(tmp_path: Path) -> None:
    for gid, n_players in VARIANTS:
        for plies in (2, 10):
            r = eng.test_belief_tracker(gid, seed=42 + n_players, plies=plies, randomize_trials=8)
            orig_h = r["original_hash"]
            assert all(h == orig_h for h in r["trial_hashes"])
            orig_sd = r["original_state"]
            for ts in r["trial_states"]:
                assert ts["bridge_dice"] == orig_sd["bridge_dice"]
                assert ts["steward_slots"] == orig_sd["steward_slots"]
                assert ts["diplomat_slots"] == orig_sd["diplomat_slots"]
                assert ts["daimyo_card_id"] == orig_sd["daimyo_card_id"]
                assert ts["die_tile_ids"] == orig_sd["die_tile_ids"]
                assert ts["garden_card_ids"] == orig_sd["garden_card_ids"]
            unique_decks = {tuple(d) for d in r["trial_decks"]}
            assert len(unique_decks) >= 4, f"[{gid}] randomize_unseen did not vary hidden decks"

        # Observer isolation: distinct seeds, identical public state / legal actions / encodings
        truth = eng.GameSession(gid, seed=77, model_path="", use_filter=False)
        obs_a = eng.GameSession(gid, seed=1111, model_path="", use_filter=False)
        obs_b = eng.GameSession(gid, seed=9999, model_path="", use_filter=False)
        init0 = truth.extract_initial_observation(0)
        obs_a.apply_initial_observation(0, init0)
        obs_b.apply_initial_observation(0, init0)
        for _ in range(15):
            if truth.is_terminal:
                break
            cur = truth.current_player
            assert obs_a.state_hash_for_perspective(cur) == truth.state_hash_for_perspective(cur)
            assert obs_b.state_hash_for_perspective(cur) == truth.state_hash_for_perspective(cur)
            assert obs_a.get_legal_actions() == truth.get_legal_actions() == obs_b.get_legal_actions()
            assert obs_a._encode(cur)["features"] == truth._encode(cur)["features"] == obs_b._encode(cur)["features"]
            act = int(truth.get_heuristic_action("rule_v1", temperature=0.0)["action"])
            tr = truth.apply_action_with_trace(act, 0)
            obs_a.apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])
            obs_b.apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])

    # Full 3-layer API belief equivalence using conftest helper
    _make_test_models(tmp_path)
    assert_api_belief_matches_selfplay(
        "thewhitecastle",
        public_keys=[
            "phase", "round", "turns_taken_in_round", "bridge_dice",
            "steward_slots", "diplomat_slots", "daimyo_card_id",
            "die_tile_ids", "garden_card_ids", "players",
        ],
        perspective=0,
        seed_gt=42,
        seed_ai=9999,
        plies=40,
        simulations=4,
    )


# ==============================================================================
# 2. The White Castle Target Config & Core Boundary Rules
# ==============================================================================

def test_03_setup_target_configuration_150_seeds() -> None:
    """Verify 150 random seeds satisfy all target setup constraints."""
    for seed in range(1, 151):
        sd = eng.GameSession("thewhitecastle_2p", seed=seed, model_path="", use_filter=False).get_state_dict()
        assert sd["restrict_res4"] == 1
        # 1) Restricted pool never exposes Starting Resource #4
        for dp in sd["draft_pairs"]:
            assert dp["res_card_id"] != 4, f"seed {seed}: restricted resource #4 leaked into draft"

        # 2) 2P never exposes diamond Stewards (#1,#3,#6,#8,#11,#14) or diamond Diplomats (#1,#9,#12)
        for cid in sd["steward_slots"]:
            assert cid not in DIAMOND_STEWARDS_2P, f"seed {seed}: 2P diamond steward #{cid}"
        for cid in sd["diplomat_slots"]:
            assert cid not in DIAMOND_DIPLOMATS_2P, f"seed {seed}: 2P diamond diplomat #{cid}"

        # 3a) Top row -3..-1 (indices 0..2) must have 1 Red, 1 Black, 1 White
        dt = sd["die_tile_ids"]
        assert len(dt) == 15 and len(set(dt)) == 15
        top_colors = sorted((tid - 1) // 5 for tid in dt[:3])
        assert top_colors == [0, 1, 2], f"seed {seed}: top row colors={top_colors}"

        # 3b) 1F/2F rooms must never be monochrome (no 2P-room same color / no all-same-color room)
        for rname, idxs in ROOM_DIE_SLOTS.items():
            cols = {(dt[i] - 1) // 5 for i in idxs}
            assert len(cols) >= 2, f"seed {seed}: monochrome room {rname} colors={cols}"

        # 3c) 1F/2F opening dark main action clans cannot all match
        st_clans = {STEWARD_DARK_CLAN[cid] for cid in sd["steward_slots"]}
        dp_clans = {DIPLOMAT_DARK_CLAN[cid] for cid in sd["diplomat_slots"]}
        assert len(st_clans) >= 2, f"seed {seed}: all 1F dark clans identical"
        assert len(dp_clans) == 2, f"seed {seed}: both 2F dark clans identical"

        # 4) Training yard sides fixed as [front, back, front, back] = [0, 1, 0, 1]
        assert sd["yard_tile_sides"] == [0, 1, 0, 1], f"seed {seed}: yard_tile_sides={sd['yard_tile_sides']}"


def test_04_resource_caps_and_seal_liquidity() -> None:
    # Caps: food/iron/pearl <= 7, seals <= 5, coins >= 10+ unbounded
    snap = _base_main_snapshot()
    snap["players"][0].update({"food": 6, "iron": 7, "pearl": 6, "seals": 4, "coins": 12})
    snap["pending"] = [{"kind": PEND_GAIN_ANY_RES, "player": 0, "params": [1, 0, 0]}]
    s = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s.load_external_state(json.dumps(snap))
    legal = s.get_legal_actions()
    assert ACT_GAIN_FOOD in legal and ACT_GAIN_PEARL in legal
    assert ACT_GAIN_IRON not in legal  # Already at cap 7

    # Seal exchanges: 1 seal -> 1 coin; 2 seals -> 1 basic resource; monotonic no-loop
    snap2 = _base_main_snapshot()
    snap2["players"][0].update({"food": 7, "iron": 0, "pearl": 0, "seals": 5, "coins": 14})
    snap2["pending"] = [{"kind": PEND_TURN_END_SEAL, "player": 0, "params": [0, 0, 0]}]
    s2 = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s2.load_external_state(json.dumps(snap2))
    leg2 = s2.get_legal_actions()
    assert ACT_SEAL_TO_COIN in leg2
    assert ACT_SEALS_TO_FOOD not in leg2  # Food capped at 7
    assert ACT_SEALS_TO_IRON in leg2 and ACT_SEALS_TO_PEARL in leg2
    assert ACT_CONFIRM_SEAL_END in leg2

    # 1 seal -> 1 coin brings coins to 15 (>10, unbounded) and seals to 4
    s2.apply_action(ACT_SEAL_TO_COIN)
    p0 = s2.get_state_dict()["players"][0]
    assert p0["coins"] == 15 and p0["seals"] == 4

    # 2 seals -> 1 iron brings seals to 2, iron to 1
    s2.apply_action(ACT_SEALS_TO_IRON)
    p0 = s2.get_state_dict()["players"][0]
    assert p0["seals"] == 2 and p0["iron"] == 1

    # 2 seals -> 1 pearl brings seals to 0 -> auto-exits seal phase cleanly (no infinite loop)
    s2.apply_action(ACT_SEALS_TO_PEARL)
    sd_after = s2.get_state_dict()
    assert sd_after["players"][0]["seals"] == 0 and sd_after["players"][0]["pearl"] == 1
    assert sd_after["current_player"] == 1  # Advanced to next player


def test_05_die_placement_coin_delta_lantern_priority_and_capacities() -> None:
    # A. Coin delta = die - base, insufficient coins forbidden; left-end lantern priority
    snap = _base_main_snapshot()
    # Bridge 0 (Red): [1, 6]; Bridge 1 (Black): [4] (only 1 die!)
    snap["bridge_dice"] = [[1, 6], [4], [2, 5]]
    snap["players"][0]["coins"] = 2
    snap["players"][0]["pearl"] = 0
    snap["courtiers_in_room"][0][0] = 1
    # Give P0 two Pearl-back cards in lantern (Starting Resource #1 & #2 -> +2 Pearl on lantern)
    snap["players"][0]["lantern_counts"] = [0, 0, 2, 0, 0, 0, 0]
    snap["players"][0]["lantern_card_count"] = 2
    snap["players"][0]["lantern_public_cards"] = [27, 28] + [-1] * 14
    s = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s.load_external_state(json.dumps(snap))
    legal = s.get_legal_actions()

    # Bridge 0 Left (val=1) on DomainRed (base=6): delta=-5, coins=2 -> forbidden!
    assert encode_place_die(0, 0, 8) not in legal
    # Bridge 0 Right (val=6) on DomainRed (base=6): delta=0 -> allowed!
    assert encode_place_die(0, 1, 8) in legal
    # Bridge 1 has only 1 die [4]: right-end actions must ALL be disabled; left-end allowed!
    assert all(encode_place_die(1, 1, sp) not in legal for sp in range(11))
    assert encode_place_die(1, 0, 5) in legal  # Outside0 (base 5, die 4 => -1 coin, coins=2>=1)

    # Take single die on Bridge 1 (left-end, val=4) -> Outside0 (base 5):
    # Coin delta = -1 (2->1), THEN lantern fires FIRST giving +2 Pearl (0->2)!
    s.apply_action(encode_place_die(1, 0, 5))
    sd = s.get_state_dict()
    assert sd["players"][0]["coins"] == 1
    assert sd["players"][0]["pearl"] == 2  # Lantern already resolved BEFORE Outside0 choice!
    assert ACT_CHOOSE_COURTIER in s.get_legal_actions()
    # Now Choose Courtier -> Enter Gate? No, let's place a courtier in Gate first so 2 pearls can climb!
    # Verify pearls were immediately usable in same turn:
    s.apply_action(ACT_CHOOSE_COURTIER)
    assert ACT_COURTIER_ENTER_GATE not in s.get_legal_actions()  # Only 1 coin (needs 2)

    # Repeat with 3 coins & a courtier already in Gate: 0 pearls -> lantern +2 pearls -> climb Gate->S0 immediately!
    snap_climb = _base_main_snapshot()
    snap_climb["bridge_dice"] = [[1, 6], [5], [2, 5]]  # Black die=5 on Outside0 (base=5, delta=0)
    snap_climb["courtiers_in_room"][0][0] = 1  # P0 has 1 courtier in Gate
    snap_climb["players"][0]["coins"] = 0
    snap_climb["players"][0]["pearl"] = 0
    snap_climb["players"][0]["lantern_counts"] = [0, 0, 2, 0, 0, 0, 0]
    snap_climb["players"][0]["lantern_card_count"] = 2
    snap_climb["players"][0]["lantern_public_cards"] = [27, 28] + [-1] * 14
    sc = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    sc.load_external_state(json.dumps(snap_climb))
    sc.apply_action(encode_place_die(1, 0, 5))  # Left-end Black 5 -> Outside0
    assert sc.get_state_dict()["players"][0]["pearl"] == 2
    sc.apply_action(ACT_CHOOSE_COURTIER)
    assert ACT_COURTIER_GATE_TO_S0 in sc.get_legal_actions()  # 2 pearls from lantern used immediately!

    # B. Capacities: 2P regular cap=1 vs 3P/4P regular cap=2 (base printed val) vs Domain cap=1 vs Well unlimited
    snap_2p = _base_main_snapshot(num_players=2)
    snap_2p["action_space_dice"][5] = [encode_die(0, 5)]  # Outside0 already has 1 die
    s2p = eng.GameSession("thewhitecastle_2p", seed=1, model_path="", use_filter=False)
    s2p.load_external_state(json.dumps(snap_2p))
    assert encode_place_die(0, 1, 5) not in s2p.get_legal_actions()  # 2P blocks 2nd die on Outside0

    snap_3p = _base_main_snapshot(num_players=3)
    snap_3p["action_space_dice"][5] = [encode_die(0, 5)]  # Outside0 has 1 die
    snap_3p["well_dice"] = [encode_die(0, 1), encode_die(1, 2), encode_die(2, 3)]  # 3 dice in Well
    snap_3p["players"][0]["domain_dice"] = [encode_die(0, 6), -1, -1]  # Red domain occupied
    s3p = eng.GameSession("thewhitecastle_3p", seed=1, model_path="", use_filter=False)
    s3p.load_external_state(json.dumps(snap_3p))
    leg3p = s3p.get_legal_actions()
    assert encode_place_die(0, 1, 5) in leg3p      # 3P allows 2nd die on Outside0!
    assert encode_place_die(0, 1, 7) in leg3p      # Well unlimited (>3 dice)!
    assert encode_place_die(0, 1, 8) not in leg3p  # Personal Domain always cap 1!
    coins_before = s3p.get_state_dict()["players"][0]["coins"]
    # Red 5 on Outside0 (base 5): delta = 5 - 5 = 0 even as 2nd stacked die
    s3p.apply_action(encode_place_die(0, 1, 5))
    assert s3p.get_state_dict()["players"][0]["coins"] == coins_before


def test_06_personal_domain_official_errata_lock() -> None:
    # Case 1 (BGA replay verified): Die placement on Red row (0) does NOT lock row 0 for BonusPersonalDomain,
    # and consecutive BonusPersonalDomain triggers can repeatedly activate the same row!
    snap = _base_main_snapshot()
    snap["bridge_dice"] = [[6, 6], [4, 5], [3, 4]]
    snap["players"][0]["coins"] = 5
    snap["players"][0]["action_card_kind"] = 0
    snap["players"][0]["action_card_id"] = 0
    snap["pending"] = [
        {"kind": PEND_BONUS_DOMAIN, "player": 0, "params": [0, 0, 0]},
        {"kind": PEND_BONUS_DOMAIN, "player": 0, "params": [0, 0, 0]},
        {"kind": PEND_MAIN_PLACE_DIE, "player": 0, "params": [0, 0, 0]},
    ]
    s = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s.load_external_state(json.dumps(snap))
    # Place Red 6 on DomainRed (space 8) -> sets domain_row_used_die[0] = 1
    s.apply_action(encode_place_die(0, 1, 8))
    # First kPendBonusPersonalDomain: all 3 rows remain legal (including row 0!)
    leg_bonus = s.get_legal_actions()
    assert ACT_BONUS_DOMAIN_BASE + 0 in leg_bonus
    assert ACT_BONUS_DOMAIN_BASE + 1 in leg_bonus
    assert ACT_BONUS_DOMAIN_BASE + 2 in leg_bonus
    s.apply_action(ACT_BONUS_DOMAIN_BASE + 0)
    # Second kPendBonusPersonalDomain in same turn: row 0 is STILL legal!
    leg_bonus2 = s.get_legal_actions()
    assert ACT_BONUS_DOMAIN_BASE + 0 in leg_bonus2
    s.apply_action(ACT_BONUS_DOMAIN_BASE + 0)
    assert s.get_state_dict()["current_player"] == 1

    # Case 2: Bonus action used first on row 0 -> placing die on DomainRed is STILL legal if domain_dice[0] is empty!
    snap2 = _base_main_snapshot()
    snap2["bridge_dice"] = [[6, 6], [6, 6], [6, 6]]
    snap2["players"][0]["domain_row_used_bonus"] = [1, 0, 0]
    snap2["players"][0]["action_card_kind"] = 0
    snap2["players"][0]["action_card_id"] = 0
    s2 = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s2.load_external_state(json.dumps(snap2))
    leg2 = s2.get_legal_actions()
    assert encode_place_die(0, 1, 8) in leg2       # Red row open for die placement!
    assert encode_place_die(1, 1, 9) in leg2       # Black row open

    # Case 3: Cross-turn unlock after player completes turn & next turn begins
    s2.apply_action(encode_place_die(1, 1, 9))  # P0 places Black -> P1 turn
    s2.apply_action(encode_place_die(1, 0, 5))  # P1 places remaining Black (left-end) -> Outside0
    # Resolve P1 pending frames until P0's next turn starts
    for _ in range(10):
        if s2.current_player == 0 or s2.is_terminal:
            break
        s2.apply_action(s2.get_legal_actions()[0])
    assert s2.current_player == 0
    p0_next = s2.get_state_dict()["players"][0]
    assert p0_next["domain_row_used_die"] == [0, 0, 0]
    assert p0_next["domain_row_used_bonus"] == [0, 0, 0]


def test_07_courtier_climbing_empty_deck_fallback_and_warriors_mult() -> None:
    # A. Gate (2 coins, 1 VP, 0 mult) vs 1F (2 pearl, 3 VP, mult) vs 2-floor climb (5 pearl, 6 VP, mult)
    snap = _base_main_snapshot()
    snap["players"][0].update({"coins": 2, "pearl": 7})
    snap["yard_warriors"][0][0] = 1  # Yard 0 (2x weight) -> weighted_warriors = 2
    snap["yard_warriors"][1][0] = 1  # Yard 1 (1x weight) -> weighted_warriors = 3
    snap["pending"] = [
        {"kind": PEND_ACT_COURTIER, "player": 0, "params": [0, 0, 0]},
    ]
    s = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s.load_external_state(json.dumps(snap))

    # Enter Gate (82): costs 2 coins -> Gate count=1, courtiers_vp=1, warriors_mult=0 (Gate excluded!)
    assert ACT_COURTIER_ENTER_GATE in s.get_legal_actions()
    s.apply_action(ACT_COURTIER_ENTER_GATE)
    sd_gate = s.get_state_dict()
    assert sd_gate["players"][0]["coins"] == 0
    assert sd_gate["courtiers_in_room"][0][0] == 1
    assert sd_gate["players"][0]["score_breakdown"][1] == 1  # courtiers = 1
    assert sd_gate["players"][0]["score_breakdown"][3] == 0  # warriors_mult = 0 (Gate excluded!)

    # Climb Gate -> Diplomat0 (2 floors, action 86): costs 5 pearl -> 2F (6 VP) + warriors_mult = 1 * 3 = 3!
    assert ACT_COURTIER_GATE_TO_D0 in s.get_legal_actions()
    s.apply_action(ACT_COURTIER_GATE_TO_D0)
    sd_2f = s.get_state_dict()
    assert sd_2f["players"][0]["pearl"] == 2
    assert sd_2f["courtiers_in_room"][0][0] == 0
    assert sd_2f["courtiers_in_room"][4][0] == 1
    assert sd_2f["players"][0]["score_breakdown"][1] == 6  # courtiers = 6 (2F)
    assert sd_2f["players"][0]["score_breakdown"][3] == 3  # warriors_mult = 1 * (2*1 + 1*1) = 3

    # B. Empty 1F & 2F deck fallback: rooms never become empty, light action still triggers
    snap_empty = _base_main_snapshot()
    snap_empty["steward_deck_len"] = 0
    snap_empty["diplomat_deck_len"] = 0
    snap_empty["courtiers_in_room"][0][0] = 1
    snap_empty["players"][0]["pearl"] = 2
    snap_empty["pending"] = [{"kind": PEND_ACT_COURTIER, "player": 0, "params": [0, 0, 0]}]
    se = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    se.load_external_state(json.dumps(snap_empty))
    se.apply_action(ACT_COURTIER_GATE_TO_S0)  # Climb into Steward0 (#2) with empty deck
    sd_e = se.get_state_dict()
    assert sd_e["steward_slots"][0] == 2     # Room never becomes empty!
    assert sd_e["players"][0]["action_card_kind"] == 1  # Personal card unchanged when deck empty
    assert len(se.get_legal_actions()) > 0   # Light block choice still active


def test_08_end_of_round_gardens_passage_checkpoints_and_tiebreak() -> None:
    # A. R1 end: only bridge_count > 0 gardens trigger; bridge_count == 0 does NOT trigger
    snap_r1 = _base_main_snapshot(num_players=2, round_num=1)
    snap_r1["turns_taken_in_round"] = 5  # Last turn of Round 1
    snap_r1["current_player"] = 1
    snap_r1["bridge_dice"] = [[3], [], [1]]  # Red >0, Black ==0, White >0
    # Slot 0 (Red Rock): Garden #7 (+3 Coins); Slot 2 (Black Rock): Garden #8 (+2 Seals)
    snap_r1["garden_card_ids"] = [7, 1, 8, 2, 6, 3]
    snap_r1["garden_occupants"] = [1, 0, 1, 0, 0, 0]  # P0 occupies slot 0 (Red) & slot 2 (Black)
    snap_r1["players"][1]["coins"] = 5
    snap_r1["pending"] = [{"kind": PEND_MAIN_PLACE_DIE, "player": 1, "params": [0, 0, 0]}]
    sr1 = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    sr1.load_external_state(json.dumps(snap_r1))
    # P1 takes the ONLY White die [1] -> Well (space 7, +1 Seal, Well tiles), leaving Red [3] (>0) & Black [] (==0)
    sr1.apply_action(encode_place_die(2, 0, 7))
    # Resolve remaining pending (Well / Seal) until Round 2 begins
    for _ in range(10):
        sd_tmp = sr1.get_state_dict()
        if sd_tmp["round"] == 2:
            break
        sr1.apply_action(sr1.get_legal_actions()[0])
    sd_r2 = sr1.get_state_dict()
    assert sd_r2["round"] == 2
    assert sd_r2["players"][0]["coins"] == 8  # +3 from Garden #7 under Bridge 0 (bridge_count > 0)
    assert sd_r2["players"][0]["seals"] == 0  # +0 from Garden #8 under Bridge 1 (bridge_count == 0)

    # B. R3 end: gardens NEVER re-trigger even when bridge_count > 0
    snap_r3 = _base_main_snapshot(num_players=2, round_num=3)
    snap_r3["turns_taken_in_round"] = 5
    snap_r3["current_player"] = 1
    snap_r3["bridge_dice"] = [[3], [], [5]]  # Red >0; P1 will take White 5 -> Outside0 -> Gardener? No, Well
    snap_r3["garden_card_ids"] = [7, 1, 8, 2, 6, 3]
    snap_r3["garden_occupants"] = [1, 0, 0, 0, 0, 0]  # P0 on Red Rock #7 (+3 Coins)
    snap_r3["players"][0]["coins"] = 5
    snap_r3["pending"] = [{"kind": PEND_MAIN_PLACE_DIE, "player": 1, "params": [0, 0, 0]}]
    sr3 = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    sr3.load_external_state(json.dumps(snap_r3))
    sr3.apply_action(encode_place_die(2, 0, 7))
    for _ in range(10):
        if sr3.is_terminal:
            break
        sr3.apply_action(sr3.get_legal_actions()[0])
    assert sr3.is_terminal
    assert sr3.get_state_dict()["players"][0]["coins"] == 5  # Unchanged: no R3 garden re-trigger!

    # C. Passage checkpoints (1/2/3 seals at 6, 11, 15) & passage_prio stacking
    snap_p = _base_main_snapshot()
    snap_p["players"][0].update({"passage_pos": 5, "seals": 1})
    snap_p["pending"] = [{"kind": PEND_PASSAGE_CKPT, "player": 0, "params": [2, 6, 1]}]
    sp = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    sp.load_external_state(json.dumps(snap_p))
    assert set(sp.get_legal_actions()) == {ACT_PASSAGE_STOP, ACT_PASSAGE_PAY1}
    sp.apply_action(ACT_PASSAGE_PAY1)
    assert sp.get_state_dict()["players"][0]["passage_pos"] == 7
    assert sp.get_state_dict()["players"][0]["seals"] == 0

    # Stop at checkpoint if declining to pay
    snap_p2 = _base_main_snapshot()
    snap_p2["players"][0].update({"passage_pos": 10, "seals": 2})
    snap_p2["pending"] = [{"kind": PEND_PASSAGE_CKPT, "player": 0, "params": [2, 11, 2]}]
    sp2 = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    sp2.load_external_state(json.dumps(snap_p2))
    assert set(sp2.get_legal_actions()) == {ACT_PASSAGE_STOP, ACT_PASSAGE_PAY2}
    sp2.apply_action(ACT_PASSAGE_STOP)
    assert sp2.get_state_dict()["players"][0]["passage_pos"] == 10
    assert sp2.get_state_dict()["players"][0]["seals"] == 2

    # D. Tiebreaker (total_vp, passage_pos, passage_prio): more coins loses if behind on Time Track!
    snap_tie = _base_main_snapshot()
    snap_tie["phase"] = PHASE_GAMEOVER
    snap_tie["terminal"] = True
    # P0: 9 coins (1 leftover VP), passage_pos=6 (3 VP) => total 4 VP
    # P1: 5 coins (1 leftover VP), passage_pos=7 (3 VP) => total 4 VP (tied VP, P0 has more coins, P1 ahead on time!)
    snap_tie["players"][0].update({"coins": 9, "passage_pos": 6, "passage_prio": 10})
    snap_tie["players"][1].update({"coins": 5, "passage_pos": 7, "passage_prio": 5})
    st_tie = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    st_tie.load_external_state(json.dumps(snap_tie))
    assert st_tie.winner == 1  # P1 wins despite fewer coins!

    # Equal total_vp and equal passage_pos: higher passage_prio (arrived later) wins!
    snap_tie["players"][0].update({"coins": 9, "passage_pos": 6, "passage_prio": 10})
    snap_tie["players"][1].update({"coins": 5, "passage_pos": 6, "passage_prio": 12})
    st_tie.load_external_state(json.dumps(snap_tie))
    assert st_tie.winner == 1


def test_09_endgame_six_category_scoring_formula() -> None:
    snap = _base_main_snapshot()
    snap["phase"] = PHASE_GAMEOVER
    snap["terminal"] = True
    # P0 setup:
    # 1) instant_and_lantern: 11
    # 2) courtiers: 1 in Gate (1) + 2 in 1F (6) + 1 in 2F (6) + 1 in 3F (10) = 23
    # 3) gardeners: occupy slot 0 (#6, 1 VP) & slot 1 (#1, 9 VP) -> 10
    # 4) warriors_mult: inner_courtiers=(2+1+1)=4 * (2*yard0(2) + 1*yard1(1) + 1*yard2(1)) = 4 * 6 = 24
    # 5) time_track: passage_pos=18 -> 10 + (18 - 15) = 13
    # 6) leftover_resources: coins=13, seals=2 => floor(15/5)=3; food=7(+2), iron=3(+1), pearl=2(+0) => 6
    snap["courtiers_in_room"][0][0] = 1
    snap["courtiers_in_room"][1][0] = 2
    snap["courtiers_in_room"][4][0] = 1
    snap["courtiers_in_room"][6][0] = 1
    snap["garden_card_ids"] = [6, 1, 7, 2, 8, 3]
    snap["garden_occupants"] = [1, 1, 0, 0, 0, 0]
    snap["yard_warriors"] = [[2, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
    snap["players"][0].update({
        "vp_during_game": 11,
        "passage_pos": 18,
        "coins": 13,
        "seals": 2,
        "food": 7,
        "iron": 3,
        "pearl": 2,
    })
    # P1 time_track tiers check: pos 5->0, 6->3, 11->6, 15->10
    s = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s.load_external_state(json.dumps(snap))
    sd = s.get_state_dict()
    assert sd["score_breakdown_categories"] == [
        "instant_and_lantern", "courtiers", "gardeners",
        "warriors_mult", "time_track", "leftover_resources",
    ]
    bd = sd["players"][0]["score_breakdown"]
    assert bd == [11, 23, 10, 24, 13, 6]
    assert sd["players"][0]["total_score"] == sum(bd) == 87

    for pos, expected_vp in ((0, 0), (5, 0), (6, 3), (10, 3), (11, 6), (14, 6), (15, 10), (20, 15)):
        snap["players"][1]["passage_pos"] = pos
        s.load_external_state(json.dumps(snap))
        assert s.get_state_dict()["players"][1]["score_breakdown"][4] == expected_vp


# ==============================================================================
# 3. Main TokenTransformer Encoder & Autoregressive Belief Network Tests
# ==============================================================================

def test_10_main_encoder_relation_bias_slots_and_onnx(tmp_path: Path) -> None:
    meta = eng.game_metadata("thewhitecastle")
    tl = meta["token_layout"]
    assert tl["token_dim"] == TOKEN_DIM and TOKEN_DIM % 8 == 0
    assert tl["variable_tokens"] is True
    assert tl["relation_key_column"] == 91
    assert tl["relation_link_column"] == 92
    assert tl["relation_link_count"] == 4

    # Verify no conflicting anchor pointer bindings across all 40x11 slots
    aa = tl["anchor_action"]
    n_anc, n_heads = tl["num_anchor_ids"], tl["num_pointer_heads"]
    assert len(aa) == n_anc * n_heads
    seen_slots: set[tuple[int, int]] = set()
    pointer_actions: set[int] = set()
    for anc in range(n_anc):
        for h in range(n_heads):
            act = int(aa[anc * n_heads + h])
            if act >= 0:
                assert 0 <= act < 256
                assert (anc, h) not in seen_slots
                seen_slots.add((anc, h))
                pointer_actions.add(act)
    assert len(pointer_actions) == 112

    total_rel_edges = 0
    for gid, _ in VARIANTS:
        sess = eng.GameSession(gid, seed=101, model_path="", use_filter=False)
        rng = np.random.default_rng(101)
        for _ in range(50):
            if sess.is_terminal:
                break
            cur = sess.current_player
            legal = sess.get_legal_actions()
            enc = sess._encode(cur)
            feats = np.asarray(enc["features"], dtype=np.float32)
            assert feats.size > 0 and feats.size % TOKEN_DIM == 0
            assert np.all(np.isfinite(feats))
            toks = feats.reshape(-1, TOKEN_DIM)

            # RelationBias: links @ key^T must contain rich valid non-zero edges with no dangling links
            keys = np.round(toks[:, 91]).astype(np.int32)
            valid_keys = {int(k) for k in keys if k > 0}
            links = np.round(toks[:, 92:96]).astype(np.int32)
            for row_links in links:
                for lid in row_links:
                    if lid > 0:
                        assert int(lid) in valid_keys, f"Dangling rel_link {lid}"
                        total_rel_edges += int(np.sum(keys == lid))

            # Every legal pointer action must have its 1-based anchor emitted in token col 2
            emitted_anchors = {int(round(a)) for a in toks[:, 2] if round(a) > 0}
            for act in legal:
                if act in pointer_actions:
                    anc_idx = [anc for (anc, h) in seen_slots if aa[anc * n_heads + h] == act][0]
                    assert (anc_idx + 1) in emitted_anchors

            sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))

    assert total_rel_edges > 500, f"Expected rich RelationBias edges, got {total_rel_edges}"

    # Verify randomize_unseen invariance on encoder features via test_belief_tracker + observer check
    s_t = eng.GameSession("thewhitecastle", seed=55, model_path="", use_filter=False)
    obs1 = eng.GameSession("thewhitecastle", seed=111, model_path="", use_filter=False)
    obs2 = eng.GameSession("thewhitecastle", seed=222, model_path="", use_filter=False)
    init = s_t.extract_initial_observation(0)
    obs1.apply_initial_observation(0, init)
    obs2.apply_initial_observation(0, init)
    assert obs1._encode(0)["features"] == obs2._encode(0)["features"] == s_t._encode(0)["features"]

    # PyTorch TokenTransformerPVNet forward + ONNX selfplay check
    main_net, _, main_onnx, _ = _make_test_models(tmp_path)
    x = torch.from_numpy(np.asarray(s_t._encode(0)["features"], dtype=np.float32).reshape(1, -1))
    with torch.no_grad():
        logits, val = main_net(x)
    assert logits.shape == (1, 256) and val.shape == (1, 2)
    assert torch.all(torch.isfinite(logits)) and torch.all(torch.isfinite(val))

    ep = eng.run_selfplay_episode(
        game_id="thewhitecastle",
        seed=12,
        model_path=str(main_onnx),
        simulations=4,
        max_game_plies=30,
        temperature=1.0,
    )
    assert len(ep["samples"]) > 0


def test_11_autoregressive_belief_network_and_unknown_lantern_sampling(tmp_path: Path) -> None:
    meta = eng.game_metadata("thewhitecastle")
    seq_layout = meta["belief_sequence_layout"]
    assert seq_layout["classes"] == BELIEF_CLASSES
    assert seq_layout["segments"] == BELIEF_SEGMENTS
    assert len(seq_layout["class_groups"]) == BELIEF_CLASSES
    assert set(seq_layout["class_groups"]) == set(range(BELIEF_GROUPS))

    _, _, main_onnx, belief_onnx = _make_test_models(tmp_path)

    # 1. Standard selfplay with autoregressive belief evaluator (triggers prepare_for_root & extract_labels)
    ep = eng.run_selfplay_episode(
        game_id="thewhitecastle",
        seed=77,
        model_path=str(main_onnx),
        belief_model_path=str(belief_onnx),
        simulations=6,
        world_cap=4,
        max_game_plies=40,
        temperature=1.0,
    )
    assert len(ep["samples"]) > 0 and len(ep["belief_samples"]) > 0
    for bs in ep["belief_samples"]:
        feats = np.asarray(bs["features"], dtype=np.float32)
        rem = np.asarray(bs["remaining"], dtype=np.int32)
        hands = np.asarray(bs["hand_counts"], dtype=np.int32)
        assert feats.shape == (BELIEF_FEAT_DIM,)
        assert np.all(np.isfinite(feats))
        assert rem.shape == (BELIEF_CLASSES,)
        assert hands.shape == (BELIEF_SEGMENTS, BELIEF_CLASSES)
        # extract_labels contract: 0 <= sum_seg target <= pool
        assert np.all((rem == 0) | (rem == 1))
        assert np.all(hands >= 0) and np.all(hands.sum(axis=0) <= rem)

        rows = eng.belief_sequence_training_rows(
            BELIEF_CLASSES, BELIEF_SEGMENTS, rem[None, :], hands[None, :, :], seq_layout["class_groups"]
        )
        t_rows = np.asarray(rows["target"], dtype=np.int64)
        lp_rows = np.asarray(rows["log_prior"], dtype=np.float32)
        pref_rows = np.asarray(rows["prefix"], dtype=np.float32)
        assert t_rows.shape[0] == int(hands.sum())
        assert lp_rows.shape == (t_rows.shape[0], BELIEF_CLASSES)
        assert np.all(np.isfinite(pref_rows))
        if t_rows.shape[0] > 0:
            assert np.all((t_rows >= 0) & (t_rows < BELIEF_CLASSES))
            assert np.all(rem[t_rows] == 1)
            assert np.all(np.isfinite(lp_rows[np.arange(t_rows.shape[0]), t_rows]))

    # 2. BGA mid-game snapshot with face-down unknown lanterns (-2..-7 for groups G0..G5)
    snap_unk = _base_main_snapshot(num_players=2, round_num=2)
    # P0 & P1 each have unknown lantern cards from G0(-2), G2(-4), G5(-7)
    snap_unk["players"][0]["lantern_card_count"] = 2
    snap_unk["players"][0]["unknown_lantern_by_group"] = [1, 0, 1, 0, 0, 0]
    snap_unk["players"][0]["lantern_public_cards"] = [-2, -4] + [-1] * 14
    snap_unk["players"][1]["lantern_card_count"] = 2
    snap_unk["players"][1]["unknown_lantern_by_group"] = [0, 1, 0, 0, 0, 1]
    snap_unk["players"][1]["lantern_public_cards"] = [-3, -7] + [-1] * 14

    s_u1 = eng.GameSession(
        "thewhitecastle", seed=1001, model_path=str(main_onnx),
        belief_model_path=str(belief_onnx), use_filter=False,
    )
    s_u2 = eng.GameSession(
        "thewhitecastle", seed=2002, model_path=str(main_onnx),
        belief_model_path=str(belief_onnx), use_filter=False,
    )
    snap_unk["hidden_fill_seed"] = 111111
    s_u1.load_external_state(json.dumps(snap_unk))
    snap_unk["hidden_fill_seed"] = 999999
    s_u2.load_external_state(json.dumps(snap_unk))

    # Zero hidden-info leakage: different hidden fills produce bit-identical belief_features!
    bf1 = np.asarray(s_u1.belief_features(0), dtype=np.float32)
    bf2 = np.asarray(s_u2.belief_features(0), dtype=np.float32)
    assert bf1.shape == (BELIEF_FEAT_DIM,) and np.all(np.isfinite(bf1))
    assert np.array_equal(bf1, bf2)

    # Trigger MCTS root with prepare_for_root + randomize_unseen sampling on unknown-lantern state
    ai_res = s_u1.get_ai_action(simulations=6, temperature=0.0, world_cap=4)
    assert ai_res["action"] in s_u1.get_legal_actions()


def test_12_rule_v1_rollout_low_die_and_no_seal_loop() -> None:
    """Regression: rule_v1 rolls out full turn chains and never loops on 144<->148."""
    # A1. kPhaseMainTurn (PEND_TURN_PRE_SEAL): coins=4, seals=2, only 1-pip dice on bridges.
    #     1F (cost 2) and Outside (cost 4) are already affordable; Personal Domain (cost 5)
    #     is worse than Steward/Outside here. rule_v1 must exit via 148 (not 144) and place a die (8..73).
    snap_pre = _base_main_snapshot(num_players=2, round_num=2)
    snap_pre["bridge_dice"] = [[1], [1], [1]]
    snap_pre["players"][0].update({"coins": 4, "seals": 2, "food": 4, "iron": 5, "pearl": 2})
    snap_pre["courtiers_in_room"][0][0] = 1
    snap_pre["pending"] = [{"kind": PEND_TURN_PRE_SEAL, "player": 0, "params": [1, 0, 0]}]
    s_pre = eng.GameSession("thewhitecastle", seed=1, model_path="", use_filter=False)
    s_pre.load_external_state(json.dumps(snap_pre))
    act_pre = int(s_pre.get_heuristic_action("rule_v1", temperature=0.0)["action"])
    assert act_pre == ACT_CONFIRM_SEAL_END, f"Expected 148 to skip useless seal exchange, got {act_pre}"
    s_pre.apply_action(act_pre)
    act_die = int(s_pre.get_heuristic_action("rule_v1", temperature=0.0)["action"])
    assert 8 <= act_die <= 73, f"Expected die placement 8..73 after 148, got {act_die}"

    # A2. kPhaseMainTurn (PEND_MAIN_PLACE_DIE): coins=4, seals=2, only 1-pip dice on bridges.
    #     Even though 1F/Outside deduct coins (-2/-4), rollout resolves the full reward chain
    #     so rule_v1 directly picks a die placement 8..73 (and prefers high-value Steward/Outside over Well).
    snap_main = _base_main_snapshot(num_players=2, round_num=2)
    snap_main["bridge_dice"] = [[1], [1], [1]]
    snap_main["players"][0].update({"coins": 4, "seals": 2, "food": 4, "iron": 5, "pearl": 2})
    snap_main["courtiers_in_room"][0][0] = 1
    snap_main["pending"] = [{"kind": PEND_MAIN_PLACE_DIE, "player": 0, "params": [0, 0, 0]}]
    s_main = eng.GameSession("thewhitecastle", seed=2, model_path="", use_filter=False)
    s_main.load_external_state(json.dumps(snap_main))
    act_main = int(s_main.get_heuristic_action("rule_v1", temperature=0.0)["action"])
    assert 8 <= act_main <= 73, f"Expected die placement 8..73, got {act_main}"
    assert (act_main - ACT_PLACE_DIE_BASE) % 11 != 7, "Should not dump onto Well due to unrolled coin delta"

    # B1. kPendTurnEndSeal in Round 2: must confirm 148 immediately, never waste seal on 144.
    snap_end_r2 = _base_main_snapshot(num_players=2, round_num=2)
    snap_end_r2["players"][0].update({"coins": 4, "seals": 2, "food": 1, "iron": 1, "pearl": 1})
    snap_end_r2["pending"] = [{"kind": PEND_TURN_END_SEAL, "player": 0, "params": [0, 0, 0]}]
    s_end_r2 = eng.GameSession("thewhitecastle", seed=3, model_path="", use_filter=False)
    s_end_r2.load_external_state(json.dumps(snap_end_r2))
    act_end_r2 = int(s_end_r2.get_heuristic_action("rule_v1", temperature=0.0)["action"])
    assert act_end_r2 == ACT_CONFIRM_SEAL_END, f"Expected 148 in R2 end-seal, got {act_end_r2}"

    # B2. kPendTurnEndSeal on final turn of Round 3 (non-threshold resources, even while behind):
    #     144 preserves floor((coins+seals)/5) and loses seal flexibility -> must pick 148 directly.
    snap_end_r3 = _base_main_snapshot(num_players=2, round_num=3)
    snap_end_r3["turns_taken_in_round"] = 5
    snap_end_r3["players"][0].update({"coins": 4, "seals": 2, "food": 1, "iron": 1, "pearl": 1, "vp_during_game": 5})
    snap_end_r3["players"][1].update({"vp_during_game": 25})
    snap_end_r3["pending"] = [{"kind": PEND_TURN_END_SEAL, "player": 0, "params": [0, 0, 0]}]
    s_end_r3 = eng.GameSession("thewhitecastle", seed=4, model_path="", use_filter=False)
    s_end_r3.load_external_state(json.dumps(snap_end_r3))
    act_end_r3 = int(s_end_r3.get_heuristic_action("rule_v1", temperature=0.0)["action"])
    assert act_end_r3 == ACT_CONFIRM_SEAL_END, f"Expected 148 in R3 end-seal, got {act_end_r3}"
