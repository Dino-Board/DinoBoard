"""Unit tests for BurgundyTokenEncoderV2Surgical (80-dim ultra-surgical V2 fix)."""
from __future__ import annotations

import numpy as np
import pytest

import dinoboard_engine as eng
from training.cli import find_game_config, find_train_config
from training.game_ids import base_game_id

HEADER = 7
V2_TOK_DIM = 80
N_TOKENS = 105

TOK_SELF_STORAGE_BASE = 25
TOK_OPP_STORAGE_BASE = 28
TOK_OWN_HEX_BASE = 31

BLD_MARKET = 0
BLD_CARPENTER = 1
BLD_CHURCH = 2
BLD_WAREHOUSE = 3
BLD_BOARDING_HOUSE = 4
BLD_BANK = 5
BLD_TOWN_HALL = 6
BLD_WATCHTOWER = 7
ANIM_SHEEP_4 = 10
TILE_CASTLE = 46
TILE_SHIP = 48


def _tokens_80(session: eng.GameSession, perspective: int) -> np.ndarray:
    enc = session._encode(perspective, False)
    arr = np.asarray(enc["features"], dtype=np.float32)
    assert arr.shape == (N_TOKENS * V2_TOK_DIM,)
    return arr.reshape(N_TOKENS, V2_TOK_DIM)


def _feat(tok: np.ndarray, row: int, idx: int) -> float:
    return float(tok[row, HEADER + idx])


def _setup_board4_pair(
    *,
    phase: int = 0,
    round_idx: int = 0,
    p0_duchy: dict[int, int] | None = None,
) -> tuple[eng.GameSession, eng.GameSession]:
    sessions = []
    for gid in ("burgundy", "burgundy_v2_fix"):
        gs = eng.GameSession(gid, seed=1234, model_path="", use_filter=False)
        gs._force_write_field("board_id", [], 3)
        gs._force_write_field("player_board_id", [0], 3)
        gs._force_write_field("player_board_id", [1], 3)
        gs._force_write_field("phase", [], phase)
        gs._force_write_field("round", [], round_idx)
        gs._force_write_field("turn_in_round", [], 0)
        gs._force_write_field("round_order", [0], 0)
        gs._force_write_field("round_order", [1], 1)
        gs._force_write_field("current_player", [], 0)
        gs._force_write_field("free_actions", [], 0)
        gs._force_write_field("bought_this_turn", [], 0)
        gs._force_write_field("pending_len", [], 0)
        for p in range(2):
            gs._force_write_field("dice", [p, 0], 3)
            gs._force_write_field("dice", [p, 1], 4)
            gs._force_write_field("player_vp", [p], 20)
            gs._force_write_field("player_silver", [p], 0)
            gs._force_write_field("player_workers", [p], 6)
            gs._force_write_field("player_knowledge_mask", [p], 0)
            gs._force_write_field("player_bonus_count", [p], 0)
            gs._force_write_field("player_mines_count", [p], 0)
            for s in range(3):
                gs._force_write_field("player_storage", [p, s], -1)
            for c in range(6):
                gs._force_write_field("player_goods", [p, c], 0)
                gs._force_write_field("player_sold_goods", [p, c], 0)
                gs._force_write_field("player_score_cat", [p, c], 0)
            for h in range(37):
                gs._force_write_field("player_duchy", [p, h], -1)
        for c in range(6):
            gs._force_write_field("color_bonus_claimed", [c], 0)
            gs._force_write_field("color_bonus_first_seat", [c], -1)
            gs._force_write_field("color_bonus_second_seat", [c], -1)
        for h, tid in (p0_duchy or {18: TILE_CASTLE}).items():
            gs._force_write_field("player_duchy", [0, h], tid)
        gs._force_write_field("player_duchy", [1, 18], TILE_CASTLE)
        sessions.append(gs)
    return sessions[0], sessions[1]


def test_v2_fix_variants_and_layout() -> None:
    for gid in ("burgundy_v2_fix", "burgundy_1st_v2_fix", "burgundy_mix_v2_fix"):
        assert base_game_id(gid) == "burgundy"
        meta = eng.game_metadata(gid)
        layout = meta["token_layout"]
        assert layout["token_dim"] == 80
        assert layout["relation_key_column"] == 76
        assert layout["relation_link_column"] == 77
        cfg = find_game_config(gid)
        assert cfg["action_space"] == 135
    _, tpath = find_train_config("burgundy_mix_v2_fix")
    assert tpath.exists()


def test_v2_fix_preserves_v2_when_no_frontier_dup() -> None:
    """In normal Phase A states without duplicate frontier slots, V2Surgical == V2 bit-for-bit."""
    for seed in (7, 19, 42):
        gs_v2 = eng.GameSession("burgundy_mix", seed=seed, model_path="", use_filter=False)
        gs_fx = eng.GameSession("burgundy_mix_v2_fix", seed=seed, model_path="", use_filter=False)
        rng = np.random.default_rng(seed)
        for _ in range(18):
            if gs_v2.is_terminal:
                break
            legal = gs_v2.get_all_legal_actions()
            act = int(legal[int(rng.integers(len(legal)))])
            gs_v2.apply_action(act)
            gs_fx.apply_action(act)
        t_v2 = _tokens_80(gs_v2, gs_v2.current_player)
        t_fx = _tokens_80(gs_fx, gs_fx.current_player)
        # Non-storage / non-hex tokens (Global, Player, DepotGoods, DepotTile, BlackTile) MUST match bit-for-bit
        assert np.array_equal(t_v2[:25], t_fx[:25])


def test_v2_fix_suppresses_duplicate_frontier_building_only() -> None:
    """3x Warehouse on Board #4 with only Region 2 (#2, #11) empty: slot 0 intact, slots 1 & 2 suppressed."""
    p0_duchy = {
        18: TILE_CASTLE,
        6: BLD_MARKET,
        9: BLD_CARPENTER,
        10: BLD_CHURCH,
        22: BLD_MARKET,
        28: BLD_CARPENTER,
        25: BLD_MARKET,
        26: BLD_CARPENTER,
        27: BLD_CHURCH,
        30: BLD_BANK,
        34: BLD_WATCHTOWER,
    }
    gs_v2, gs_fx = _setup_board4_pair(phase=0, round_idx=0, p0_duchy=p0_duchy)
    for gs in (gs_v2, gs_fx):
        gs._force_write_field("player_knowledge_mask", [0], 1 << (16 - 1))
        for s in range(3):
            gs._force_write_field("player_storage", [0, s], BLD_WAREHOUSE)

    t_v2 = _tokens_80(gs_v2, 0)
    t_fx = _tokens_80(gs_fx, 0)

    # Slot 0 stays bit-for-bit identical to V2
    assert np.array_equal(t_v2[TOK_SELF_STORAGE_BASE + 0], t_fx[TOK_SELF_STORAGE_BASE + 0])
    # Slots 1 & 2 are suppressed: legal/afford/synergy cleared, unused cols 45/46 untouched (0.0)
    for s in (1, 2):
        row = TOK_SELF_STORAGE_BASE + s
        assert _feat(t_fx, row, 0) == 1.0
        assert _feat(t_fx, row, 1) == 1.0
        assert _feat(t_fx, row, 2 + 14) == 0.0
        assert _feat(t_fx, row, 2 + 15) == 0.0
        for idx in (36, 37, 38, 39, 42, 43, 44, 45, 46):
            assert _feat(t_fx, row, idx) == 0.0
    # Hex #11 (frontier) keeps slot 0 preview, zeroes slots 1 & 2 preview, and keeps f[34]=1.0
    h11 = TOK_OWN_HEX_BASE + 11
    assert _feat(t_fx, h11, 34) == 1.0
    assert _feat(t_fx, h11, 43) == 1.0
    for idx in range(46, 52):
        assert _feat(t_fx, h11, idx) == 0.0


def test_v2_fix_phase_e_budget_and_ship_preservation() -> None:
    """Phase E Round 5 with 1 die left: Ship f[2+32..33] stays 1.0 even when suppressed, f[34] recomputed."""
    gs_v2, gs_fx = _setup_board4_pair(
        phase=4,
        round_idx=4,
        p0_duchy={18: TILE_CASTLE, 15: ANIM_SHEEP_4, 16: ANIM_SHEEP_4},
    )
    for gs in (gs_v2, gs_fx):
        gs._force_write_field("dice", [0, 0], 3)
        gs._force_write_field("dice", [0, 1], 0)
        gs._force_write_field("player_storage", [0, 0], TILE_SHIP)
        gs._force_write_field("player_storage", [0, 1], ANIM_SHEEP_4)

    t_fx = _tokens_80(gs_fx, 0)
    # Sheep-4 on #17 wins the 1 remaining die; Ship (slot 0) is suppressed in Phase E
    assert _feat(t_fx, TOK_SELF_STORAGE_BASE + 1, 36) > 0.0
    assert _feat(t_fx, TOK_SELF_STORAGE_BASE + 0, 36) == 0.0
    # NEVER clear f[2+32..33] on Ship/Mine/Castle
    assert _feat(t_fx, TOK_SELF_STORAGE_BASE + 0, 2 + 32) == 1.0
    assert _feat(t_fx, TOK_SELF_STORAGE_BASE + 0, 2 + 33) == 1.0
    # Frontier Ship hex #12 had only slot 0 legal -> f[34] (any_st) recomputed to 0.0!
    assert _feat(t_fx, TOK_OWN_HEX_BASE + 12, 34) == 0.0
    assert _feat(t_fx, TOK_OWN_HEX_BASE + 12, 43) == 0.0
    # Frontier Sheep hex #17 keeps slot 1 and f[34] == 1.0
    assert _feat(t_fx, TOK_OWN_HEX_BASE + 17, 34) == 1.0
    assert _feat(t_fx, TOK_OWN_HEX_BASE + 17, 46) == 1.0
