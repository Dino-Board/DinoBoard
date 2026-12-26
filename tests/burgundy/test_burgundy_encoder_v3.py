"""Comprehensive unit tests for BurgundyTokenEncoderV3 (88-dim opt-in encoder)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from training.model import create_model_from_config, export_onnx
from training.symmetry import parse_symmetry_augmentation

ROOT = Path(__file__).resolve().parents[2]

HEADER = 7
V3_TOK_DIM = 88
N_TOKENS = 105

# Token row offsets in the 105-token sequence
TOK_GLOBAL = 0
TOK_SELF_PLAYER = 1
TOK_OPP_PLAYER = 2
TOK_DEPOT_GOODS_BASE = 3
TOK_DEPOT_TILE_BASE = 9
TOK_BLACK_TILE_BASE = 21
TOK_SELF_STORAGE_BASE = 25
TOK_OPP_STORAGE_BASE = 28
TOK_OWN_HEX_BASE = 31
TOK_OPP_HEX_BASE = 68

# TileId constants from burgundy_data.h
BLD_MARKET = 0
BLD_CARPENTER = 1
BLD_CHURCH = 2
BLD_WAREHOUSE = 3
BLD_BOARDING_HOUSE = 4
BLD_BANK = 5
BLD_TOWN_HALL = 6
BLD_WATCHTOWER = 7
ANIM_SHEEP_4 = 10  # 8 + 0*3 + (4-2)
TILE_CASTLE = 46
TILE_MINE = 47
TILE_SHIP = 48


def _tokens_v3(session: eng.GameSession, perspective: int) -> np.ndarray:
    enc = session._encode(perspective, False)
    arr = np.asarray(enc["features"], dtype=np.float32)
    assert arr.shape == (N_TOKENS * V3_TOK_DIM,)
    return arr.reshape(N_TOKENS, V3_TOK_DIM)


def _feat(tok: np.ndarray, row: int, idx: int) -> float:
    return float(tok[row, HEADER + idx])


def _setup_blank_board4_session(
    game_id: str = "burgundy_v3",
    *,
    phase: int = 0,
    round_idx: int = 0,
    current_player: int = 0,
    p0_duchy: dict[int, int] | None = None,
    p1_duchy: dict[int, int] | None = None,
) -> eng.GameSession:
    gs = eng.GameSession(game_id, seed=1234, model_path="", use_filter=False)
    gs._force_write_field("board_id", [], 3)
    gs._force_write_field("player_board_id", [0], 3)
    gs._force_write_field("player_board_id", [1], 3)
    gs._force_write_field("phase", [], phase)
    gs._force_write_field("round", [], round_idx)
    gs._force_write_field("turn_in_round", [], 0)
    gs._force_write_field("round_order", [0], 0)
    gs._force_write_field("round_order", [1], 1)
    gs._force_write_field("current_player", [], current_player)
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
    for h, tid in (p1_duchy or {18: TILE_CASTLE}).items():
        gs._force_write_field("player_duchy", [1, h], tid)
    return gs


def test_v2_zero_change_guarantee() -> None:
    """V2 games retain 80-dim / rel_key=76; V3 opt-in games expose 88-dim / rel_key=84."""
    for gid in ("burgundy", "burgundy_1st", "burgundy_mix"):
        meta = eng.game_metadata(gid)
        layout = meta["token_layout"]
        assert layout["token_dim"] == 80
        assert layout["relation_key_column"] == 76
        assert layout["relation_link_column"] == 77
        enc = eng.encode_state(gid, seed=7)
        assert len(enc["features"]) == N_TOKENS * 80

    for gid in ("burgundy_v3", "burgundy_1st_v3", "burgundy_mix_v3"):
        meta = eng.game_metadata(gid)
        layout = meta["token_layout"]
        assert layout["token_dim"] == V3_TOK_DIM
        assert layout["relation_key_column"] == 84
        assert layout["relation_link_column"] == 85
        assert layout["relation_link_count"] == 3
        enc = eng.encode_state(gid, seed=7)
        assert len(enc["features"]) == N_TOKENS * V3_TOK_DIM


def test_v3_duplicate_building_dedup_with_and_without_k1() -> None:
    """3x Warehouse in storage with only hexes #2 and #11 (both Region 2) empty on Board #4."""
    # Board #4 building hexes:
    #   Region 2: [2, 6, 9, 10, 11]  (leave #2 and #11 empty; #11 touches #18, #2 touches #6)
    #   Region 9: [22, 28]
    #   Region 11: [25, 26, 27, 30, 34]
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
    gs = _setup_blank_board4_session(phase=0, round_idx=0, p0_duchy=p0_duchy)
    # Give AI K16 (Warehouse knowledge) and 3x Warehouse in storage
    gs._force_write_field("player_knowledge_mask", [0], 1 << (16 - 1))
    for s in range(3):
        gs._force_write_field("player_storage", [0, s], BLD_WAREHOUSE)

    # Without K1: only 1 Warehouse can enter Region 2 -> slots 1 & 2 are dead
    tok_no_k1 = _tokens_v3(gs, 0)
    assert _feat(tok_no_k1, TOK_SELF_STORAGE_BASE + 0, 45) == 0.0
    assert _feat(tok_no_k1, TOK_SELF_STORAGE_BASE + 0, 36) > 0.0
    assert _feat(tok_no_k1, TOK_SELF_STORAGE_BASE + 0, 2 + 14) == 1.0
    assert _feat(tok_no_k1, TOK_SELF_STORAGE_BASE + 0, 46) > 0.0
    for dead_s in (1, 2):
        row = TOK_SELF_STORAGE_BASE + dead_s
        assert _feat(tok_no_k1, row, 45) == 1.0
        assert _feat(tok_no_k1, row, 36) == 0.0
        assert _feat(tok_no_k1, row, 37) == 0.0
        assert _feat(tok_no_k1, row, 2 + 14) == 0.0
    for h in (2, 11):
        h_row = TOK_OWN_HEX_BASE + h
        assert _feat(tok_no_k1, h_row, 43) == 1.0
        assert _feat(tok_no_k1, h_row, 44) > 0.0
        assert _feat(tok_no_k1, h_row, 45) == 0.0
        for idx in range(46, 52):
            assert _feat(tok_no_k1, h_row, idx) == 0.0
    assert _feat(tok_no_k1, TOK_SELF_PLAYER, 70) == pytest.approx(2.0 / 3.0, abs=1e-5)

    # With K1 (Yellow Tile #1): duplicate buildings allowed -> slots 0 & 1 active, slot 2 dead (only 2 hexes left)
    gs._force_write_field("player_knowledge_mask", [0], (1 << (1 - 1)) | (1 << (16 - 1)))
    tok_with_k1 = _tokens_v3(gs, 0)
    for act_s in (0, 1):
        row = TOK_SELF_STORAGE_BASE + act_s
        assert _feat(tok_with_k1, row, 45) == 0.0
        assert _feat(tok_with_k1, row, 36) > 0.0
        assert _feat(tok_with_k1, row, 46) > 0.0
    dead_row = TOK_SELF_STORAGE_BASE + 2
    assert _feat(tok_with_k1, dead_row, 45) == 1.0
    assert _feat(tok_with_k1, dead_row, 36) == 0.0
    assert _feat(tok_with_k1, dead_row, 37) == 0.0
    assert _feat(tok_with_k1, dead_row, 2 + 14) == 0.0
    assert _feat(tok_with_k1, TOK_SELF_PLAYER, 70) == pytest.approx(1.0 / 3.0, abs=1e-5)


def test_v3_two_step_frontier_bridging() -> None:
    """Frontier Ship hex #21 (Region 8, size 1) bridges from #14 to non-frontier Building hex #27."""
    # Only hex #14 (Mine) filled on Board #4:
    #   neighbors(#14) = [8 (Ship), 13 (Castle), 20 (Mine), 21 (Ship)] -> no Building hexes on frontier!
    #   hex #27 (Building) touches [20, 21, 26, 32], not #14.
    #   Placing Ship on #21 completes size-1 Region 8 (1 + 10 = 11 VP) and opens #27 for Watchtower (+4 VP)!
    gs = _setup_blank_board4_session(phase=0, round_idx=0, p0_duchy={14: TILE_MINE})
    gs._force_write_field("player_storage", [0, 0], TILE_SHIP)
    gs._force_write_field("player_storage", [0, 1], BLD_WATCHTOWER)

    tok = _tokens_v3(gs, 0)
    for s in (0, 1):
        row = TOK_SELF_STORAGE_BASE + s
        assert _feat(tok, row, 45) == 0.0
        assert _feat(tok, row, 36) > 0.0
        assert _feat(tok, row, 46) > 0.0
    assert _feat(tok, TOK_SELF_PLAYER, 70) == 0.0
    # Hex #27 must receive slot-1 (Watchtower) placement preview after virtual Ship placement on #21
    assert _feat(tok, TOK_OWN_HEX_BASE + 27, 46) == 1.0
    assert _feat(tok, TOK_OWN_HEX_BASE + 27, 48) == pytest.approx(4.0 / 25.0, abs=1e-5)


def test_v3_phase_e_budget_truncation_and_chain_placer() -> None:
    """Phase E Round 5 with 1 die left: 1 non-chain active vs 2 active with TownHall/Castle."""
    # Fill #18 (Castle) + #15, #16 (Region 6 livestock, leaving #17 empty adjacent to #18 for high-VP completion)
    gs = _setup_blank_board4_session(
        phase=4,
        round_idx=4,
        current_player=0,
        p0_duchy={18: TILE_CASTLE, 15: ANIM_SHEEP_4, 16: ANIM_SHEEP_4, 12: TILE_SHIP},
    )
    # 1 die left in final round of Phase E, 0 free actions
    gs._force_write_field("dice", [0, 0], 3)
    gs._force_write_field("dice", [0, 1], 0)
    gs._force_write_field("free_actions", [], 0)
    # Put non-chain placeable tile on Depot 0 slot 0 (building on depot 0)
    gs._force_write_field("depot_tiles", [0], BLD_MARKET)

    # 3 placeable non-chain tiles: Sheep-4 completes Region 6 (6 + 2 + 4 = 12 VP), beats Warehouse & Market
    gs._force_write_field("player_storage", [0, 0], BLD_WAREHOUSE)
    gs._force_write_field("player_storage", [0, 1], BLD_MARKET)
    gs._force_write_field("player_storage", [0, 2], ANIM_SHEEP_4)

    tok1 = _tokens_v3(gs, 0)
    assert _feat(tok1, TOK_SELF_STORAGE_BASE + 2, 45) == 0.0  # Sheep-4 active
    assert _feat(tok1, TOK_SELF_STORAGE_BASE + 0, 45) == 1.0  # dead
    assert _feat(tok1, TOK_SELF_STORAGE_BASE + 1, 45) == 1.0  # dead
    assert _feat(tok1, TOK_SELF_PLAYER, 70) == pytest.approx(2.0 / 3.0, abs=1e-5)
    # DepotTile 0 (non-chain Market) is a dead take with only 1 die left
    assert _feat(tok1, TOK_DEPOT_TILE_BASE + 0, 58) == 1.0

    # Replace slot 0 with TownHall (6): 0-net-cost chain -> TownHall + Sheep-4 both active!
    gs._force_write_field("player_storage", [0, 0], BLD_TOWN_HALL)
    tok2 = _tokens_v3(gs, 0)
    assert _feat(tok2, TOK_SELF_STORAGE_BASE + 0, 45) == 0.0
    assert _feat(tok2, TOK_SELF_STORAGE_BASE + 2, 45) == 0.0
    assert _feat(tok2, TOK_SELF_STORAGE_BASE + 1, 45) == 1.0
    assert _feat(tok2, TOK_SELF_PLAYER, 70) == pytest.approx(1.0 / 3.0, abs=1e-5)

    # Also verify Castle (46) on frontier (#13 touches filled #12): 0-net-cost chain -> 2 active!
    gs._force_write_field("player_storage", [0, 0], TILE_CASTLE)
    tok3 = _tokens_v3(gs, 0)
    assert _feat(tok3, TOK_SELF_STORAGE_BASE + 0, 45) == 0.0
    assert _feat(tok3, TOK_SELF_STORAGE_BASE + 2, 45) == 0.0
    assert _feat(tok3, TOK_SELF_STORAGE_BASE + 1, 45) == 1.0
    assert _feat(tok3, TOK_SELF_PLAYER, 70) == pytest.approx(1.0 / 3.0, abs=1e-5)


def test_v3_opp_realizable_storage_burst_and_goods_antisymmetry() -> None:
    """Verify opp Player f[71..74] realizable storage VP, sellable goods net VP, and antisymmetric diff."""
    # Phase E Round 4 (phase=4, round=3 -> 1 future round = 2 dice + current round 2 dice = 4 dice)
    gs = _setup_blank_board4_session(
        phase=4,
        round_idx=3,
        current_player=0,
        p0_duchy={18: TILE_CASTLE},
        p1_duchy={18: TILE_CASTLE, 15: ANIM_SHEEP_4, 16: ANIM_SHEEP_4},
    )
    # Give opp (seat 1) a high-VP storage burst:
    #   TownHall (6) -> incomplete region = 0 VP (0 net cost)
    #   Sheep-4 (10) -> hex #17 completing size-3 Region 6 in Phase E with 8 existing sheep = 6 + 2 + 12 = 20 VP
    #   Watchtower (7) -> incomplete region = 4 VP
    #   Total realizable_storage_vp = 0 + 20 + 4 = 24 VP
    gs._force_write_field("player_vp", [0], 100)
    gs._force_write_field("player_vp", [1], 95)
    gs._force_write_field("player_storage", [1, 0], BLD_TOWN_HALL)
    gs._force_write_field("player_storage", [1, 1], ANIM_SHEEP_4)
    gs._force_write_field("player_storage", [1, 2], BLD_WATCHTOWER)
    # Give opp K15 and K25 + 3 unsold goods of color 0:
    #   rem_total_game_dice = 2*1 + 2 (turn_in_round=0, round_order[1]=1) = 4
    #   non_chain_assigned = 2 (Sheep-4 + Watchtower) -> rem_dice_for_goods = 4 - 2 = 2 >= 1
    #   sellable_goods_net_vp for 3 goods = 3 + 1 (silver) + 3 (K25) + 2 (K15 in 2019) = 9 VP
    #   eg_k_vp for K15 (0 sold) + K25 (0 sold) = 0; unsold = 3; workers = 6 -> 3
    gs._force_write_field("player_knowledge_mask", [1], (1 << (15 - 1)) | (1 << (25 - 1)))
    gs._force_write_field("player_goods", [1, 0], 3)

    # Give me (seat 0) 1 unsold goods of color 0 (net gain = 1 + 1 = 2 VP), empty storage
    gs._force_write_field("player_goods", [0, 0], 1)

    tok_p0 = _tokens_v3(gs, 0)
    tok_p1 = _tokens_v3(gs, 1)

    expected_opp_storage_vp = 24.0
    expected_opp_goods_net_vp = 9.0
    expected_opp_proj = 95 + 3 + 0 + (6 // 2) + 0  # 101
    expected_opp_full = expected_opp_proj + expected_opp_storage_vp + expected_opp_goods_net_vp  # 134

    expected_me_proj = 100 + 1 + 0 + (6 // 2) + 0  # 104
    expected_me_goods_net_vp = 2.0
    expected_me_full = expected_me_proj + 0.0 + expected_me_goods_net_vp  # 106

    assert _feat(tok_p0, TOK_OPP_PLAYER, 71) == pytest.approx(expected_opp_storage_vp / 40.0, abs=1e-5)
    assert _feat(tok_p0, TOK_OPP_PLAYER, 72) == pytest.approx(expected_opp_goods_net_vp / 25.0, abs=1e-5)
    assert _feat(tok_p0, TOK_OPP_PLAYER, 73) == pytest.approx(expected_opp_full / 220.0, abs=1e-5)

    expected_diff = (expected_me_full - expected_opp_full) / 60.0
    assert _feat(tok_p0, TOK_SELF_PLAYER, 74) == pytest.approx(expected_diff, abs=1e-5)
    assert _feat(tok_p0, TOK_OPP_PLAYER, 74) == pytest.approx(-expected_diff, abs=1e-5)
    assert _feat(tok_p1, TOK_SELF_PLAYER, 74) == pytest.approx(-expected_diff, abs=1e-5)
    assert _feat(tok_p1, TOK_OPP_PLAYER, 74) == pytest.approx(expected_diff, abs=1e-5)


@pytest.mark.parametrize("game_id", ["burgundy_v3", "burgundy_1st_v3"])
def test_v3_d6_symmetry_type_pool_and_onnx_export(game_id: str, tmp_path: Path) -> None:
    """12x D6 policy equivariance + value invariance with TokenTransformer(type_pool) + ONNX export."""
    cfg = json.loads((ROOT / "games/burgundy/config/train.json").read_text())
    assert cfg["network"]["value_pool"] == "type_pool"

    meta = eng.game_metadata(game_id)
    layout = meta["token_layout"]
    act_space = meta["action_space"]
    assert layout["token_dim"] == V3_TOK_DIM
    assert layout["relation_key_column"] == 84

    aug = parse_symmetry_augmentation(
        cfg["training"], game_id, feature_dim=0, action_space=act_space, token_layout=layout
    )
    assert aug is not None and aug.count == 12

    # Collect multi-step midgame/endgame states across several seeds
    xs = []
    for seed, target_plies in ((11, 24), (22, 55), (33, 85), (44, 110)):
        gs = eng.GameSession(game_id, seed=seed, model_path="", use_filter=False)
        rng = np.random.default_rng(seed)
        for _ in range(target_plies):
            if gs.is_terminal:
                break
            legal = gs.get_all_legal_actions()
            gs.apply_action(int(legal[int(rng.integers(len(legal)))]))
        if gs.is_terminal:
            continue
        enc = gs._encode(gs.current_player, False)
        xs.append(np.asarray(enc["features"], dtype=np.float32))
    assert len(xs) >= 3
    X = np.stack(xs, axis=0)

    model = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=act_space,
        num_players=2,
        token_layout=layout,
    )
    model.eval()

    # ONNX export must succeed cleanly
    onnx_path = tmp_path / f"{game_id}.onnx"
    exported = export_onnx(model, onnx_path, input_dim=0)
    assert Path(exported).exists() and Path(exported).stat().st_size > 0

    with torch.no_grad():
        for name, param in model.named_parameters():
            if "rel_pos" in name:
                param.zero_()

        p0, v0 = (t.numpy() for t in model(torch.from_numpy(X))[:2])
        for g in range(12):
            g_arr = np.full(len(X), g, dtype=np.int64)
            Xg, (expected_pg,) = aug.transform(X, [p0], g_arr)
            pg, vg = (t.numpy() for t in model(torch.from_numpy(Xg))[:2])
            assert np.max(np.abs(pg - expected_pg)) < 1e-4, f"{game_id} sym {g} policy mismatch"
            assert np.max(np.abs(vg - v0)) < 1e-4, f"{game_id} sym {g} value mismatch"
