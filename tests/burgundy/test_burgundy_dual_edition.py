"""Unit & compatibility tests for dual-edition (2011 1st Ed + 2019 Ed) Castles of Burgundy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

import dinoboard_engine as eng
from scripts.adapt_burgundy_dual_edition import (
    BURGUNDY_DUAL_NEW_ROWS,
    HEADER_COLS,
    TOKEN_DIM,
    adapt_checkpoint,
    adapt_onnx,
)
from training.game_ids import base_game_id

ROOT = Path(__file__).resolve().parents[2]


def test_variants_and_base_game_id() -> None:
    assert base_game_id("burgundy") == "burgundy"
    assert base_game_id("burgundy_1st") == "burgundy"
    assert base_game_id("burgundy_mix") == "burgundy"

    # Same seed gives identical deal across 2019 and 1st edition
    for seed in range(1, 15):
        g19 = eng.GameSession("burgundy", seed=seed)
        g11 = eng.GameSession("burgundy_1st", seed=seed)
        s19 = g19.get_state_dict()
        s11 = g11.get_state_dict()
        assert s19["is_1st_edition"] == 0
        assert s11["is_1st_edition"] == 1
        assert s19["player_board_id"] == s11["player_board_id"]
        assert s19["depot_tiles"] == s11["depot_tiles"]
        assert s19["black_tiles"] == s11["black_tiles"]
        assert s19["phase_round_goods"] == s11["phase_round_goods"]

    # burgundy_mix draws ~50/50 editions and independent random boards 0..9 for both seats
    ed_counts = [0, 0]
    boards_p0, boards_p1 = set(), set()
    diff_boards = 0
    for seed in range(2000, 2600):
        gm = eng.GameSession("burgundy_mix", seed=seed)
        sd = gm.get_state_dict()
        ed = int(sd["is_1st_edition"])
        assert ed in (0, 1)
        ed_counts[ed] += 1
        b0, b1 = sd["player_board_id"]
        boards_p0.add(int(b0))
        boards_p1.add(int(b1))
        if b0 != b1:
            diff_boards += 1
    assert 255 <= ed_counts[1] <= 345, f"expected ~50/50 edition split, got {ed_counts}"
    assert boards_p0 == set(range(10))
    assert boards_p1 == set(range(10))
    assert diff_boards > 450


def _make_base_snapshot(is_1st: int) -> dict:
    gs = eng.GameSession("burgundy", seed=42)
    # Advance past starting castle choices (2 plies)
    for _ in range(2):
        gs.apply_action(int(gs.get_legal_actions()[0]))
    obs = gs.export_public_snapshot() if hasattr(gs, "export_public_snapshot") else None
    if obs is not None and "public_snapshot" in obs:
        snap = obs["public_snapshot"]
        snap["is_1st_edition"] = [[], int(is_1st)]
        return snap
    raise AssertionError("export_public_snapshot unavailable")


def test_knowledge_6_and_bga_buy_timing() -> None:
    # Build an explicit mid-turn state using public_snapshot via GameSession
    gs = eng.GameSession("burgundy", seed=77)
    gs.apply_action(int(gs.get_legal_actions()[0]))
    gs.apply_action(int(gs.get_legal_actions()[0]))

    # Construct viz snapshot directly from get_state_dict
    sd = gs.get_state_dict()
    p0, p1 = sd["players"][0], sd["players"][1]

    def build_snap(
        is_1st: int,
        *,
        silver: int = 3,
        workers: int = 3,
        k_mask: int = (1 << 5),  # Knowledge #6
        free_actions: int = 0,
        pending_kind: int = 0,
        storage: list[int] | None = None,
    ) -> dict:
        st = storage if storage is not None else [0, -1, -1]
        pk = [pending_kind] + [0] * 7
        plen = 1 if pending_kind != 0 else 0
        snap: dict = {}
        viz: dict = {}

        def put0(k: str, v: int) -> None:
            snap[k] = [[], int(v)]
            viz[k] = [1]

        def put1(k: str, arr: list[int]) -> None:
            flat = []
            for idx_i, x in enumerate(arr):
                flat.append([idx_i])
                flat.append(int(x))
            snap[k] = flat
            viz[k] = [1] * len(arr)

        def put2(k: str, mat: list[list[int]]) -> None:
            flat = []
            n = 0
            for i_r, row in enumerate(mat):
                for j_c, x in enumerate(row):
                    flat.append([i_r, j_c])
                    flat.append(int(x))
                    n += 1
            snap[k] = flat
            viz[k] = [1] * n

        put0("board_id", sd["board_id"])
        put1("player_board_id", sd["player_board_id"])
        put0("is_1st_edition", is_1st)
        put0("current_player", 0)
        put0("game_first_player", 0)
        put0("winner", -1)
        put0("terminal", 0)
        put0("phase", 0)
        put0("round", 0)
        put0("turn_in_round", 0)
        put0("white_die", sd["white_die"])
        put1("round_order", [0, 1])
        put2("dice", [[2, 5], [3, 4]])
        put0("free_actions", free_actions)
        put0("bought_this_turn", 0)
        put0("pending_len", plen)
        put1("pending_kind", pk)
        put1("pending_param0", [-1] * 8)
        put1("pending_param1", [-1] * 8)
        put1("depot_tiles", sd["depot_tiles"])
        put1("black_tiles", sd["black_tiles"])
        put2("depot_goods", sd["depot_goods"])
        put1("phase_round_goods", sd["phase_round_goods"])
        put1("color_bonus_claimed", [0] * 6)
        put1("color_bonus_first_seat", [-1] * 6)
        put1("color_bonus_second_seat", [-1] * 6)
        put1("regular_bag", sd["regular_bag"])
        put1("black_bag", sd["black_bag"])
        put1("goods_bag", sd["goods_bag"])
        put0("next_bridge_prio", 2)
        put2("player_duchy", [p0["duchy"], p1["duchy"]])
        put2("player_storage", [st, [-1, -1, -1]])
        put2("player_goods", [p0["goods"], p1["goods"]])
        put2("player_sold_goods", [[1, 1, 1, 0, 0, 0], [0] * 6])
        put1("player_knowledge_mask", [k_mask, 0])
        put1("player_vp", [10, 10])
        put1("player_silver", [silver, 1])
        put1("player_workers", [workers, 2])
        put1("player_bridge_pos", [0, 0])
        put1("player_bridge_prio", [1, 0])
        put1("player_bonus_count", [2, 0])
        put1("player_mines_count", [0, 0])
        put2("player_score_cat", [[0] * 6, [0] * 6])
        snap["__viz__"] = viz
        return snap

    # 1. Normal playerAction: #6 allows 2-silver depot buy in both, 2-worker buy ONLY in 2019
    s2019 = eng.GameSession("burgundy", seed=1)
    s2019.apply_initial_observation(0, {"public_snapshot": build_snap(0)})
    la_2019 = set(int(a) for a in s2019.get_legal_actions())
    assert any(81 <= a <= 84 for a in la_2019)
    assert any(85 <= a <= 96 for a in la_2019)
    assert any(97 <= a <= 112 for a in la_2019)

    s1st = eng.GameSession("burgundy_1st", seed=1)
    s1st.apply_initial_observation(0, {"public_snapshot": build_snap(1)})
    la_1st = set(int(a) for a in s1st.get_legal_actions())
    assert any(81 <= a <= 84 for a in la_1st)
    assert any(85 <= a <= 96 for a in la_1st)
    assert not any(97 <= a <= 112 for a in la_1st)

    # 2. Castle bonus action (free_actions=1): 2019 allows buy (if storage<3), 1st ed FORBIDS all buys
    s2019.apply_initial_observation(0, {"public_snapshot": build_snap(0, free_actions=1)})
    assert any(81 <= a <= 112 for a in s2019.get_legal_actions())

    s1st.apply_initial_observation(0, {"public_snapshot": build_snap(1, free_actions=1)})
    assert not any(81 <= a <= 112 for a in s1st.get_legal_actions())

    # 3. Town Hall pending (kPendTownHall=3): 2019 allows buy (if storage<3) and keeps Town Hall active!
    # Warehouse pending (kPendWarehouse=4): both editions forbid buy!
    s2019.apply_initial_observation(0, {"public_snapshot": build_snap(0, pending_kind=4, storage=[-1, -1, -1])})
    assert not any(81 <= a <= 112 for a in s2019.get_legal_actions())

    s2019.apply_initial_observation(0, {"public_snapshot": build_snap(0, pending_kind=3, storage=[-1, -1, -1])})
    la_th_2019 = [int(a) for a in s2019.get_legal_actions()]
    buy_acts = [a for a in la_th_2019 if 81 <= a <= 112]
    assert len(buy_acts) > 0
    s2019.apply_action(buy_acts[0])
    after_buy = s2019.get_state_dict()
    assert after_buy["bought_this_turn"] == 1
    assert after_buy["pending_len"] == 1
    assert after_buy["pending_kind"] == 3  # Still in kPendTownHall!

    s1st.apply_initial_observation(0, {"public_snapshot": build_snap(1, pending_kind=3, storage=[0, -1, -1])})
    assert not any(81 <= a <= 112 for a in s1st.get_legal_actions())

    # 4. Endgame #15 (3 sold colors: 9 vs 6 VP) + #26 (2 bonus tiles: 4 vs 6 VP)
    # Test #15 alone (bit 14): 1st ed = 3*3 = 9 VP; 2019 ed = 2*3 = 6 VP
    # Verify via encoder Player token f[19] = eg_k_vp / 40.0
    s2019.apply_initial_observation(0, {"public_snapshot": build_snap(0, k_mask=(1 << 14))})
    s1st.apply_initial_observation(0, {"public_snapshot": build_snap(1, k_mask=(1 << 14))})
    e19 = np.asarray(s2019._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    e11 = np.asarray(s1st._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    assert np.isclose(e19[1, HEADER_COLS + 19], 6.0 / 40.0)
    assert np.isclose(e11[1, HEADER_COLS + 19], 9.0 / 40.0)

    # Test #26 alone (bit 25, 2 bonus tiles): 1st ed = 2*2 = 4 VP; 2019 ed = 3*2 = 6 VP
    s2019.apply_initial_observation(0, {"public_snapshot": build_snap(0, k_mask=(1 << 25))})
    s1st.apply_initial_observation(0, {"public_snapshot": build_snap(1, k_mask=(1 << 25))})
    e19_26 = np.asarray(s2019._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    e11_26 = np.asarray(s1st._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    assert np.isclose(e19_26[1, HEADER_COLS + 19], 6.0 / 40.0)
    assert np.isclose(e11_26[1, HEADER_COLS + 19], 4.0 / 40.0)


def test_adapted_onnx_2019_equivalence_and_dual_edition_mcts() -> None:
    model_path = ROOT / "games" / "burgundy" / "model" / "burgundy_2p.onnx"
    assert model_path.is_file()

    # Verify adapted ONNX is completely invariant to random values in BURGUNDY_DUAL_NEW_ROWS
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    gs = eng.GameSession("burgundy", seed=123)
    for _ in range(10):
        gs.apply_action(int(gs.get_legal_actions()[0]))
    enc = np.asarray(gs._encode(gs.current_player)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    n = -(-(len(enc) + 1) // 8) * 8 - 1
    x = np.vstack([enc, np.zeros((n - len(enc), TOKEN_DIM), np.float32)])
    y = x.copy()
    for t_id, col in BURGUNDY_DUAL_NEW_ROWS:
        sel = (y[:, 0] == 1.0) & (y[:, 3] == float(t_id))
        y[sel, HEADER_COLS + col] = 0.0
    p_new, v_new = sess.run(None, {inp_name: x.reshape(1, -1)})
    p_zero, v_zero = sess.run(None, {inp_name: y.reshape(1, -1)})
    assert float(np.abs(p_new - p_zero).max()) < 1e-6
    assert float(np.abs(v_new - v_zero).max()) < 1e-6

    # Check golden pre-change 2019 reference if present in /tmp
    golden = Path("/tmp/burgundy_2019_golden_ref.npz")
    if golden.is_file():
        ref = np.load(str(golden), allow_pickle=False)
        new_set = set(BURGUNDY_DUAL_NEW_ROWS)
        max_p_diff, max_v_diff, max_old_feat_diff = 0.0, 0.0, 0.0
        for seed, traj_s, old_enc, old_p, old_v in zip(
            ref["seeds"], ref["trajs"], ref["feats"], ref["pol"], ref["val"]
        ):
            g = eng.GameSession("burgundy", seed=int(seed))
            for a in json.loads(str(traj_s)):
                g.apply_action(int(a))
            cur_enc = np.asarray(g._encode(g.current_player)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
            # Every column NOT in BURGUNDY_DUAL_NEW_ROWS must match bit-for-bit!
            mask = np.ones_like(cur_enc, dtype=bool)
            for row_i in range(cur_enc.shape[0]):
                t_id = int(round(float(cur_enc[row_i, 3])))
                for (nt, nc) in new_set:
                    if nt == t_id:
                        mask[row_i, HEADER_COLS + nc] = False
            max_old_feat_diff = max(max_old_feat_diff, float(np.abs(cur_enc[mask] - old_enc[mask]).max()))
            pad_x = np.vstack([cur_enc, np.zeros((n - len(cur_enc), TOKEN_DIM), np.float32)]).reshape(1, -1)
            p, v = sess.run(None, {inp_name: pad_x})
            max_p_diff = max(max_p_diff, float(np.abs(p[0] - old_p).max()))
            max_v_diff = max(max_v_diff, float(np.abs(v[0] - old_v).max()))
        assert max_old_feat_diff == 0.0, f"old feature cols drifted by {max_old_feat_diff}"
        assert max_p_diff < 1e-5, f"2019 policy drifted by {max_p_diff}"
        assert max_v_diff < 1e-5, f"2019 value drifted by {max_v_diff}"

    # Play a full game of BOTH 2019 ("burgundy") and 2011 ("burgundy_1st") using adapted ONNX + Gumbel MCTS
    for variant in ("burgundy", "burgundy_1st"):
        g = eng.GameSession(variant, 303, str(model_path), False, "")
        plies = 0
        while not g.is_terminal and plies < 450:
            res = g.get_ai_action(
                simulations=16,
                temperature=0.0,
                c_puct=1.4,
                world_cap=4,
                search={"algorithm": "gumbel", "gumbel_num_considered": 8, "gumbel_c_scale": 1.0},
            )
            act = int(res["action"])
            assert act in [int(a) for a in g.get_legal_actions()]
            g.apply_action(act)
            plies += 1
        assert g.is_terminal, f"{variant} did not reach terminal within 450 plies"


def test_checkpoint_adaptation_zeroes_model_ema_and_muon(tmp_path: Path) -> None:
    tw = torch.randn(8, 73, 192)
    ema_tw = torch.randn(8, 73, 192)
    mom = torch.randn(8, 73, 192)
    other = torch.randn(192, 192)
    ckpt = {
        "step": 8655,
        "model_state_dict": {"type_weight": tw.clone(), "other": other.clone()},
        "ema_state_dict": {"type_weight": ema_tw.clone()},
        "optimizer_state_dict": {
            "state": {
                0: {"momentum_buffer": mom.clone()},
                1: {"momentum_buffer": other.clone()},
            }
        },
    }
    p = tmp_path / "checkpoint.pt"
    torch.save(ckpt, str(p))
    stats = adapt_checkpoint(p, backup_dir=tmp_path / "bak")
    assert stats == {"model": 1, "ema": 1, "opt_buffers": 1}

    out = torch.load(str(p), map_location="cpu", weights_only=False)
    new_set = set(BURGUNDY_DUAL_NEW_ROWS)
    for t_id in range(8):
        for col in range(73):
            if (t_id, col) in new_set:
                assert torch.all(out["model_state_dict"]["type_weight"][t_id, col] == 0)
                assert torch.all(out["ema_state_dict"]["type_weight"][t_id, col] == 0)
                assert torch.all(out["optimizer_state_dict"]["state"][0]["momentum_buffer"][t_id, col] == 0)
            else:
                assert torch.allclose(out["model_state_dict"]["type_weight"][t_id, col], tw[t_id, col])
                assert torch.allclose(out["ema_state_dict"]["type_weight"][t_id, col], ema_tw[t_id, col])
                assert torch.allclose(out["optimizer_state_dict"]["state"][0]["momentum_buffer"][t_id, col], mom[t_id, col])
