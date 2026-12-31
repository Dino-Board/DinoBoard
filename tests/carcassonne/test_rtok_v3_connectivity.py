"""Tests for carcassonne_rtok_v3 (kDenseConnV3: 9-type dense graph, RelationBias, and D4 symmetry)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from training.klent import parse_klent_config
from training.model import _validate_pv_network_config, create_model_from_config, export_onnx, padded_token_count
from training.symmetry import SampleSymmetryAugmenter, parse_symmetry_augmentation

from . import carc_reference as ref
from .test_snapshot_equivalence import _flat, _load, _pairs
from .test_symmetry import _turned

GAME = "carcassonne_rtok_v3"
ROOT = Path(__file__).resolve().parents[2]
SIZE = 20
H = 7
KEY = 111
LINK_COL = 112
LINKS = 24
DIM = 136
GLOBAL, CURRENT, MEEPLE_SLOT, TILE, FRONTIER, CITY_REG, ROAD_REG, FARM_REG, CLOISTER_REG = range(9)
SIDE_MIRROR = (0, 3, 2, 1)


def _tokens(features) -> np.ndarray:
    return np.asarray(features, dtype=np.float32).reshape(-1, DIM)


def _rel_adj_count(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    max_r = max(1, int(arr[:, KEY].max()))
    key_mat = np.zeros((n, max_r), dtype=np.int32)
    link_mat = np.zeros((n, max_r), dtype=np.int32)
    for i, row in enumerate(arr):
        rk = int(row[KEY])
        if rk > 0:
            key_mat[i, rk - 1] = 1
        for lv in row[LINK_COL:]:
            li = int(lv)
            if li > 0:
                link_mat[i, li - 1] = 1
    directed = link_mat @ key_mat.T
    return directed + directed.T


def _make_snapshot(tiles: dict[tuple[int, int], tuple[int, int]],
                   meeples: dict[tuple[int, int], tuple[int, int]],
                   current_tile: int) -> eng.GameSession:
    gs = eng.GameSession(GAME, seed=1)
    snap = dict(gs.extract_initial_observation(0)["public_snapshot"])
    bt = {(i,): -1 for i in range(400)}
    br = {(i,): 0 for i in range(400)}
    bmo = {(i,): -1 for i in range(400)}
    bmp = {(i,): -1 for i in range(400)}
    for (r, c), (t, rot) in tiles.items():
        idx = r * SIZE + c
        bt[(idx,)], br[(idx,)] = t, rot
    for (r, c), (owner, pos) in meeples.items():
        idx = r * SIZE + c
        bmo[(idx,)], bmp[(idx,)] = owner, pos
    snap["board_tile"] = _flat(bt)
    snap["board_rotation"] = _flat(br)
    snap["board_meeple_owner"] = _flat(bmo)
    snap["board_meeple_pos"] = _flat(bmp)
    snap["current_tile"] = [[], current_tile]
    snap["stage"] = [[], 0]
    snap["current_player"] = [[], 0]
    return _load(GAME, 0, snap)


def _mirror_shape(ttype: int, rot: int):
    edge, city_of, road_of, farm_of, farm_city = ref.rot_view(ttype, rot)
    d = ref.TILES[ttype]
    m_edge = [edge[SIDE_MIRROR[s]] for s in range(4)]
    m_cities = frozenset(frozenset(SIDE_MIRROR[s] for s in range(4) if city_of[s] == g) for g in range(len(d["cities"])))
    m_roads = frozenset(frozenset(SIDE_MIRROR[s] for s in range(4) if road_of[s] == g) for g in range(len(d["roads"])))
    m_farms = frozenset((frozenset(h ^ 3 for h in range(8) if farm_of[h] == g),
                         frozenset(SIDE_MIRROR[s] for s in farm_city[g])) for g in range(len(d["farms"])))
    return tuple(m_edge), m_cities, m_roads, m_farms


def _build_mirror_tables():
    mir_tile, mir_rot = {}, {}
    for t in range(len(ref.TILES)):
        for r in range(ref.rotation_period(t)):
            target = _mirror_shape(t, r)
            for t2 in range(len(ref.TILES)):
                if (ref.TILES[t]["shield"] != ref.TILES[t2]["shield"] or
                        ref.TILES[t]["chapel"] != ref.TILES[t2]["chapel"]):
                    continue
                for r2 in range(ref.rotation_period(t2)):
                    if ref.shape(t2, r2)[1:] == target:
                        mir_tile[t] = t2
                        mir_rot[(t, r)] = r2
    return mir_tile, mir_rot


_MIR_TILE, _MIR_ROT = _build_mirror_tables()


def _mirror_pos(pos: int) -> int:
    if 0 <= pos < 4:
        return SIDE_MIRROR[pos]
    if 4 <= pos < 12:
        return 4 + ((pos - 4) ^ 3)
    return pos


def _mirror_payload(payload: dict) -> dict:
    out = dict(payload)
    tile = _pairs(payload["board_tile"])
    rot = _pairs(payload["board_rotation"])
    m_cell = lambda c: (c // SIZE) * SIZE + (SIZE - 1 - (c % SIZE))
    for key in ("board_meeple_owner", "final_meeple_scores"):
        out[key] = _flat({(m_cell(c),): v for (c,), v in _pairs(payload[key]).items()})
    out["board_tile"] = _flat({(m_cell(c),): (_MIR_TILE[t] if t >= 0 else t) for (c,), t in tile.items()})
    out["board_rotation"] = _flat({(m_cell(c),): (_MIR_ROT[(tile[(c,)], r % ref.rotation_period(tile[(c,)]))]
                                                  if tile[(c,)] >= 0 else r) for (c,), r in rot.items()})
    out["board_meeple_pos"] = _flat({(m_cell(c),): _mirror_pos(p) for (c,), p in _pairs(payload["board_meeple_pos"]).items()})
    ct = _pairs(payload["current_tile"])[()]
    if ct >= 0:
        out["current_tile"] = [[], _MIR_TILE[ct]]
    for bag_key in ("bag_counts", "discarded_tile_counts"):
        if bag_key in payload:
            bc = _pairs(payload[bag_key])
            out[bag_key] = _flat({(t,): bc[(_MIR_TILE[t],)] for (t,) in bc})
    row, col = _pairs(payload["last_row"])[()], _pairs(payload["last_col"])[()]
    if row >= 0 and col >= 0:
        mc = m_cell(row * SIZE + col)
        out["last_row"], out["last_col"] = [[], mc // SIZE], [[], mc % SIZE]
        lt = tile[(row * SIZE + col,)]
        lr = _pairs(payload["last_rotation"])[()] % ref.rotation_period(lt)
        out["last_rotation"] = [[], _MIR_ROT[(lt, lr)]]
    h_tile = dict(_pairs(payload["history_tile"]))
    h_row, h_col, h_rot = (dict(_pairs(payload[k])) for k in ("history_row", "history_col", "history_rotation"))
    for k, t in list(h_tile.items()):
        if t < 0:
            continue
        mc = m_cell(h_row[k] * SIZE + h_col[k])
        h_tile[k] = _MIR_TILE[t]
        h_row[k], h_col[k] = mc // SIZE, mc % SIZE
        h_rot[k] = _MIR_ROT[(t, h_rot[k] % ref.rotation_period(t))]
    out["history_tile"] = _flat(h_tile)
    out["history_row"], out["history_col"], out["history_rotation"] = _flat(h_row), _flat(h_col), _flat(h_rot)
    return out


def _transform_payload(payload: dict, g: int) -> dict:
    p = _mirror_payload(payload) if g >= 4 else dict(payload)
    return _turned(p, g % 4) if (g % 4) else p


def _structure_v3(arr: np.ndarray):
    content = [tuple(row[:KEY].tolist()) for row in arr]
    by_id = {int(row[KEY]): content[i] for i, row in enumerate(arr) if row[KEY] > 0}
    return sorted((content[i], tuple(sorted(by_id[int(v)] for v in arr[i, LINK_COL:] if v > 0))) for i in range(len(arr)))


def test_v3_layout_dense_and_relation_graph():
    meta = eng.game_metadata(GAME)
    lay = meta["token_layout"]
    assert lay["graph_sparse_mask"] is False
    assert lay["global_token_types"] == 0
    assert lay["token_dim"] == 136 and lay["token_dim"] % 8 == 0
    assert lay["num_token_types"] == 9
    assert lay["num_anchor_ids"] == 413
    assert lay["num_pointer_heads"] == 4
    assert lay["relation_key_column"] == 111
    assert lay["relation_link_column"] == 112
    assert lay["relation_link_count"] == 24
    assert lay["relation_max_id"] == 192
    assert eng.encoder_sample_symmetry_count(GAME) == 8

    rng = random.Random(17)
    gs = eng.GameSession(GAME, seed=17)
    seen = set()
    seen_completed_city_farm = False
    seen_mergeable_same_reg = False
    for ply in range(60):
        if gs.is_terminal:
            break
        if ply >= 4:
            arr = _tokens(gs._encode(gs.current_player)["features"])
            types = arr[:, 3].astype(int)
            adj = _rel_adj_count(arr)
            nz_i, nz_j = np.nonzero(adj)
            for i, j in zip(nz_i.tolist(), nz_j.tolist()):
                ti, tj = int(types[i]), int(types[j])
                if ti == TILE and tj >= CITY_REG:
                    seen.add("tile_reg")
                elif ti == FRONTIER and tj >= CITY_REG:
                    seen.add("frontier_reg")
                elif ti == MEEPLE_SLOT and tj >= CITY_REG:
                    seen.add("meeple_reg")
                elif ti == FARM_REG and tj == CITY_REG and adj[i, j] == 2:
                    seen.add("farm_city_bi")
                    if arr[j, H + 4] == 1.0:
                        seen_completed_city_farm = True
                elif ti == tj and CITY_REG <= ti <= FARM_REG and i != j and adj[i, j] == 2:
                    seen_mergeable_same_reg = True
        legal = gs.get_legal_actions()
        if gs.get_state_dict()["stage"] == 1 and len(legal) > 1:
            non_pass = [a for a in legal if a != ref.PASS]
            gs.apply_action(rng.choice(non_pass))
        else:
            gs.apply_action(gs.get_heuristic_action("rule", 0.0)["action"])

    assert seen == {"tile_reg", "frontier_reg", "meeple_reg", "farm_city_bi"}
    assert seen_completed_city_farm
    assert seen_mergeable_same_reg


def test_v3_resolves_farm_merge_completed_city_blind_spot():
    # Case A: both farms adjacent to the frontier (9, 11) touch the SAME completed city C1.
    gs_a = _make_snapshot({(8, 10): (4, 2), (9, 10): (6, 1), (10, 10): (4, 0), (10, 11): (1, 0)},
                          {(10, 10): (0, 9)}, current_tile=1)
    arr_a = _tokens(gs_a._encode(0)["features"])
    fr_a = arr_a[(arr_a[:, 3] == FRONTIER) & (arr_a[:, 5] == 11) & (arr_a[:, 6] == 9)]
    assert len(fr_a) == 1
    assert fr_a[0, H + 68 + 0 * 9 + 8] == pytest.approx(0.0)

    by_key_a = {int(r[KEY]): r for r in arr_a if r[KEY] > 0}
    fr_farms_a = [by_key_a[int(v)] for v in fr_a[0, LINK_COL:] if v > 0 and int(by_key_a[int(v)][3]) == FARM_REG]
    assert len(fr_farms_a) == 2
    city_links_a = [
        [int(v) for v in fm[LINK_COL:] if v > 0 and int(by_key_a[int(v)][3]) == CITY_REG and by_key_a[int(v)][H + 4] == 1.0]
        for fm in fr_farms_a
    ]
    assert len(city_links_a[0]) == 1 and city_links_a[0] == city_links_a[1]

    # Case B: the two farms adjacent to frontier (9, 11) touch TWO DISTINCT completed cities C1 and C2.
    gs_b = _make_snapshot({(7, 10): (4, 2), (8, 10): (4, 0), (9, 10): (20, 1), (10, 10): (4, 2), (11, 10): (4, 0)},
                          {(10, 10): (0, 4)}, current_tile=0)
    arr_b = _tokens(gs_b._encode(0)["features"])
    fr_b = arr_b[(arr_b[:, 3] == FRONTIER) & (arr_b[:, 5] == 11) & (arr_b[:, 6] == 9)]
    assert len(fr_b) == 1
    assert fr_b[0, H + 68 + 1 * 9 + 8] == pytest.approx(3.0 / 20.0)

    by_key_b = {int(r[KEY]): r for r in arr_b if r[KEY] > 0}
    fr_farms_b = [by_key_b[int(v)] for v in fr_b[0, LINK_COL:] if v > 0 and int(by_key_b[int(v)][3]) == FARM_REG]
    assert len(fr_farms_b) == 2
    city_links_b = [
        [int(v) for v in fm[LINK_COL:] if v > 0 and int(by_key_b[int(v)][3]) == CITY_REG and by_key_b[int(v)][H + 4] == 1.0]
        for fm in fr_farms_b
    ]
    assert len(city_links_b[0]) == 1 and len(city_links_b[1]) == 1 and city_links_b[0] != city_links_b[1]


def test_v3_disambiguates_meeple_stage_unoccupied_farms():
    gs = _make_snapshot({(10, 10): (3, 0)}, {}, current_tile=20)
    gs.apply_action((10 * SIZE + 11) * 4 + 1)
    assert gs.get_state_dict()["stage"] == 1
    arr = _tokens(gs._encode(0)["features"])
    by_key = {int(r[KEY]): r for r in arr if r[KEY] > 0}
    farm_slots = [r for r in arr if int(r[3]) == MEEPLE_SLOT and r[H + 1 + 2] == 1.0]
    assert len(farm_slots) == 2
    assert farm_slots[0][2] != farm_slots[1][2]
    assert not np.array_equal(farm_slots[0][H + 9:H + 17], farm_slots[1][H + 9:H + 17])

    rk0, rk1 = int(farm_slots[0][LINK_COL]), int(farm_slots[1][LINK_COL])
    assert rk0 > 0 and rk1 > 0 and rk0 != rk1
    assert int(by_key[rk0][3]) == FARM_REG and int(by_key[rk1][3]) == FARM_REG
    c0 = [int(v) for v in by_key[rk0][LINK_COL:] if v > 0 and int(by_key[int(v)][3]) == CITY_REG]
    c1 = [int(v) for v in by_key[rk1][LINK_COL:] if v > 0 and int(by_key[int(v)][3]) == CITY_REG]
    assert sorted((len(c0), len(c1))) == [0, 1]


def test_v3_cloister_diagonal_empty_and_tie_breaker():
    gs = _make_snapshot({(9, 10): (4, 2), (10, 10): (3, 0)}, {}, current_tile=1)
    gs.apply_action((11 * SIZE + 10) * 4 + 0)
    arr0 = _tokens(gs._encode(0)["features"])
    arr1 = _tokens(gs._encode(1)["features"])
    clo = arr0[arr0[:, 3] == CLOISTER_REG]
    assert len(clo) == 1
    assert (clo[0, 4], clo[0, 5], clo[0, 6]) == (1.0, 10.0, 11.0)
    assert clo[0, H + 16] == pytest.approx(7.0 / 8.0)
    assert arr0[0, H + 49] == 0.0
    assert arr1[0, H + 49] == 1.0


def test_v3_d4_eightfold_symmetry_and_pvnet_forward():
    samples = []
    # Guaranteed coverage of J(9), K(10), O(14), P(15), F(5), U(20) in place & meeple stages.
    for tile_code in (9, 10, 14, 15, 5, 20):
        gs = _make_snapshot({(10, 10): (3, 0)}, {}, current_tile=tile_code)
        samples.append((0, dict(gs.extract_initial_observation(0)["public_snapshot"])))
        place_act = next(a for a in gs.get_legal_actions() if a < ref.PASS)
        gs.apply_action(place_act)
        samples.append((0, dict(gs.extract_initial_observation(0)["public_snapshot"])))
    # Plus mid-game positions with meeples and regions.
    gs_mid = eng.GameSession(GAME, seed=29)
    for ply in range(28):
        if ply in (10, 11, 20, 21):
            seat = gs_mid.current_player
            samples.append((seat, dict(gs_mid.extract_initial_observation(seat)["public_snapshot"])))
        gs_mid.apply_action(gs_mid.get_heuristic_action("rule", 0.0)["action"])

    for seat, payload in samples:
        base = _load(GAME, seat, payload)
        for g in range(8):
            transformed_gs = _load(GAME, seat, _transform_payload(payload, g))
            for me in (0, 1):
                a, b = base._encode(me), transformed_gs._encode(me)
                feats, (mask,) = eng.apply_sample_symmetries(
                    GAME, np.array([g], dtype=np.int64),
                    np.asarray([a["features"]], dtype=np.float32),
                    [np.asarray([a["legal_mask"]], dtype=np.float32)],
                )
                sa = _structure_v3(_tokens(feats[0]))
                sb = _structure_v3(_tokens(b["features"]))
                assert len(sa) == len(sb)
                for (ca, la), (cb, lb) in zip(sa, sb):
                    np.testing.assert_allclose(ca, cb, atol=1e-6, rtol=0.0)
                    assert len(la) == len(lb)
                    for lca, lcb in zip(la, lb):
                        np.testing.assert_allclose(lca, lcb, atol=1e-6, rtol=0.0)
                np.testing.assert_array_equal(mask[0], np.asarray(b["legal_mask"], dtype=np.float32))

    meta = eng.game_metadata(GAME)
    cfg = json.loads((ROOT / "games/carcassonne/config/train_rtok_v3_klent.json").read_text(encoding="utf-8"))
    tiny_net_cfg = {**cfg["network"], "d_model": 48, "num_layers": 2, "num_heads": 4, "ffn_dim": 96}
    torch.manual_seed(7)
    net = create_model_from_config(tiny_net_cfg, input_dim=0, policy_dim=meta["action_space"],
                                   num_players=2, token_layout=meta["token_layout"]).eval()

    aug = SampleSymmetryAugmenter(GAME, 8)
    rng = np.random.default_rng(123)
    for seat, payload in samples[-4:]:
        enc = _load(GAME, seat, payload)._encode(seat)
        arr = _tokens(enc["features"])
        n_tok = padded_token_count(len(arr))
        pad = np.zeros((1, n_tok * DIM), dtype=np.float32)
        pad[0, :len(arr) * DIM] = enc["features"]
        mask0 = np.asarray([enc["legal_mask"]], dtype=np.float32)
        with torch.no_grad():
            p0, v0 = net(torch.from_numpy(pad))
        assert p0.shape == (1, meta["action_space"]) and v0.shape == (1, 2)
        assert torch.isfinite(p0).all() and torch.isfinite(v0).all()

        # Token permutation & region-ID relabeling invariance of TokenTransformerPVNet.
        perm = rng.permutation(len(arr))
        relabelled = arr[perm].copy()
        max_rk = int(relabelled[:, KEY].max())
        if max_rk > 0:
            id_map = np.zeros(max_rk + 1, dtype=np.float32)
            id_map[1:] = rng.permutation(max_rk) + 1
            relabelled[:, KEY] = id_map[relabelled[:, KEY].astype(int)]
            links_i = relabelled[:, LINK_COL:].astype(int)
            relabelled[:, LINK_COL:] = np.where(links_i > 0, id_map[links_i], 0.0)
        pad_perm = np.zeros_like(pad)
        pad_perm[0, :len(arr) * DIM] = relabelled.reshape(-1)
        with torch.no_grad():
            pp, vp = net(torch.from_numpy(pad_perm))
        assert np.allclose(vp.numpy(), v0.numpy(), atol=1e-5)
        legal_idx0 = np.flatnonzero(mask0[0] > 0.5)
        assert np.allclose(pp.numpy()[0, legal_idx0], p0.numpy()[0, legal_idx0], atol=1e-5)

        p0_np = p0.numpy() * mask0
        for g in (1, 2, 3):
            fg, (mg, pg_ref) = eng.apply_sample_symmetries(
                GAME, np.array([g], dtype=np.int64), pad.copy(), [mask0.copy(), p0_np.copy()])
            with torch.no_grad():
                pg, vg = net(torch.from_numpy(fg))
            assert pg.shape == (1, meta["action_space"]) and vg.shape == (1, 2)
            assert torch.isfinite(pg).all() and torch.isfinite(vg).all()
            assert (pg_ref[0, mg[0] < 0.5] == 0.0).all()

        act = np.array([int(legal_idx0[0])], dtype=np.int64)
        for g in range(8):
            t_feats, t_mask, t_act = aug.transform_on_policy(
                pad.copy(), mask0 > 0.5, act, np.array([g], dtype=np.int64))
            assert t_feats.shape == pad.shape
            assert bool(t_mask[0, int(t_act[0])])


def test_v3_episode_stats_and_klent_config(tmp_path):
    cfg = json.loads((ROOT / "games/carcassonne/config/train_rtok_v3_klent.json").read_text(encoding="utf-8"))
    _validate_pv_network_config(cfg["network"])
    klent_cfg = parse_klent_config(cfg["training"])
    assert klent_cfg is not None and klent_cfg.cpo is not None and klent_cfg.cpo.num_followers == 3
    meta = eng.game_metadata(GAME)
    aug = parse_symmetry_augmentation(cfg["training"], GAME, feature_dim=0,
                                      action_space=meta["action_space"], token_layout=meta["token_layout"])
    assert isinstance(aug, SampleSymmetryAugmenter) and aug.count == 8

    tiny_net_cfg = {**cfg["network"], "d_model": 48, "num_layers": 2, "num_heads": 4, "ffn_dim": 96}
    net = create_model_from_config(tiny_net_cfg, input_dim=0, policy_dim=meta["action_space"],
                                   num_players=2, token_layout=meta["token_layout"]).eval()
    onnx_path = tmp_path / "v3_tiny.onnx"
    export_onnx(net, onnx_path, 0)
    ep = eng.run_selfplay_episode(game_id=GAME, seed=31, model_path=str(onnx_path), simulations=4, max_game_plies=200)
    stats = ep["custom_stats"]
    arch_sum = (stats["win_arch_city"] + stats["win_arch_farm"] +
                stats["win_arch_road_cloister"] + stats["win_arch_balanced"])
    assert arch_sum == pytest.approx(1.0)
