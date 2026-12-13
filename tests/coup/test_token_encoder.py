"""Mathematical verification of Coup V2 Token Transformer encoder and RelationBias."""
import json
from pathlib import Path

import dinoboard_engine
import numpy as np
import pytest
import torch

from training.model import TokenTransformerPVNet, export_onnx, padded_token_count

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ["coup", "coup_3p", "coup_4p"]
TOKEN_DIM = 80
ACTION_SPACE = 32
COUP_OFF, ASSN_OFF, STEAL_OFF = 2, 7, 11
REV0, REV1, LOSE0, LOSE1 = 23, 24, 25, 26


def _load_train_net_cfg():
    return json.loads((ROOT / "games" / "coup" / "config" / "train.json").read_text())["network"]


def _make_net(game_id: str, seed: int = 0) -> tuple[TokenTransformerPVNet, dict]:
    meta = dinoboard_engine.game_metadata(game_id)
    layout = meta["token_layout"]
    net_cfg = _load_train_net_cfg()
    torch.manual_seed(seed)
    m = TokenTransformerPVNet(
        layout,
        ACTION_SPACE,
        meta["num_players"],
        d_model=int(net_cfg["d_model"]),
        num_layers=int(net_cfg["num_layers"]),
        num_heads=int(net_cfg["num_heads"]),
        ffn_dim=int(net_cfg["ffn_dim"]),
        attention=net_cfg["attention"],
        value_pool=net_cfg["value_pool"],
        anchor_embedding=bool(net_cfg["anchor_embedding"]),
    ).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0.0, 0.25)
    return m, layout


def _run_net(m: TokenTransformerPVNet, feats: list[float] | np.ndarray):
    arr = np.asarray(feats, dtype=np.float32).reshape(1, -1)
    with torch.no_grad():
        p, v = m(torch.from_numpy(arr))
    return p[0], v[0]


def _trace_sequence(game_id: str, seed: int, policy_fn) -> list[tuple[int, int]]:
    gs = dinoboard_engine.GameSession(game_id, seed=seed, model_path="", use_filter=False)
    events = []
    for _ in range(20):
        if gs.is_terminal:
            break
        cur = gs.current_player
        legal = list(gs.get_legal_actions())
        act = policy_fn(gs.get_state_dict(), legal)
        if act is None:
            break
        events.append((cur, act))
        gs.apply_action(act)
    return events


def _write_rotated_state(gs, n: int, shift: int, base: dict):
    """Write a cyclically +shift mod N rotated copy of `base` into `gs`."""
    rot_p = lambda p: (p + shift) % n if 0 <= p < n else p
    for key in ("active_player", "current_player", "action_target", "blocker", "challenger"):
        gs._force_write_field(key, [], rot_p(int(base[key])))
    gs._force_write_field("first_player", [], rot_p(int(base["first_player"])))
    gs._force_write_field("stage", [], int(base["stage"]))
    gs._force_write_field("ply", [], int(base["ply"]))
    gs._force_write_field("deck_size", [], int(base["deck_size"]))
    gs._force_write_field("claimed_character", [], int(base["claimed_character"]))
    gs._force_write_field("block_character", [], int(base["block_character"]))
    act = int(base["declared_action"])
    for off in (COUP_OFF, ASSN_OFF, STEAL_OFF):
        if off <= act < off + n:
            act = off + ((act - off + shift) % n)
            break
    gs._force_write_field("declared_action", [], act)
    for p in range(n):
        rp = rot_p(p)
        pm = base["players"][p]
        gs._force_write_field("alive", [rp], bool(pm["alive"]))
        gs._force_write_field("coins", [rp], int(pm["coins"]))
        for sl in range(2):
            inf = pm["influences"][sl]
            gs._force_write_field("influence", [rp, sl], int(inf["character"]))
            gs._force_write_field("revealed", [rp, sl], bool(inf["revealed"]))
        for c in range(5):
            gs._force_write_field("deck_known", [rp, c], int(pm["deck_known"][c]))
        for q in range(n):
            rq = rot_p(q)
            for sl in range(2):
                gs._force_write_field(
                    "deck_known_taint", [rp, rq, sl], int(pm["deck_known_taint"][q * 2 + sl])
                )


@pytest.mark.parametrize("game_id", VARIANTS)
def test_layout_and_fp16_alignment(game_id, tmp_path):
    meta = dinoboard_engine.game_metadata(game_id)
    layout = meta["token_layout"]
    net_cfg = _load_train_net_cfg()
    assert meta["feature_dim"] == 0
    assert layout["token_dim"] == TOKEN_DIM and layout["token_dim"] % 8 == 0
    assert net_cfg["anchor_embedding"] is False
    assert padded_token_count(15) == 15  # +1 CLS = 16

    m, _ = _make_net(game_id, seed=1)
    onnx_path = export_onnx(m, tmp_path / f"{game_id}.onnx", 0)
    ep = dinoboard_engine.run_selfplay_episode(
        game_id=game_id, seed=42, model_path=onnx_path, simulations=4, max_game_plies=30
    )
    samples = ep["samples"]
    assert len(samples) > 0
    for s in samples:
        feats = s["features"]
        assert len(feats) % TOKEN_DIM == 0
        n_tok = len(feats) // TOKEN_DIM
        if game_id == "coup":
            assert 10 <= n_tok <= 15
            assert padded_token_count(n_tok) <= 15


@pytest.mark.parametrize("game_id", VARIANTS)
def test_relation_bias_edges_and_sensitivity(game_id):
    m, layout = _make_net(game_id, seed=11)
    k_col = layout["relation_key_column"]
    l_col = layout["relation_link_column"]
    l_cnt = layout["relation_link_count"]
    max_id = layout["relation_max_id"]

    # Drive sequences to hit challenge (Tax), block (FA->BlockDuke), and exchange stages.
    seqs = [
        _trace_sequence(game_id, 5, lambda sd, leg: 6 if sd["stage"] == 0 and 6 in leg else None),
        _trace_sequence(
            game_id, 7,
            lambda sd, leg: 1 if sd["stage"] == 0 and 1 in leg else (18 if sd["stage"] == 4 and 18 in leg else None),
        ),
        _trace_sequence(
            game_id, 9,
            lambda sd, leg: 15 if sd["stage"] == 0 and 15 in leg else (17 if sd["stage"] == 1 and 17 in leg else None),
        ),
    ]
    # Also include a multi-ply sequence with non-empty history.
    seqs.append(_trace_sequence(game_id, 13, lambda sd, leg: leg[0]))

    seen_types = set()
    for evs in seqs:
        enc = dinoboard_engine.encode_state_for_perspective(
            game_id, seed=13, encode_player=0, tracker_perspective=0, event_actions=evs
        )
        toks = np.asarray(enc["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
        keys = toks[:, k_col].astype(int)
        links = toks[:, l_col : l_col + l_cnt].astype(int)
        key_set = set(keys.tolist()) - {0}
        for row_links in links:
            for lid in row_links:
                if lid != 0:
                    assert lid in key_set, f"orphan link id {lid} not in keys {key_set}"
        k_oh = np.eye(max_id + 1, dtype=np.int32)[keys]
        k_oh[:, 0] = 0
        l_oh = np.eye(max_id + 1, dtype=np.int32)[links].sum(axis=1)
        l_oh[:, 0] = 0
        adj = l_oh @ k_oh.T
        rel_count = adj + adj.T
        ttypes = toks[:, 3].astype(int)
        for t in range(5):
            mask = ttypes == t
            if mask.any():
                assert rel_count[mask].sum() > 0, f"token type {t} has zero relation edges"
                seen_types.add(t)

        p0, v0 = _run_net(m, toks)
        with torch.no_grad():
            m.relation_bias.add_(1.5)
        p1, v1 = _run_net(m, toks)
        with torch.no_grad():
            m.relation_bias.sub_(1.5)
        assert not torch.allclose(p0, p1, atol=1e-4) or not torch.allclose(v0, v1, atol=1e-4)

    assert seen_types == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("game_id", VARIANTS)
def test_slot_permutation_equivariance(game_id):
    m, _ = _make_net(game_id, seed=21)
    gs_a = dinoboard_engine.GameSession(game_id, seed=101, model_path="", use_filter=False)
    gs_b = dinoboard_engine.GameSession(game_id, seed=101, model_path="", use_filter=False)
    me = gs_a.current_player
    for gs, (c0, c1) in ((gs_a, (0, 3)), (gs_b, (3, 0))):
        gs._force_write_field("stage", [], 2)  # kResolveChallengeAction
        gs._force_write_field("active_player", [], me)
        gs._force_write_field("claimed_character", [], 0)
        gs._force_write_field("influence", [me, 0], c0)
        gs._force_write_field("influence", [me, 1], c1)
        gs._force_write_field("revealed", [me, 0], False)
        gs._force_write_field("revealed", [me, 1], False)

    pa, va = _run_net(m, gs_a._encode(me)["features"])
    pb, vb = _run_net(m, gs_b._encode(me)["features"])
    assert torch.allclose(va, vb, atol=1e-5)
    assert torch.allclose(pa[REV0], pb[REV1], atol=1e-5) and torch.allclose(pa[REV1], pb[REV0], atol=1e-5)
    assert torch.allclose(pa[LOSE0], pb[LOSE1], atol=1e-5) and torch.allclose(pa[LOSE1], pb[LOSE0], atol=1e-5)
    other = [i for i in range(ACTION_SPACE) if i not in (REV0, REV1, LOSE0, LOSE1)]
    assert torch.allclose(pa[other], pb[other], atol=1e-5)


@pytest.mark.parametrize("game_id", VARIANTS)
def test_seat_rotation_equivariance(game_id):
    m, _ = _make_net(game_id, seed=31)
    n = dinoboard_engine.game_metadata(game_id)["num_players"]
    gs0 = dinoboard_engine.GameSession(game_id, seed=202, model_path="", use_filter=False)
    for _ in range(4):
        if not gs0.is_terminal:
            gs0.apply_action(gs0.get_legal_actions()[0])
    gs0._force_write_field("stage", [], 0)
    gs0._force_write_field("coins", [0], 8)
    gs0._force_write_field("active_player", [], 0)
    gs0._force_write_field("current_player", [], 0)
    gs0._force_write_field("action_target", [], 1 % n)
    base = gs0.get_state_dict()
    base["first_player"] = 0

    gs1 = dinoboard_engine.GameSession(game_id, seed=203, model_path="", use_filter=False)
    _write_rotated_state(gs1, n, 1, base)

    for p in range(n):
        p0, v0 = _run_net(m, gs0._encode(p)["features"])
        p1, v1 = _run_net(m, gs1._encode((p + 1) % n)["features"])
        assert torch.allclose(v0, v1, atol=1e-5)
        for t in range(n):
            rt = (t + 1) % n
            for off in (COUP_OFF, ASSN_OFF, STEAL_OFF):
                assert torch.allclose(p0[off + t], p1[off + rt], atol=1e-5)


@pytest.mark.parametrize("game_id", VARIANTS)
def test_exchange_draw_order_invariance(game_id):
    gs_a = dinoboard_engine.GameSession(game_id, seed=303, model_path="", use_filter=False)
    gs_b = dinoboard_engine.GameSession(game_id, seed=303, model_path="", use_filter=False)
    me = gs_a.current_player
    for gs, (d0, d1) in ((gs_a, (1, 4)), (gs_b, (4, 1))):
        gs._force_write_field("stage", [], 8)  # kExchangeReturn1
        gs._force_write_field("active_player", [], me)
        gs._force_write_field("current_player", [], me)
        gs._force_write_field("exchange_held_count", [], 2)
        gs._force_write_field("exchange_drawn", [0], d0)
        gs._force_write_field("exchange_drawn", [1], d1)
    assert gs_a._encode(me)["features"] == gs_b._encode(me)["features"]
