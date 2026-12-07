"""12x D6 hex symmetry tests for Castles of Burgundy V2 encoder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import dinoboard_engine as eng
from training.model import create_model_from_config
from training.symmetry import parse_symmetry_augmentation

ROOT = Path(__file__).resolve().parents[2]


def _load_burgundy_cfg() -> dict:
    return json.loads((ROOT / "games/burgundy/config/train.json").read_text())


def test_burgundy_d6_group_and_config() -> None:
    cfg = _load_burgundy_cfg()
    assert cfg["training"].get("symmetry_augmentation") is True

    meta = eng.game_metadata("burgundy")
    layout = meta["token_layout"]
    act_space = meta["action_space"]
    syms = eng.encoder_symmetries("burgundy")
    assert len(syms) == 12

    aug = parse_symmetry_augmentation(
        cfg["training"], "burgundy", feature_dim=0, action_space=act_space, token_layout=layout
    )
    assert aug is not None and aug.count == 12

    act_maps = [tuple(s["action_map"]) for s in syms]
    anc_maps = [tuple(s["anchor_map"]) for s in syms]
    assert len(set(act_maps)) == 12
    assert len(set(anc_maps)) == 12
    assert act_maps[0] == tuple(range(act_space))
    assert anc_maps[0] == tuple(range(len(anc_maps[0])))

    act_set = set(act_maps)
    for m1 in act_maps:
        for m2 in act_maps:
            assert tuple(m1[m2[a]] for a in range(act_space)) in act_set


def test_burgundy_token_transformer_d6_equivariance() -> None:
    cfg = _load_burgundy_cfg()
    meta = eng.game_metadata("burgundy")
    layout = meta["token_layout"]
    act_space = meta["action_space"]
    aug = parse_symmetry_augmentation(
        cfg["training"], "burgundy", feature_dim=0, action_space=act_space, token_layout=layout
    )
    assert aug is not None

    # Encode initial states across several seeds
    xs = []
    for seed in range(1, 9):
        enc = eng.encode_state("burgundy", seed=seed)
        xs.append(np.asarray(enc["features"], dtype=np.float32))
    X = np.stack(xs, axis=0)

    n_tok = X.shape[1] // layout["token_dim"]
    d_tok = layout["token_dim"]
    valid_hex_coords = {
        (q, r) for q in range(-3, 4) for r in range(-3, 4) if abs(q + r) <= 3
    }

    model = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=act_space,
        num_players=2,
        token_layout=layout,
    )
    model.eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "rel_pos" in name:
                param.zero_()

        p0, v0 = (t.numpy() for t in model(torch.from_numpy(X))[:2])
        for g in range(12):
            g_arr = np.full(len(X), g, dtype=np.int64)
            Xg, (expected_pg,) = aug.transform(X, [p0], g_arr)
            tok0 = X.reshape(len(X), n_tok, d_tok)
            tok = Xg.reshape(len(X), n_tok, d_tok)

            for i in range(len(X)):
                for grp in (1, 2):
                    mask = (tok[i, :, 0] > 0.5) & (tok[i, :, 4] == grp)
                    coords = {
                        (int(round(tok[i, j, 5])), int(round(tok[i, j, 6])))
                        for j in np.where(mask)[0]
                    }
                    assert coords == valid_hex_coords
                non_hex = tok0[i, :, 4] == 0
                assert np.array_equal(tok[i, non_hex], tok0[i, non_hex])

            pg, vg = (t.numpy() for t in model(torch.from_numpy(Xg))[:2])
            assert np.max(np.abs(pg - expected_pg)) < 1e-4
            assert np.max(np.abs(vg - v0)) < 1e-4
