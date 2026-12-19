"""Ark Nova Belief V2: 2-segment TokenTransformerAutoregressiveBeliefNet and tracker_memory."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import dinoboard_engine as engine
from conftest import get_test_model

sys.path.insert(0, str(Path(__file__).parent))
from arknova_reference import card_index  # noqa: E402

GAME = "arknova"
ROOT = Path(__file__).resolve().parents[2]
CLASSES, NUM_TOKENS, TOKEN_DIM = 304, 308, 64


def test_token_transformer_belief_v2_train_export_and_joint_mcts(tmp_path):
    from training.model import create_belief_model_from_config, export_belief_onnx

    meta = engine.game_metadata(GAME)
    assert meta["belief_sequence_layout"] == {"classes": CLASSES, "segments": 2, "prefix_dim": 3 * CLASSES + 2}
    cfg = {**json.loads((ROOT / "games/arknova/config/belief.json").read_text()),
           "d_model": 32, "num_layers": 1, "num_heads": 2, "ffn_dim": 64, "head": [32]}
    net = create_belief_model_from_config(
        cfg, input_dim=meta["belief_feature_dim"], output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    ).eval()

    ep = engine.run_selfplay_episode(game_id=GAME, seed=21, model_path=get_test_model(GAME),
                                     simulations=4, max_game_plies=60)
    samples = [s for s in ep["belief_samples"] if np.asarray(s["hand_counts"]).sum() > 0][:8]
    assert samples
    pool = np.stack([np.asarray(s["remaining"], dtype=np.int32) for s in samples])
    hands = np.stack([np.asarray(s["hand_counts"], dtype=np.int32) for s in samples])
    rows = engine.belief_sequence_training_rows(CLASSES, 2, pool, hands)
    feats = torch.tensor(np.stack([np.asarray(s["features"], dtype=np.float32) for s in samples]))
    pos = torch.from_numpy(rows["position"])
    pref = torch.from_numpy(rows["prefix"])
    prior = torch.from_numpy(rows["log_prior"])
    tgt = torch.from_numpy(rows["target"])
    with torch.no_grad():
        assert torch.allclose(net(feats, pref, pos), torch.zeros(len(tgt), CLASSES))

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    net.train()
    for _ in range(3):
        opt.zero_grad()
        loss = F.cross_entropy(net(feats, pref, pos) + prior, tgt)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)

    onnx_path = tmp_path / "belief_v2.onnx"
    export_belief_onnx(net.eval(), onnx_path, meta["belief_feature_dim"])
    gs = engine.GameSession(GAME, seed=9, model_path=get_test_model(GAME), belief_model_path=str(onnx_path))
    act = gs.get_ai_action(simulations=16, world_cap=8, temperature=0.0)
    assert act["action"] in gs.get_legal_actions()


def test_load_external_state_tracker_memory_populates_belief_token():
    host = engine.ExternalHost(GAME, 19, "map0")
    st = json.loads(host.state_json())
    idx = card_index()
    # Put an unseen regular hand card in opponent (seat 1) hand, observer is seat 0.
    opp_cid = st["players"][1]["hand"][0]
    opp_idx = idx[opp_cid]
    st["current"] = 0
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    epoch = [[0] * CLASSES, [0] * CLASSES]
    seq = [[0] * CLASSES, [0] * CLASSES]
    epoch[1][opp_idx] = 1
    seq[1][opp_idx] = 3
    st["tracker_memory"] = {
        "public_memory": [0] * 64,
        "dark_discards": [0, 1],
        "last_dark_hand_before": [0, 4],
        "take_clock": 5,
        "public_take_dark_epoch": epoch,
        "public_take_seq": seq,
    }
    gs = engine.GameSession(GAME, seed=19, model_path="")
    gs.load_external_state(json.dumps(st))
    obs = engine.GameSession(GAME, seed=19, model_path="")
    obs.apply_initial_observation(0, gs.extract_initial_observation(0))
    snap = obs.get_belief_snapshot()
    assert snap["dark_discards"] == [0, 1]
    assert snap["last_dark_hand_before"] == [0, 4]
    assert snap["take_clock"] == 5
    tok = np.asarray(gs.belief_features(0), dtype=np.float32).reshape(NUM_TOKENS, TOKEN_DIM)
    assert np.array_equal(tok, np.asarray(obs.belief_features(0), dtype=np.float32).reshape(NUM_TOKENS, TOKEN_DIM))
    assert tok[opp_idx, 50] == 1.0
    assert tok[opp_idx, 51] == np.float32(1.0 / 2.0)
    assert tok[opp_idx, 53] == np.float32(1.0 / 4.0)
    assert tok[opp_idx, 54] == np.float32(1.0 / 3.0)
    assert tok[opp_idx, 55] == 0.0
