"""Ark Nova belief network: the opponent's hidden hand is written card by card, lowest card first
(belief.json type "autoregressive", engine/core/belief_sequence.h).

* The metadata's sequence layout, game.json and belief.json agree.
* The selfplay labels are possible hands of the pool: inside the unseen regular cards the features
  show, as many cards as the opponent hides, and they walk into training rows.
* Worlds dealt from a belief model search with maybe-tucked cards and play whole games
  reproducibly (the tracker refuses a hand that holds a card it cannot), and two steps of the real
  training loop train and export the belief net.

Hidden-slot independence with a belief model: test_arknova_encoding.py; the model's hands reaching
the search and not being reused for another position: test_arknova_actions.py.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

import dinoboard_engine as engine
from conftest import get_test_model

GAME = "arknova"
ROOT = Path(__file__).resolve().parents[2]
CLASSES = 304
NUM_TOKENS = 308
TOKEN_DIM = 64
FEATURE_DIM = NUM_TOKENS * TOKEN_DIM  # 19712
# Card token columns: 34=unseen_reg, 35=unseen_end, 36=opp_known, 37=opp_maybe
COL_UNSEEN_REG, COL_UNSEEN_END, COL_OPP_KNOWN, COL_OPP_MAYBE = 34, 35, 36, 37
TOK_OPP, TOK_TABLE, TOK_TRK = 304, 306, 307


def _belief_model(tmp_path, seed=7):
    """An untrained belief net with a random last layer, so that its hands depend on the features (a
    new net's last layer is zero: the uniform deal)."""
    import torch

    from training.model import create_belief_model_from_config, export_belief_onnx

    meta = engine.game_metadata(GAME)
    cfg = json.loads((ROOT / "games/arknova/config/belief.json").read_text())
    torch.manual_seed(seed)
    net = create_belief_model_from_config(cfg, input_dim=meta["belief_feature_dim"],
                                          output_dim=meta["belief_logit_count"],
                                          sequence_layout=meta["belief_sequence_layout"]).eval()
    torch.nn.init.normal_(net.head[-1].weight, std=0.3)
    path = tmp_path / f"belief_{seed}.onnx"
    export_belief_onnx(net, path, meta["belief_feature_dim"])
    return str(path)


def _tokens(features):
    return np.asarray(features, dtype=np.float32).reshape(NUM_TOKENS, TOKEN_DIM)


def _card_col(features, col):
    return _tokens(features)[:CLASSES, col]


def test_metadata():
    meta = engine.game_metadata(GAME)
    variants = json.loads((ROOT / "games/arknova/config/game.json").read_text())["variants"]
    variant = variants[GAME]
    assert meta["has_belief_extractor"]
    assert meta["belief_feature_dim"] == variant["belief_feature_dim"] == FEATURE_DIM == 19712
    assert all(v["belief_feature_dim"] == FEATURE_DIM for v in variants.values())
    assert meta["belief_logit_count"] == variant["belief_logit_count"] == CLASSES
    assert meta["belief_sequence_layout"] == {"classes": CLASSES, "segments": 2, "prefix_dim": 3 * CLASSES + 2}
    belief = json.loads((ROOT / "games/arknova/config/belief.json").read_text())
    assert belief["type"] == "autoregressive" and belief["backbone"] == "token_transformer"
    assert belief["num_tokens"] == NUM_TOKENS and belief["token_dim"] == TOKEN_DIM
    assert belief["training"] == {"loss": "sequence_nll"}


def test_labels_are_possible_hands_of_the_pool(tmp_path):
    """Selfplay with a belief model, every ply, both observers. The pool is the unseen regular cards
    of the features (prefix-named cards already moved out of UNSEEN into OPP_KNOWN); the label lies in
    it and has as many cards as the opponent hides beyond those and its maybe-tucked cards."""
    ep = engine.run_selfplay_episode(game_id=GAME, seed=21, model_path=get_test_model(GAME), simulations=6,
                                     max_game_plies=200, belief_model_path=_belief_model(tmp_path))
    assert ep["belief_samples"]
    exact = hidden_hands = 0
    for bs in ep["belief_samples"]:
        tok = _tokens(bs["features"])
        pool = np.asarray(bs["remaining"])
        hc = np.asarray(bs["hand_counts"], dtype=np.int32)
        hand_final = np.flatnonzero(hc[0])
        hand_reg = np.flatnonzero(hc[1])
        unseen_reg, unseen_end = tok[:CLASSES, COL_UNSEEN_REG], tok[:CLASSES, COL_UNSEEN_END]
        assert pool.shape == (CLASSES,) and set(np.unique(pool)) <= {0, 1}
        assert np.array_equal((unseen_reg + unseen_end).astype(np.int32), pool.astype(np.int32))
        assert np.all(unseen_end[hand_final] == 1) and np.all(unseen_reg[hand_reg] == 1)
        assert not np.any(tok[:CLASSES, COL_OPP_KNOWN][hand_reg]) and not np.any(tok[:CLASSES, COL_OPP_MAYBE][hand_reg])
        not_visible = round(float(tok[TOK_OPP, 6]) * 20)
        maybe = int(tok[:CLASSES, COL_OPP_MAYBE].sum())
        assert not_visible - maybe <= len(hand_reg) <= not_visible
        assert len(hand_final) == round(float(tok[TOK_OPP, 7]) * 4)
        exact += maybe == 0
        rows = engine.belief_sequence_training_rows(CLASSES, 2, pool[None].astype(np.int32), hc[None])
        assert rows["target"].tolist() == hand_final.tolist() + hand_reg.tolist()
        hidden_hands += len(hand_reg) > 0
    assert exact > 0 and hidden_hands > 100


def test_searches_with_maybe_tucked_cards(tmp_path):
    """Worlds from the model's samples when the opponent holds maybe-tucked cards: each sample places
    them in the hand or among the tucked cards and the model writes the hand cards left."""
    model, belief = get_test_model(GAME), _belief_model(tmp_path)
    searched = 0
    for seed in range(40):
        gs = engine.GameSession(GAME, seed=seed, model_path=model, belief_model_path=belief)
        rng = random.Random(seed)
        while not gs.is_terminal and searched < 20:
            x = np.asarray(gs.belief_features(gs.current_player), dtype=np.float32)
            if _card_col(x, COL_OPP_MAYBE).any() and len(gs.get_legal_actions()) > 1:
                assert gs.get_ai_action(simulations=16, temperature=0.0)["action"] in gs.get_legal_actions()
                searched += 1
            gs.apply_action(rng.choice(gs.get_legal_actions()))
        if searched >= 20:
            return
    pytest.fail(f"only {searched} searches had maybe-tucked cards")


def test_whole_games_play_out_with_a_belief_model(tmp_path):
    kw = dict(game_id=GAME, seed=33, model_path=get_test_model(GAME), simulations=8, max_game_plies=300,
              belief_model_path=_belief_model(tmp_path), dirichlet_alpha=0.0, dirichlet_epsilon=0.0)
    a, b = engine.run_selfplay_episode(**kw), engine.run_selfplay_episode(**kw)
    assert a["total_plies"] >= 200
    assert [s["action_id"] for s in a["samples"]] == [s["action_id"] for s in b["samples"]]


def test_training_loop_trains_the_belief_net(tmp_path, caplog):
    """Two steps of the real pipeline with belief.json: the belief net is trained on the selfplay
    labels, exported with its two inputs, and the next selfplay searches with it."""
    import logging

    import onnxruntime as ort

    from training.cli import find_belief_config, find_game_config, find_heuristic_config, find_train_config
    from training.pipeline import run_training_loop
    cfg = find_game_config(GAME)
    cfg["max_game_plies"] = 60
    train_cfg, _ = find_train_config(GAME)
    train_cfg["heuristic"], _ = find_heuristic_config(GAME)
    train_cfg["belief"], _ = find_belief_config(GAME)
    train_cfg["belief"] = {**train_cfg["belief"], "d_model": 32, "num_layers": 1, "num_heads": 2, "ffn_dim": 64, "head": [32]}
    train_cfg["network"] = {**train_cfg["network"], "type": "token_transformer", "d_model": 32, "num_layers": 2,
                            "num_heads": 4, "ffn_dim": 64, "relative_position_radius": 4}
    train_cfg["heuristic_guidance"] = {"name": "greedy", "hold_steps": 0, "steps": 0, "initial_ratio": 0.0,
                                       "temperature": 0.0}
    train_cfg["training"] = {**train_cfg["training"], "train_batches_per_step": 2, "training_filter_steps": 0,
                             "playout_cap": {"full_simulations": 4, "fast_simulations": 2, "full_search_prob": 0.5}}
    with caplog.at_level(logging.INFO):
        run_training_loop(game_id=GAME, game_config=cfg, train_config=train_cfg, output_dir=tmp_path, steps=2,
                          episodes_per_step=2, eval_every=0, eval_games=2, max_workers=1, batch_size=16,
                          learning_rate=0.001, seed=5, save_every=0)
    assert "b_loss=" in caplog.text and "b_gain=" in caplog.text
    meta = engine.game_metadata(GAME)
    latest = tmp_path / "models" / "belief_latest.onnx"
    inputs = ort.InferenceSession(str(latest), providers=["CPUExecutionProvider"]).get_inputs()
    assert {i.name: i.shape[1] for i in inputs} == {
        "features": meta["belief_feature_dim"], "prefix": meta["belief_sequence_layout"]["prefix_dim"]}
    assert (tmp_path / "belief_checkpoint.pt").exists()
    ep = engine.run_selfplay_episode(
        game_id=GAME, seed=3, model_path=str(tmp_path / "models" / "model_latest.onnx"), simulations=4,
        max_game_plies=60, belief_model_path=str(latest))
    assert ep["samples"] and ep["belief_samples"]


def test_base_projects_populate_open_project_features_on_turn_1():
    """On turn 1, before any project card enters s.projects, s.base_projects[0..2] must already
    populate the 20-dim open-project block in belief features."""
    for seed in (1, 2, 3, 4):
        gs = engine.GameSession(GAME, seed=seed)
        core = json.loads(gs.get_state_dict()["core_json"])
        assert core["projects"] == [] and len(core["base_projects"]) == 3
        x = np.asarray(gs.belief_features(0), dtype=np.float32)
        open_proj = _tokens(x)[TOK_TABLE, 10:30]
        assert float(open_proj.sum()) >= 1.5, f"seed={seed}: base_projects did not populate open project features"


def test_tracker_active_discards_and_perspective_invariance():
    """observe_public_event records active opponent hand discards, ignores secret Pouch tucks
    (projected to kHiddenHandCard), and stays byte-equal across perspectives."""
    model_path = get_test_model(GAME)
    traces = [
        engine.run_selfplay_episode(game_id=GAME, seed=17, model_path=model_path,
                                    simulations=4, max_game_plies=30, trace_perspective=p)
        for p in range(2)
    ]
    obs = [engine.GameSession(GAME, seed=500 + p, model_path="", use_filter=False) for p in range(2)]
    for p in range(2):
        obs[p].apply_initial_observation(p, traces[p]["initial_observation"])
    assert obs[0].get_belief_snapshot() == obs[1].get_belief_snapshot()

    for ply_idx in range(len(traces[0]["observation_trace"])):
        for p in range(2):
            step_p = traces[p]["observation_trace"][ply_idx]
            obs[p].apply_observation(step_p["action"], events=step_p["events"],
                                     public_snapshot=step_p.get("public_snapshot", {}))
        assert obs[0].get_belief_snapshot() == obs[1].get_belief_snapshot() == traces[0]["observation_trace"][ply_idx]["belief_snapshot_after"]

    # Both players actively discarded 4 cards during setup_keep -> active_discards[1] >= 4,
    # while setup discards are dark so private discard_type is NOT leaked.
    x0 = np.asarray(obs[0].belief_features(0), dtype=np.float32)
    t0 = _tokens(x0)[TOK_TRK]
    assert t0[0] >= 4.0 / 15.0 - 1e-6
    assert float(t0[10:13].sum()) == 0.0

    # Secret Pouch tuck (ab_pouch -> kHiddenHandCard) must NOT increment active_discards, whereas discard_hand MUST.
    host = engine.ExternalHost(GAME, 9, "map0")
    st = json.loads(host.state_json())
    hand1 = list(st["players"][1]["hand"])
    assert len(hand1) >= 2
    st["current"] = 1
    base_frame = {"kind": "turn", "player": 0, "data": {}}
    st["stack"] = [base_frame, {"kind": "ab_pouch", "player": 1, "data": {"left": 1}}]
    gs_pouch = engine.GameSession(GAME, seed=9, model_path="", use_filter=False)
    gs_pouch.load_external_state(json.dumps(st))
    tuck_atoms = [atoms for key, atoms in gs_pouch.external_options() if json.loads(key)[0] == "tuck"][0]
    gs_pouch.apply_action(tuck_atoms[0])
    assert float(_tokens(gs_pouch.belief_features(0))[TOK_TRK, 0]) == 0.0

    st["stack"] = [base_frame, {"kind": "discard_hand", "player": 1, "data": {"count": 1, "limit": None}}]
    gs_disc = engine.GameSession(GAME, seed=9, model_path="", use_filter=False)
    gs_disc.load_external_state(json.dumps(st))
    disc_atoms = [atoms for key, atoms in gs_disc.external_options() if json.loads(key)[0] == "discard"][0]
    gs_disc.apply_action(disc_atoms[0])
    assert float(_tokens(gs_disc.belief_features(0))[TOK_TRK, 0]) == pytest.approx(1.0 / 15.0)


def test_10cp_sample_world_prefers_high_yield_final_scoring_cards():
    """After the 10-CP discard, sample_world samples opponent's kept Final Scoring card via best-of-2
    endgame_yield on opponent's zoo while preserving exact final-deck card conservation."""
    host = engine.ExternalHost(GAME, 12, "map0")
    st = json.loads(host.state_json())
    all_final = list(st["players"][0]["final_cards"]) + list(st["players"][1]["final_cards"]) + list(st["final_deck"])
    assert len(all_final) == 11 and "003" in all_final and "006" in all_final
    # Observer (seat 0) holds 006 (Naturalists Zoo); seat 1 holds 1 unseen final card, 9 remain in final_deck.
    unseen_final = [c for c in all_final if c != "006"]
    st["players"][0]["final_cards"] = ["006"]
    st["players"][1]["final_cards"] = [unseen_final[0]]
    st["final_deck"] = unseen_final[1:]
    # Give seat 1 6+ science icons (2 science universities = 3 science icons, plus science sponsors from deck)
    # so 003 Research Zoo scores full 4 CP while the other unseen final cards score 0 CP.
    st["players"][1]["universities"] = ["science2", "science_rep"]
    sci_sponsors = [c for c in ("201", "202", "203", "204", "206", "208", "225") if c in st["deck"]][:4]
    for c in sci_sponsors:
        st["deck"].remove(c)
        st["players"][1]["zoo_cards"].append(c)
    st["stack"] = [{"kind": "turn", "player": 0, "data": {}}]
    st["current"] = 0

    st["final_card_discarded"] = False
    uniform_draws = json.loads(engine.external_rules_query(GAME, json.dumps(st), '{"q":"sample_opp_final"}'))
    st["final_card_discarded"] = True
    informed_draws = json.loads(engine.external_rules_query(GAME, json.dumps(st), '{"q":"sample_opp_final"}'))
    uniform_rate = uniform_draws.count("003") / len(uniform_draws)
    informed_rate = informed_draws.count("003") / len(informed_draws)
    assert informed_rate > uniform_rate + 0.06 and informed_rate >= 0.16, (uniform_rate, informed_rate)
