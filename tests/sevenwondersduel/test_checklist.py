"""End-to-end 11-step checklist, RelationBias audit, P0 encoder regression checks,
BeliefTracker/sequence rows, rule_v1 strength, Muon optimizer, and ONNX FP16 selfplay tests
for 7 Wonders Duel (Base + Pantheon + Agora)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from training.model import (
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
)
from training.optimizer import build_optimizer, parse_optimizer_config

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = "sevenwondersduel"


def test_01_metadata_and_configs() -> None:
    meta = eng.game_metadata(GAME_ID)
    assert meta["num_players"] == 2
    assert meta["action_space"] == 542
    assert meta["feature_dim"] == 0
    assert meta["belief_feature_dim"] == 192
    assert meta["belief_logit_count"] == 16
    assert meta["score_breakdown_categories"] == 10

    tl = meta["token_layout"]
    assert tl["variable_tokens"] is True
    assert tl["token_positions"] is True
    assert tl["graph_sparse_mask"] is False
    assert tl["token_dim"] == 80
    assert tl["token_dim"] % 8 == 0
    assert tl["num_token_types"] == 11
    assert tl["num_entity_ids"] == 184
    assert tl["num_pointer_heads"] == 4
    assert tl["num_anchor_ids"] == 198
    assert tl["relation_key_column"] == 76
    assert tl["relation_link_column"] == 77
    assert tl["relation_max_id"] == 107

    for name in ("train.json", "train_klent.json"):
        cfg = json.loads((ROOT / f"games/{GAME_ID}/config/{name}").read_text())
        opt = parse_optimizer_config(cfg["training"])
        assert opt["type"] == "muon"
        assert cfg["network"]["type"] == "token_transformer"
        assert cfg["network"]["anchor_embedding"] is False


def test_02_token_encoder_p0_fixes_and_relation_bias() -> None:
    """Verify variable-length tokens, finite values, legal-action anchor coverage (incl. SelectStartPlayer),
    Pantheon base cost alignment, lossless kTokDecision, live unrealized score categories, and RelationBias."""
    meta = eng.game_metadata(GAME_ID)
    tl = meta["token_layout"]
    d_tok = tl["token_dim"]
    rel_key_col = tl["relation_key_column"]
    rel_link_col = tl["relation_link_column"]
    anchor_action = tl["anchor_action"]
    n_heads = tl["num_pointer_heads"]
    n_anc = tl["num_anchor_ids"]
    assert len(anchor_action) == n_anc * n_heads
    action_to_anchor = {}
    for anc in range(n_anc):
        for h in range(n_heads):
            act = anchor_action[anc * n_heads + h]
            if act >= 0:
                action_to_anchor[act] = anc

    # SelectStartPlayer(0..1) = actions 456..457 must be bound to Player anchors 196..197!
    assert action_to_anchor[456] == 196
    assert action_to_anchor[457] == 197

    total_edges = 0
    chain_edges = 0
    senate_edges = 0
    pantheon_edges = 0
    resource_edges = 0
    token_counts = []
    saw_live_coin_vp = False
    saw_pantheon_cost_check = False

    for seed in (20261210, 777, 1337):
        sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
        rng = np.random.default_rng(seed)
        for ply in range(180):
            if sess.is_terminal:
                break
            cur = sess.current_player
            legal = sess.get_legal_actions()
            assert len(legal) > 0
            feats = np.asarray(sess._encode(cur)["features"], dtype=np.float32)
            assert np.all(np.isfinite(feats))
            assert feats.size % d_tok == 0
            n_tok = feats.size // d_tok
            token_counts.append(n_tok)
            toks = feats.reshape(n_tok, d_tok)

            # Every pointer-bound legal action must map to an emitted token's 1-indexed anchor_id (anc + 1)
            anchors = set(int(round(a)) for a in toks[:, 2])
            for a in legal:
                if a in action_to_anchor:
                    anc = action_to_anchor[a]
                    assert (anc + 1) in anchors, (
                        f"seed={seed} ply={ply} legal action {a} anchor {anc}+1 missing from {sorted(anchors)[:20]}"
                    )

            # Verify kTokDecision has exact 1-hot NodeKind in [7..55]
            dec_toks = toks[np.round(toks[:, 3]).astype(np.int32) == 1]
            assert len(dec_toks) == 1
            assert abs(float(dec_toks[0, 7:56].sum()) - 1.0) < 1e-5

            # Verify Pantheon slot base costs align with me_is_game_start_player (kTokGlobal[7+7])
            g_tok = toks[np.round(toks[:, 3]).astype(np.int32) == 0][0]
            me_is_gsp = float(g_tok[7 + 7]) > 0.5
            pan_toks = toks[np.round(toks[:, 3]).astype(np.int32) == 4]
            assert len(pan_toks) == 6
            for s in range(6):
                expected_me = (9 - (s + 1)) / 8.0 if me_is_gsp else ((s + 1) + 2) / 8.0
                expected_op = ((s + 1) + 2) / 8.0 if me_is_gsp else (9 - (s + 1)) / 8.0
                assert abs(float(pan_toks[s, 7 + 1]) - expected_me) < 1e-5
                assert abs(float(pan_toks[s, 7 + 2]) - expected_op) < 1e-5
            saw_pantheon_cost_check = True

            # Verify live unrealized score categories on kTokPlayer are non-zero during non-terminal play!
            p_toks = toks[np.round(toks[:, 3]).astype(np.int32) == 2]
            assert len(p_toks) == 2
            # Live Coin VP (cat 7) is at kF + 48 + 7 = 62
            if float(p_toks[0, 7 + 48 + 7]) > 0.0 or float(p_toks[1, 7 + 48 + 7]) > 0.0:
                saw_live_coin_vp = True

            # Count RelationBias edges
            rel_keys = np.round(toks[:, rel_key_col]).astype(np.int32)
            rel_links = np.round(toks[:, rel_link_col : rel_link_col + 3]).astype(np.int32)
            for i in range(n_tok):
                for l in rel_links[i]:
                    if l <= 0:
                        continue
                    matches = int(np.sum(rel_keys == l))
                    if matches > 0:
                        total_edges += matches
                        if 1 <= l <= 91:
                            chain_edges += matches
                        elif 92 <= l <= 97:
                            senate_edges += matches
                        elif 98 <= l <= 102:
                            pantheon_edges += matches
                        elif 103 <= l <= 107:
                            resource_edges += matches

            sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))

    assert saw_pantheon_cost_check
    assert saw_live_coin_vp, "Expected live unrealized Coin VP category to be non-zero during non-terminal play"
    assert min(token_counts) >= 26
    assert max(token_counts) <= 145
    assert total_edges > 500
    assert senate_edges > 0, "Expected Senate chamber RelationBias edges"
    assert pantheon_edges > 0, "Expected Pantheon divinity-type RelationBias edges"
    assert resource_edges > 0, "Expected Resource producer-consumer RelationBias edges"
    print(f"\n[RelationBias audit] tokens=[{min(token_counts)}, {max(token_counts)}], total={total_edges}, chain={chain_edges}, senate={senate_edges}, pantheon={pantheon_edges}, resource={resource_edges}")
    assert chain_edges > 0, "Expected Building-chain RelationBias edges"


def test_03_rule_v1_beats_random() -> None:
    """Verify rule_v1 heuristic decisively beats random over swapped seats."""
    wins_rule = 0
    total = 20
    for i in range(total):
        seed = 7000 + i
        rule_seat = i % 2
        names = ["rule_v1", "random"] if rule_seat == 0 else ["random", "rule_v1"]
        res = eng.run_heuristic_vs_heuristic(
            GAME_ID, seed, 220, names, [0.0, 0.0]
        )
        if res["winner"] == rule_seat:
            wins_rule += 1
    print(f"\n[Heuristic audit] rule_v1 vs random: {wins_rule}/{total} ({100.0*wins_rule/total:.1f}%)")
    assert wins_rule >= 16, f"Expected rule_v1 to dominate random, got {wins_rule}/{total}"


def test_04_model_muon_onnx_and_selfplay_smoke(tmp_path: Path) -> None:
    """Verify Token Transformer forward, Muon optimizer step, ONNX export, and C++ selfplay episode."""
    meta = eng.game_metadata(GAME_ID)
    cfg = json.loads((ROOT / f"games/{GAME_ID}/config/train.json").read_text())
    model = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    )
    opt_cfg = parse_optimizer_config(cfg["training"])
    opt = build_optimizer(model, {}, cfg["training"]["learning_rate"], cfg["training"]["weight_decay"], None, opt_cfg)

    sess = eng.GameSession(GAME_ID, seed=42, model_path="", use_filter=False)
    f0 = np.asarray(sess._encode(sess.current_player)["features"], dtype=np.float32)
    x = torch.from_numpy(f0.reshape(1, -1))
    out = model(x)
    policy_logits, value = out[0], out[1]
    assert policy_logits.shape == (1, 542)
    assert value.shape == (1, 2)
    assert torch.isfinite(policy_logits).all()
    assert torch.isfinite(value).all()

    loss = policy_logits.pow(2).mean() + value.pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    onnx_path = tmp_path / "swd_smoke.onnx"
    export_onnx(model, onnx_path, 0)
    assert onnx_path.exists()

    ep = eng.run_selfplay_episode(
        GAME_ID,
        seed=101,
        model_path=str(onnx_path),
        simulations=8,
        world_cap=4,
        temperature=1.0,
        max_game_plies=220,
    )
    assert len(ep["samples"]) >= 40
    assert ep["winner"] in (-1, 0, 1)
    assert "score_breakdown" in ep or "final_scores" in ep


def test_05_belief_tracker_and_192d_features() -> None:
    """Verify belief tracker C++ self-test and 192-dim BGA-guided belief features (no dead tail)."""
    res = eng.test_belief_tracker(GAME_ID, 42, 80)
    assert res["plies"] == 80
    assert all(h == res["original_hash"] for h in res["trial_hashes"])
    assert res["belief_snapshot"]["public_event_count"] == 80

    max_abs = np.zeros(192, dtype=np.float32)
    for seed in range(1, 90):
        sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
        rng = np.random.default_rng(seed + 1000)
        for _ in range(180):
            if sess.is_terminal:
                break
            bf = np.asarray(sess.belief_features(sess.current_player), dtype=np.float32)
            assert bf.shape == (192,)
            assert np.all(np.isfinite(bf))
            max_abs = np.maximum(max_abs, np.abs(bf))
            legal = sess.get_legal_actions()
            sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))

    active_dims = int(np.sum(max_abs > 0.0))
    print(f"\n[Belief 192d audit] active dims across 89 random games: {active_dims}/192, max={float(np.max(max_abs)):.4f}")
    assert np.any(max_abs[124:144] > 0.0), "Expected live score breakdown channels to be active"
    assert np.any(max_abs[168:192] > 0.0), "Expected tracker behavioral tell channels to be active"
    assert int(np.sum(max_abs > 0)) == 192
    assert float(np.max(max_abs)) <= 1.6


def test_06_p0_regressions_and_strategy_features(tmp_path: Path) -> None:
    """Explicit P0 regression & strategy-feature assertions (decrees, tokens, foundations, OOD-free belief)."""
    meta = eng.game_metadata(GAME_ID)
    d_tok = meta["token_layout"]["token_dim"]
    ch_dec_max = np.zeros(18, dtype=np.float32)
    dc_tok_max = np.zeros(6, dtype=np.float32)
    dc_geo_max = np.zeros(6, dtype=np.float32)
    saw_wonder_fnd, saw_consp_fnd, saw_age1_myth = False, False, False

    for seed in range(301, 316):
        sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
        rng = np.random.default_rng(seed)
        for _ in range(190):
            if sess.is_terminal:
                break
            st = sess.get_state_dict()
            if st.get("age") == 1 and st.get("pyramid"):
                if any(int(c.get("myth_type", 0)) > 0 for c in st["pyramid"]):
                    saw_age1_myth = True
            toks = np.asarray(sess._encode(sess.current_player)["features"], dtype=np.float32).reshape(-1, d_tok)
            tt = np.round(toks[:, 3]).astype(np.int32)
            if np.any(tt == 3):
                ch_dec_max = np.maximum(ch_dec_max, np.max(np.abs(toks[tt == 3][:, 7 + 10 : 7 + 28]), axis=0))
            if np.any(tt == 5):
                dc_tok_max = np.maximum(dc_tok_max, np.max(np.abs(toks[tt == 5][:, 7 + 15 : 7 + 21]), axis=0))
                dc_geo_max = np.maximum(dc_geo_max, np.max(np.abs(toks[tt == 5][:, 7 + 63 : 7 + 69]), axis=0))
            if np.any(tt == 9):
                assert np.all(toks[tt == 9][:, 7 + 22] == 0.0)
            if np.any(tt == 10):
                bc = toks[tt == 10]
                fnd_mask = (bc[:, 7 + 66] == 1.0) | (bc[:, 7 + 67] == 1.0)
                if np.any(fnd_mask):
                    assert np.all(bc[fnd_mask, 2] == 0.0), "Foundation BuiltCard tokens must have anchor == 0"
                    saw_wonder_fnd = saw_wonder_fnd or bool(np.any(bc[:, 7 + 66] == 1.0))
                    saw_consp_fnd = saw_consp_fnd or bool(np.any(bc[:, 7 + 67] == 1.0))
            legal = sess.get_legal_actions()
            sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))

    assert saw_age1_myth, "Expected serialize_state() pyramid myth_type > 0 in Age 1"
    assert np.any(ch_dec_max[:2] > 0.0) and np.any(ch_dec_max[2:] > 0.0), "Expected kTokChamber decree channels active"
    assert np.any(dc_tok_max[:5] > 0.0) and dc_tok_max[5] > 0.0, "Expected kTokDraftCard myth & offering channels active"
    assert np.all(dc_geo_max > 0.0), f"Expected all kTokDraftCard geometry/sole-unlock channels active: {dc_geo_max}"
    assert saw_wonder_fnd and saw_consp_fnd, "Expected WonderFoundation and ConspiracyFoundation BuiltCard tokens"

    cfg = json.loads((ROOT / f"games/{GAME_ID}/config/train.json").read_text())
    b_cfg = json.loads((ROOT / f"games/{GAME_ID}/config/belief.json").read_text())
    model = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    )
    b_net = create_belief_model_from_config(b_cfg, input_dim=meta["belief_feature_dim"], output_dim=meta["belief_logit_count"], sequence_layout=meta["belief_sequence_layout"])
    main_onnx, belief_onnx = tmp_path / "main.onnx", tmp_path / "belief.onnx"
    export_onnx(model, main_onnx, 0)
    export_belief_onnx(b_net, belief_onnx, meta["belief_feature_dim"])
    ep = eng.run_selfplay_episode(GAME_ID, seed=202, model_path=str(main_onnx), belief_model_path=str(belief_onnx), simulations=8, world_cap=4, temperature=1.0, max_game_plies=220)
    assert len(ep["samples"]) >= 40
    for s in ep["samples"]:
        stoks = np.asarray(s["features"], dtype=np.float32).reshape(-1, d_tok)
        consp = stoks[np.round(stoks[:, 3]).astype(np.int32) == 9]
        if len(consp) > 0:
            assert np.all(consp[:, 7 + 22] == 0.0)
    bsess = eng.GameSession(GAME_ID, seed=202, model_path=str(main_onnx), use_filter=False, belief_model_path=str(belief_onnx))
    btoks = np.asarray(bsess._encode(bsess.current_player)["features"], dtype=np.float32).reshape(-1, d_tok)
    bconsp = btoks[np.round(btoks[:, 3]).astype(np.int32) == 9]
    if len(bconsp) > 0:
        assert np.all(bconsp[:, 7 + 22] == 0.0)
