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
from collections import deque
from training.belief_train import _train_belief_step_sequence
from training.optimizer import build_optimizer, parse_optimizer_config

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = "sevenwondersduel"


def test_01_metadata_and_configs() -> None:
    meta = eng.game_metadata(GAME_ID)
    assert meta["num_players"] == 2
    assert meta["action_space"] == 542
    assert meta["feature_dim"] == 0
    assert meta["belief_feature_dim"] == 2240
    assert meta["belief_logit_count"] == 31
    assert meta["score_breakdown_categories"] == 10

    tl = meta["token_layout"]
    assert tl["variable_tokens"] is True
    assert tl["token_positions"] is True
    assert tl["graph_sparse_mask"] is False
    assert tl["token_dim"] == 112
    assert tl["token_dim"] % 8 == 0
    assert tl["num_token_types"] == 11
    assert tl["num_entity_ids"] == 184
    assert tl["num_pointer_heads"] == 4
    assert tl["num_anchor_ids"] == 198
    assert tl["relation_key_column"] == 107
    assert tl["relation_link_column"] == 108
    assert tl["relation_link_count"] == 4
    assert tl["relation_max_id"] == 140

    for v in ("sevenwondersduel_mix", "sevenwondersduel_pantheon", "sevenwondersduel_agora", "sevenwondersduel_pa"):
        vm = eng.game_metadata(v)
        assert vm["token_layout"]["token_dim"] == 112
        assert vm["belief_feature_dim"] == 2240 and vm["belief_logit_count"] == 31
    bm = eng.game_metadata("sevenwondersduel_base")
    assert bm["token_layout"]["token_dim"] == 112 and bm["has_belief_extractor"] is False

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
            rel_links = np.round(toks[:, rel_link_col : rel_link_col + 4]).astype(np.int32)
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


def test_05_belief_tracker_and_2240d_v2_features() -> None:
    """Verify V2 belief tracker C++ self-test and 56x40=2240 Token-Transformer belief features."""
    res = eng.test_belief_tracker(GAME_ID, 42, 80)
    assert res["plies"] == 80
    assert all(h == res["original_hash"] for h in res["trial_hashes"])
    assert res["belief_snapshot"]["public_event_count"] == 80

    meta = eng.game_metadata(GAME_ID)
    assert meta["belief_sequence_layout"] == {
        "classes": 31,
        "segments": 7,
        "prefix_dim": 255,
        "class_groups": [i // 3 for i in range(15)] + [5] * 16,
    }

    max_tok_abs = np.zeros((56, 40), dtype=np.float32)
    for seed in range(1, 35):
        sess = eng.GameSession("sevenwondersduel_mix", seed=seed, model_path="", use_filter=False)
        rng = np.random.default_rng(seed + 1000)
        for _ in range(180):
            if sess.is_terminal:
                break
            bf = np.asarray(sess.belief_features(sess.current_player), dtype=np.float32)
            assert bf.shape == (2240,)
            assert np.all(np.isfinite(bf))
            max_tok_abs = np.maximum(max_tok_abs, np.abs(bf.reshape(56, 40)))
            legal = sess.get_legal_actions()
            sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))

    tok_active = np.any(max_tok_abs > 0.0, axis=1)
    print(f"\n[Belief 56x40 audit] active token slots: {int(np.sum(tok_active))}/56, max={float(np.max(max_tok_abs)):.4f}")
    assert np.all(tok_active[:41]), f"Expected all 41 static/card/slot/tell tokens active: {np.where(~tok_active[:41])[0]}"
    assert np.any(tok_active[41:52]), "Expected opponent tactical event history tokens active"
    assert np.any(tok_active[52:56]), "Expected observer tactical event history tokens active"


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
def _count_relation_bias_edges(toks: np.ndarray, rel_key_col: int, rel_link_col: int) -> dict[str, int]:
    rel_keys = np.round(toks[:, rel_key_col]).astype(np.int32)
    rel_links = np.round(toks[:, rel_link_col : rel_link_col + 4]).astype(np.int32)
    counts = {"total": 0, "chain": 0, "senate": 0, "pantheon": 0, "resource": 0, "guild": 0, "grand_temple": 0}
    for row in rel_links:
        for l in row:
            if l <= 0:
                continue
            m = int(np.sum(rel_keys == l))
            if m <= 0:
                continue
            counts["total"] += m
            if 1 <= l <= 91:
                counts["chain"] += m
            elif 92 <= l <= 97:
                counts["senate"] += m
            elif 98 <= l <= 102:
                counts["pantheon"] += m
            elif 103 <= l <= 107:
                counts["resource"] += m
            elif 108 <= l <= 114:
                counts["guild"] += m
            elif l == 115:
                counts["grand_temple"] += m
    return counts


def test_07_four_mode_relation_bias_and_belief_pipeline(tmp_path: Path) -> None:
    """Verify 4-mode RelationBias + hygiene across Base/Pantheon/Agora/PA/Mix,
    Base 0-query fast-path, Pantheon Age I / Agora / PA prepare_for_root sampling,
    and finite-loss sequence_nll belief training."""
    meta = eng.game_metadata(GAME_ID)
    tl = meta["token_layout"]
    d_tok = tl["token_dim"]
    rel_key_col, rel_link_col = tl["relation_key_column"], tl["relation_link_column"]

    mode_specs = [
        ("sevenwondersduel_base", 0, False, False),
        ("sevenwondersduel_pantheon", 1, True, False),
        ("sevenwondersduel_agora", 2, False, True),
        ("sevenwondersduel_pa", 3, True, True),
    ]
    for variant, exp_mask, has_p, has_a in mode_specs:
        agg = {"total": 0, "chain": 0, "senate": 0, "pantheon": 0, "resource": 0, "guild": 0, "grand_temple": 0}
        for seed in (11, 23, 37):
            sess = eng.GameSession(variant, seed=seed, model_path="", use_filter=False)
            assert sess.get_state_dict()["expansion_mask"] == exp_mask
            rng = np.random.default_rng(seed + 500)
            for _ in range(190):
                if sess.is_terminal:
                    break
                toks = np.asarray(sess._encode(sess.current_player)["features"], dtype=np.float32).reshape(-1, d_tok)
                tt = np.round(toks[:, 3]).astype(np.int32)
                if not has_p:
                    assert not np.any(np.isin(tt, [4, 8])), f"{variant} leaked Pantheon tokens"
                if not has_a:
                    assert not np.any(np.isin(tt, [3, 9])), f"{variant} leaked Agora tokens"
                c = _count_relation_bias_edges(toks, rel_key_col, rel_link_col)
                for k, v in c.items():
                    agg[k] += v
                legal = sess.get_legal_actions()
                sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))
        assert agg["total"] > 200 and agg["chain"] > 0 and agg["resource"] > 0, f"{variant} missing core edges: {agg}"
        if has_p:
            assert agg["pantheon"] > 0, f"{variant} expected Pantheon RelationBias edges"
        else:
            assert agg["pantheon"] == 0 and agg["guild"] > 0, f"{variant} expected Base Guild RelationBias edges: {agg}"
        if has_a:
            assert agg["senate"] > 0, f"{variant} expected Senate RelationBias edges"
        else:
            assert agg["senate"] == 0

    # Verify sevenwondersduel_mix visits all 4 expansion masks with non-zero RelationBias in each
    mix_masks_edges: dict[int, int] = {}
    mix_seed_by_mask: dict[int, int] = {}
    for seed in range(1, 64):
        sess = eng.GameSession("sevenwondersduel_mix", seed=seed, model_path="", use_filter=False)
        em = int(sess.get_state_dict()["expansion_mask"])
        mix_seed_by_mask.setdefault(em, seed)
        if em not in mix_masks_edges:
            rng = np.random.default_rng(seed + 900)
            edges = 0
            for _ in range(40):
                if sess.is_terminal:
                    break
                toks = np.asarray(sess._encode(sess.current_player)["features"], dtype=np.float32).reshape(-1, d_tok)
                edges += _count_relation_bias_edges(toks, rel_key_col, rel_link_col)["total"]
                legal = sess.get_legal_actions()
                sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))
            mix_masks_edges[em] = edges
        if len(mix_masks_edges) == 4:
            break
    assert set(mix_masks_edges.keys()) == {0, 1, 2, 3}
    assert all(v > 0 for v in mix_masks_edges.values()), f"Expected RelationBias > 0 across all 4 mix modes: {mix_masks_edges}"

    # Export main policy/value ONNX, tilted V2 2240d belief ONNX, and a 32d trap belief ONNX (throws if queried!)
    cfg = json.loads((ROOT / f"games/{GAME_ID}/config/train.json").read_text())
    b_cfg = json.loads((ROOT / f"games/{GAME_ID}/config/belief.json").read_text())
    assert b_cfg["training"]["loss"] == "sequence_nll"
    seq_layout = meta["belief_sequence_layout"]

    torch.manual_seed(17)
    model = create_model_from_config(
        cfg["network"], input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=tl,
    ).eval()
    b_net = create_belief_model_from_config(
        b_cfg, input_dim=meta["belief_feature_dim"], output_dim=meta["belief_logit_count"], sequence_layout=seq_layout,
    ).eval()
    torch.nn.init.normal_(b_net.head[-1].weight, std=0.4)
    torch.nn.init.normal_(b_net.card_bias.weight, std=0.4)
    trap_cfg = {**b_cfg, "num_tokens": 32, "token_dim": 8}
    trap_net = create_belief_model_from_config(
        trap_cfg, input_dim=256, output_dim=meta["belief_logit_count"], sequence_layout=seq_layout,
    ).eval()

    main_onnx = tmp_path / "main_4m.onnx"
    belief_onnx = tmp_path / "belief_4m.onnx"
    trap_onnx = tmp_path / "trap_256d_belief.onnx"
    export_onnx(model, main_onnx, 0)
    export_belief_onnx(b_net, belief_onnx, meta["belief_feature_dim"])
    export_belief_onnx(trap_net, trap_onnx, 256)

    # Base 0-query fast-path: passing 32d trap_onnx must NEVER trigger an ONNX query in pure Base or Mix(mask=0)!
    ep_base = eng.run_selfplay_episode(
        "sevenwondersduel_base", seed=101, model_path=str(main_onnx), belief_model_path=str(trap_onnx),
        simulations=6, world_cap=3, temperature=1.0, max_game_plies=200,
    )
    assert ep_base["custom_stats"]["expansion_mask"] == 0.0
    assert len(ep_base["belief_samples"]) == 0

    ep_mix_base = eng.run_selfplay_episode(
        "sevenwondersduel_mix", seed=mix_seed_by_mask[0], model_path=str(main_onnx), belief_model_path=str(trap_onnx),
        simulations=6, world_cap=3, temperature=1.0, max_game_plies=200,
    )
    assert ep_mix_base["custom_stats"]["expansion_mask"] == 0.0
    assert len(ep_mix_base["belief_samples"]) > 0
    for bs in ep_mix_base["belief_samples"]:
        assert int(np.asarray(bs["hand_counts"], dtype=np.int32).sum()) == 0
        assert bs["alive_per_opp"] == [0]

    # Prove Pantheon-only Age I and Agora both actively invoke ONNX evaluation inside prepare_for_root (trap_onnx fails!)
    for active_var, active_seed, active_plies in (
        ("sevenwondersduel_pantheon", 303, 45),
        ("sevenwondersduel_agora", 400, 115),
    ):
        with pytest.raises(Exception):
            eng.run_selfplay_episode(
                active_var, seed=active_seed, model_path=str(main_onnx), belief_model_path=str(trap_onnx),
                simulations=6, world_cap=3, temperature=1.0, max_game_plies=active_plies,
            )

    active_buf = deque()
    saw_pantheon_age1_hidden = False
    saw_agora_consp_hidden = False
    saw_pa_hidden = False

    for variant, exp_m, seeds, max_plies in (
        ("sevenwondersduel_pantheon", 1.0, (303, 304), 55),
        ("sevenwondersduel_agora", 2.0, (400, 408), 160),
        ("sevenwondersduel_pa", 3.0, (505, 506), 160),
    ):
        for s in seeds:
            ep = eng.run_selfplay_episode(
                variant, seed=s, model_path=str(main_onnx), belief_model_path=str(belief_onnx),
                simulations=6, world_cap=3, temperature=1.0, max_game_plies=max_plies,
            )
            assert ep["custom_stats"]["expansion_mask"] == exp_m
            assert len(ep["samples"]) >= 25 and len(ep["belief_samples"]) > 0
            for bs in ep["belief_samples"]:
                feats = np.asarray(bs["features"], dtype=np.float32)
                rem = np.asarray(bs["remaining"], dtype=np.int32)
                hands = np.asarray(bs["hand_counts"], dtype=np.int32)
                assert feats.shape == (2240,) and rem.shape == (31,) and hands.shape == (7, 31)
                assert not hands[:6, 15:].any() and not hands[6, :15].any()
                p_hid = int(hands[:6].sum())
                c_hid = int(hands[6].sum())
                if variant == "sevenwondersduel_pantheon" and p_hid > 0:
                    assert c_hid == 0
                    saw_pantheon_age1_hidden = True
                elif variant == "sevenwondersduel_agora" and c_hid > 0:
                    assert p_hid == 0
                    saw_agora_consp_hidden = True
                elif variant == "sevenwondersduel_pa" and (p_hid + c_hid) > 0:
                    saw_pa_hidden = True
                if (p_hid + c_hid) > 0:
                    rows = eng.belief_sequence_training_rows(31, 7, rem[None, :], hands[None, :, :])
                    assert rows["target"].shape[0] == p_hid + c_hid
                    active_buf.append((feats, bs["hand_counts"], bs["remaining"], bs["alive_per_opp"]))

    assert saw_pantheon_age1_hidden, "Expected hidden Pantheon slot belief samples in Pantheon-only Age I"
    assert saw_agora_consp_hidden, "Expected hidden Conspiracy belief samples in Agora mode"
    assert saw_pa_hidden, "Expected hidden belief samples in PA mode"
    assert len(active_buf) >= 12

    # Verify sequence_nll belief training step produces finite loss and learns below uniform prior
    torch.manual_seed(29)
    train_net = create_belief_model_from_config(
        b_cfg, input_dim=meta["belief_feature_dim"], output_dim=meta["belief_logit_count"], sequence_layout=seq_layout,
    )
    opt = torch.optim.AdamW(train_net.parameters(), lr=2e-3)
    fit_buf = deque(list(active_buf)[:16])
    l0, u0 = _train_belief_step_sequence(
        train_net, opt, fit_buf, layout=seq_layout, batch_size=8, batches_per_step=1, grad_clip=1.0,
    )
    assert np.isfinite(l0) and np.isfinite(u0)
    assert l0 == pytest.approx(u0, abs=1e-4)
    l1, u1 = _train_belief_step_sequence(
        train_net, opt, fit_buf, layout=seq_layout, batch_size=8, batches_per_step=12, grad_clip=1.0,
    )
    assert np.isfinite(l1) and np.isfinite(u1)
    assert l1 < u1 - 0.05, f"Expected sequence_nll loss {l1:.4f} < uniform {u1:.4f} - 0.05"
