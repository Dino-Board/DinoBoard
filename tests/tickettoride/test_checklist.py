"""11-step acceptance checklist, RelationBias audit, Token Transformer + Muon + Autoregressive
Belief ONNX roundtrip, rule_v1 strength, and observation-session belief separation for
Ticket to Ride (USA Base, 2p, BGA turn-order-after-tickets)."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from conftest import assert_api_belief_matches_selfplay, get_test_model, load_game_config
from training.model import (
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
)
from training.optimizer import build_optimizer, parse_optimizer_config

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = "tickettoride"

PUBLIC_KEYS = [
    "current_player",
    "is_terminal",
    "winner",
    "phase",
    "first_player",
    "ply",
    "pending_route",
    "pending_ticket_count",
    "final_turns_left",
    "train_deck_size",
    "ticket_deck_size",
    "face_up_counts",
    "discard_counts",
    "route_owner",
]


def test_01_registry_metadata_and_configs() -> None:
    assert GAME_ID in eng.available_games()
    cfg_bundle = load_game_config(GAME_ID)
    assert cfg_bundle is not None

    meta = eng.game_metadata(GAME_ID)
    assert meta["num_players"] == 2
    assert meta["action_space"] == 158
    assert meta["feature_dim"] == 0
    assert meta["has_belief_extractor"] is True
    assert meta["belief_feature_dim"] == 4608
    assert meta["belief_logit_count"] == 30
    assert meta["belief_sequence_layout"]["classes"] == 30
    assert meta["belief_sequence_layout"]["segments"] == 1
    assert meta["score_breakdown_categories"] == 3

    tl = meta["token_layout"]
    assert tl["variable_tokens"] is True
    assert tl["token_positions"] is False
    assert tl["graph_sparse_mask"] is False
    assert tl["global_token_types"] == 0
    assert tl["token_dim"] == 64
    assert tl["num_token_types"] == 6
    assert tl["num_entity_ids"] == 169
    assert tl["num_pointer_heads"] == 10
    assert tl["num_anchor_ids"] == 100
    assert tl["relation_key_column"] == 60
    assert tl["relation_link_column"] == 61
    assert tl["relation_link_count"] == 3
    assert tl["relation_max_id"] == 45

    for name in ("train.json", "train_klent.json"):
        cfg = json.loads((ROOT / f"games/{GAME_ID}/config/{name}").read_text(encoding="utf-8"))
        opt = parse_optimizer_config(cfg["training"])
        assert opt["type"] == "muon"
        assert cfg["network"]["type"] == "token_transformer"
        assert cfg["network"]["anchor_embedding"] is False


def test_02_session_basic_and_action_descriptors() -> None:
    sess = eng.GameSession(GAME_ID, seed=42, model_path="", use_filter=False)
    st = sess.get_state_dict()
    for k in PUBLIC_KEYS:
        assert k in st
    legal = sess.get_legal_actions()
    assert len(legal) == 4  # 4 initial ticket keep masks (3, 5, 6, 7)
    for a in range(158):
        desc = sess.get_action_info(a)
        assert desc["action_id"] == a
        assert desc["type"] != "invalid"


def test_03_token_encoder_anchors_and_relation_bias() -> None:
    meta = eng.game_metadata(GAME_ID)
    tl = meta["token_layout"]
    d_tok = tl["token_dim"]
    n_heads = tl["num_pointer_heads"]
    n_anc = tl["num_anchor_ids"]
    anchor_action = tl["anchor_action"]
    assert len(anchor_action) == n_anc * n_heads

    action_to_anchor = {}
    for anc in range(n_anc):
        for h in range(n_heads):
            act = anchor_action[anc * n_heads + h]
            if act >= 0:
                assert act not in action_to_anchor, f"Duplicate binding for action {act}"
                action_to_anchor[act] = anc
    # All 158 actions must be bound 1-to-1 to semantic token anchors!
    assert len(action_to_anchor) == 158

    route_city_edges = 0
    route_color_edges = 0
    ticket_city_edges = 0
    token_counts = []
    prev_feat = None
    changed_count = 0

    for seed in (101, 202, 303):
        sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
        rng = random.Random(seed)
        for ply in range(140):
            if sess.is_terminal:
                break
            cur = sess.current_player
            legal = sess.get_legal_actions()
            assert legal
            feats = np.asarray(sess._encode(cur)["features"], dtype=np.float32)
            assert np.all(np.isfinite(feats))
            assert feats.size % d_tok == 0
            assert not np.all(feats == 0.0)
            if prev_feat is not None and (feats.shape != prev_feat.shape or not np.array_equal(feats, prev_feat)):
                changed_count += 1
            prev_feat = feats

            n_tok = feats.size // d_tok
            token_counts.append(n_tok)
            toks = feats.reshape(n_tok, d_tok)

            anchors = set(int(round(a)) for a in toks[:, 2])
            for a in legal:
                anc = action_to_anchor[a]
                assert (anc + 1) in anchors, f"Missing anchor {anc + 1} for legal action {a}"

            if ply < 5:
                rel_keys = np.round(toks[:, 60]).astype(np.int32)
                rel_links = np.round(toks[:, 61:64]).astype(np.int32)
                tok_types = np.round(toks[:, 3]).astype(np.int32)
                for i in range(n_tok):
                    tt = tok_types[i]
                    for l in rel_links[i]:
                        if l <= 0:
                            continue
                        matches = int(np.sum(rel_keys == l))
                        if matches > 0:
                            if tt == 5 and 1 <= l <= 36:
                                route_city_edges += matches
                            elif tt == 5 and 37 <= l <= 45:
                                route_color_edges += matches
                            elif tt == 3 and 1 <= l <= 36:
                                ticket_city_edges += matches
                    # Gray routes must never link RelationBias to kColorWild (45)!
                    if tt == 5:
                        r_idx = int(round(toks[i, 1])) - 46
                        r_col = ROUTES[r_idx][4]
                        if r_col == 9:
                            assert rel_links[i, 2] == 0, f"Gray route {r_idx} linked to {rel_links[i, 2]}"
                        else:
                            assert rel_links[i, 2] == 37 + r_col

            sess.apply_action(rng.choice(legal))

    assert changed_count > 100
    assert min(token_counts) >= 138
    assert max(token_counts) <= 165
    assert route_city_edges > 0
    assert route_color_edges > 0
    assert ticket_city_edges > 0
    print(
        f"\n[RelationBias audit] tokens=[{min(token_counts)}, {max(token_counts)}], "
        f"route_city={route_city_edges}, route_color={route_color_edges}, ticket_city={ticket_city_edges}"
    )


def test_03b_p1_unrealized_vp_blocking_and_belief_features() -> None:
    """Verify stand-pat & projected VP margins, KeepMask 1..7 subset scores, my/opp longest-path
    deltas, symmetric double-track path/blocking features, and 96x48=4608-dim token belief channels."""
    seen_stand_pat = False
    seen_union_trains = False
    seen_keep_mask_scores = False
    seen_my_longest_delta = False
    seen_opp_longest_delta = False
    seen_block_score = False
    seen_opp_player_sym = False
    active_belief = np.zeros(4608, dtype=bool)

    for seed in range(501, 509):
        sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
        while not sess.is_terminal:
            cur = sess.current_player
            toks = np.asarray(sess._encode(cur)["features"], dtype=np.float32).reshape(-1, 64)
            g = toks[toks[:, 3] == 0][0, 4:60]
            if abs(g[25]) > 0.0 and abs(g[30]) > 0.0:
                seen_stand_pat = True
            if g[31] > 0.0:
                seen_union_trains = True
            if np.any(np.abs(g[33:40]) > 0.0):
                seen_keep_mask_scores = True

            players = toks[toks[:, 3] == 1][:, 4:60]
            if np.any(players[1, 13:18] > 0.0):
                seen_opp_player_sym = True

            routes = toks[toks[:, 3] == 5][:, 4:60]
            if np.any(routes[:, 35] > 0.0):
                seen_my_longest_delta = True
            if np.any(routes[:, 11] > 0.0):
                seen_opp_longest_delta = True
            if np.any(routes[:, 37] > 0.0):
                seen_block_score = True
            # Verify all open colored double-track pairs have symmetric path & blocking features!
            for r_id, _, _, _, _, twin_id, _ in ROUTES:
                if twin_id > r_id and routes[r_id, 14] > 0.5 and routes[twin_id, 14] > 0.5:
                    assert abs(routes[r_id, 23] - routes[twin_id, 23]) < 1e-6
                    assert abs(routes[r_id, 24] - routes[twin_id, 24]) < 1e-6
                    assert abs(routes[r_id, 25] - routes[twin_id, 25]) < 1e-6
                    assert abs(routes[r_id, 37] - routes[twin_id, 37]) < 1e-6

            bf = np.asarray(sess.belief_features(cur), dtype=np.float32)
            assert bf.shape == (4608,) and np.all(np.isfinite(bf))
            active_belief |= (bf != 0.0)
            sess.apply_action(sess.get_heuristic_action("rule_v1", 0.1)["action"])

    assert seen_stand_pat, "stand-pat / projected VP margins never active"
    assert seen_union_trains, "combined union held trains never active"
    assert seen_keep_mask_scores, "KeepMask 1..7 subset scores never active"
    assert seen_opp_player_sym, "symmetric opponent Player token ticket/wild slots never active"
    assert seen_my_longest_delta, "my exact longest-path delta never active"
    assert seen_opp_longest_delta, "opp exact longest-path denial delta never active"
    assert seen_block_score, "opponent blocking detour value never active"
    tok_act = active_belief.reshape(96, 48)
    assert int(tok_act[:30].sum()) >= 900, f"ticket tokens too sparse: {int(tok_act[:30].sum())}"
    assert int(tok_act[30].sum()) >= 30, f"global token too sparse: {int(tok_act[30].sum())}"
    assert int(tok_act[31:40].sum()) >= 150, f"color tokens too sparse: {int(tok_act[31:40].sum())}"
    assert int(tok_act[40:76].sum()) >= 450, f"city tokens too sparse: {int(tok_act[40:76].sum())}"
    assert int(tok_act[76:80].sum()) >= 50, f"milestone tokens too sparse: {int(tok_act[76:80].sum())}"
    assert int(tok_act[80:96].sum()) >= 200, (
        f"recent opponent event tokens inactive: {int(tok_act[80:96].sum())}/768"
    )
    assert int(active_belief.sum()) >= 1800, f"too few active belief dims: {int(active_belief.sum())}/4608"
    print(f"\n[TTR Belief audit] active belief dims: {int(active_belief.sum())}/4608")


def test_04_rule_v1_beats_random_and_scores_healthily() -> None:
    wins_rule = 0
    total = 20
    rule_vps = []
    for i in range(total):
        seed = 8000 + i
        rule_seat = i % 2
        names = ["rule_v1", "random"] if rule_seat == 0 else ["random", "rule_v1"]
        res = eng.run_heuristic_vs_heuristic(GAME_ID, seed, 360, names, [0.0, 0.0])
        if res["winner"] == rule_seat:
            wins_rule += 1
        rule_vps.append(res["final_scores"][rule_seat])

    # Also run 6 rule_v1 vs rule_v1 games to inspect typical VP distribution
    mirror_vps = []
    for i in range(6):
        res = eng.run_heuristic_vs_heuristic(
            GAME_ID, 9000 + i, 360, ["rule_v1", "rule_v1"], [0.0, 0.0]
        )
        mirror_vps.extend(res["final_scores"])

    print(
        f"\n[Heuristic audit] rule_v1 vs random: {wins_rule}/{total} ({100.0 * wins_rule / total:.1f}%), "
        f"rule_v1 mean VP vs random={np.mean(rule_vps):.1f}, mirror mean VP={np.mean(mirror_vps):.1f}"
    )
    assert wins_rule >= 18, f"Expected rule_v1 to crush random, got {wins_rule}/{total}"
    assert np.mean(mirror_vps) >= 60.0


def test_05_pv_and_belief_onnx_muon_and_selfplay(tmp_path: Path) -> None:
    meta = eng.game_metadata(GAME_ID)
    cfg = json.loads((ROOT / f"games/{GAME_ID}/config/train.json").read_text(encoding="utf-8"))
    bcfg = json.loads((ROOT / f"games/{GAME_ID}/config/belief.json").read_text(encoding="utf-8"))

    pv = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    )
    opt_cfg = parse_optimizer_config(cfg["training"])
    opt = build_optimizer(
        pv, {}, cfg["training"]["learning_rate"], cfg["training"]["weight_decay"], None, opt_cfg
    )

    sess = eng.GameSession(GAME_ID, seed=42, model_path="", use_filter=False)
    f0 = np.asarray(sess._encode(sess.current_player)["features"], dtype=np.float32)
    x = torch.from_numpy(f0.reshape(1, -1))
    out = pv(x)
    policy_logits, value = out[0], out[1]
    assert policy_logits.shape == (1, 158)
    assert value.shape == (1, 2)
    assert torch.isfinite(policy_logits).all()
    assert torch.isfinite(value).all()

    loss = policy_logits.pow(2).mean() + value.pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    pv_onnx = tmp_path / "ttr_pv.onnx"
    export_onnx(pv.eval(), pv_onnx, 0)
    assert pv_onnx.exists()

    bm = create_belief_model_from_config(
        bcfg,
        input_dim=meta["belief_feature_dim"],
        output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    ).eval()
    belief_onnx = tmp_path / "ttr_belief.onnx"
    export_belief_onnx(bm, belief_onnx, meta["belief_feature_dim"])
    assert belief_onnx.exists()

    ep = eng.run_selfplay_episode(
        GAME_ID,
        seed=101,
        model_path=str(pv_onnx),
        simulations=8,
        world_cap=4,
        c_puct=1.5,
        temperature=1.0,
        max_game_plies=360,
        belief_model_path=str(belief_onnx),
    )
    assert len(ep["samples"]) >= 30
    assert len(ep.get("belief_samples", [])) >= 20
    assert ep["winner"] in (-1, 0, 1)
    assert len(ep["final_scores"]) == 2
    assert len(ep["final_score_breakdown"]) == 6  # 2 players * 3 categories

    # Zero-sum z_values and valid sparse MCTS visit targets
    for s in ep["samples"]:
        assert abs(sum(s["z_values"])) < 1e-5
        aids = s["policy_action_ids"]
        visits = s["policy_action_visits"]
        assert len(aids) == len(visits) and len(aids) > 0
        assert all(0 <= a < 158 for a in aids)
        assert sum(visits) > 0

    # Verify autoregressive belief sequence training rows build cleanly from GT belief_samples
    bs_list = [b for b in ep["belief_samples"] if sum(b["alive_per_opp"]) > 0]
    assert len(bs_list) > 0
    pools = np.asarray([b["remaining"] for b in bs_list], dtype=np.int32)
    hands = np.asarray([b["hand_counts"] for b in bs_list], dtype=np.int32)
    rows = eng.belief_sequence_training_rows(
        meta["belief_sequence_layout"]["classes"],
        meta["belief_sequence_layout"]["segments"],
        pools,
        hands,
    )
    assert len(rows["target"]) >= len(bs_list)

    print(
        f"\n[Selfplay PV + AR-Belief ONNX] samples={len(ep['samples'])}, "
        f"belief_samples={len(ep['belief_samples'])}, ar_rows={len(rows['target'])}, "
        f"scores={ep['final_scores']}, breakdown={ep['final_score_breakdown']}"
    )


def test_06_belief_tracker_and_api_observation_equivalence() -> None:
    # C++ belief tracker self-test across multiple plies
    for plies in (1, 2, 10, 40, 80):
        res = eng.test_belief_tracker(GAME_ID, seed=42, plies=plies, randomize_trials=10)
        assert all(h == res["original_hash"] for h in res["trial_hashes"])

    # Observation-only session equivalence for both seats!
    for persp in (0, 1):
        assert_api_belief_matches_selfplay(
            GAME_ID,
            public_keys=PUBLIC_KEYS,
            perspective=persp,
            seed_gt=42 + persp * 17,
            seed_ai=9999 + persp * 17,
        )


def test_07_card_and_ticket_conservation_invariants() -> None:
    """Verify strict 110 train card + 30 ticket + 45 plastic train conservation at every ply."""
    for seed in range(1, 21):
        sess = eng.GameSession(GAME_ID, seed=seed, model_path="", use_filter=False)
        rng = random.Random(seed)
        while not sess.is_terminal:
            st = sess.get_state_dict()
            fu = st["face_up_counts"]
            dc = st["discard_counts"]
            h0 = st["players"][0]["hand_counts"]
            h1 = st["players"][1]["hand_counts"]
            assert sum(fu) <= 5
            for c, tot in enumerate([12, 12, 12, 12, 12, 12, 12, 12, 14]):
                assert fu[c] + dc[c] + h0[c] + h1[c] <= tot
            total_train = sum(fu) + sum(dc) + sum(h0) + sum(h1) + st["train_deck_size"]
            assert total_train == 110

            t0 = st["players"][0]["tickets"]
            t1 = st["players"][1]["tickets"]
            o0 = st["players"][0]["offered_tickets"]
            o1 = st["players"][1]["offered_tickets"]
            all_seen_t = list(t0) + list(t1) + list(o0) + list(o1)
            assert len(all_seen_t) == len(set(all_seen_t)), "Duplicate ticket id!"
            assert len(all_seen_t) + st["ticket_deck_size"] == 30

            # Plastic trains conservation per player
            for p in range(2):
                used_trains = sum(
                    ROUTES[r][3] for r, ow in enumerate(st["route_owner"]) if ow == p
                )
                assert used_trains + st["players"][p]["trains_left"] == 45

            sess.apply_action(rng.choice(sess.get_legal_actions()))


def test_08_fifo_buried_tickets_and_blind_hand_card_counting() -> None:
    """P0 regressions:
      1. Rejected destination tickets pushed to the bottom of ticket_deck are tracked in
         `buried_above[me][t]` and excluded from opponent's sampled tickets until popped.
      2. Card-counted `Route[:, 39]` (`exp_opp_col / length`) detects blind-hoarded opponent
         cards (> 0) even when opponent has taken 0 face-up cards.
    """
    sess = eng.GameSession(GAME_ID, seed=777, model_path="", use_filter=False)
    st0 = sess.get_state_dict()
    off0 = list(st0["players"][0]["offered_tickets"])
    assert len(off0) == 3
    rejected_t0 = off0[2]

    # Seat 0 keeps slots 0 & 1 (mask=3 -> action 152), rejecting slot 2; seat 1 keeps all 3 (mask=7 -> 156).
    sess.apply_action(152)
    sess.apply_action(156)
    st_after = sess.get_state_dict()
    assert st_after["players"][0]["buried_above"][rejected_t0] == 24
    assert rejected_t0 not in st_after["players"][0]["tickets"]

    # Belief features for seat 0 must mark `rejected_t0` unavailable (slot 8) & buried (slot 10) in 96x48 tokens.
    bf0 = np.asarray(sess.belief_features(0), dtype=np.float32)
    t_block = bf0[: 30 * 48].reshape(30, 48)
    assert t_block[rejected_t0, 8] == 1.0, "Buried rejected ticket was not marked unavailable for opp!"
    assert t_block[rejected_t0, 10] == 1.0, "Buried rejected ticket was not marked buried for opp!"

    # Blind-draw hoarding: have current player draw 2 blind cards -> opponent sees 6 blind cards, 0 face-up.
    fp = sess.current_player
    sess.apply_action(9)  # blind draw 1
    sess.apply_action(9)  # blind draw 2
    obs = 1 - fp
    toks = np.asarray(sess._encode(obs)["features"], dtype=np.float32).reshape(-1, 64)
    routes = toks[toks[:, 3] == 5][:, 4:60]
    assert np.all(routes[:, 39] > 0.0), "Blind-drawn opponent hand still produced 0.0 color threat!"


# Reuse parsed ROUTES for test_03/test_03b/test_07
from tests.tickettoride.test_differential_oracle import ROUTES  # noqa: E402
