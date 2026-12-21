#!/usr/bin/env python3
"""Phase 4A unit tests for 96-dim FP16-aligned WingspanEncoder + RelationBias + TokenTransformerNet."""

from __future__ import annotations

import json
import random
from pathlib import Path

import dinoboard_engine as eng
import numpy as np
import onnxruntime as ort
import pytest
import torch

from training.model import (
    convert_onnx_fp16,
    create_model_from_config,
    export_onnx,
    padded_token_count,
)

TOKEN_DIM = 96
REL_KEY_COL = 90
REL_LINK_COL = 91
REL_LINK_COUNT = 5
REL_MAX_ID = 64

TOK_GLOBAL = 0
TOK_PLAYER = 1
TOK_ROUND_GOAL = 2
TOK_HABITAT_ROW = 3
TOK_FOOD_SUPPLY = 4
TOK_FEEDER_FACE = 5
TOK_TRAY_DISPLAY = 6
TOK_HAND_BIRD = 7
TOK_BONUS_CARD = 8
TOK_BOARD_BIRD = 9
TOK_OPP_KNOWN_HAND_BIRD = 10


def _as_tokens(feat_vec: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(feat_vec, dtype=np.float32)
    assert arr.ndim == 1 and arr.size > 0 and arr.size % TOKEN_DIM == 0
    return arr.reshape(-1, TOKEN_DIM)


def _pad_batch(token_arrays: list[np.ndarray]) -> np.ndarray:
    max_n = max(t.shape[0] for t in token_arrays)
    n_pad = padded_token_count(max_n)
    out = np.zeros((len(token_arrays), n_pad, TOKEN_DIM), dtype=np.float32)
    for i, t in enumerate(token_arrays):
        out[i, : t.shape[0], :] = t
    return out.reshape(len(token_arrays), n_pad * TOKEN_DIM)


def test_metadata_and_token_layout_contract():
    for gid in ("wingspan", "wingspan_full180"):
        meta = eng.game_metadata(gid)
        assert meta["feature_dim"] == 0
        assert meta["action_space"] == 283
        assert meta["num_players"] == 2
        tl = meta["token_layout"]
        assert tl is not None
        assert tl["variable_tokens"] is True
        assert tl["token_positions"] is False
        assert tl["token_dim"] == TOKEN_DIM and TOKEN_DIM % 8 == 0
        assert tl["graph_sparse_mask"] is False
        assert tl["num_token_types"] == 11
        assert tl["num_entity_ids"] == 234
        assert tl["num_pointer_heads"] == 2
        assert tl["num_anchor_ids"] == 238
        assert tl["relation_key_column"] == REL_KEY_COL
        assert tl["relation_link_column"] == REL_LINK_COL
        assert tl["relation_link_count"] == REL_LINK_COUNT
        assert tl["relation_max_id"] == REL_MAX_ID


def test_200_random_games_token_bounds_anchors_and_legal_logit_sensitivity():
    meta = eng.game_metadata("wingspan")
    tl = meta["token_layout"]
    num_heads = tl["num_pointer_heads"]
    anchor_action = tl["anchor_action"]
    action_to_anchor_1based: dict[int, int] = {}
    for idx, act in enumerate(anchor_action):
        if act >= 0:
            assert act not in action_to_anchor_1based, f"duplicate anchor binding for action {act}"
            action_to_anchor_1based[act] = 1 + (idx // num_heads)

    max_tokens_seen = 0
    min_tokens_seen = 999
    sampled_states: list[tuple[np.ndarray, list[int]]] = []
    seen_action_buckets: set[str] = set()

    def bucket_of(a: int) -> str:
        if a < 180:
            return "bird"
        if a < 183:
            return "tray"
        if a < 198:
            return "slot"
        if a < 201:
            return "hab"
        if a < 204:
            return "hab_trade"
        if a < 211:
            return "feeder_die"
        if a < 216:
            return "gain_food"
        if a < 221:
            return "pay_food"
        if a < 247:
            return "bonus"
        if a < 279:
            return "setup_mask"
        return f"global_{a}"

    for g_idx in range(200):
        gid = "wingspan" if g_idx < 100 else "wingspan_full180"
        seed = 10_000 + g_idx
        sess = eng.GameSession(gid, seed=seed)
        rng = random.Random(seed * 31 + 7)
        ply = 0
        while not sess.is_terminal:
            cur = sess.current_player
            legal = sess.get_legal_actions()
            assert legal
            if ply < 8 or ply % 12 == 0 or any(bucket_of(a) not in seen_action_buckets for a in legal):
                enc = sess._encode(cur)
                tok = _as_tokens(enc["features"])
                n_tok = tok.shape[0]
                max_tokens_seen = max(max_tokens_seen, n_tok)
                min_tokens_seen = min(min_tokens_seen, n_tok)
                assert 24 <= n_tok <= 128, f"token count {n_tok} out of [24, 120]"
                assert np.all(np.isfinite(tok)), "non-finite feature detected"
                assert np.all(tok[:, 0] == 1.0)
                assert np.all((tok[:, 4:REL_KEY_COL] >= -2.5) & (tok[:, 4:REL_KEY_COL] <= 3.0))
                anchors = tok[:, 2].astype(np.int64)
                nz_anchors = anchors[anchors > 0]
                assert nz_anchors.size == np.unique(nz_anchors).size, "duplicate non-zero anchor_id in state!"
                present_anchors = set(nz_anchors.tolist())
                for a in legal:
                    if a in action_to_anchor_1based:
                        req_a = action_to_anchor_1based[a]
                        assert req_a in present_anchors, f"legal action {a} missing anchor {req_a} at ply={ply}"
                    bname = bucket_of(a)
                    if bname not in seen_action_buckets and len(sampled_states) < 28:
                        seen_action_buckets.add(bname)
                        sampled_states.append((tok.copy(), list(legal)))
            sess.apply_action(rng.choice(legal))
            ply += 1

    assert max_tokens_seen <= 128, f"max_tokens_seen={max_tokens_seen} > 120"
    assert min_tokens_seen >= 24

    # Verify every legal action in sampled states has a finite, trainable, input-sensitive logit.
    torch.manual_seed(123)
    net = create_model_from_config(
        {"type": "token_transformer", "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128, "attention": "fused"},
        input_dim=0,
        policy_dim=283,
        num_players=2,
        token_layout=tl,
    ).eval()
    for tok, legal in sampled_states:
        x_np = _pad_batch([tok])
        x = torch.tensor(x_np, dtype=torch.float32, requires_grad=True)
        logits, val = net(x)
        assert torch.all(torch.isfinite(logits)) and torch.all(torch.isfinite(val))
        for a in legal:
            if x.grad is not None:
                x.grad.zero_()
            net.zero_grad()
            logits[0, a].backward(retain_graph=True)
            assert x.grad is not None and float(x.grad.abs().sum()) > 1e-8, f"legal action {a} logit is input-insensitive!"


def _collect_midgame_tokens(num_states: int = 8) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for s in range(num_states):
        sess = eng.GameSession("wingspan", seed=500 + s)
        rng = random.Random(900 + s)
        for _ in range(75 + s * 6):
            if sess.is_terminal:
                break
            sess.apply_action(rng.choice(sess.get_legal_actions()))
        out.append(_as_tokens(sess._encode(sess.current_player)["features"]))
    return out


def test_token_transformer_192d_6l_forward_backward_and_onnx_fp16_parity(tmp_path: Path):
    meta = eng.game_metadata("wingspan")
    tl = meta["token_layout"]
    torch.manual_seed(2026)
    net = create_model_from_config(
        {
            "type": "token_transformer",
            "d_model": 192,
            "num_layers": 6,
            "num_heads": 6,
            "ffn_dim": 384,
            "attention": "fused",
        },
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=tl,
    )
    with torch.no_grad():
        net.relation_bias.normal_(0.0, 0.25)

    toks = _collect_midgame_tokens(6)
    batch_np = _pad_batch(toks)
    x = torch.from_numpy(batch_np)

    net.train()
    policy, value = net(x)
    assert policy.shape == (6, 283) and value.shape == (6, 2)
    loss = policy.square().mean() + value.square().mean()
    loss.backward()
    for pname in ("type_weight", "pointer_head.weight", "global_policy.weight"):
        grad = dict(net.named_parameters())[pname].grad
        assert grad is not None and torch.all(torch.isfinite(grad)) and float(grad.abs().sum()) > 0.0
    assert net.relation_bias.grad is not None and float(net.relation_bias.grad.abs().sum()) > 0.0

    net.eval()
    fp32_path = Path(export_onnx(net, tmp_path / "wingspan_pv.onnx", 0))
    fp16_path = Path(convert_onnx_fp16(fp32_path, tmp_path / "wingspan_pv_fp16.onnx"))

    with torch.no_grad():
        tp, tv = net(x)
    tp_np, tv_np = tp.numpy(), tv.numpy()

    p32, v32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"]).run(
        None, {"features": batch_np}
    )
    assert np.allclose(p32, tp_np, atol=1e-4)
    assert np.allclose(v32, tv_np, atol=1e-4)

    p16, v16 = ort.InferenceSession(str(fp16_path), providers=["CPUExecutionProvider"]).run(
        None, {"features": batch_np}
    )
    assert np.allclose(p16, tp_np, atol=3e-2)
    assert np.allclose(v16, tv_np, atol=3e-2)


def test_relation_bias_adjacency_channels_and_zero_cross_seat_leaks():
    toks = _collect_midgame_tokens(12)
    chan_edges = {"hab": 0, "food": 0, "bonus": 0, "goal": 0}
    eye = np.eye(REL_MAX_ID + 1, dtype=np.float32)
    eye[0, 0] = 0.0

    for tok in toks:
        keys_id = tok[:, REL_KEY_COL].astype(np.int64)
        links_id = tok[:, REL_LINK_COL : REL_LINK_COL + REL_LINK_COUNT].astype(np.int64)
        assert np.all((keys_id >= 0) & (keys_id <= REL_MAX_ID))
        assert np.all((links_id >= 0) & (links_id <= REL_MAX_ID))

        key_oh = eye[keys_id]
        links_oh = sum(eye[links_id[:, k]] for k in range(REL_LINK_COUNT))
        dir_adj = links_oh @ key_oh.T
        sym_adj = dir_adj + dir_adj.T

        # Count channel-specific directed links @ key^T edges
        for cid in range(1, 7):
            chan_edges["hab"] += int(((links_oh[:, cid : cid + 1]) @ (key_oh[:, cid : cid + 1].T) > 0).sum())
        for cid in range(7, 12):
            chan_edges["food"] += int(((links_oh[:, cid : cid + 1]) @ (key_oh[:, cid : cid + 1].T) > 0).sum())
        for cid in range(17, 43):
            chan_edges["bonus"] += int(((links_oh[:, cid : cid + 1]) @ (key_oh[:, cid : cid + 1].T) > 0).sum())
        for cid in range(43, 47):
            chan_edges["goal"] += int(((links_oh[:, cid : cid + 1]) @ (key_oh[:, cid : cid + 1].T) > 0).sum())

        # Strictly 0 edges between me-habitat tokens and opp-habitat tokens!
        ttype = tok[:, 3].astype(np.int64)
        me_hab_toks = ((ttype == TOK_HABITAT_ROW) & (tok[:, 4] > 0)) | ((ttype == TOK_BOARD_BIRD) & (tok[:, 44] > 0))
        opp_hab_toks = ((ttype == TOK_HABITAT_ROW) & (tok[:, 4] < 0)) | ((ttype == TOK_BOARD_BIRD) & (tok[:, 44] < 0))
        if np.any(me_hab_toks) and np.any(opp_hab_toks):
            cross = sym_adj[np.ix_(me_hab_toks, opp_hab_toks)]
            assert int((cross > 0).sum()) == 0, f"cross-seat habitat leak detected: {cross}"

    for cname, cnt in chan_edges.items():
        assert cnt > 0, f"RelationBias channel {cname!r} had 0 edges across 12 midgame states!"


def test_zero_hidden_information_leakage_and_potential_vp_monotonicity():
    # 1) Zero hidden-info leakage across setup and mid-game
    for steps in (0, 2, 65):
        sess = eng.GameSession("wingspan", seed=777)
        rng = random.Random(888)
        for _ in range(steps):
            if sess.is_terminal:
                break
            sess.apply_action(rng.choice(sess.get_legal_actions()))
        me = 0
        opp = 1
        base_f = np.asarray(sess._encode(me)["features"], dtype=np.float32)

        # Mutate opponent's hidden hand bitmap (preserving public hand_count), hidden bonus cards, setup deals, and decks
        opp_hand_birds = [b for b in range(180) if sess._read_field("hand_has_bird", [opp, b]) == 1]
        me_hand_set = {b for b in range(180) if sess._read_field("hand_has_bird", [me, b]) == 1}
        if opp_hand_birds:
            old_b = opp_hand_birds[0]
            new_b = next(b for b in range(179, -1, -1) if b not in me_hand_set and b not in opp_hand_birds)
            sess._force_write_field("hand_has_bird", [opp, old_b], 0)
            sess._force_write_field("hand_has_bird", [opp, new_b], 1)
        opp_bonuses = [bn for bn in range(26) if sess._read_field("bonus_has_card", [opp, bn]) == 1]
        me_bonus_set = {bn for bn in range(26) if sess._read_field("bonus_has_card", [me, bn]) == 1}
        if opp_bonuses:
            old_bn = opp_bonuses[0]
            new_bn = next(bn for bn in range(25, -1, -1) if bn not in me_bonus_set and bn not in opp_bonuses)
            sess._force_write_field("bonus_has_card", [opp, old_bn], 0)
            sess._force_write_field("bonus_has_card", [opp, new_bn], 1)
        sess._force_write_field("setup_dealt_birds", [opp, 0], 170)
        sess._force_write_field("setup_dealt_bonuses", [opp, 0], 24)
        sess._force_write_field("bird_deck", [0], 123)
        sess._force_write_field("bonus_deck", [0], 19)

        mut_f = np.asarray(sess._encode(me)["features"], dtype=np.float32)
        assert np.array_equal(base_f, mut_f), f"Hidden info leakage at steps={steps}!"

    # 2) Unrealized potential VP monotonicity when adding a qualifying bonus + goal bird to me's board
    # Bonus #15 ("Omnivore Specialist", per_bird_vp=2, matches Bird #3); Goal #4 ("birds_in_forest").
    bn_id = 15
    match_bird = 3

    sess = eng.GameSession("wingspan", seed=314)
    rng = random.Random(314)
    while sess.get_state_dict()["phase"] == 0:
        sess.apply_action(rng.choice(sess.get_legal_actions()))

    for bn in range(26):
        sess._force_write_field("bonus_has_card", [0, bn], 1 if bn == bn_id else 0)
    sess._force_write_field("bonus_count", [0], 1)
    sess._force_write_field("round_goals", [0], 4)
    sess._force_write_field("hab_count", [0, 0], 0)
    sess._force_write_field("hab_count", [1, 0], 0)

    def get_me_player_feats() -> np.ndarray:
        tok = _as_tokens(sess._encode(0)["features"])
        p_toks = tok[tok[:, 3].astype(np.int64) == TOK_PLAYER]
        assert p_toks.shape[0] == 2 and p_toks[0, 4] > 0
        return p_toks[0, 4:]

    f_before = get_me_player_feats()
    sess._force_write_field("hab_count", [0, 0], 1)
    sess._force_write_field("slot_bird", [0, 0, 0], match_bird)
    sess._force_write_field("slot_eggs", [0, 0, 0], 2)
    f_after = get_me_player_feats()

    # f[40]=unrealized_goals_vp, f[42]=unrealized_bonus_vp, f[55]=total_projected_vp, f[57]=projected_margin
    assert f_after[42] > f_before[42], f"unrealized_bonus_vp did not increase: {f_before[42]} -> {f_after[42]}"
    assert f_after[40] > f_before[40], f"unrealized_goals_vp did not increase: {f_before[40]} -> {f_after[40]}"
    assert f_after[55] > f_before[55], f"total_projected_vp did not increase: {f_before[55]} -> {f_after[55]}"
    assert f_after[57] > f_before[57], f"projected_margin did not increase: {f_before[57]} -> {f_after[57]}"


def test_96d_tactical_upgrades_opp_known_hand_setup_pending_reroll_predator_and_egg_deltas():
    # 1) Setup Step-3 pending_commits reflection on kTokHandBird & kTokFoodSupply
    sess = eng.GameSession("wingspan", seed=404)
    # Player 0 picks bird keep mask keeping slots 0 and 2 (mask = 0b00101 = 5 -> action 247 + 5 = 252)
    assert 252 in sess.get_legal_actions()
    sess.apply_action(252)
    tok_setup = _as_tokens(sess._encode(0)["features"])
    hb = tok_setup[tok_setup[:, 3].astype(np.int64) == TOK_HAND_BIRD]
    assert hb.shape[0] == 5
    # Kept slots {0, 2} have f[46] (col 50) == 1.0 & f[63] (col 67) == 0.0; discarded slots {1, 3, 4} vice versa
    for slot_i in range(5):
        row = hb[hb[:, 45 + slot_i] == 1.0]
        assert row.shape[0] == 1
        want_kept = 1.0 if slot_i in (0, 2) else 0.0
        assert row[0, 50] == pytest.approx(want_kept)
        assert row[0, 67] == pytest.approx(1.0 - want_kept)

    # Finish setup cleanly
    rng = random.Random(404)
    while sess.get_state_dict()["phase"] == 0:
        sess.apply_action(rng.choice(sess.get_legal_actions()))

    # 2) Feeder reroll unlock flag & feeder_count == 5 -> 0.0 dice-hunt prob
    sess._force_write_field("feeder_count", [], 5)
    for i in range(5):
        sess._force_write_field("feeder_dice", [i], i % 3)
    tok5 = _as_tokens(sess._encode(0)["features"])
    g5 = tok5[tok5[:, 3].astype(np.int64) == TOK_GLOBAL][0]
    assert g5[88] == pytest.approx(0.0), "feeder_count == 5 must have 0.0 roll_hit_prob!"

    sess._force_write_field("feeder_count", [], 3)
    sess._force_write_field("feeder_dice", [0], 0)
    sess._force_write_field("feeder_dice", [1], 1)
    sess._force_write_field("feeder_dice", [2], 1)
    tok3 = _as_tokens(sess._encode(0)["features"])
    g3 = tok3[tok3[:, 3].astype(np.int64) == TOK_GLOBAL][0]
    assert g3[88] == pytest.approx(1.0 - (5.0 / 6.0) ** 2, abs=1e-4)
    ff = tok3[tok3[:, 3].astype(np.int64) == TOK_FEEDER_FACE]
    # Face 0 (cnt=1, leaves [1, 1]) unlocks reroll -> f[17] (col 21) == 1.0; Face 1 (leaves [0, 1]) -> 0.0
    assert ff[0, 21] == pytest.approx(1.0)
    assert ff[1, 21] == pytest.approx(0.0)

    # 3) In-flight pending_bird during PayFood/PayEggs
    sess2 = eng.GameSession("wingspan", seed=515)
    rng2 = random.Random(515)
    found_inflight = False
    for _ in range(400):
        if sess2.is_terminal:
            break
        ph = sess2.get_state_dict()["phase"]
        to = sess2._read_field("turn_owner", [])
        pb = sess2._read_field("pending_bird", [])
        if ph in (2, 3, 4) and pb >= 0 and sess2._read_field("hand_has_bird", [to, pb]) == 0:
            tk = _as_tokens(sess2._encode(to)["features"])
            hb2 = tk[(tk[:, 3].astype(np.int64) == TOK_HAND_BIRD) & (tk[:, 1].astype(np.int64) == 1 + pb)]
            assert hb2.shape[0] == 1
            assert hb2[0, 2] == 0.0 and hb2[0, 68] == pytest.approx(1.0)
            found_inflight = True
            break
        legal = sess2.get_legal_actions()
        bird_acts = [a for a in legal if a < 180]
        sess2.apply_action(bird_acts[0] if (ph == 1 and bird_acts) else rng2.choice(legal))
    assert found_inflight, "Did not encounter an in-flight pending_bird state"

    # 4) Marginal lay_1_egg vs pay_1_egg deltas on OwnBoardBird (Breeding Manager 4+ eggs & Cavity goal)
    # Find kBonusBirdsWith4PlusEggs ("Breeding Manager" = bonus #2) + Barn Owl (#18, Cavity, egg_limit=4)
    for bn in range(26):
        sess._force_write_field("bonus_has_card", [0, bn], 1 if bn == 4 else 0)
    sess._force_write_field("bonus_count", [0], 1)
    sess._force_write_field("hab_count", [0, 0], 1)
    sess._force_write_field("slot_bird", [0, 0, 0], 18)  # Barn Owl, egg_limit=4
    sess._force_write_field("slot_eggs", [0, 0, 0], 3)
    bb3 = _as_tokens(sess._encode(0)["features"])
    own_b3 = bb3[(bb3[:, 3].astype(np.int64) == TOK_BOARD_BIRD) & (bb3[:, 44] > 0)][0]
    assert own_b3[75] > 0.0 and own_b3[77] == pytest.approx(0.0)  # 3->4 gains Breeding Manager; 3->2 loses 0
    sess._force_write_field("slot_eggs", [0, 0, 0], 4)
    bb4 = _as_tokens(sess._encode(0)["features"])
    own_b4 = bb4[(bb4[:, 3].astype(np.int64) == TOK_BOARD_BIRD) & (bb4[:, 44] > 0)][0]
    assert own_b4[75] == pytest.approx(0.0) and own_b4[77] > 0.0  # 4/4 full: lay=0, pay_1_egg loses Breeding Manager!

    # 5) kTokOppKnownHandBird emission when opponent draws a face-up tray bird
    found_opp_kh = False
    for sd in range(600, 640):
        s3 = eng.GameSession("wingspan", seed=sd)
        r3 = random.Random(sd)
        hist: list[tuple[int, int]] = []
        while not s3.is_terminal:
            cur = s3.current_player
            leg = s3.get_legal_actions()
            tray_acts = [a for a in leg if 180 <= a < 183]
            if tray_acts:
                picked_slot = tray_acts[0] - 180
                picked_bird = s3._read_field("tray_birds", [picked_slot])
                s3.apply_action(tray_acts[0])
                hist.append((cur, tray_acts[0]))
                obs = 1 - cur
                enc_obs = eng.encode_state_for_perspective("wingspan", sd, obs, obs, hist)
                tk_obs = _as_tokens(enc_obs["features"])
                opp_kh = tk_obs[tk_obs[:, 3].astype(np.int64) == TOK_OPP_KNOWN_HAND_BIRD]
                if any(int(r[1]) == 1 + picked_bird for r in opp_kh):
                    assert np.all(opp_kh[:, 2] == 0.0)  # unanchored
                    assert np.all(opp_kh[:, 44] == -1.0)  # opp seat sign
                    found_opp_kh = True
                    break
            else:
                a_pick = r3.choice(leg)
                s3.apply_action(a_pick)
                hist.append((cur, a_pick))
        if found_opp_kh:
            break
    assert found_opp_kh, "Expected kTokOppKnownHandBird after opponent tray draw!"
