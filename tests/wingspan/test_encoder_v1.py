#!/usr/bin/env python3
"""Phase 4A unit tests for 112-dim FP16-aligned WingspanEncoder + RelationBias + TokenTransformerNet."""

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

TOKEN_DIM = 112
REL_KEY_COL = 105
REL_LINK_COL = 106
REL_LINK_COUNT = 6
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


def test_112d_unseen_pool_white_bonus_ev_maybe_hand_reroll_gift_and_full_game_vp():
    # 1) Unseen pool stats & analytical white_draw2_keep1_bonus_ev + full-game projected VP
    sess = eng.GameSession("wingspan", seed=1201)
    rng = random.Random(1201)
    while sess.get_state_dict()["phase"] == 0:
        sess.apply_action(rng.choice(sess.get_legal_actions()))

    # Find a kPowerDrawBonusKeep bird (white bonus draw) — e.g. Bell's Vireo / Great Egret / etc.
    # Put bird #134 (or check via hand_has_bird) or check unseen_bonuses count changes.
    tok0 = _as_tokens(sess._encode(0)["features"])
    g0 = tok0[tok0[:, 3].astype(np.int64) == TOK_GLOBAL][0]
    p0 = tok0[tok0[:, 3].astype(np.int64) == TOK_PLAYER][0]
    # f[86..100] -> cols 90..104 in [0, 1]
    assert np.all((g0[90:105] >= 0.0) & (g0[90:105] <= 1.0))
    # unseen_bonuses / 26.0 in col 104 (> 0)
    assert g0[104] > 0.0
    # white_draw2_keep1_bonus_ev[me] / 8.0 in player col 82 (f[78]) > 0
    assert p0[82] > 0.0
    # true_full_game_projected_vp (f[75], col 79) >= remaining-round total_projected_vp (f[55], col 59)
    assert p0[79] >= p0[59]

    # Marking 2 more bonuses as public discarded reduces g[104] (unseen_bonuses)
    for bn in range(26):
        if sess._read_field("bonus_has_card", [0, bn]) == 0:
            sess._force_write_field("bonus_known_discarded", [bn], 1)
            break
    tok1 = _as_tokens(sess._encode(0)["features"])
    g1 = tok1[tok1[:, 3].astype(np.int64) == TOK_GLOBAL][0]
    assert g1[104] < g0[104] or g0[104] == 0.0

    # 2) Feeder free-reroll gifting (f[24], col 28) vs pending_can_reroll (f[23], col 27)
    sess._force_write_field("phase", [], 1)  # kPhaseMainTurn (pending_count=0, pending_can_reroll=0)
    sess._force_write_field("pending_count", [], 0)
    sess._force_write_field("pending_can_reroll", [], 0)
    sess._force_write_field("feeder_count", [], 3)
    sess._force_write_field("feeder_dice", [0], 0)
    sess._force_write_field("feeder_dice", [1], 1)
    sess._force_write_field("feeder_dice", [2], 1)
    tok_f = _as_tokens(sess._encode(0)["features"])
    ff = tok_f[tok_f[:, 3].astype(np.int64) == TOK_FEEDER_FACE]
    assert ff[0, 26] == pytest.approx(0.0)  # can_reroll_feeder == 0
    assert ff[0, 27] == pytest.approx(0.0)  # pending_can_reroll == 0
    assert ff[0, 28] == pytest.approx(1.0)  # taking face 0 gifts free reroll!
    assert ff[1, 28] == pytest.approx(0.0)  # taking face 1 does not

    # 3) 2P green goal zero-out trap (f[35], col 39)
    sess._force_write_field("goal_board_type", [], 0)  # kGoalBoardGreen
    sess._force_write_field("round", [], 1)
    sess._force_write_field("round_goals", [1], 4)  # Birds in Forest
    sess._force_write_field("hab_count", [0, 0], 0)
    tok_rg = _as_tokens(sess._encode(0)["features"])
    rg = tok_rg[tok_rg[:, 3].astype(np.int64) == TOK_ROUND_GOAL]
    assert rg[1, 39] == pytest.approx(1.0)  # green zero-out trap active for round 1
    assert rg[1, 44] > 0.0  # f[40] exact 2nd-place VP value > 0

    # 4) hand_maybe_public opponent tokens with survival_prob & tucks_since_take
    sess_m = eng.GameSession("wingspan", seed=1205)
    rng_m = random.Random(1205)
    while sess_m.get_state_dict()["phase"] == 0:
        sess_m.apply_action(rng_m.choice(sess_m.get_legal_actions()))
    # Pick an unused bird and mark it as hand_maybe_public for opp=1 (and ensure hand_count[1] >= 1)
    used = set()
    for p in (0, 1):
        for b in range(180):
            if sess_m._read_field("hand_has_bird", [p, b]) == 1:
                used.add(b)
    cand_b = next(b for b in range(180) if b not in used)
    sess_m._force_write_field("hand_count", [1], max(1, sess_m._read_field("hand_count", [1])))
    sess_m._force_write_field("hand_maybe_public", [1, cand_b], 1)
    tok_m = _as_tokens(sess_m._encode(0)["features"])
    opp_m = tok_m[(tok_m[:, 3].astype(np.int64) == TOK_OPP_KNOWN_HAND_BIRD) & (tok_m[:, 1].astype(np.int64) == 1 + cand_b)]
    assert opp_m.shape[0] == 1
    assert opp_m[0, 65] == pytest.approx(0.0)  # is_certain = 0
    assert opp_m[0, 66] == pytest.approx(1.0)  # is_maybe = 1
    assert opp_m[0, 67] == pytest.approx(0.75)  # default heuristic survival_prob without belief memory
    # Verify kTokTrayOrDisplayBird links both me & opp habitats via rel_links without me_hab<->opp_hab leak
    trays = tok_m[tok_m[:, 3].astype(np.int64) == TOK_TRAY_DISPLAY]
    assert trays.shape[0] >= 1
    for row in trays:
        rlinks = set(row[REL_LINK_COL : REL_LINK_COL + REL_LINK_COUNT].astype(np.int64).tolist())
        assert any(1 <= x <= 3 for x in rlinks) and any(4 <= x <= 6 for x in rlinks)


def _build_endgame_critical_session(
    hand_birds: list[int],
    tray_birds: list[int],
    *,
    cubes_me: int = 1,
    cubes_opp: int = 1,
    played_last: bool = False,
    terminal: bool = False,
    goal3: int = 4,
    use_forester: bool = True,
    food_vec: list[int] | None = None,
) -> eng.GameSession:
    """Build a Round-4 critical board: Forest 4/5 (1 empty slot, egg_cost=2), Grass 5/5, Wet 5/5.

    Birds 81 (Great Crested Flycatcher, 5 VP, Forest-only, Inv+Fruit),
          48 (Cassin's Finch, 4 VP, Forest-only, Seed+Fruit),
          51 (Cerulean Warbler, 4 VP, Forest-only, Inv+Seed),
          33 (Blue Jay, 3 VP, Forest-only, Seed+Wild),
          46 (Carolina Chickadee, 2 VP, Forest-only, Inv+Seed).
    """
    board_forest_only = [0, 17]  # Acorn Woodpecker, Baltimore Oriole -> 2 Forester matches
    board_forest_multi = [4, 12]  # American Crow, Anna's Hummingbird -> non-Forester Forest birds
    grass_birds = [5, 6, 15, 36, 37]
    wet_birds = [1, 2, 3, 7, 9]

    s = eng.GameSession("wingspan", seed=1337)
    rng = random.Random(1337)
    while s.get_state_dict()["phase"] == 0:
        s.apply_action(rng.choice(s.get_legal_actions()))
    s._force_write_field("round", [], 3)
    s._force_write_field("phase", [], 1)  # kPhaseMainTurn
    s._force_write_field("turn_owner", [], 0)
    s._force_write_field("cubes_left", [0], 0 if (played_last or terminal) else cubes_me)
    s._force_write_field("cubes_left", [1], 0 if terminal else cubes_opp)
    s._force_write_field("terminal", [], 1 if terminal else 0)
    s._force_write_field("round_goals", [3], goal3)

    for bn in range(26):
        s._force_write_field("bonus_has_card", [0, bn], 1 if (use_forester and bn == 11) else 0)
    s._force_write_field("bonus_count", [0], 1 if use_forester else 0)

    for p in (0, 1):
        for h in range(3):
            for c in range(5):
                s._force_write_field("slot_bird", [p, h, c], -1)
                s._force_write_field("slot_eggs", [p, h, c], 0)
                s._force_write_field("slot_cached", [p, h, c], 0)
                s._force_write_field("slot_tucked", [p, h, c], 0)

    f0 = board_forest_only + board_forest_multi + ([48] if played_last else [])
    s._force_write_field("hab_count", [0, 0], len(f0))
    s._force_write_field("hab_count", [0, 1], 5)
    s._force_write_field("hab_count", [0, 2], 5)
    for c, b in enumerate(f0):
        s._force_write_field("slot_bird", [0, 0, c], b)
    for c, b in enumerate(grass_birds):
        s._force_write_field("slot_bird", [0, 1, c], b)
    for c, b in enumerate(wet_birds):
        s._force_write_field("slot_bird", [0, 2, c], b)
    if not played_last:
        s._force_write_field("slot_eggs", [0, 0, 0], 2)

    opp_f = [10, 20, 24, 32]
    opp_g = [38, 40, 41, 49, 52]
    opp_w = [11, 14, 16, 19, 21]
    s._force_write_field("hab_count", [1, 0], 4)
    s._force_write_field("hab_count", [1, 1], 5)
    s._force_write_field("hab_count", [1, 2], 5)
    for c, b in enumerate(opp_f):
        s._force_write_field("slot_bird", [1, 0, c], b)
    for c, b in enumerate(opp_g):
        s._force_write_field("slot_bird", [1, 1, c], b)
    for c, b in enumerate(opp_w):
        s._force_write_field("slot_bird", [1, 2, c], b)
    s._force_write_field("slot_eggs", [1, 0, 0], 2)

    if food_vec is None:
        food_vec = [0, 0, 0, 0, 0] if played_last else [1, 1, 0, 1, 0]
    for fd, val in enumerate(food_vec):
        s._force_write_field("food", [0, fd], val)
        s._force_write_field("food", [1, fd], 2)

    for b in range(180):
        s._force_write_field("hand_has_bird", [0, b], 0)
    for b in hand_birds:
        s._force_write_field("hand_has_bird", [0, b], 1)
    s._force_write_field("hand_count", [0], len(hand_birds))

    for i in range(3):
        s._force_write_field("tray_birds", [i], tray_birds[i])
    return s


def test_three_layer_per_card_facts_and_order_invariance():
    # Section 4.1: Two competing cards can BOTH enter the single empty Forest slot while budget allows ONLY ONE.
    # 1) Hand competition: 48 (4 VP, Forest-only, Seed+Fruit) & 51 (4 VP, Forest-only, Inv+Seed)
    s_hand = _build_endgame_critical_session([48, 51], [10, 20, 24], cubes_me=1, cubes_opp=1)
    tok_h = _as_tokens(s_hand._encode(0)["features"])
    hb = tok_h[tok_h[:, 3].astype(np.int64) == TOK_HAND_BIRD][:, 4:]
    assert hb.shape[0] == 2

    # Layer 1 independent facts remain truthful (=1) on BOTH competing cards (never zeroed for Policy!)
    assert np.all(hb[:, 47] == 1.0)  # playable_anywhere
    assert np.all(hb[:, 48] == 1.0)  # playable_hab[Forest]
    assert np.all(hb[:, 51] == 1.0)  # food_affordable
    assert np.all(hb[:, 57] > 0.0)   # b_cnt (Forester matches)
    assert np.all(hb[:, 58] == 1.0)  # cur_g (Round-4 Forest goal)

    # Layer 2 plan flags select exactly ONE winner
    assert float(hb[:, 71].sum()) == pytest.approx(1.0)  # in_budget_plan
    assert float(hb[:, 70].sum()) == pytest.approx(1.0)  # in_immediate_budget_plan
    assert float(hb[:, 72].sum()) == pytest.approx(1.0)  # !in_budget_plan
    win_h = hb[hb[:, 71] == 1.0]
    lose_h = hb[hb[:, 71] == 0.0]
    assert win_h.shape[0] == 1 and lose_h.shape[0] == 1
    # Layer 3 deduplicated preview yields are strictly 0.0 on the runner-up
    for col in (56, 60, 62, 69, 86):
        assert lose_h[0, col] == pytest.approx(0.0, abs=1e-7), f"Hand runner-up leaked L3 col f[{col}]"
    assert win_h[0, 56] > 0.0 and win_h[0, 62] > 0.0 and win_h[0, 69] > 0.0

    # 2) Tray competition + strict order invariance across tray permutations (equal-VP tiebreak 48 vs 51):
    # cubes_me=2 gives 1 draw + 1 play budget for 1 tray bird into the single empty Forest slot.
    tray_perms = [
        [48, 51, 10],
        [51, 48, 10],
        [10, 51, 48],
    ]
    ref_tray_by_ent: dict[int, np.ndarray] | None = None
    ref_tray_l3_sum: np.ndarray | None = None
    ref_player: np.ndarray | None = None

    for perm in tray_perms:
        s_tr = _build_endgame_critical_session([], perm, cubes_me=3, cubes_opp=3, food_vec=[1, 1, 0, 1, 0])
        # Keep Grassland/Wetland at 1 bird so best_row_yield < tray bird net_vp/2 (2-turn draw+play)
        s_tr._force_write_field("hab_count", [0, 1], 1)
        s_tr._force_write_field("hab_count", [0, 2], 1)
        s_tr._force_write_field("slot_bird", [0, 1, 0], 105)
        s_tr._force_write_field("slot_bird", [0, 2, 0], 101)
        for c in range(1, 5):
            s_tr._force_write_field("slot_bird", [0, 1, c], -1)
            s_tr._force_write_field("slot_bird", [0, 2, c], -1)
        tok_tr = _as_tokens(s_tr._encode(0)["features"])
        tr_rows = tok_tr[(tok_tr[:, 3].astype(np.int64) == TOK_TRAY_DISPLAY) & (tok_tr[:, 44] == 1.0)]
        assert tr_rows.shape[0] == 3
        tr_comp = tr_rows[np.isin(tr_rows[:, 1].astype(np.int64), [1 + 48, 1 + 51])]
        assert tr_comp.shape[0] == 2
        trf = tr_comp[:, 4:]

        # Layer 1 objective facts truthful on BOTH competing tray cards
        assert np.all(trf[:, 45] == 1.0)  # me_food_affordable
        assert np.all(trf[:, 46] == 1.0)  # can_play_anywhere(me)
        assert np.all(trf[:, 50] > 0.0)   # me b_cnt
        assert np.all(trf[:, 51] == 1.0)  # me cur_g
        assert np.all(trf[:, 72] == 1.0)  # me_unlocks_row

        # Layer 2 plan flag selects exactly 1 tray winner (48 wins deterministic bird_id tie-break)
        assert float(trf[:, 87].sum()) == pytest.approx(1.0)
        win_tr = tr_comp[tr_comp[:, 4 + 87] == 1.0]
        lose_tr = tr_comp[tr_comp[:, 4 + 87] == 0.0]
        assert int(win_tr[0, 1]) == 1 + 48
        for col in (49, 57, 86):
            assert lose_tr[0, 4 + col] == pytest.approx(0.0, abs=1e-7), f"Tray runner-up leaked L3 col f[{col}]"
        assert win_tr[0, 4 + 49] > 0.0 and win_tr[0, 4 + 57] > 0.0

        # Order invariance: match by entity_id (masking only slot one-hot f[42..44])
        by_ent = {}
        for r in tr_rows:
            ent = int(r[1])
            fv = r[4:].copy()
            fv[42:45] = 0.0
            by_ent[ent] = fv
        l3_sum = tr_rows[:, [4 + 49, 4 + 57, 4 + 86]].sum(axis=0)
        p_me = tok_tr[tok_tr[:, 3].astype(np.int64) == TOK_PLAYER][0, 4:]

        if ref_tray_by_ent is None:
            ref_tray_by_ent = by_ent
            ref_tray_l3_sum = l3_sum
            ref_player = p_me
        else:
            for ent, fv in by_ent.items():
                assert np.allclose(fv, ref_tray_by_ent[ent], atol=1e-7)
            assert np.allclose(l3_sum, ref_tray_l3_sum, atol=1e-7)
            assert np.allclose(p_me, ref_player, atol=1e-7)


def test_three_layer_competing_hoard_budget_cap_ablation():
    # Section 4.2: Round-4 endgame T_rem == 1, 1 empty Forest slot, 1-card food+egg budget.
    # Competing Forest birds: 48 (4 VP), 81 (5 VP), 51 (4 VP), 33 (3 VP), 46 (2 VP)
    competing_forest_birds = [48, 81, 51, 33, 46]

    s1_tray = _build_endgame_critical_session([competing_forest_birds[0]], [48, 51, 33])
    s1 = _build_endgame_critical_session([competing_forest_birds[0]], [10, 20, 24])
    s2 = _build_endgame_critical_session(competing_forest_birds[:2], [10, 20, 24])
    s4 = _build_endgame_critical_session(competing_forest_birds[:4], [10, 20, 24])
    s5 = _build_endgame_critical_session(competing_forest_birds, [10, 20, 24])

    tok1 = _as_tokens(s1._encode(0)["features"])
    tok2 = _as_tokens(s2._encode(0)["features"])
    tok4 = _as_tokens(s4._encode(0)["features"])
    tok5 = _as_tokens(s5._encode(0)["features"])

    hb1 = tok1[tok1[:, 3].astype(np.int64) == TOK_HAND_BIRD][:, 4:]
    hb2 = tok2[tok2[:, 3].astype(np.int64) == TOK_HAND_BIRD][:, 4:]
    hb4 = tok4[tok4[:, 3].astype(np.int64) == TOK_HAND_BIRD][:, 4:]
    hb5 = tok5[tok5[:, 3].astype(np.int64) == TOK_HAND_BIRD][:, 4:]
    assert hb1.shape[0] == 1 and hb2.shape[0] == 2 and hb4.shape[0] == 4 and hb5.shape[0] == 5

    # 1) Layer 1 Policy vision stays truthful & uncapped: playable_anywhere == 1, 2, 4, 5
    for hb, expected_n in ((hb1, 1), (hb2, 2), (hb4, 4), (hb5, 5)):
        assert int((hb[:, 47] == 1.0).sum()) == expected_n
        assert int((hb[:, 48] == 1.0).sum()) == expected_n
        assert int((hb[:, 51] == 1.0).sum()) == expected_n
        assert int((hb[:, 0] > 0.0).sum()) == expected_n

    # 2) Layer 2 plan flags strictly capped at 1 across 1 -> 2 -> 4 -> 5
    for hb, expected_n in ((hb1, 1), (hb2, 2), (hb4, 4), (hb5, 5)):
        assert int((hb[:, 70] == 1.0).sum()) == 1
        assert int((hb[:, 71] == 1.0).sum()) == 1
        assert int((hb[:, 72] == 1.0).sum()) == expected_n - 1

    # 3) Layer 3 deduplicated preview channels strictly 0 on dead cards and constant/capped across 1 -> 2 -> 4 -> 5
    # Note: s2/s4/s5 include bird 81 (5 VP) while s1 has bird 48 (4 VP), so compare s2 vs s4 vs s5 (all pick 81)
    # for exact constant equality within 1e-6, and verify s2..s5 have at most 1 non-zero L3 row.
    l3_hand_cols = (56, 60, 62, 69, 86)
    for col in l3_hand_cols:
        assert int((hb1[:, col] != 0.0).sum()) <= 1
        assert int((hb2[:, col] != 0.0).sum()) <= 1
        assert int((hb4[:, col] != 0.0).sum()) <= 1
        assert int((hb5[:, col] != 0.0).sum()) <= 1
        tol = 0.03 if col == 86 else 1e-6
        assert float(hb4[:, col].sum()) == pytest.approx(float(hb2[:, col].sum()), abs=tol)
        assert float(hb5[:, col].sum()) == pytest.approx(float(hb2[:, col].sum()), abs=tol)

    dead_rows = hb5[hb5[:, 71] == 0.0]
    assert dead_rows.shape[0] == 4
    for col in l3_hand_cols:
        assert np.all(dead_rows[:, col] == 0.0), f"Dead hand bird leaked L3 col f[{col}]"
    assert np.all(dead_rows[:, 72] == 1.0)
    assert np.all(dead_rows[:, 47] == 1.0)  # Layer-1 playability intact!

    # kTokPlayer: L1 f[59] grows (1, 2, 4, 5)/6 while L2 f[89] stays 1/6 and L3 projected VP stays constant (2->4->5)
    p1 = tok1[tok1[:, 3].astype(np.int64) == TOK_PLAYER][0, 4:]
    p2 = tok2[tok2[:, 3].astype(np.int64) == TOK_PLAYER][0, 4:]
    p4 = tok4[tok4[:, 3].astype(np.int64) == TOK_PLAYER][0, 4:]
    p5 = tok5[tok5[:, 3].astype(np.int64) == TOK_PLAYER][0, 4:]
    assert p1[59] == pytest.approx(1.0 / 6.0, abs=1e-6)
    assert p2[59] == pytest.approx(2.0 / 6.0, abs=1e-6)
    assert p4[59] == pytest.approx(4.0 / 6.0, abs=1e-6)
    assert p5[59] == pytest.approx(5.0 / 6.0, abs=1e-6)
    for p_row in (p1, p2, p4, p5):
        assert p_row[89] == pytest.approx(1.0 / 6.0, abs=1e-6)
    for p_col in (43, 44, 45, 52, 55, 56, 75):
        assert p4[p_col] == pytest.approx(p2[p_col], abs=1e-6), f"kTokPlayer L3 f[{p_col}] grew 2->4"
        assert p5[p_col] == pytest.approx(p2[p_col], abs=1e-6), f"kTokPlayer L3 f[{p_col}] grew 2->5"

    # 4) Cross-category T_rem == 1 mutual exclusion
    assert p1[52] == pytest.approx(0.0)  # playing bird beats Grassland -> 0 remaining_engine_vp
    bb_me_play = tok1[(tok1[:, 3].astype(np.int64) == TOK_BOARD_BIRD) & (tok1[:, 4 + 40] == 1.0)][:, 4:]
    assert bb_me_play.shape[0] == 14
    assert np.all(bb_me_play[:, 70] == 0.0)
    assert np.all(bb_me_play[:, 71] == 0.0)
    assert np.all(bb_me_play[:, 87] == 0.0)

    s_chaff = _build_endgame_critical_session([105, 101], [10, 20, 24], goal3=0, use_forester=False)
    tok_chaff = _as_tokens(s_chaff._encode(0)["features"])
    hb_chaff = tok_chaff[tok_chaff[:, 3].astype(np.int64) == TOK_HAND_BIRD][:, 4:]
    p_chaff = tok_chaff[tok_chaff[:, 3].astype(np.int64) == TOK_PLAYER][0, 4:]
    bb_me_chaff = tok_chaff[(tok_chaff[:, 3].astype(np.int64) == TOK_BOARD_BIRD) & (tok_chaff[:, 4 + 40] == 1.0)][:, 4:]
    assert np.all(hb_chaff[:, 71] == 0.0)
    assert np.all(hb_chaff[:, 72] == 1.0)
    assert p_chaff[52] > 0.0
    assert np.any(bb_me_chaff[:, 70] > 0.0)
    assert np.any(bb_me_chaff[:, 87] == 1.0)

    # 5) Last-cube tray gate: T_rem == 1 -> me_in_tray_budget_plan == 0 & tray L3 == 0, while tray L1 stays truthful!
    tok_tray = _as_tokens(s1_tray._encode(0)["features"])
    tr = tok_tray[(tok_tray[:, 3].astype(np.int64) == TOK_TRAY_DISPLAY) & (tok_tray[:, 44] == 1.0)]
    assert tr.shape[0] == 3
    trf = tr[:, 4:]
    assert np.all(trf[:, 46] == 1.0)  # Layer-1 can_play_anywhere(me) stays truthful
    assert np.all(trf[:, 87] == 0.0)  # Layer-2 me_in_tray_budget_plan == 0 (needs >= 2 cubes)
    assert np.all(trf[:, 49] == 0.0)  # Layer-3 me_b_delta == 0
    assert np.all(trf[:, 57] == 0.0)  # Layer-3 me_cur_swing == 0
    assert np.all(trf[:, 86] == 0.0)  # Layer-3 me_white_ev == 0

    # 6) type_pool Value head ablation: no inflation 1 -> 2 -> 4 -> 5, no post-play inversion
    meta = eng.game_metadata("wingspan")
    torch.manual_seed(77)
    net = create_model_from_config(
        {
            "type": "token_transformer",
            "d_model": 64,
            "num_layers": 2,
            "num_heads": 4,
            "ffn_dim": 128,
            "value_pool": "type_pool",
        },
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    )

    s_played_win = _build_endgame_critical_session([], [10, 20, 24], played_last=True, terminal=True)
    s_unplayed_1 = _build_endgame_critical_session([competing_forest_birds[0]], [10, 20, 24], played_last=False, terminal=True)
    s_unplayed_5 = _build_endgame_critical_session(competing_forest_birds, [10, 20, 24], played_last=False, terminal=True)

    t_played = _as_tokens(s_played_win._encode(0)["features"])
    t_unplayed_1 = _as_tokens(s_unplayed_1._encode(0)["features"])
    t_unplayed_5 = _as_tokens(s_unplayed_5._encode(0)["features"])

    train_x = torch.from_numpy(_pad_batch([t_played, t_unplayed_1, tok1]))
    train_y = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.8, -0.8]], dtype=torch.float32)

    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    net.train()
    for _ in range(35):
        opt.zero_grad()
        _, v_pred = net(train_x)
        loss = (v_pred - train_y).square().mean()
        loss.backward()
        opt.step()

    net.eval()
    eval_x = torch.from_numpy(_pad_batch([t_played, tok1, tok2, tok4, tok5, t_unplayed_5]))
    with torch.no_grad():
        _, eval_v = net(eval_x)
    v_played = float(eval_v[0, 0])
    v_1bird = float(eval_v[1, 0])
    v_2birds = float(eval_v[2, 0])
    v_4birds = float(eval_v[3, 0])
    v_5birds = float(eval_v[4, 0])
    v_unplayed_5 = float(eval_v[5, 0])

    assert v_2birds <= v_1bird + 0.05, f"2 competing dead birds inflated Value: 1bird={v_1bird:.3f}, 2birds={v_2birds:.3f}"
    assert v_4birds <= v_1bird + 0.05, f"4 competing dead birds inflated Value: 1bird={v_1bird:.3f}, 4birds={v_4birds:.3f}"
    assert v_5birds <= v_1bird + 0.05, f"5 competing dead birds inflated Value: 1bird={v_1bird:.3f}, 5birds={v_5birds:.3f}"
    assert v_played > v_unplayed_5, f"Played win ({v_played:.3f}) should beat 5 unplayed ({v_unplayed_5:.3f})"
    assert v_played > v_4birds or abs(v_played - v_1bird) < 0.25
    assert v_played > v_5birds or abs(v_played - v_1bird) < 0.25
