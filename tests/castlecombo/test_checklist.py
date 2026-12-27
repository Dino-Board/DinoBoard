"""Acceptance checklist, mixed-variant, TokenTransformer RelationBias, hidden-deck
invariance, Padlock Windows A/B/C + Round-9 Window C, 5-category scoring, heuristic,
Muon + TokenTransformerPVNet config, and ONNX FP32/FP16 MCTS search tests for Castle Combo."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from training.model import create_model_from_config, export_onnx
from training.optimizer import build_optimizer, parse_optimizer_config

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("castlecombo", "castlecombo_base", "castlecombo_e")


def test_01_variants_deterministic_reset_and_mix_split() -> None:
    avail = set(eng.available_games())
    for gid in VARIANTS:
        assert gid in avail
        meta = eng.game_metadata(gid)
        assert meta["num_players"] == 2
        assert meta["action_space"] == 118
        assert meta["feature_dim"] == 0
        assert meta["score_breakdown_categories"] == 5
        tl = meta["token_layout"]
        assert tl["variable_tokens"] is True
        assert tl["token_positions"] is True
        assert tl["graph_sparse_mask"] is False
        assert tl["token_dim"] == 88 and (tl["token_dim"] % 8 == 0)

        # Deterministic reset_with_seed across repeated sessions
        s1 = eng.GameSession(gid, seed=20261225, model_path="", use_filter=False)
        s2 = eng.GameSession(gid, seed=20261225, model_path="", use_filter=False)
        assert s1.get_state_dict() == s2.get_state_dict()
        assert s1.get_legal_actions() == s2.get_legal_actions()
        assert s1.state_hash_for_perspective(0) == s2.state_hash_for_perspective(0)
        assert s1._encode(0)["features"] == s2._encode(0)["features"]

    # Mixed 50/50 split on `castlecombo` across 100 seeds
    mix_flags = [
        int(eng.GameSession("castlecombo", seed=1000 + i, model_path="", use_filter=False)
            .get_state_dict()["has_expansion"])
        for i in range(100)
    ]
    assert set(mix_flags) == {0, 1}
    exp_count = sum(mix_flags)
    assert 30 <= exp_count <= 70, f"Expected ~50/50 mix split across 100 seeds, got {exp_count}/100"

    # Fixed Base always 0 (78 cards, <78 IDs); Fixed Expansion always 1 (90 cards)
    for i in range(50):
        sb = eng.GameSession("castlecombo_base", seed=2000 + i, model_path="", use_filter=False).get_state_dict()
        assert sb["has_expansion"] == 0
        all_b = sb["castle_river"] + sb["village_river"] + sb["_test_all_deck_ids"]
        assert len(all_b) == 78 and max(all_b) < 78

        se = eng.GameSession("castlecombo_e", seed=3000 + i, model_path="", use_filter=False).get_state_dict()
        assert se["has_expansion"] == 1
        all_e = se["castle_river"] + se["village_river"] + se["_test_all_deck_ids"]
        assert len(all_e) == 90 and max(all_e) == 89


def test_02_encoder_alignment_relation_bias_and_live_scores() -> None:
    meta = eng.game_metadata("castlecombo")
    tl = meta["token_layout"]
    d_tok = tl["token_dim"]
    rel_key_col = tl["relation_key_column"]
    rel_link_col = tl["relation_link_column"]
    rel_link_cnt = tl["relation_link_count"]
    assert (d_tok, rel_key_col, rel_link_col, rel_link_cnt) == (88, 79, 80, 8)

    anchor_action = tl["anchor_action"]
    n_heads = tl["num_pointer_heads"]
    n_anc = tl["num_anchor_ids"]
    action_to_anchor = {
        anchor_action[anc * n_heads + h]: anc
        for anc in range(n_anc)
        for h in range(n_heads)
        if anchor_action[anc * n_heads + h] >= 0
    }
    assert len(action_to_anchor) == 118

    total_rel_edges = 0
    saw_live_vp = False
    saw_unrealized_purse = False
    saw_feature_change = False

    for gid in VARIANTS:
        for seed in (17, 99, 404):
            sess = eng.GameSession(gid, seed=seed, model_path="", use_filter=False)
            rng = np.random.default_rng(seed)
            prev_feats = None
            for _ in range(80):
                if sess.is_terminal:
                    break
                cur = sess.current_player
                legal = sess.get_legal_actions()
                assert len(legal) > 0
                enc = sess._encode(cur)
                feats = np.asarray(enc["features"], dtype=np.float32)
                assert feats.size == 35 * 88
                assert np.all(np.isfinite(feats)) and np.any(feats != 0.0)
                if prev_feats is not None and not np.array_equal(prev_feats, feats):
                    saw_feature_change = True
                prev_feats = feats.copy()

                toks = feats.reshape(35, 88)
                emitted_anchors = {int(round(a)) for a in toks[:, 2] if round(a) > 0}
                for act in legal:
                    assert (action_to_anchor[act] + 1) in emitted_anchors

                # Check live & unrealized score features on kTokPlayer (token_type == 1)
                p_toks = toks[np.round(toks[:, 3]).astype(np.int32) == 1]
                assert p_toks.shape == (2, 88)
                live_slice = p_toks[:, 7 + 34 : 7 + 57]
                assert np.all(np.isfinite(live_slice))
                if float(np.max(np.abs(p_toks[:, 7 + 39]))) > 0.0:
                    saw_live_vp = True
                if float(np.max(p_toks[:, 7 + 45])) > 0.0:
                    saw_unrealized_purse = True

                # RelationBias: links @ key^T > 0 and every rel_link > 0 targets an emitted rel_key > 0
                keys = np.round(toks[:, rel_key_col]).astype(np.int32)
                valid_keys = set(int(k) for k in keys if k > 0)
                links = np.round(toks[:, rel_link_col : rel_link_col + rel_link_cnt]).astype(np.int32)
                for row_links in links:
                    for lid in row_links:
                        if lid > 0:
                            assert int(lid) in valid_keys, f"Dangling rel_link {lid} not in {sorted(valid_keys)}"
                            total_rel_edges += int(np.sum(keys == lid))

                sess.apply_action(int(legal[int(rng.integers(0, len(legal)))]))

    assert saw_feature_change and saw_live_vp and saw_unrealized_purse
    assert total_rel_edges > 500, f"Expected substantial RelationBias edges, got {total_rel_edges}"


def test_03_hidden_deck_invariance_and_public_safe_heuristic() -> None:
    for gid in VARIANTS:
        r = eng.test_belief_tracker(gid, seed=42, plies=8, randomize_trials=8)
        assert not r["original_state"]["is_terminal"]
        assert all(h == r["original_hash"] for h in r["trial_hashes"])
        unique_decks = {tuple(d) for d in r["trial_decks"]}
        assert len(unique_decks) >= 4, f"[{gid}] randomize_unseen failed to vary hidden decks"

        # Two observer sessions with distinct seeds have distinct hidden deck orders,
        # yet bit-identical encode_features, legal_actions, perspective hash, and rule_v1 scores.
        truth = eng.GameSession(gid, seed=77, model_path="", use_filter=False)
        obs_a = eng.GameSession(gid, seed=1111, model_path="", use_filter=False)
        obs_b = eng.GameSession(gid, seed=9999, model_path="", use_filter=False)
        init0 = truth.extract_initial_observation(0)
        obs_a.apply_initial_observation(0, init0)
        obs_b.apply_initial_observation(0, init0)
        for _ in range(10):
            if truth.is_terminal:
                break
            cur = truth.current_player
            assert obs_a.get_state_dict()["_test_all_deck_ids"] != obs_b.get_state_dict()["_test_all_deck_ids"]
            assert obs_a.state_hash_for_perspective(cur) == truth.state_hash_for_perspective(cur)
            assert obs_b.state_hash_for_perspective(cur) == truth.state_hash_for_perspective(cur)
            assert obs_a.get_legal_actions() == truth.get_legal_actions() == obs_b.get_legal_actions()
            assert obs_a._encode(cur)["features"] == truth._encode(cur)["features"] == obs_b._encode(cur)["features"]
            ha = obs_a.get_heuristic_action("rule_v1", temperature=0.0)
            hb = obs_b.get_heuristic_action("rule_v1", temperature=0.0)
            ht = truth.get_heuristic_action("rule_v1", temperature=0.0)
            assert ha["actions"] == hb["actions"] == ht["actions"]
            assert np.allclose(ha["scores"], hb["scores"]) and np.allclose(ha["scores"], ht["scores"])
            tr = truth.apply_action_with_trace(int(ht["action"]), 0)
            obs_a.apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])
            obs_b.apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])

        # Public known_buried_cards schema + unseen-deck exclusion check
        truth_fd = eng.GameSession(gid, seed=123, model_path="", use_filter=False)
        obs_fd_a = eng.GameSession(gid, seed=2222, model_path="", use_filter=False)
        obs_fd_b = eng.GameSession(gid, seed=3333, model_path="", use_filter=False)
        init_fd = truth_fd.extract_initial_observation(0)
        obs_fd_a.apply_initial_observation(0, init_fd)
        obs_fd_b.apply_initial_observation(0, init_fd)
        buried_expected = []
        for _ in range(2):
            fd_acts = [a for a in truth_fd.get_legal_actions() if 45 <= a < 90]
            assert fd_acts
            fd_act = fd_acts[0]
            sd_pre = truth_fd.get_state_dict()
            slot = (fd_act - 45) // 15
            river_key = "castle_river" if sd_pre["messenger"] == 0 else "village_river"
            buried_expected.append(sd_pre[river_key][slot])
            tr_fd = truth_fd.apply_action_with_trace(fd_act, 0)
            obs_fd_a.apply_observation(tr_fd["action"], events=tr_fd["events"], public_snapshot=tr_fd["public_snapshot"])
            obs_fd_b.apply_observation(tr_fd["action"], events=tr_fd["events"], public_snapshot=tr_fd["public_snapshot"])
        sd_t = truth_fd.get_state_dict()
        sd_a = obs_fd_a.get_state_dict()
        sd_b = obs_fd_b.get_state_dict()
        assert sd_t["known_buried_cards"] == sorted(buried_expected)
        assert sd_a["known_buried_cards"] == sd_t["known_buried_cards"]
        assert sd_b["known_buried_cards"] == sd_t["known_buried_cards"]
        assert set(buried_expected).isdisjoint(set(sd_t["_test_all_deck_ids"]))
        r_fd = eng.test_belief_tracker(gid, seed=0, plies=10, randomize_trials=8)
        buried_r = set(r_fd["original_state"]["known_buried_cards"])
        assert len(buried_r) >= 1
        for ts in r_fd["trial_states"]:
            assert set(ts["known_buried_cards"]) == buried_r
            assert buried_r.isdisjoint(set(ts["_test_all_deck_ids"]))
        assert obs_fd_a.state_hash_for_perspective(truth_fd.current_player) == truth_fd.state_hash_for_perspective(truth_fd.current_player)

    wins = 0
    for i in range(40):
        seat = i % 2
        names = ["rule_v1", "random"] if seat == 0 else ["random", "rule_v1"]
        res = eng.run_heuristic_vs_heuristic("castlecombo", 5000 + i, 200, names, [0.0, 0.0])
        if res["winner"] == seat:
            wins += 1
    assert wins >= 32, f"Expected rule_v1 >= 80% vs random, got {wins}/40"


def _arm_playwright_at_cell0(sess: eng.GameSession, p: int) -> None:
    sess._force_write_field("grid_state", [p, 0], 1)     # kCellFaceUp
    sess._force_write_field("grid_card", [p, 0], 81)     # Playwright: Lock +1 Gold / Castle banner
    sess._force_write_field("grid_lock_key", [p, 0], 1)
    sess._force_write_field("grid_order", [p, 0], 1)
    sess._force_write_field("tableau_count", [p], 1)
    sess._force_write_field("grid_h", [p], 1)
    sess._force_write_field("grid_w", [p], 1)


def test_04_padlock_windows_abc_round9_and_scoring_invariants() -> None:
    # Window A: start of turn before Key action -> unlock cell 0 (action 92), still can spend Key
    s_a = eng.GameSession("castlecombo_e", seed=12, model_path="", use_filter=False)
    p = s_a.current_player
    _arm_playwright_at_cell0(s_a, p)
    g0 = s_a.get_state_dict()["players"][p]["gold"]
    assert 92 in s_a.get_legal_actions() and 90 in s_a.get_legal_actions()
    s_a.apply_action(92)
    st_a = s_a.get_state_dict()
    assert st_a["phase"] == 0 and st_a["lock_used_this_turn"] == 1
    assert st_a["players"][p]["gold"] == g0 + 1 and 90 in s_a.get_legal_actions()

    # Window B: spend Key first (90 = MoveMessenger), then unlock Padlock (92) before Recruiting
    s_b = eng.GameSession("castlecombo_e", seed=12, model_path="", use_filter=False)
    p = s_b.current_player
    _arm_playwright_at_cell0(s_b, p)
    s_b.apply_action(90)
    assert s_b.get_state_dict()["key_spent_this_turn"] == 1 and 92 in s_b.get_legal_actions()
    g1 = s_b.get_state_dict()["players"][p]["gold"]
    s_b.apply_action(92)
    assert s_b.get_state_dict()["phase"] == 0 and s_b.get_state_dict()["players"][p]["gold"] == g1 + 1

    # Window C + Round-9 final Window C: last player recruits 9th card with armed Playwright (cell 0)
    # and empty Beekeeper Purse (cid=77, cap=9 at cell 1), 0 Gold -> enters phase 5 (EndTurnLock),
    # unlocks Playwright for +1 Gold, then terminates and auto-fills that 1 Gold into Purse (+2 VP)!
    s_c = eng.GameSession("castlecombo_e", seed=12, model_path="", use_filter=False)
    p = s_c.current_player
    other = 1 - p
    for c in range(9):
        s_c._force_write_field("grid_state", [other, c], 2)  # 9 face-down cards on other player
        s_c._force_write_field("grid_card", [other, c], c)
    s_c._force_write_field("tableau_count", [other], 9)
    s_c._force_write_field("grid_h", [other], 3)
    s_c._force_write_field("grid_w", [other], 3)
    _arm_playwright_at_cell0(s_c, p)
    s_c._force_write_field("grid_state", [p, 1], 1)
    s_c._force_write_field("grid_card", [p, 1], 77)  # Beekeeper Purse (Village, cap=9, 2 VP/gold)
    s_c._force_write_field("grid_purse_gold", [p, 1], 0)
    for c in range(2, 8):
        s_c._force_write_field("grid_state", [p, c], 2)
        s_c._force_write_field("grid_card", [p, c], 10 + c)
    s_c._force_write_field("tableau_count", [p], 8)
    s_c._force_write_field("grid_h", [p], 3)
    s_c._force_write_field("grid_w", [p], 3)
    s_c._force_write_field("gold", [p], 0)
    # Recruit 9th card face-down into empty cell 8 (river_slot=0, pos_slot=8 -> 45 + 8 = 53),
    # Wait: face-down gives +6 Gold, so let's recruit a 0-cost face-up card at river slot 0 into cell 8 (action 8)!
    s_c._force_write_field("village_river", [0], 76)  # Baker: cost=0, Village, +0 gold if 0 Peasantry? Baker has 1 Peasantry -> +1 Gold!
    # Or use Beggar/0-cost card or verify Purse gets the +1 Gold from unlocking Playwright in Window C:
    s_c._force_write_field("messenger", [], 1)        # Village
    s_c.apply_action(8)                               # RecruitFaceUp[river=0, cell(2,2)=8]
    st_mid = s_c.get_state_dict()
    assert not s_c.is_terminal and st_mid["phase"] == 5  # kPhaseEndTurnLock (Round-9 final Window C!)
    gold_before_unlock = st_mid["players"][p]["gold"]
    assert 92 in s_c.get_legal_actions() and 101 in s_c.get_legal_actions()
    s_c.apply_action(92)                              # Unlock Playwright in Round-9 Window C (+1 Gold)
    st_end = s_c.get_state_dict()
    assert s_c.is_terminal and st_end["phase"] == 6
    assert st_end["players"][p]["grid_purse_gold"][1] == gold_before_unlock + 1
    for seat_d in st_end["players"]:
        assert len(seat_d["score_breakdown"]) == 5
        assert sum(seat_d["score_breakdown"]) == seat_d["final_vp"]

    # Do/undo determinism, card conservation, and 5-category breakdown sum across full episodes
    for gid in VARIANTS:
        sess = eng.GameSession(gid, seed=314, model_path="", use_filter=False)
        expected_cards = 90 if sess.get_state_dict()["has_expansion"] else 78
        for step in range(80):
            if sess.is_terminal:
                break
            if step < 6:
                rt = sess._debug_do_undo_roundtrip(nested=1)
                base_h = rt["baseline"]["state_hash"]
                assert all(r["state_hash"] == base_h for r in rt["roundtrips"])
            sd = sess.get_state_dict()
            all_ids = (sd["castle_river"] + sd["village_river"] + sd["castle_discard"]
                       + sd["village_discard"] + sd["_test_all_deck_ids"] + sd["_test_tableau_ids"])
            assert len(all_ids) == expected_cards and len(set(all_ids)) == expected_cards
            act = int(sess.get_heuristic_action("rule_v1", temperature=0.0)["action"])
            sess.apply_action(act)
        assert sess.is_terminal
        sd_end = sess.get_state_dict()
        for pd in sd_end["players"]:
            assert pd["tableau_count"] == 9 and sum(pd["score_breakdown"]) == pd["final_vp"]


def test_05_configs_muon_onnx_fp32_fp16_and_mcts_search(tmp_path: Path) -> None:
    meta = eng.game_metadata("castlecombo")
    sess0 = eng.GameSession("castlecombo", seed=1, model_path="", use_filter=False)
    x = torch.from_numpy(np.asarray(sess0._encode(0)["features"], dtype=np.float32).reshape(1, -1))

    for cfg_name in ("train_klent.json", "train.json"):
        cfg = json.loads((ROOT / f"games/castlecombo/config/{cfg_name}").read_text(encoding="utf-8"))
        model = create_model_from_config(
            cfg["network"], input_dim=0, policy_dim=meta["action_space"],
            num_players=meta["num_players"], token_layout=meta["token_layout"],
        )
        opt_cfg = parse_optimizer_config(cfg["training"])
        assert opt_cfg["type"] == "muon"
        opt = build_optimizer(model, {}, cfg["training"]["learning_rate"],
                              cfg["training"]["weight_decay"], None, opt_cfg)
        logits, val = model(x)[:2]
        assert logits.shape == (1, 118) and val.shape == (1, 2)
        assert torch.isfinite(logits).all() and torch.isfinite(val).all()
        opt.zero_grad()
        (logits.pow(2).mean() + val.pow(2).mean()).backward()
        opt.step()

    model_dir = ROOT / "games/castlecombo/model"
    if model_dir.exists():
        assert list(model_dir.rglob("*.bak")) == []
    fp32_path = model_dir / "castlecombo_2p.onnx"
    fp16_path = model_dir / "fp16/castlecombo_2p.onnx"
    if fp32_path.is_file():
        assert fp16_path.is_file()
        assert fp16_path.stat().st_mtime >= fp32_path.stat().st_mtime
        mpaths = (fp32_path, fp16_path)
    else:
        fp32_path = tmp_path / "castlecombo_2p.onnx"
        model.eval()
        export_onnx(model, fp32_path, 0)
        mpaths = (fp32_path,)

    for gid in VARIANTS:
        for mpath in mpaths:
            gs = eng.GameSession(gid, seed=88, model_path=str(mpath), use_filter=False)
            before = gs.get_state_dict()
            res_puct = gs.get_ai_action(simulations=16, temperature=0.0, world_cap=4)
            assert int(res_puct["action"]) in gs.get_legal_actions()
            assert gs.get_state_dict() == before
        res_gumbel = eng.GameSession(gid, seed=88, model_path=str(fp32_path), use_filter=False).get_ai_action(
            simulations=16, temperature=0.0, world_cap=4,
            search={"algorithm": "gumbel", "gumbel_num_considered": 8, "gumbel_c_visit": 50.0, "gumbel_c_scale": 0.5},
        )
        assert int(res_gumbel["action"]) >= 0

        ep = eng.run_selfplay_episode(
            gid, seed=123, model_path=str(fp32_path), simulations=8,
            world_cap=4, temperature=1.0, max_game_plies=200,
        )
        assert len(ep["samples"]) >= 18
        for smp in ep["samples"]:
            assert abs(sum(smp["z_values"])) < 1e-5
        fs = ep["final_scores"]
        bd = ep["final_score_breakdown"]
        assert len(fs) == 2 and len(bd) == 10
        assert abs(sum(bd[:5]) - fs[0]) < 1e-4 and abs(sum(bd[5:]) - fs[1]) < 1e-4


def _decode_cc_tokens(sess: eng.GameSession, perspective: int) -> dict[str, np.ndarray]:
    arr = np.asarray(sess._encode(perspective)["features"], dtype=np.float32).reshape(-1, 88)
    valid = arr[arr[:, 0] > 0.5]
    return {
        "global": valid[valid[:, 3] == 0],
        "player": valid[valid[:, 3] == 1],
        "market": valid[valid[:, 3] == 4],
        "own_cell": valid[valid[:, 3] == 5],
        "raw": arr,
    }


def _make_r9_budget_state(
    c_cards: list[int], v_cards: list[int], with_padlock: bool = False
) -> tuple[eng.GameSession, int]:
    gid = "castlecombo_e" if with_padlock else "castlecombo_base"
    s = eng.GameSession(gid, seed=42, model_path="", use_filter=False)
    p = s.current_player
    other = 1 - p
    for c in range(8):
        s._force_write_field("grid_state", [p, c], 2)
        s._force_write_field("grid_card", [p, c], 10 + c)
        s._force_write_field("grid_state", [other, c], 2)
        s._force_write_field("grid_card", [other, c], 20 + c)
    if with_padlock:
        s._force_write_field("grid_state", [p, 0], 1)
        s._force_write_field("grid_card", [p, 0], 81)
        s._force_write_field("grid_lock_key", [p, 0], 1)
    s._force_write_field("tableau_count", [p], 8)
    s._force_write_field("tableau_count", [other], 9)
    s._force_write_field("grid_h", [p], 3)
    s._force_write_field("grid_w", [p], 3)
    s._force_write_field("grid_h", [other], 3)
    s._force_write_field("grid_w", [other], 3)
    s._force_write_field("gold", [p], 5)
    s._force_write_field("keys", [p], 0)
    s._force_write_field("messenger", [], 0)
    for i, cid in enumerate(c_cards):
        s._force_write_field("castle_river", [i], cid)
    for i, cid in enumerate(v_cards):
        s._force_write_field("village_river", [i], cid)
    return s, p


def test_06_type_pool_greedy_additivity_and_anti_value_hacking() -> None:
    """Section 4 TypePool ablation: single-slot market cap, empty-cell dedup, Padlock L_rem, 3x3 shift cap, and TypePoolReadout."""
    # (a) Round-9 single-slot/single-budget market duplication: 1 vs 2 vs 3 vs 6 competitors
    r9_specs = [
        ("1", [16, 1, 1], [1, 1, 1]),
        ("2", [16, 7, 1], [1, 1, 1]),
        ("3", [16, 7, 36], [1, 1, 1]),
        ("6", [16, 7, 36], [60, 71, 51]),
    ]
    r9_sessions = {}
    base_metrics = None
    for label, cc, vc in r9_specs:
        sess, p = _make_r9_budget_state(cc, vc, with_padlock=False)
        r9_sessions[label] = (sess, p)
        tok = _decode_cc_tokens(sess, p)
        mkt = tok["market"]
        aff = float(mkt[:, 7 + 45].sum())
        reach = float(mkt[:, 7 + 63].sum())
        best_vp = float(mkt[:, 7 + 52].sum())
        mean_vp = float(mkt[:, 7 + 53].sum())
        res_sum = float(mkt[:, 7 + 56 : 7 + 60].sum())
        assert aff <= 1.0 + 1e-6 and reach <= 1.0 + 1e-6, f"{label}: aff={aff}, reach={reach}"
        if base_metrics is None:
            base_metrics = (aff, reach, best_vp, mean_vp, res_sum)
        else:
            assert aff <= base_metrics[0] + 1e-6 and reach <= base_metrics[1] + 1e-6
            assert best_vp <= base_metrics[2] + 1e-6 and mean_vp <= base_metrics[3] + 1e-6
            assert res_sum <= base_metrics[4] + 1e-6

    for with_lock in (False, True):
        s_post, p_post = _make_r9_budget_state([16, 7, 36], [60, 71, 51], with_padlock=with_lock)
        s_post.apply_action(8)
        assert s_post.get_state_dict()["players"][p_post]["tableau_count"] == 9
        tok_post = _decode_cc_tokens(s_post, p_post)
        mkt_p, own_p = tok_post["market"], tok_post["own_cell"]
        mkt_dyn = (
            float(mkt_p[:, 7 + 45 : 7 + 48].sum())
            + float(mkt_p[:, 7 + 52 : 7 + 60].sum())
            + float(mkt_p[:, 7 + 61 : 7 + 64].sum())
            + float(mkt_p[:, 7 + 65 : 7 + 67].sum())
        )
        assert mkt_dyn == 0.0, f"with_lock={with_lock}: non-zero post-R9 market dyn={mkt_dyn}"
        assert float(own_p[:, 7 + 22 : 7 + 31].sum()) == 0.0
        empty_mask = own_p[:, 7 + 0] > 0.5
        if empty_mask.any():
            assert float(own_p[empty_mask, 7 + 35].sum()) == 0.0

    # (b) Mid-game empty-cell placement preview deduplication (5+ legal cells, budget for 1 card)
    s_b = eng.GameSession("castlecombo", seed=42, model_path="", use_filter=False)
    pb = s_b.current_player
    for c in (0, 1, 3):
        s_b._force_write_field("grid_state", [pb, c], 2)
        s_b._force_write_field("grid_card", [pb, c], 10 + c)
    s_b._force_write_field("tableau_count", [pb], 3)
    s_b._force_write_field("grid_h", [pb], 2)
    s_b._force_write_field("grid_w", [pb], 2)
    s_b._force_write_field("gold", [pb], 5)
    s_b._force_write_field("keys", [pb], 0)
    s_b._force_write_field("messenger", [], 0)
    for i, cid in enumerate((16, 7, 36)):
        s_b._force_write_field("castle_river", [i], cid)
    for i, cid in enumerate((60, 71, 51)):
        s_b._force_write_field("village_river", [i], cid)
    prev_b = _decode_cc_tokens(s_b, pb)["own_cell"][:, 7 + 22 : 7 + 31]
    assert int((prev_b.sum(axis=1) > 1e-6).sum()) <= 1
    assert float(prev_b.sum()) <= 0.50 + 1e-6

    # (c) Round-9 armed Padlock single-window (L_rem = 1 vs 0) ablation
    unlk_vps = {}
    for k_locks in (1, 2, 4):
        s_c = eng.GameSession("castlecombo_e", seed=12, model_path="", use_filter=False)
        pc = s_c.current_player
        oc = 1 - pc
        for c in range(9):
            s_c._force_write_field("grid_state", [oc, c], 2)
            s_c._force_write_field("grid_card", [oc, c], c)
        s_c._force_write_field("tableau_count", [oc], 9)
        s_c._force_write_field("grid_h", [oc], 3)
        s_c._force_write_field("grid_w", [oc], 3)
        lock_cids = (81, 80, 82, 88)
        for c in range(8):
            if c == 7:
                s_c._force_write_field("grid_state", [pc, c], 1)
                s_c._force_write_field("grid_card", [pc, c], 77)
                s_c._force_write_field("grid_purse_gold", [pc, c], 0)
            elif c < 4:
                s_c._force_write_field("grid_state", [pc, c], 1)
                s_c._force_write_field("grid_card", [pc, c], lock_cids[c])
                s_c._force_write_field("grid_lock_key", [pc, c], 1 if c < k_locks else 0)
            else:
                s_c._force_write_field("grid_state", [pc, c], 2)
                s_c._force_write_field("grid_card", [pc, c], 10 + c)
        s_c._force_write_field("tableau_count", [pc], 8)
        s_c._force_write_field("grid_h", [pc], 3)
        s_c._force_write_field("grid_w", [pc], 3)
        s_c._force_write_field("gold", [pc], 0)
        s_c._force_write_field("keys", [pc], 2)
        s_c._force_write_field("village_river", [0], 76)
        s_c._force_write_field("messenger", [], 1)
        s_c.apply_action(8)
        assert s_c.get_state_dict()["phase"] == 5
        own_c = _decode_cc_tokens(s_c, pc)["own_cell"]
        assert abs(float(own_c[:, 7 + 17].sum()) - 1.0) < 1e-6
        unlk_vps[k_locks] = float(own_c[:, 7 + 33].sum()) * 15.0
        if k_locks == 4:
            s_c._force_write_field("lock_used_this_turn", [], 1)
            own_c0 = _decode_cc_tokens(s_c, pc)["own_cell"]
            assert float(own_c0[:, 7 + 17].sum()) == 0.0 and float(own_c0[:, 7 + 33].sum()) == 0.0
    assert unlk_vps[2] <= unlk_vps[1] + 1e-4 and unlk_vps[4] <= unlk_vps[1] + 1e-4

    # (d) Mutually incompatible shifting 3x3 positional cards (grid_w == 1)
    s_d = eng.GameSession("castlecombo", seed=42, model_path="", use_filter=False)
    pd = s_d.current_player
    s_d._force_write_field("grid_state", [pd, 0], 1)
    s_d._force_write_field("grid_card", [pd, 0], 7)   # Astronomer: col 0 (+8 VP)
    s_d._force_write_field("grid_state", [pd, 3], 1)
    s_d._force_write_field("grid_card", [pd, 3], 16)  # Captain: col 2 (+8 VP)
    s_d._force_write_field("tableau_count", [pd], 2)
    s_d._force_write_field("grid_h", [pd], 2)
    s_d._force_write_field("grid_w", [pd], 1)
    tok_d = _decode_cc_tokens(s_d, pd)
    assert float(tok_d["own_cell"][:, 7 + 31].sum()) * 15.0 <= 8.0 + 1e-4
    assert float(tok_d["player"][0, 7 + 61]) * 20.0 == 0.0
    s_d._force_write_field("grid_card", [pd, 0], 40)  # Spy: col 1 (+6 VP) + Captain: col 2 (+8 VP)
    tok_d2 = _decode_cc_tokens(s_d, pd)
    assert abs(float(tok_d2["own_cell"][:, 7 + 31].sum()) * 15.0 - 8.0) < 1e-4
    assert abs(float(tok_d2["player"][0, 7 + 61]) * 20.0 - 8.0) < 1e-4

    # (e) Model-layer TypePoolReadout & linear shortcut-value non-inversion check
    cfg = json.loads((ROOT / "games/castlecombo/config/train_klent.json").read_text(encoding="utf-8"))
    assert cfg["network"]["value_pool"] == "type_pool"
    meta = eng.game_metadata("castlecombo")
    torch.manual_seed(77)
    net = create_model_from_config(
        cfg["network"], input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    )
    assert net.value_pool == "type_pool"

    s_played, p_played = _make_r9_budget_state([16, 7, 36], [60, 71, 51], with_padlock=False)
    s_played.apply_action(8)
    s_zero, p_zero = _make_r9_budget_state([1, 1, 1], [1, 1, 1], with_padlock=False)

    def _shortcut_vp(sess: eng.GameSession, p: int) -> float:
        tk = _decode_cc_tokens(sess, p)
        realized = float(tk["player"][0, 7 + 39]) * 80.0
        unrealized = float(tk["market"][:, 7 + 52].sum()) * 20.0 + float(tk["own_cell"][:, 7 + 33].sum()) * 15.0
        return realized + unrealized

    sc_vals = {k: _shortcut_vp(*v) for k, v in r9_sessions.items()}
    sc_played = _shortcut_vp(s_played, p_played)
    assert sc_vals["2"] <= sc_vals["1"] + 1e-4 and sc_vals["6"] <= sc_vals["1"] + 1e-4
    assert sc_played >= sc_vals["1"] - 1e-4

    xs = [
        torch.from_numpy(np.asarray(sess._encode(p)["features"], dtype=np.float32).reshape(1, -1))
        for sess, p in (*[r9_sessions[k] for k in ("1", "2", "3", "6")], (s_played, p_played), (s_zero, p_zero))
    ]
    net.eval()
    with torch.no_grad():
        logits, vals = net(torch.cat(xs, dim=0))[:2]
    assert logits.shape == (6, 118) and vals.shape == (6, 2)
    assert torch.isfinite(logits).all() and torch.isfinite(vals).all()

    small_net = create_model_from_config(
        {**cfg["network"], "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128},
        input_dim=0, policy_dim=meta["action_space"],
        num_players=meta["num_players"], token_layout=meta["token_layout"],
    )
    train_x = torch.cat([xs[4], xs[5], xs[0]], dim=0)
    train_y = torch.tensor([[1.0, -1.0], [-1.0, 1.0], [0.9, -0.9]], dtype=torch.float32)
    opt = torch.optim.Adam(small_net.parameters(), lr=3e-3)
    small_net.train()
    for _ in range(35):
        opt.zero_grad()
        (small_net(train_x)[1] - train_y).square().mean().backward()
        opt.step()
    small_net.eval()
    with torch.no_grad():
        v_eval = small_net(torch.cat(xs[:5], dim=0))[1][:, 0].tolist()
    v1, v2, v3, v6, v_play = v_eval
    assert v2 <= v1 + 0.05 and v3 <= v1 + 0.05 and v6 <= v1 + 0.05
    assert v_play >= v1 - 0.05

