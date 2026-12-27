"""11-step acceptance checklist for Lost Ruins of Arnak (Bird & Snake Temples)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import dinoboard_engine as eng
from training.optimizer import parse_optimizer_config

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = "arnak"
TOKEN_DIM = 96
FEAT_OFFSET = 7


def _action_to_anchor_map(tl: dict) -> dict[int, int]:
    anchor_action = tl["anchor_action"]
    n_heads = int(tl["num_pointer_heads"])
    n_anc = int(tl["num_anchor_ids"])
    assert len(anchor_action) == n_anc * n_heads
    mapping: dict[int, int] = {}
    for anc in range(n_anc):
        for h in range(n_heads):
            act = int(anchor_action[anc * n_heads + h])
            if act >= 0:
                mapping[act] = anc
    return mapping


def test_01_metadata_and_configs() -> None:
    for gid in ("arnak", "arnak_bird", "arnak_snake"):
        meta = eng.game_metadata(gid)
        assert meta["num_players"] == 2
        assert meta["action_space"] == 348
        assert meta["feature_dim"] == 0
        assert meta["belief_feature_dim"] == 8192
        assert meta["belief_logit_count"] == 102
        assert meta["score_breakdown_categories"] == 6
        assert meta["has_belief_extractor"] is True
        assert meta["has_final_score_extractor"] is True

        tl = meta["token_layout"]
        assert tl["variable_tokens"] is True
        assert tl["token_positions"] is True
        assert tl["graph_sparse_mask"] is False
        assert tl["token_dim"] == TOKEN_DIM
        assert tl["token_dim"] % 8 == 0
        assert tl["num_token_types"] == 10
        assert tl["num_entity_ids"] == 176
        assert tl["num_pointer_heads"] == 2
        assert tl["num_anchor_ids"] == 178
        assert tl["relation_key_column"] == 88
        assert tl["relation_link_column"] == 89
        assert tl["relation_link_count"] == 7
        assert tl["relation_max_id"] == 96

        seq = meta["belief_sequence_layout"]
        assert seq["segments"] == 1
        assert seq["classes"] == 102

    klent_cfg = json.loads((ROOT / "games/arnak/config/train_klent.json").read_text())
    assert klent_cfg["network"]["type"] == "token_transformer"
    assert klent_cfg["network"]["anchor_embedding"] is False
    assert klent_cfg["training"]["algorithm"] == "klent"
    assert klent_cfg["training"]["klent"]["cpo"]["num_followers"] == 3
    assert parse_optimizer_config(klent_cfg["training"])["type"] == "muon"

    belief_cfg = json.loads((ROOT / "games/arnak/config/belief.json").read_text())
    assert belief_cfg["type"] == "autoregressive"
    assert belief_cfg["backbone"] == "token_transformer"
    assert belief_cfg["num_tokens"] == 128
    assert belief_cfg["token_dim"] == 64
    assert belief_cfg["card_tokens"] == 102
    assert belief_cfg["training"]["loss"] == "sequence_nll"


def test_02_dual_temple_mix_sampling() -> None:
    mix_counts = {0: 0, 1: 0}
    for seed in range(1, 41):
        st = eng.GameSession("arnak", seed=seed, model_path="", use_filter=False).get_state_dict()
        tid = int(st["temple_id"])
        assert tid in (0, 1)
        mix_counts[tid] += 1
    assert mix_counts[0] >= 12 and mix_counts[1] >= 12, f"Skewed arnak temple mix: {mix_counts}"

    for seed in range(1, 21):
        bird = eng.GameSession("arnak_bird", seed=seed, model_path="", use_filter=False).get_state_dict()
        snake = eng.GameSession("arnak_snake", seed=seed, model_path="", use_filter=False).get_state_dict()
        assert bird["temple_id"] == 0 and bird["temple_name"] == "Bird"
        assert snake["temple_id"] == 1 and snake["temple_name"] == "Snake"


def test_03_bird_vs_snake_temple_differences() -> None:
    bird = eng.GameSession("arnak_bird", seed=17, model_path="", use_filter=False)
    snake = eng.GameSession("arnak_snake", seed=17, model_path="", use_filter=False)

    b_toks = np.asarray(bird._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    s_toks = np.asarray(snake._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)

    # 1. Research track node count: Bird = 15 nodes vs Snake = 15 nodes (token_type == 3).
    b_nodes = b_toks[np.round(b_toks[:, 3]).astype(np.int32) == 3]
    s_nodes = s_toks[np.round(s_toks[:, 3]).astype(np.int32) == 3]
    assert len(b_nodes) == 15
    assert len(s_nodes) == 15

    # 2. Board site travel costs differ across Bird vs Snake temples (token_type == 2, site_feat::kTravelCost = 5..8).
    b_sites = b_toks[np.round(b_toks[:, 3]).astype(np.int32) == 2]
    s_sites = s_toks[np.round(s_toks[:, 3]).astype(np.int32) == 2]
    assert len(b_sites) == 17 and len(s_sites) == 17
    b_travel = b_sites[5:, FEAT_OFFSET + 5 : FEAT_OFFSET + 9]
    s_travel = s_sites[5:, FEAT_OFFSET + 5 : FEAT_OFFSET + 9]
    assert not np.allclose(b_travel, s_travel), "Expected Bird vs Snake discovery site travel costs to differ"

    # 3. Snake Temple Row 4 supply-idol sacrifice & rescue assistant stack.
    b_st = bird.get_state_dict()
    s_st = snake.get_state_dict()
    assert b_st["snake_rescue_count"] == 0 and b_st["snake_rescue_top"] == -1
    assert s_st["snake_rescue_count"] == 2 and s_st["snake_rescue_top"] >= 0

    # Place P0 Mag Glass on Snake Row 3 (node 6). Row 4 rescue node 8 (action 246+8=254) requires supply_idols >= 1.
    snake._force_write_field("mag_node", [0], 6)
    snake._force_write_field("supply_idols", [0], 0)
    assert 246 + 8 not in snake.get_legal_actions()

    snake._force_write_field("supply_idols", [0], 1)
    assert 246 + 8 in snake.get_legal_actions()
    snake.apply_action(246 + 8)
    after_adv = snake.get_state_dict()
    assert after_adv["players"][0]["mag_node"] == 8
    assert after_adv["players"][0]["supply_idols"] == 0
    assert after_adv["sub_phase"] == 7  # kSelectAssistant for Row 4 rescue
    rescue_legal = snake.get_legal_actions()
    assert len(rescue_legal) >= 1
    snake.apply_action(int(rescue_legal[0]))
    after = snake.get_state_dict()
    assert after["snake_rescue_count"] == 1


def test_04_six_category_scoring_and_tiebreakers() -> None:
    cats = (
        "research_vp",
        "temple_tiles_vp",
        "idols_vp",
        "guardians_vp",
        "items_artifacts_vp",
        "fear_penalty_vp",
    )
    for variant in ("arnak_bird", "arnak_snake"):
        gs = eng.GameSession(variant, seed=101, model_path="", use_filter=False)
        st = gs.get_state_dict()
        for p in range(2):
            pl = st["players"][p]
            assert sum(pl[c] for c in cats) == pl["total_vp"]

    # Verify 3-tier tiebreaker: total_vp -> lost_temple_rank -> research_vp -> draw.
    def _make_terminal():
        s = eng.GameSession("arnak_bird", seed=7, model_path="", use_filter=False)
        s._force_write_field("game_over", [], 1)
        # Clear hands/decks so items/fear VP = 0, idols = 10 each, research = 0.
        s._force_write_field("hand_count", [0], 0)
        s._force_write_field("hand_count", [1], 0)
        s._force_write_field("deck_count", [0], 0)
        s._force_write_field("deck_count", [1], 0)
        return s

    # Tier 1: total_vp (give P1 a guardian = +5 VP).
    s1 = _make_terminal()
    s1._force_write_field("player_guardian_count", [1], 1)
    assert s1.get_state_dict()["winner"] == 1

    # Tier 2: equal total_vp, earlier lost_temple_rank wins.
    # Node 14 (Lost Temple): rank 1 = 23 VP, rank 2 = 21 VP; compensate P1 with a 2 VP temple tile.
    s2 = _make_terminal()
    s2._force_write_field("mag_node", [0], 14)
    s2._force_write_field("lost_temple_rank", [0], 1)  # 23 VP
    s2._force_write_field("mag_node", [1], 14)
    s2._force_write_field("lost_temple_rank", [1], 2)  # 21 VP
    s2._force_write_field("player_temple_tiles", [1, 0], 1)  # +2 VP -> tied 33 vs 33
    st2 = s2.get_state_dict()
    assert st2["players"][0]["total_vp"] == st2["players"][1]["total_vp"]
    assert st2["winner"] == 0

    # Tier 3: equal total_vp and equal lost_temple_rank (0), higher research_vp wins.
    # Bird node 1 has mag_vp=1, node 3 has mag_vp=2; compensate P0 with 1 guardian (+5) vs P1 1 temple tile (+2)?
    # Even simpler: P0 mag_node=5 (4 VP) + 1 guardian (5 VP) = 9 VP; P1 mag_node=9 (9 VP) -> tied total_vp, P1 higher research_vp.
    s3 = _make_terminal()
    s3._force_write_field("mag_node", [0], 5)   # 4 research_vp
    s3._force_write_field("player_guardian_count", [0], 1)  # +5 -> 9
    s3._force_write_field("mag_node", [1], 9)   # 9 research_vp
    st3 = s3.get_state_dict()
    assert st3["players"][0]["total_vp"] == st3["players"][1]["total_vp"]
    assert st3["players"][1]["research_vp"] > st3["players"][0]["research_vp"]
    assert st3["winner"] == 1

    # Complete tie -> draw (-1).
    s4 = _make_terminal()
    assert s4.get_state_dict()["winner"] == -1


def test_05_encoder_anchors_and_heuristic_rule_v1() -> None:
    meta = eng.game_metadata(GAME_ID)
    a2anc = _action_to_anchor_map(meta["token_layout"])

    for variant in ("arnak_bird", "arnak_snake"):
        gs = eng.GameSession(variant, seed=55, model_path="", use_filter=False)
        for ply in range(25):
            if gs.is_terminal:
                break
            cur = gs.current_player
            legal = gs.get_legal_actions()
            assert len(legal) > 0
            enc = gs._encode(cur, True)
            feats = np.asarray(enc["features"], dtype=np.float32)
            assert feats.size % TOKEN_DIM == 0
            assert np.all(np.isfinite(feats))
            toks = feats.reshape(-1, TOKEN_DIM)
            anchors = set(int(round(a)) for a in toks[:, 2])
            for act in legal:
                if act in a2anc:
                    assert (a2anc[act] + 1) in anchors, (
                        f"[{variant}] ply={ply} action={act} missing anchor {a2anc[act] + 1}"
                    )
            h_res = gs.get_heuristic_action("rule_v1", temperature=0.0)
            h_act = int(h_res["action"] if isinstance(h_res, dict) else h_res)
            assert h_act in legal
            gs.apply_action(h_act)


def test_06_midgame_takeover_round_trip() -> None:
    for variant in ("arnak_bird", "arnak_snake"):
        for perspective in (0, 1):
            truth = eng.GameSession(variant, seed=313, model_path="", use_filter=False)
            stream = eng.GameSession(variant, seed=80000 + perspective, model_path="", use_filter=False)
            stream.apply_initial_observation(perspective, truth.extract_initial_observation(perspective))
            for ply in range(18):
                if truth.is_terminal:
                    break
                if ply in (0, 6, 12, 17) or truth.current_player == perspective:
                    init_truth = truth.extract_initial_observation(perspective)
                    init_stream = stream.extract_initial_observation(perspective)
                    assert "public_snapshot" in init_truth and "tracker_init" in init_truth
                    obs_from_truth = eng.GameSession(variant, seed=90000 + ply, model_path="", use_filter=False)
                    obs_from_truth.apply_initial_observation(perspective, init_truth)
                    obs_from_stream = eng.GameSession(variant, seed=95000 + ply, model_path="", use_filter=False)
                    obs_from_stream.apply_initial_observation(perspective, init_stream)
                    if truth.current_player == perspective:
                        assert obs_from_truth.get_legal_actions() == truth.get_legal_actions()
                        assert obs_from_stream.get_legal_actions() == truth.get_legal_actions()
                    assert stream.state_hash_for_perspective(perspective) == truth.state_hash_for_perspective(perspective)
                    assert obs_from_truth.state_hash_for_perspective(perspective) == obs_from_stream.state_hash_for_perspective(perspective)
                    assert np.array_equal(
                        np.asarray(obs_from_stream._encode(perspective, True)["features"], dtype=np.float32),
                        np.asarray(stream._encode(perspective, True)["features"], dtype=np.float32),
                    )
                    assert np.array_equal(
                        np.asarray(obs_from_stream.belief_features(perspective), dtype=np.float32),
                        np.asarray(stream.belief_features(perspective), dtype=np.float32),
                    )
                h_res = truth.get_heuristic_action("rule_v1", temperature=0.0)
                h_act = int(h_res["action"] if isinstance(h_res, dict) else h_res)
                tr = truth.apply_action_with_trace(h_act, perspective)
                stream.apply_observation(tr["action"], events=tr["events"], public_snapshot=tr["public_snapshot"])


def test_07_do_undo_and_action_consistency() -> None:
    for variant in ("arnak_bird", "arnak_snake"):
        gs = eng.GameSession(variant, seed=77, model_path="", use_filter=False)
        for _ in range(15):
            if gs.is_terminal:
                break
            gs._debug_do_undo_roundtrip(nested=2)
            legal = gs.get_legal_actions()
            gs.apply_action(int(legal[0]))


def test_08_shipped_onnx_fp32_and_fp16_search() -> None:
    fp32_main = ROOT / "games/arnak/model/arnak_2p.onnx"
    fp32_bel = ROOT / "games/arnak/model/arnak_belief_2p.onnx"
    fp16_main = ROOT / "games/arnak/model/fp16/arnak_2p.onnx"
    fp16_bel = ROOT / "games/arnak/model/fp16/arnak_belief_2p.onnx"
    if not fp32_main.is_file():
        pytest.skip("no trained arnak model deployed yet")
    for p in (fp32_main, fp32_bel, fp16_main, fp16_bel):
        assert p.is_file(), f"Missing shipped model: {p}"

    for main_p, bel_p in ((fp32_main, fp32_bel), (fp16_main, fp16_bel)):
        for variant in ("arnak", "arnak_bird", "arnak_snake"):
            gs = eng.GameSession(
                variant,
                seed=2026,
                model_path=str(main_p),
                use_filter=False,
                belief_model_path=str(bel_p),
            )
            res = gs.get_ai_action(
                simulations=8,
                world_cap=4,
                temperature=0.0,
                opponent_selection="puct",
            )
            assert int(res["action"]) in gs.get_legal_actions()
def test_09_bga_official_data_and_rules_alignment() -> None:
    # 1. Chronometer (design_id=14 -> inst_id=36) buy cost is 3 Coins (not 2).
    chrono = eng.GameSession("arnak_bird", seed=17, model_path="", use_filter=False)
    chrono._force_write_field("moon_staff_split", [], 1)  # slots 1..5 are Items
    chrono._force_write_field("card_row", [1], 36)       # Chronometer
    chrono._force_write_field("resources", [0, 0], 2)
    assert (204 + 1) not in chrono.get_legal_actions()
    chrono._force_write_field("resources", [0, 0], 3)
    assert (204 + 1) in chrono.get_legal_actions()

    # 2. L2 Site #6 (index 5): 2 Tablets + 2 Arrowheads + 1 Fear.
    l2s = eng.GameSession("arnak_bird", seed=19, model_path="", use_filter=False)
    l2s._force_write_field("site_discovered", [13], 1)
    l2s._force_write_field("site_tile", [13], 5)
    l2s._force_write_field("site_occupant", [13], -1)
    l2s._force_write_field("site_guardian", [13], -1)
    l2s._force_write_field("hand_count", [0], 0)
    l2s._force_write_field("play_area_count", [0], 0)
    l2s._force_write_field("resources", [0, 0], 4)  # 4 Coins -> 2 Planes for L2 site 13
    l2s._force_write_field("resources", [0, 2], 0)
    l2s._force_write_field("resources", [0, 3], 0)
    l2s.apply_action(212 + 13)
    while l2s.get_state_dict()["sub_phase"] == 1:  # kPayTravel
        l2s.apply_action(329)  # kActPayCoinsForPlane
    st_l2 = l2s.get_state_dict()
    assert st_l2["players"][0]["resources"][2] == 2  # 2 Tablets
    assert st_l2["players"][0]["resources"][3] == 2  # 2 Arrowheads
    assert st_l2["players"][0]["play_area_count"] == 1  # 1 Fear card

    # 3. L1 Site #6 (index 5): +2 Compasses OR Free Market Item (0 Coins, deck bottom).
    l1s = eng.GameSession("arnak_bird", seed=23, model_path="", use_filter=False)
    l1s._force_write_field("moon_staff_split", [], 1)  # slot 1 is Item
    l1s._force_write_field("card_row", [1], 37)       # Aeroplane (design 15, buy_cost=4)
    l1s._force_write_field("site_discovered", [5], 1)
    l1s._force_write_field("site_tile", [5], 5)
    l1s._force_write_field("site_occupant", [5], -1)
    l1s._force_write_field("site_guardian", [5], -1)
    l1s._force_write_field("hand_count", [0], 0)
    l1s._force_write_field("resources", [0, 0], 2)  # 2 Coins -> 1 Plane for L1 site 5 -> 0 Coins left
    deck_before = l1s.get_state_dict()["players"][0]["deck_count"]
    l1s.apply_action(212 + 5)
    if l1s.get_state_dict()["sub_phase"] == 1:
        l1s.apply_action(329)  # kActPayCoinsForPlane
    assert l1s.get_state_dict()["sub_phase"] == 14  # kBinaryChoice (kBinarySiteL1_6)
    assert 336 in l1s.get_legal_actions() and 337 in l1s.get_legal_actions()
    l1s.apply_action(337)  # Choose Free Item
    assert l1s.get_state_dict()["sub_phase"] == 4   # kSelectMarketCard
    assert (204 + 1) in l1s.get_legal_actions()     # 4-Coin Aeroplane is free (0 Coins)
    l1s.apply_action(204 + 1)
    st_l1 = l1s.get_state_dict()
    assert st_l1["players"][0]["resources"][0] == 0
    assert st_l1["players"][0]["deck_count"] == deck_before + 1

    # 4. Bird track: 2P bonus slots on {3,4,6,7,8,10,11} + edge 11 -> 12.
    bird = eng.GameSession("arnak_bird", seed=29, model_path="", use_filter=False)
    b_nbc = bird.extract_initial_observation(0)["public_snapshot"]["node_bonus_count"][1::2]
    assert [i for i, c in enumerate(b_nbc) if c > 0] == [3, 4, 6, 7, 8, 10, 11]
    bird._force_write_field("mag_node", [0], 11)
    bird._force_write_field("resources", [0, 0], 1)
    bird._force_write_field("resources", [0, 2], 1)
    bird._force_write_field("resources", [0, 3], 1)
    bird._force_write_field("resources", [0, 4], 0)
    assert (246 + 12) in bird.get_legal_actions()
    bird.apply_action(246 + 12)
    assert bird.get_state_dict()["players"][0]["mag_node"] == 12

    # 5. Snake track: 15 nodes (0..14), 2P bonus slots, 9->11 (1 Tab + 1 Jew), 9->12,
    #    Row 6 (11,12) independent tiles, Row 7 (13) shared 2-tile choice, Lost Temple = 14.
    snake = eng.GameSession("arnak_snake", seed=31, model_path="", use_filter=False)
    s_nbc = snake.extract_initial_observation(0)["public_snapshot"]["node_bonus_count"][1::2]
    assert s_nbc[:15] == [0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 2, 0]
    assert s_nbc[15:] == [0, 0, 0]

    snake._force_write_field("mag_node", [0], 9)
    for r in range(5):
        snake._force_write_field("resources", [0, r], 0)
    snake._force_write_field("resources", [0, 2], 1)  # 1 Tablet
    snake._force_write_field("resources", [0, 4], 1)  # 1 Jewel
    assert (246 + 11) in snake.get_legal_actions()
    assert (246 + 12) not in snake.get_legal_actions()
    snake._force_write_field("resources", [0, 1], 1)  # 1 Compass
    snake._force_write_field("resources", [0, 2], 3)  # 3 Tablets
    snake._force_write_field("resources", [0, 4], 0)
    assert (246 + 12) in snake.get_legal_actions()

    # Row 6 (node 11) resolves its single tile immediately (no kSelectResearchBonus).
    snake._force_write_field("resources", [0, 2], 1)
    snake._force_write_field("resources", [0, 4], 1)
    snake.apply_action(246 + 11)
    s_after_11 = snake.get_state_dict()
    s_nbc_11 = snake.extract_initial_observation(0)["public_snapshot"]["node_bonus_count"][1::2]
    assert s_after_11["players"][0]["mag_node"] == 11
    assert s_nbc_11[11] == 0
    assert s_nbc_11[12] == 1
    if s_after_11["sub_phase"] in (6, 2):  # kResourceUpgrade / kExileCard from bonus tile
        snake.apply_action(328)
    snake._force_write_field("sub_phase", [], 0)
    snake._force_write_field("main_action_done", [], 0)
    snake._force_write_field("current_player", [], 0)
    snake._force_write_field("turn_owner", [], 0)

    # Row 7 (node 13) triggers kSelectResearchBonus (2 tiles -> pick 1, leaving 1).
    snake._force_write_field("resources", [0, 0], 1)
    snake._force_write_field("resources", [0, 2], 1)
    snake._force_write_field("resources", [0, 3], 1)
    assert (246 + 13) in snake.get_legal_actions()
    snake.apply_action(246 + 13)
    s_after_13 = snake.get_state_dict()
    assert s_after_13["players"][0]["mag_node"] == 13
    assert s_after_13["sub_phase"] == 10  # kSelectResearchBonus
    bonus_acts = [a for a in snake.get_legal_actions() if 342 <= a <= 347]
    assert len(bonus_acts) >= 1
    snake.apply_action(bonus_acts[0])
    assert snake.extract_initial_observation(0)["public_snapshot"]["node_bonus_count"][1::2][13] == 1

    # Row 8 Lost Temple is node 14 (23 VP for rank 1).
    lt = eng.GameSession("arnak_snake", seed=37, model_path="", use_filter=False)
    lt._force_write_field("mag_node", [0], 14)
    lt._force_write_field("lost_temple_rank", [0], 1)
    assert lt.get_state_dict()["players"][0]["research_vp"] == 23
