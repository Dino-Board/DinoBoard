"""Playbook unit & gatekeeper tests for Twilight Struggle engine, 96-dim encoder, belief, ONNX MCTS, and configs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import dinoboard_engine as eng
from training.model import (
    TokenTransformerAutoregressiveBeliefNet,
    TokenTransformerPVNet,
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
)

ROOT = Path(__file__).resolve().parents[2]
TS_CONFIG_DIR = ROOT / "games" / "twilightstruggle" / "config"

TOKEN_DIM = 96
HEADER_DIM = 4
TOK_GLOBAL = 0
TOK_REGION = 1
TOK_PLAYER = 2
TOK_COUNTRY = 3
TOK_HAND_CARD = 4
TOK_MACRO_CARD = 5

# Card IDs (1..110) matching ts_core/ts/constants.hpp
CID_ASIA_SCORING = 1
CID_DUCK_AND_COVER = 4
CID_MARSHALL_PLAN = 23
CID_CONTAINMENT = 25
CID_UN_INTERVENTION = 32
CID_SALT_NEGOTIATIONS = 43
CID_MISSILE_ENVY = 49
CID_WE_WILL_BURY_YOU = 50
CID_CAMP_DAVID_ACCORDS = 65
CID_VOICE_OF_AMERICA = 74
CID_ALLIANCE_FOR_PROGRESS = 78
CID_KAL_007 = 89
CID_THE_CAMBRIDGE_FIVE = 104
REGION_SCORING_CIDS = (1, 2, 3, 37, 38, 79, 81)

# Country IDs (0..83)
C_WEST_GERMANY = 7
C_FRANCE = 8
C_ITALY = 10
C_EAST_GERMANY = 14
C_IRAN = 25
C_THAILAND = 36


def _setup_ar_session(
    *,
    seed: int = 101,
    turn: int = 10,
    action_round: int = 7,
    defcon: int = 2,
    hand_cids: list[int],
    write_reverse: bool = False,
) -> eng.GameSession:
    s = eng.GameSession("twilightstruggle", seed=seed)
    s._force_write_field("current_phase", [], 2)  # Phase::ACTION_ROUND
    s._force_write_field("turn", [], turn)
    s._force_write_field("action_round", [], action_round)
    s._force_write_field("phasing_player", [], 1)  # Player::US
    s._force_write_field("current_player", [], 0)  # seat 0 = US
    s._force_write_field("defcon", [], defcon)
    s._force_write_field("us_space_track", [], 0)
    s._force_write_field("ussr_space_track", [], 0)
    s._force_write_field("persistent_effects_lo", [], 0)
    s._force_write_field("persistent_effects_hi", [], 0)
    s._force_write_field("china_card_holder", [], 0)  # Player::NONE
    s._force_write_field("china_card_playable", [], 0)
    s._force_write_field("forced_card_player", [], 0)
    s._force_write_field("forced_card_id", [], 0)

    # Clear active context stack to SELECT_CARD for US
    s._force_write_field("ctx_stack_depth", [], 0)
    for k in range(6):
        for j in range(17):
            s._force_write_field("ctx_scalars", [k, j], 0)
        for j in range(14):
            s._force_write_field("ctx_bitwords", [k, j], 0)
    s._force_write_field("ctx_scalars", [0, 0], 1)  # Player::US
    s._force_write_field("ctx_scalars", [0, 1], 1)  # DecisionType::SELECT_CARD

    # Clear hands and place non-hand cards in public discard so MacroCard stays deterministic
    hand_set = set(hand_cids)
    for idx in range(110):
        s._force_write_field("hand_secret", [0, idx], 0)
        s._force_write_field("hand_secret", [1, idx], 0)
        s._force_write_field("card_public_zone", [idx], 0 if (idx + 1) in hand_set else 4)

    ordered = list(reversed(hand_cids)) if write_reverse else list(hand_cids)
    for cid in ordered:
        s._force_write_field("hand_secret", [0, cid - 1], 1)

    s._force_write_field("hand_count", [0], len(hand_cids))
    s._force_write_field("unknown_hand_count", [0], len(hand_cids))
    s._force_write_field("hand_count", [1], 1)
    s._force_write_field("unknown_hand_count", [1], 1)

    # Deterministic country influence changes to exercise order-invariance on board targets too
    country_writes = [
        ("countries_us", C_WEST_GERMANY, 3),
        ("countries_ussr", C_WEST_GERMANY, 4),
        ("countries_us", C_ITALY, 2),
        ("countries_ussr", C_ITALY, 2),
        ("countries_us", C_FRANCE, 1),
        ("countries_ussr", C_IRAN, 2),
        ("countries_us", C_THAILAND, 2),
    ]
    if write_reverse:
        country_writes = list(reversed(country_writes))
    for fname, cidx, val in country_writes:
        s._force_write_field(fname, [cidx], val)
    return s


def test_1_relation_bias_nonzero_graph_edges():
    meta = eng.game_metadata("twilightstruggle")
    tl = meta["token_layout"]
    assert tl["token_dim"] == 96
    assert tl["relation_key_column"] == 87
    assert tl["relation_link_column"] == 88
    assert tl["relation_link_count"] == 8
    assert tl["relation_max_id"] == 92

    key_col = tl["relation_key_column"]
    link_col = tl["relation_link_column"]
    link_cnt = tl["relation_link_count"]

    s = eng.GameSession("twilightstruggle", seed=77)
    states_checked = 0
    saw_country_country = False
    saw_country_region = False
    saw_card_country = False
    saw_card_region = False

    # Step through initial Headline into Action Rounds across multiple turns/plies
    for ply in range(60):
        if s.is_terminal:
            break
        if ply in (0, 2, 10, 25, 50):
            p = max(0, s.current_player)
            toks = np.asarray(s._encode(p)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
            toks = toks[toks[:, 0] == 1.0]
            keys = toks[:, key_col].astype(np.int64)
            links = toks[:, link_col : link_col + link_cnt].astype(np.int64)
            types = toks[:, 3].astype(np.int64)

            assert np.all((keys >= 0) & (keys <= tl["relation_max_id"]))
            assert np.all((links >= 0) & (links <= tl["relation_max_id"]))

            # [T, T] symmetric link match matrix: (links_i == key_j) + (links_j == key_i) for non-zero IDs
            fwd = (
                (links[:, None, :] == keys[None, :, None])
                & (keys[None, :, None] > 0)
                & (links[:, None, :] > 0)
            ).any(axis=2)
            edge_mat = fwd.astype(np.int32) + fwd.T.astype(np.int32)
            np.fill_diagonal(edge_mat, 0)

            is_reg = types == TOK_REGION
            is_cty = types == TOK_COUNTRY
            is_card = (types == TOK_HAND_CARD) | (types == TOK_MACRO_CARD)

            if edge_mat[np.ix_(is_cty, is_cty)].sum() > 0:
                saw_country_country = True
            if edge_mat[np.ix_(is_cty, is_reg)].sum() > 0:
                saw_country_region = True
            if is_card.any() and edge_mat[np.ix_(is_card, is_cty)].sum() > 0:
                saw_card_country = True
            if is_card.any() and edge_mat[np.ix_(is_card, is_reg)].sum() > 0:
                saw_card_region = True
            states_checked += 1

        legal = s.get_legal_actions()
        s.apply_action(legal[ply % len(legal)])

    assert states_checked >= 3
    assert saw_country_country, "Expected non-zero RelationBias edges for Country <-> Neighbor Country"
    assert saw_country_region, "Expected non-zero RelationBias edges for Country <-> Region"
    assert saw_card_country, "Expected non-zero RelationBias edges for Card <-> Country"
    assert saw_card_region, "Expected non-zero RelationBias edges for Card <-> Region"


def test_2_three_layer_per_card_facts_and_order_invariance():
    # Turn 10 AR6 -> 2 ARs remaining, DEFCON 2, 1 Space Race slot:
    #   - 2 DEFCON-2 suicide cards compete for 1 Space slot (WE_WILL_BURY_YOU 4op > DUCK_AND_COVER 3op)
    #   - 2 normal US event cards compete for 1 remaining AR (MARSHALL_PLAN 4op > CONTAINMENT 3op)
    cids = [CID_DUCK_AND_COVER, CID_MARSHALL_PLAN, CID_CONTAINMENT, CID_WE_WILL_BURY_YOU]
    s_fwd = _setup_ar_session(seed=201, turn=10, action_round=6, defcon=2, hand_cids=cids, write_reverse=False)
    s_rev = _setup_ar_session(seed=201, turn=10, action_round=6, defcon=2, hand_cids=cids, write_reverse=True)

    toks_fwd = np.asarray(s_fwd._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    toks_rev = np.asarray(s_rev._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    assert toks_fwd.shape == toks_rev.shape

    hand_fwd = toks_fwd[toks_fwd[:, 3] == TOK_HAND_CARD]
    hand_rev = toks_rev[toks_rev[:, 3] == TOK_HAND_CARD]
    assert len(hand_fwd) == len(cids)

    by_cid = {int(row[1]) - 85 + 1: row for row in hand_fwd}
    assert set(by_cid.keys()) == set(cids)

    # Layer 1: Independent facts (cols 4..50) remain faithfully populated on ALL candidate cards
    for cid in cids:
        row = by_cid[cid]
        assert row[4] > 0.0, f"cid={cid}: printed_ops zeroed"
        assert row[5] > 0.0, f"cid={cid}: eff_ops zeroed"
        assert row[13] == 1.0, f"cid={cid}: can_space should be 1.0 (ops>=2 at space track 0)"
        assert row[16] != 0.0, f"cid={cid}: raw_independent_yield zeroed"
        assert row[17] == 1.0, f"cid={cid}: my_hand_flag should be 1.0"

    assert by_cid[CID_MARSHALL_PLAN][12] == 1.0  # can_event
    assert by_cid[CID_CONTAINMENT][12] == 1.0    # can_event
    assert by_cid[CID_DUCK_AND_COVER][14] == 1.0  # is_defcon2_suicide
    assert by_cid[CID_WE_WILL_BURY_YOU][14] == 1.0
    assert by_cid[CID_MARSHALL_PLAN][14] == 0.0
    assert by_cid[CID_CONTAINMENT][14] == 0.0

    # Layer 2 [51..54] & Layer 3 [55]: Budget winner vs non-winner separation
    assert float(hand_fwd[:, 51].sum()) == pytest.approx(2.0)  # 1 space slot + 1 remaining AR
    assert float(hand_fwd[:, 52].sum()) == pytest.approx(1.0)  # 1 space slot
    assert by_cid[CID_WE_WILL_BURY_YOU][52] == 1.0 and by_cid[CID_WE_WILL_BURY_YOU][51] == 1.0
    assert by_cid[CID_DUCK_AND_COVER][52] == 0.0 and by_cid[CID_DUCK_AND_COVER][51] == 0.0
    assert by_cid[CID_DUCK_AND_COVER][54] == 1.0 and by_cid[CID_DUCK_AND_COVER][55] == 0.0
    assert by_cid[CID_MARSHALL_PLAN][51] == 1.0 and by_cid[CID_MARSHALL_PLAN][55] > 0.0
    assert by_cid[CID_CONTAINMENT][51] == 0.0 and by_cid[CID_CONTAINMENT][55] == 0.0

    # Order invariance: per-card features and global/player Layer-3 planned yield are bit-identical
    for ent in hand_fwd[:, 1]:
        assert np.array_equal(hand_fwd[hand_fwd[:, 1] == ent], hand_rev[hand_rev[:, 1] == ent])
    assert np.array_equal(toks_fwd[toks_fwd[:, 3] == TOK_GLOBAL], toks_rev[toks_rev[:, 3] == TOK_GLOBAL])
    assert np.array_equal(toks_fwd[toks_fwd[:, 3] == TOK_PLAYER], toks_rev[toks_rev[:, 3] == TOK_PLAYER])


def test_3_three_layer_hoarding_budget_cap_ablation():
    # Regime A: Turn 10 AR7 (rem_ars=1) — hoarding 1 vs 2 vs 4 high-value non-suicide US events
    normal_pool = [CID_MARSHALL_PLAN, CID_VOICE_OF_AMERICA, CID_CONTAINMENT, CID_CAMP_DAVID_ACCORDS]
    base_card_yield = base_player_yield = base_global_yield = None
    for n_cards in (1, 2, 4):
        s = _setup_ar_session(
            seed=301, turn=10, action_round=7, defcon=2, hand_cids=normal_pool[:n_cards]
        )
        toks = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
        hand = toks[toks[:, 3] == TOK_HAND_CARD]
        me_tok = toks[toks[:, 3] == TOK_PLAYER][0]
        glb_tok = toks[toks[:, 3] == TOK_GLOBAL][0]

        assert len(hand) == n_cards
        assert np.all(hand[:, 4] > 0.0) and np.all(hand[:, 16] > 0.0)
        assert float(hand[:, 51].sum()) == pytest.approx(1.0)  # sum(in_budget_plan) strictly capped at 1

        card_yield_sum = float(hand[:, 55].sum())
        player_yield = float(me_tok[71])
        global_yield = float(glb_tok[86])
        assert card_yield_sum > 0.0
        if base_card_yield is None:
            base_card_yield, base_player_yield, base_global_yield = (
                card_yield_sum,
                player_yield,
                global_yield,
            )
        else:
            assert card_yield_sum == pytest.approx(base_card_yield, abs=1e-6)
            assert player_yield == pytest.approx(base_player_yield, abs=1e-6)
            assert global_yield == pytest.approx(base_global_yield, abs=1e-6)

    # Regime B: DEFCON 2, 1 Space Race slot — hoarding 1 vs 2 vs 4 DEFCON-2 suicide cards
    suicide_pool = [CID_WE_WILL_BURY_YOU, CID_KAL_007, CID_DUCK_AND_COVER, CID_MISSILE_ENVY]
    base_sp_yield = base_sp_player = base_sp_global = None
    for n_cards in (1, 2, 4):
        s = _setup_ar_session(
            seed=302, turn=10, action_round=1, defcon=2, hand_cids=suicide_pool[:n_cards]
        )
        toks = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
        hand = toks[toks[:, 3] == TOK_HAND_CARD]
        me_tok = toks[toks[:, 3] == TOK_PLAYER][0]
        glb_tok = toks[toks[:, 3] == TOK_GLOBAL][0]

        assert len(hand) == n_cards
        assert np.all(hand[:, 14] == 1.0)  # all marked is_defcon2_suicide in Layer 1
        assert float(hand[:, 52].sum()) == pytest.approx(1.0)  # card_in_space capped at 1
        assert float(hand[:, 51].sum()) == pytest.approx(1.0)  # card_in_budget capped at 1
        assert float(hand[:, 54].sum()) == pytest.approx(float(n_cards - 1))  # unmitigated suicides

        sp_yield_sum = float(hand[:, 55].sum())
        player_yield = float(me_tok[71])
        global_yield = float(glb_tok[86])
        assert sp_yield_sum == pytest.approx(0.1, abs=1e-6)
        if base_sp_yield is None:
            base_sp_yield, base_sp_player, base_sp_global = sp_yield_sum, player_yield, global_yield
        else:
            assert sp_yield_sum == pytest.approx(base_sp_yield, abs=1e-6)
            assert player_yield == pytest.approx(base_sp_player, abs=1e-6)
            assert global_yield == pytest.approx(base_sp_global, abs=1e-6)


def test_4_belief_and_pv_models_params_and_onnx_mcts_smoke(tmp_path: Path):
    stage1 = json.loads((TS_CONFIG_DIR / "train_12m_stage1_cpo_klent.json").read_text(encoding="utf-8"))
    belief_cfg = json.loads((TS_CONFIG_DIR / "belief.json").read_text(encoding="utf-8"))
    meta = eng.game_metadata("twilightstruggle")

    pv_net = create_model_from_config(
        stage1["network"],
        input_dim=meta["feature_dim"],
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    ).eval()
    belief_net = create_belief_model_from_config(
        belief_cfg,
        input_dim=meta["belief_feature_dim"],
        output_dim=meta["belief_logit_count"],
        sequence_layout=meta["belief_sequence_layout"],
    ).eval()

    assert meta["belief_feature_dim"] == 12288
    assert belief_cfg["token_dim"] == 96
    assert belief_cfg["num_tokens"] == 128
    assert isinstance(pv_net, TokenTransformerPVNet)
    assert isinstance(belief_net, TokenTransformerAutoregressiveBeliefNet)
    assert belief_cfg["num_layers"] == 5
    assert stage1["network"]["num_layers"] == 9
    assert belief_cfg["num_layers"] < stage1["network"]["num_layers"]

    pv_params = sum(p.numel() for p in pv_net.parameters())
    belief_params = sum(p.numel() for p in belief_net.parameters())
    assert 10_000_000 <= pv_params <= 15_000_000, f"Expected ~12M PV params, got {pv_params}"
    assert belief_params < pv_params, f"Expected belief_params ({belief_params}) < pv_params ({pv_params})"

    pv_onnx = tmp_path / "ts_pv.onnx"
    belief_onnx = tmp_path / "ts_belief.onnx"
    export_onnx(pv_net, pv_onnx, meta["feature_dim"])
    export_belief_onnx(belief_net, belief_onnx, meta["belief_feature_dim"])
    assert pv_onnx.is_file() and belief_onnx.is_file()

    sess = eng.GameSession(
        "twilightstruggle",
        seed=7,
        model_path=str(pv_onnx),
        belief_model_path=str(belief_onnx),
    )
    legal = set(sess.get_legal_actions())
    res = sess.get_ai_action(simulations=16, world_cap=8)
    assert res["action"] in legal
    visits = res["stats"]["root_action_visits"]
    assert len(visits) > 0 and sum(visits) >= 16


def test_5_three_stage_and_search_config_redlines():
    s0 = json.loads((TS_CONFIG_DIR / "train_12m_stage0_warmstart.json").read_text(encoding="utf-8"))
    s1 = json.loads((TS_CONFIG_DIR / "train_12m_stage1_cpo_klent.json").read_text(encoding="utf-8"))
    s2 = json.loads((TS_CONFIG_DIR / "train_12m_stage2_puct800.json").read_text(encoding="utf-8"))
    online = json.loads((TS_CONFIG_DIR / "online_search.json").read_text(encoding="utf-8"))
    web = json.loads((TS_CONFIG_DIR / "web.json").read_text(encoding="utf-8"))

    # Stage 0 redlines
    t0 = s0["training"]
    assert t0["ema"] is None
    assert "klent_q_warmstart" in t0 and t0["klent_q_warmstart"]["zero_init_q"] is True
    assert t0["algorithm"] == "alphazero"
    assert t0["mcts_selfplay_overrides"]["opponent_selection"] == "puct"
    assert t0["mcts_selfplay_overrides"]["search"]["algorithm"] == "puct"

    # Stage 1 redlines
    t1 = s1["training"]
    k1 = t1["klent"]
    cpo1 = k1["cpo"]
    alpha = float(k1["alpha"])
    assert t1["algorithm"] == "klent"
    assert 0.010 <= alpha <= 0.030
    assert 0.60 <= float(k1["beta"]) <= 0.85
    assert k1["epochs"] == 1
    assert k1["minibatch_size"] == 4096
    assert 0.20 <= float(t1["belief_target_replay_ratio"]) <= 0.30
    assert 1.5 * alpha <= float(cpo1["kl_to_leader"]) <= 2.5 * alpha
    assert 1.0 not in [float(x) for x in cpo1["follower_alpha_scales"]]
    assert float(t1["ema"]["decay"]) == pytest.approx(0.995)
    assert t1["mcts_eval_overrides"]["simulations"] >= 2000
    assert t1["selfplay_concurrency"]["eval_leaf_batch_size"] == 16
    assert float(s1["heuristic_guidance"]["initial_ratio"]) == 0.0

    # Stage 2 redlines
    t2 = s2["training"]
    assert t2["algorithm"] == "alphazero"
    assert t2["mcts_selfplay_overrides"]["search"]["algorithm"] == "puct"
    assert t2["mcts_selfplay_overrides"]["simulations"] == 800
    assert t2["mcts_selfplay_overrides"]["opponent_selection"] == "mmd:0.30:6.0"
    assert t2["steps"] > t1["steps"]
    assert t2["lr_schedule"]["start_step"] == t1["steps"] + 1
    assert float(t2["learning_rate"]) == pytest.approx(float(t1["lr_schedule"]["lr_min"]))
    assert float(t2["target_replay_ratio"]) < 1.0

    # web.json & online_search.json redlines
    for prof_name in ("web_expert", "web_casual", "analysis"):
        assert web[prof_name]["simulations"] == 100
        assert web[prof_name]["search"] == {}
    assert online["profiles"]["default"]["opponent_selection"] == "mmd:0.20:4.0"
    assert online["profiles"]["gumbel_tuned_ref"]["opponent_selection"] == "mmd:0.20:4.0"
    assert online["profiles"]["gumbel_tuned_ref"]["time_limit_ms"] == 0


def test_6_uncapped_influence_deficit_and_log1p():
    deficits = []
    opp_infs = []
    log1p_opps = []
    for opp_val in (15, 25, 35):
        s = _setup_ar_session(seed=601, hand_cids=[CID_MARSHALL_PLAN])
        s._force_write_field("countries_us", [C_ITALY], 0)
        s._force_write_field("countries_ussr", [C_ITALY], opp_val)
        toks = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
        cty = toks[(toks[:, 3] == TOK_COUNTRY) & (toks[:, 1] == float(1 + C_ITALY))][0]
        opp_infs.append(float(cty[5]))
        deficits.append(float(cty[11]))
        log1p_opps.append(float(cty[37]))

    assert deficits[0] > 2.0, f"Expected uncapped deficit > 2.0 at opp=15, got {deficits[0]}"
    assert opp_infs[0] < opp_infs[1] < opp_infs[2]
    assert deficits[0] < deficits[1] < deficits[2]
    assert log1p_opps[0] < log1p_opps[1] < log1p_opps[2]


def test_7_se_asia_final_scoring_chernobyl_and_shuttle_diplomacy():
    # 1. SE Asia Final Scoring delta == 0.0 even when US controls Thailand
    s = _setup_ar_session(seed=701, turn=10, hand_cids=[CID_MARSHALL_PLAN])
    s._force_write_field("countries_us", [C_THAILAND], 2)
    s._force_write_field("countries_ussr", [C_THAILAND], 0)
    toks = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    se_asia = toks[(toks[:, 3] == TOK_REGION) & (toks[:, 1] == float(195 + 6))][0]
    assert se_asia[11] > 0.0  # live SE Asia scoring delta > 0
    assert se_asia[23] == 1.0  # Thailand controlled by US (me)
    assert se_asia[12] == 0.0  # Turn-10 Final Scoring delta strictly 0.0

    # 2. Chernobyl active on Middle East (r=2): bit 39 (hi bit 7) + region 2 (hi bits 8..10)
    s._force_write_field("persistent_effects_hi", [], (1 << 7) | (2 << 8))
    toks_ch = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    glb_ch = toks_ch[toks_ch[:, 3] == TOK_GLOBAL][0]
    assert glb_ch[84] == 1.0
    assert glb_ch[85] == pytest.approx(3.0 / 6.0)
    regs_ch = {int(r[1]) - 195: r for r in toks_ch[toks_ch[:, 3] == TOK_REGION]}
    assert regs_ch[2][50] == 1.0
    for other_r in (0, 1, 3, 4, 5):
        assert regs_ch[other_r][50] == 0.0
    ctys_ch = {int(c[1]) - 1: c for c in toks_ch[toks_ch[:, 3] == TOK_COUNTRY]}
    assert ctys_ch[C_IRAN][53] == 1.0
    assert ctys_ch[C_WEST_GERMANY][53] == 0.0

    # 3. Shuttle Diplomacy changes scored USSR BG/country counts on Asia (r=1) & Middle East (r=2)
    s_sd = _setup_ar_session(seed=702, turn=6, hand_cids=[CID_MARSHALL_PLAN])
    s_sd._force_write_field("countries_ussr", [C_IRAN], 3)      # USSR controls Iran (ME BG)
    s_sd._force_write_field("countries_ussr", [C_THAILAND], 2)  # USSR controls Thailand (Asia BG)
    s_sd._force_write_field("countries_us", [C_THAILAND], 0)
    toks_no_sd = np.asarray(s_sd._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    regs_no_sd = {int(r[1]) - 195: r for r in toks_no_sd[toks_no_sd[:, 3] == TOK_REGION]}

    s_sd._force_write_field("persistent_effects_lo", [], 1 << 21)  # SHUTTLE_DIPLOMACY_ACTIVE
    toks_sd = np.asarray(s_sd._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    regs_sd = {int(r[1]) - 195: r for r in toks_sd[toks_sd[:, 3] == TOK_REGION]}

    for r in (1, 2):
        assert regs_sd[r][24] == pytest.approx(regs_no_sd[r][24] - 1.0 / 6.0)
        assert regs_sd[r][22] == pytest.approx(regs_no_sd[r][22] - 1.0 / 10.0)
        assert regs_sd[r][38] == pytest.approx(regs_no_sd[r][38])  # raw USSR BGs unchanged
        assert regs_no_sd[r][32] == 0.0 and regs_sd[r][32] == 1.0
        assert regs_no_sd[r][51] == 0.0 and regs_sd[r][51] == 1.0


def test_8_own_known_bridge_ctx_bitwords_and_last_play_deltas():
    # OWN_KNOWN, LAST_PLAY country deltas, and ctx_bitwords (node_count & visited_nodes)
    s = _setup_ar_session(seed=801, hand_cids=[CID_MARSHALL_PLAN, CID_CONTAINMENT])
    s._force_write_field("card_public_zone", [CID_MARSHALL_PLAN - 1], 2)  # kPubZoneHandUSKnown
    s._force_write_field("last_play_own_delta", [0, C_WEST_GERMANY], 3)
    s._force_write_field("last_play_other_delta", [1, C_IRAN], -2)
    s._force_write_field("ctx_bitwords", [0, 4], 1 << C_WEST_GERMANY)          # visited_nodes
    s._force_write_field("ctx_bitwords", [0, 8], 2 << (C_WEST_GERMANY * 2))    # node_count = 2

    toks = np.asarray(s._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    cards = {int(c[1]) - 85 + 1: c for c in toks[toks[:, 3] == TOK_HAND_CARD]}
    assert cards[CID_MARSHALL_PLAN][17] == 1.0 and cards[CID_MARSHALL_PLAN][34] == 1.0
    assert cards[CID_CONTAINMENT][17] == 1.0 and cards[CID_CONTAINMENT][34] == 0.0

    ctys = {int(c[1]) - 1: c for c in toks[toks[:, 3] == TOK_COUNTRY]}
    assert ctys[C_WEST_GERMANY][42] == pytest.approx(0.75)  # last_play_own_delta[me] / 4
    assert ctys[C_IRAN][41] == pytest.approx(-0.5)          # last_play_other_delta[opp] / 4
    assert ctys[C_WEST_GERMANY][33] == 1.0                  # visited_nodes
    assert ctys[C_WEST_GERMANY][38] == pytest.approx(1.0)   # node_count / 2

    # Geopolitical Bridge / Chokepoint score on initial setup gateways (Iran & East Germany)
    s0 = eng.GameSession("twilightstruggle", seed=77)
    toks0 = np.asarray(s0._encode(0)["features"], dtype=np.float32).reshape(-1, TOKEN_DIM)
    ctys0 = {int(c[1]) - 1: c for c in toks0[toks0[:, 3] == TOK_COUNTRY]}
    assert ctys0[C_IRAN][57] > 0.0 and ctys0[C_IRAN][58] > 0.0
    assert ctys0[C_EAST_GERMANY][59] > 0.0 and ctys0[C_EAST_GERMANY][60] > 0.0


def test_9_belief_96d_features_and_deductions():
    # 1. 96-dim Belief Features (12,288) & Token 110 unseen-pool composition histograms
    s0 = eng.GameSession("twilightstruggle", seed=77)
    bf0 = np.asarray(s0.belief_features(0), dtype=np.float32)
    assert len(bf0) == 12288
    assert np.all(np.isfinite(bf0))
    g110 = bf0.reshape(128, 96)[110]
    assert g110[32] > 0.0                    # unseen_scoring_cnt
    assert np.all(g110[64:75] > 0.0)         # ops tiers, sides, defcon_dropper, war, hand_disruptor, one_time

    # 2. Cambridge Five (#104) excludes US scoring cards; SALT (#43) recovery preserves exclusions
    s = eng.GameSession("twilightstruggle", seed=77)
    for _ in range(20):
        if s._read_field("current_phase", []) == 2:
            break
        s.apply_action(s.get_legal_actions()[0])

    s._force_write_field("hand_secret", [0, CID_SALT_NEGOTIATIONS - 1], 1)
    s._force_write_field("card_public_zone", [CID_SALT_NEGOTIATIONS - 1], 0)
    s._force_write_field("deck_secret", [CID_SALT_NEGOTIATIONS - 1], 0)
    s._force_write_field("card_public_zone", [CID_DUCK_AND_COVER - 1], 4)  # Discard
    s._force_write_field("hand_secret", [0, CID_DUCK_AND_COVER - 1], 0)
    s._force_write_field("hand_secret", [1, CID_DUCK_AND_COVER - 1], 0)
    s._force_write_field("deck_secret", [CID_DUCK_AND_COVER - 1], 0)
    s._force_write_field("hand_count", [0], s._read_field("hand_count", [0]) + 1)
    s._force_write_field("unknown_hand_count", [0], s._read_field("unknown_hand_count", [0]) + 1)

    obs_ussr = eng.GameSession("twilightstruggle", seed=77)
    obs_ussr.apply_initial_observation(1, s.extract_initial_observation(1))

    def step_both(act: int):
        tr = s.apply_action_with_trace(act, 1)
        obs_ussr.apply_observation(act, events=tr["events"], public_snapshot=tr["public_snapshot"])
        return tr

    step_both(CID_THE_CAMBRIDGE_FIVE - 1)
    tr_c5 = step_both(110)  # Trigger Event
    assert any(ev["kind"] == "cambridge_five_reveal" for ev in tr_c5["events"])
    assert obs_ussr.get_belief_snapshot()["excl_us_checksum"] == sum(REGION_SCORING_CIDS)
    bf_c5 = np.asarray(obs_ussr.belief_features(1), dtype=np.float32).reshape(128, 96)
    for sc in REGION_SCORING_CIDS:
        assert bf_c5[sc - 1, 48] == 1.0

    # If US had a scoring card, complete USSR's 1-influence placement from Cambridge Five
    if s.current_player == 1:
        step_both(s.get_legal_actions()[0])
    assert s.current_player == 0

    step_both(CID_SALT_NEGOTIATIONS - 1)
    step_both(110)  # Trigger Event
    tr_salt = step_both(CID_DUCK_AND_COVER - 1)
    assert any(ev["kind"] == "salt_retrieve" for ev in tr_salt["events"])
    assert obs_ussr.get_belief_snapshot()["excl_us_checksum"] == sum(REGION_SCORING_CIDS)

    # 3. Quagmire <2 effective-op hard deduction via non-forced scoring play on AR1..7
    sq = eng.GameSession("twilightstruggle", seed=77)
    for _ in range(20):
        if sq._read_field("current_phase", []) == 2:
            break
        sq.apply_action(sq.get_legal_actions()[0])
    sq.apply_action(8)    # Vietnam Revolts -> Event
    sq.apply_action(110)  # switches cleanly to US AR1

    for idx in range(110):
        if sq._read_field("hand_secret", [0, idx]) == 1:
            sq._force_write_field("hand_secret", [0, idx], 0)
            sq._force_write_field("card_public_zone", [idx], 4)
    sq._force_write_field("deck_secret", [CID_ASIA_SCORING - 1], 0)
    sq._force_write_field("deck_secret", [CID_UN_INTERVENTION - 1], 0)
    sq._force_write_field("hand_secret", [0, CID_UN_INTERVENTION - 1], 1)
    sq._force_write_field("card_public_zone", [CID_UN_INTERVENTION - 1], 0)
    sq._force_write_field("hand_secret", [0, CID_ASIA_SCORING - 1], 1)
    sq._force_write_field("card_public_zone", [CID_ASIA_SCORING - 1], 0)
    sq._force_write_field("hand_count", [0], 2)
    sq._force_write_field("unknown_hand_count", [0], 2)
    sq._force_write_field("persistent_effects_lo", [], 1 << 14)  # QUAGMIRE_ACTIVE

    obs_q = eng.GameSession("twilightstruggle", seed=77)
    obs_q.apply_initial_observation(1, sq.extract_initial_observation(1))
    tr_q = sq.apply_action_with_trace(CID_ASIA_SCORING - 1, 1)
    obs_q.apply_observation(CID_ASIA_SCORING - 1, events=tr_q["events"], public_snapshot=tr_q["public_snapshot"])
    snap_q = obs_q.get_belief_snapshot()
    assert any(ev["kind"] == "trap_no_2op" for ev in tr_q["events"])
    assert snap_q["trap_no_2op_us"] == 1
    assert snap_q["max_ops_us"] == 1
    assert snap_q["soft_max_ops_us"] == 1
    assert snap_q["excl_us_checksum"] > 0
    bf_q = np.asarray(obs_q.belief_features(1), dtype=np.float32).reshape(128, 96)
    assert bf_q[CID_MARSHALL_PLAN - 1, 48] == 1.0

    # 4. ITSL Grandmaster multi-turn hand-reading signals:
    #    - f[50..52] full-game seen history (beyond 15-event sliding window) & f[92] burial tell
    #    - f[93] Non-BG domination unlock & f[94] neglected domination tell
    #    - f[95] China Card non-Asia choke / space-exhausted-at-DEFCON2 + g[5] AR8 + Event[56..61]
    s_i = eng.GameSession("twilightstruggle", seed=77)
    for _ in range(20):
        if s_i._read_field("current_phase", []) == 2:
            break
        s_i.apply_action(s_i.get_legal_actions()[0])
    s_i.apply_action(8)    # Vietnam Revolts -> Event (USSR AR1)
    s_i.apply_action(110)  # switches cleanly to US AR1
    s_i._force_write_field("countries_us", [C_WEST_GERMANY], 4)
    s_i._force_write_field("countries_ussr", [C_WEST_GERMANY], 0)
    s_i._force_write_field("countries_us", [C_ITALY], 2)
    s_i._force_write_field("countries_ussr", [C_ITALY], 0)
    s_i._force_write_field("countries_us", [C_FRANCE], 2)
    s_i._force_write_field("countries_ussr", [C_FRANCE], 0)
    s_i._force_write_field("countries_us", [9], 1)   # Spain/Portugal
    s_i._force_write_field("countries_ussr", [9], 0)
    s_i._force_write_field("countries_us", [13], 0)  # Austria = Non-BG in Europe
    s_i._force_write_field("countries_ussr", [13], 0)
    s_i._force_write_field("china_card_holder", [], 1)  # Player::US
    s_i._force_write_field("china_card_playable", [], 1)
    s_i._force_write_field("card_public_zone", [5], 6)  # China Card ongoing
    s_i._force_write_field("hand_secret", [0, CID_CONTAINMENT - 1], 1)
    s_i._force_write_field("card_public_zone", [CID_CONTAINMENT - 1], 0)
    s_i._force_write_field("deck_secret", [CID_CONTAINMENT - 1], 0)

    obs_i = eng.GameSession("twilightstruggle", seed=77)
    obs_i.apply_initial_observation(1, s_i.extract_initial_observation(1))

    def step_i(act: int):
        tr = s_i.apply_action_with_trace(act, 1)
        obs_i.apply_observation(act, events=tr["events"], public_snapshot=tr["public_snapshot"])
        return tr

    # US AR1: Play Containment (#25) for Influence Ops into Austria (Non-BG in Europe, id=13 -> slot 116+13=129)
    step_i(CID_CONTAINMENT - 1)
    step_i(112)  # OPS_INFLUENCE mode
    for _ in range(3):
        if s_i.current_player == 0 and (116 + 13) in s_i.get_legal_actions():
            step_i(116 + 13)
    while s_i.current_player == 0:
        step_i(s_i.get_legal_actions()[0])

    snap_i = obs_i.get_belief_snapshot()
    assert snap_i["non_bg_inf_us"][0] >= 1
    assert snap_i["ar_elsewhere_dom_us"][0] >= 1
    bf_i = np.asarray(obs_i.belief_features(1), dtype=np.float32).reshape(128, 96)
    assert bf_i[2 - 1, 93] == 1.0            # Europe Scoring Non-BG domination unlock tell
    assert bf_i[2 - 1, 94] > 0.0             # Europe Scoring neglected domination tell
    assert bf_i[113, 56] == 1.0              # Event token: was_non_bg_target
    assert bf_i[113, 59] == 1.0              # Event token: opp_dominated_any_unscored_region

    # USSR AR2: advance back to US AR2
    while s_i.current_player == 1:
        step_i(s_i.get_legal_actions()[0])

    # US AR2: Play The China Card (#6) for Influence in Europe (Spain/Portugal=9 -> slot 116+9=125 -> choke!)
    step_i(5)    # China Card (idx 5)
    step_i(112)  # OPS_INFLUENCE mode
    while s_i.current_player == 0:
        leg = s_i.get_legal_actions()
        step_i((116 + 9) if (116 + 9) in leg else leg[0])

    snap_c = obs_i.get_belief_snapshot()
    assert snap_c["china_choke_us"] == 1
    bf_c = np.asarray(obs_i.belief_features(1), dtype=np.float32).reshape(128, 96)
    assert bf_c[62 - 1, 95] == 1.0           # Lone Gunman (US DEFCON-2 suicide)
    assert bf_c[17 - 1, 95] == 1.0           # De Gaulle Leads France (USSR card = painful for US)
    assert bf_c[CID_MARSHALL_PLAN - 1, 95] == 0.0  # Marshall Plan (US card = not painful for US)
    assert bf_c[113, 57] == 1.0              # Event token: was_china_choke_play

    # Full-game seen history beyond 15-event window + Turn 3 burial tell f[92]
    for _ in range(18):
        obs_i.apply_observation(
            0,
            events=[{"kind": "card_play", "payload": {"actor": 1, "card_id": 4, "use": 1, "turn": 2, "ar": 3, "defcon": 4, "vp_delta": 0}}],
            public_snapshot={},
        )
    s_i._force_write_field("turn", [], 3)
    s_i._force_write_field("card_public_zone", [CID_CONTAINMENT - 1], 0)
    s_i._force_write_field("card_public_zone", [10 - 1], 0)  # Blockade (USSR Early War)
    s_i._force_write_field("hand_secret", [1, 10 - 1], 0)
    s_i._force_write_field("card_public_zone", [11 - 1], 0)  # Korean War (USSR Early War)
    s_i._force_write_field("hand_secret", [1, 11 - 1], 0)
    s_i._force_write_field("card_public_zone", [22 - 1], 0)  # Independent Reds (US Early War)
    s_i._force_write_field("hand_secret", [1, 22 - 1], 0)
    obs_i.apply_observation(
        0,
        events=[{"kind": "turn_deal", "payload": {"turn": 3, "held_us": 2, "held_ussr": 0, "dealt_us": 8, "dealt_ussr": 8, "china_holder": 1, "china_playable": 0, "defcon": 4}}],
        public_snapshot=s_i.extract_initial_observation(1)["public_snapshot"],
    )
    bf_t3 = np.asarray(obs_i.belief_features(1), dtype=np.float32).reshape(128, 96)
    assert bf_t3[CID_CONTAINMENT - 1, 50] > 0.0   # Still remembered despite >15 events since Turn 1
    assert bf_t3[CID_CONTAINMENT - 1, 51] > 0.0
    unseen_me_early = [i for i in range(110) if bf_t3[i, 0] == 1.0 and bf_t3[i, 15] == 1.0 and bf_t3[i, 18] == 1.0 and bf_t3[i, 50] == 0.0 and bf_t3[i, 21] == 0.0]
    unseen_opp_early = [i for i in range(110) if bf_t3[i, 0] == 1.0 and bf_t3[i, 15] == 1.0 and bf_t3[i, 19] == 1.0 and bf_t3[i, 50] == 0.0 and bf_t3[i, 21] == 0.0 and bf_t3[i, 26] == 0.0]
    assert unseen_me_early and unseen_opp_early
    assert bf_t3[unseen_me_early[0], 92] > bf_t3[unseen_opp_early[0], 92]

    # Space-exhausted-at-DEFCON2 f[95] & Global g[5] AR8 fix
    s_ar8 = _setup_ar_session(turn=9, action_round=7, defcon=2, hand_cids=[CID_UN_INTERVENTION])
    s_ar8._force_write_field("persistent_effects_lo", [], 1 << 27)  # NORTH_SEA_OIL_ACTIVE
    s_ar8._force_write_field("persistent_effects_hi", [], 1 << 11)  # SPACE_US_ATTEMPT_1
    obs_ar8 = eng.GameSession("twilightstruggle", seed=101)
    obs_ar8.apply_initial_observation(1, s_ar8.extract_initial_observation(1))
    bf_ar8 = np.asarray(obs_ar8.belief_features(1), dtype=np.float32).reshape(128, 96)
    assert np.isclose(bf_ar8[110, 5], 1.0 / 8.0)  # AR8 gives 1 remaining AR on AR7
    assert bf_ar8[62 - 1, 95] == 1.0              # Space-exhausted-at-DEFCON2 hand-choke tell
