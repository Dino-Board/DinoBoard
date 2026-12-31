"""Information completeness, 2D RelationBias, high-level feature sensitivity audit,
and CPO-KLENT + autoregressive sequence_nll belief dry-run tests for Arnak."""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

import dinoboard_engine as eng
from training.belief_train import _train_belief_step_sequence
from training.cpo import CpoFollowerHeads, parse_cpo_config
from training.klent import KlentQHead, KlentTrainer, parse_klent_config
from training.model import (
    AuxHead,
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
)
from training.pipeline import _parse_arnak_ai_benchmark, pad_token_rows, rows_to_tensor, score_margin_targets

ROOT = Path(__file__).resolve().parents[2]
GAME_ID = "arnak"
TOKEN_DIM = 96
FEAT_OFFSET = 7


def _encode_tokens(sess: eng.GameSession, perspective: int, *, use_tracker: bool = True) -> np.ndarray:
    feats = np.asarray(sess._encode(perspective, use_tracker)["features"], dtype=np.float32)
    assert feats.size % TOKEN_DIM == 0
    return feats.reshape(-1, TOKEN_DIM)


def test_relation_bias_real_net_and_onnx_parity(tmp_path: Path) -> None:
    meta = eng.game_metadata(GAME_ID)
    tl = meta["token_layout"]
    cfg = json.loads((ROOT / "games/arnak/config/train_klent.json").read_text())

    torch.manual_seed(17)
    model = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=tl,
    ).eval()

    rel_builder = model.bias_builder.builders["relation"]
    with torch.no_grad():
        torch.nn.init.normal_(rel_builder.relation_bias, std=0.25)

    for variant in ("arnak_bird", "arnak_snake"):
        gs = eng.GameSession(variant, seed=42, model_path="", use_filter=False)
        for _ in range(6):
            if gs.is_terminal:
                break
            legal = gs.get_legal_actions()
            gs.apply_action(int(legal[0]))

        raw = np.asarray(gs._encode(gs.current_player, True)["features"], dtype=np.float32)
        padded = pad_token_rows([raw], TOKEN_DIM)
        tok = torch.from_numpy(padded).view(1, -1, TOKEN_DIM)
        valid = tok[:, :, 0] > 0.5
        kinds = model.type_onehot[tok[:, :, 3].long()] * valid.unsqueeze(-1).to(tok.dtype)
        bias, count = rel_builder.compute_bias_and_count(tok, kinds)
        assert float(count.sum().item()) > 0.0, f"[{variant}] expected non-zero RelationBias edges"
        assert torch.any(bias != 0.0)

    onnx_path = tmp_path / "arnak_rel_check.onnx"
    export_onnx(model, onnx_path, 0)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    gs_cmp = eng.GameSession("arnak_snake", seed=123, model_path="", use_filter=False)
    raw = np.asarray(gs_cmp._encode(0, True)["features"], dtype=np.float32)
    padded = pad_token_rows([raw], TOKEN_DIM)
    with torch.no_grad():
        t_pol, t_val = model(torch.from_numpy(padded))
    o_pol, o_val = sess.run(None, {"features": padded})
    np.testing.assert_allclose(t_pol.numpy(), o_pol, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(t_val.numpy(), o_val, atol=1e-4, rtol=1e-4)


def test_high_level_strategy_feature_sensitivity() -> None:
    # 1. Un-overcome Guardian potential VP swing (kOccupiedUnovercomeGuardians / kGuardianFearSwingVp / kUnrealizedPotentialVp).
    g0 = eng.GameSession("arnak_bird", seed=11, model_path="", use_filter=False)
    g0._force_write_field("site_discovered", [5], 1)
    g0._force_write_field("site_tile", [5], 0)
    g0._force_write_field("site_occupant", [5], 0)
    g0._force_write_field("site_guardian", [5], -1)
    t_no_guard = _encode_tokens(g0, 0)
    p0_no_guard = t_no_guard[np.round(t_no_guard[:, 3]).astype(np.int32) == 1][0]

    g1 = eng.GameSession("arnak_bird", seed=11, model_path="", use_filter=False)
    g1._force_write_field("site_discovered", [5], 1)
    g1._force_write_field("site_tile", [5], 0)
    g1._force_write_field("site_occupant", [5], 0)
    g1._force_write_field("site_guardian", [5], 0)
    t_with_guard = _encode_tokens(g1, 0)
    p0_with_guard = t_with_guard[np.round(t_with_guard[:, 3]).astype(np.int32) == 1][0]

    assert p0_no_guard[FEAT_OFFSET + 43] == 0.0
    assert p0_with_guard[FEAT_OFFSET + 43] > 0.0
    assert p0_with_guard[FEAT_OFFSET + 44] != p0_no_guard[FEAT_OFFSET + 44]
    assert p0_with_guard[FEAT_OFFSET + 47] != p0_no_guard[FEAT_OFFSET + 47]

    # 2. Snake Temple Row 4 supply-idol readiness flag (player_feat::kSnakeRow4IdolReady).
    sn = eng.GameSession("arnak_snake", seed=21, model_path="", use_filter=False)
    sn._force_write_field("mag_node", [0], 6)
    sn._force_write_field("supply_idols", [0], 0)
    p0_no_idol = _encode_tokens(sn, 0)[1]
    assert p0_no_idol[FEAT_OFFSET + 17] == 0.0

    sn._force_write_field("supply_idols", [0], 1)
    p0_has_idol = _encode_tokens(sn, 0)[1]
    assert p0_has_idol[FEAT_OFFSET + 17] == 1.0
    assert p0_has_idol[FEAT_OFFSET + 47] > p0_no_idol[FEAT_OFFSET + 47]

    # 3. Moon Staff flanking market exile imminent flag (market_feat::kMoonStaffExileImminent = 34).
    ms = eng.GameSession("arnak_bird", seed=31, model_path="", use_filter=False)
    ms._force_write_field("moon_staff_split", [], 1)
    m_toks_1 = _encode_tokens(ms, 0)
    m_toks_1 = m_toks_1[np.round(m_toks_1[:, 3]).astype(np.int32) == 5]
    imminent_1 = [int(round(float(x))) for x in m_toks_1[:6, FEAT_OFFSET + 34]]
    assert imminent_1 == [1, 1, 0, 0, 0, 0]

    ms._force_write_field("moon_staff_split", [], 3)
    m_toks_3 = _encode_tokens(ms, 0)
    m_toks_3 = m_toks_3[np.round(m_toks_3[:, 3]).astype(np.int32) == 5]
    imminent_3 = [int(round(float(x))) for x in m_toks_3[:6, FEAT_OFFSET + 34]]
    assert imminent_3 == [0, 0, 1, 1, 0, 0]

    # 4. Bought-to-deck-bottom ordered cohort signal (card_feat zone known_deck + kDeckDistFromTopNorm / kIsExactKnownCohort).
    truth_buy = eng.GameSession("arnak_bird", seed=41, model_path="", use_filter=False)
    truth_buy._force_write_field("resources", [0, 0], 10)  # Give P0 enough coins to buy market item
    obs_buy = eng.GameSession("arnak_bird", seed=941, model_path="", use_filter=False)
    obs_buy.apply_initial_observation(0, truth_buy.extract_initial_observation(0))
    toks_before = _encode_tokens(obs_buy, 0, use_tracker=True)
    known_deck_before = toks_before[
        (np.round(toks_before[:, 3]).astype(np.int32) == 7) & (toks_before[:, FEAT_OFFSET + 5] > 0.5)
    ]

    # Find a legal market buy for an item slot (205..209 -> slots 1..5).
    buy_act = next(a for a in truth_buy.get_legal_actions() if 205 <= a <= 209)
    step = truth_buy.apply_action_with_trace(buy_act, 0)
    obs_buy.apply_observation(step["action"], events=step["events"], public_snapshot=step["public_snapshot"])
    toks_after = _encode_tokens(obs_buy, 0, use_tracker=True)
    known_deck_after = toks_after[
        (np.round(toks_after[:, 3]).astype(np.int32) == 7) & (toks_after[:, FEAT_OFFSET + 5] > 0.5)
    ]
    assert len(known_deck_after) == len(known_deck_before) + 1
    assert np.any(known_deck_after[:, FEAT_OFFSET + 37] > 0.5)  # kIsExactKnownCohort == 1.0
    assert np.any(known_deck_after[:, FEAT_OFFSET + 36] > 0.0)  # kDeckDistFromTopNorm > 0

    # 5. Belief tracker opponent hand prior (card_feat zone opp_belief + kOppHandBeliefProb > 0).
    obs_p1 = eng.GameSession("arnak_bird", seed=51, model_path="", use_filter=False)
    init_p1 = obs_p1.extract_initial_observation(1)
    # Seed observer (P1) with tracker knowing P0 (opp) has card instance 0 in hand (via hand_known_flat) and/or priors.
    tk = dict(init_p1["tracker_init"])
    hk = list(tk["hand_known_flat"])
    hk[0 * 102 + 0] = 1  # P0 holds P0 basic card 0
    tk["hand_known_flat"] = hk
    init_p1["tracker_init"] = tk

    view_p1 = eng.GameSession("arnak_bird", seed=951, model_path="", use_filter=False)
    view_p1.apply_initial_observation(1, init_p1)
    t_no_trk = _encode_tokens(view_p1, 1, use_tracker=False)
    t_with_trk = _encode_tokens(view_p1, 1, use_tracker=True)
    opp_bel_no = t_no_trk[(np.round(t_no_trk[:, 3]).astype(np.int32) == 7) & (t_no_trk[:, FEAT_OFFSET + 6] > 0.5)]
    opp_bel_yes = t_with_trk[(np.round(t_with_trk[:, 3]).astype(np.int32) == 7) & (t_with_trk[:, FEAT_OFFSET + 6] > 0.5)]
    assert len(opp_bel_no) == 0
    assert len(opp_bel_yes) >= 1
    assert np.any(opp_bel_yes[:, FEAT_OFFSET + 39] > 0.5)


def test_cpo_klent_and_autoregressive_belief_dry_run(tmp_path: Path) -> None:
    meta = eng.game_metadata(GAME_ID)
    tl = meta["token_layout"]
    klent_file = json.loads((ROOT / "games/arnak/config/train_klent.json").read_text())
    belief_file = json.loads((ROOT / "games/arnak/config/belief.json").read_text())

    # 1. CPO-KLENT + ScoreHead 1-step gradient dry-run on real Arnak episodes.
    torch.manual_seed(7)
    net = create_model_from_config(
        klent_file["network"],
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=tl,
    )
    kcfg = parse_klent_config(klent_file["training"])
    assert kcfg.cpo is not None
    q_head = KlentQHead(net, meta["action_space"], zero_init=kcfg.zero_init_q)
    cpo_heads = CpoFollowerHeads(
        net,
        num_followers=kcfg.cpo.num_followers,
        action_space=meta["action_space"],
        num_players=meta["num_players"],
        with_q_heads=True,
        zero_init_q=kcfg.zero_init_q,
        init_noise_std=kcfg.cpo.init_noise_std,
    )
    sc_cfg = klent_file["training"]["score_head"]
    score_head = AuxHead(net.embedding_dim, meta["num_players"])
    params = (
        list(net.parameters())
        + list(q_head.parameters())
        + list(cpo_heads.parameters())
        + list(score_head.parameters())
    )
    opt = torch.optim.AdamW(params, lr=1e-4)

    # Harvest 4 quick real episodes (1 leader mirror + 3 follower vs leader, capped at 10 plies each).
    pv_shipped_path = ROOT / "games/arnak/model/arnak_2p.onnx"
    if pv_shipped_path.is_file():
        shipped_onnx = str(pv_shipped_path)
    else:
        pv_tmp = tmp_path / "arnak_pv_dryrun.onnx"
        net.eval()
        export_onnx(net, pv_tmp, 0)
        net.train()
        shipped_onnx = str(pv_tmp)
    episodes = []
    specs = [(-1, None, False), (0, 0, True), (1, 1, True), (2, 0, True)]
    for idx, (agent_id, latest_seat, opp_leader) in enumerate(specs):
        ep = eng.run_selfplay_episode(
            game_id=GAME_ID,
            seed=1000 + idx,
            model_path=shipped_onnx,
            simulations=0,
            temperature=1.0,
            max_game_plies=10,
        )
        for s in ep["samples"]:
            s.setdefault("behavior_logp", -1.5)
            s.setdefault("behavior_value", 0.0)
            s["policy_sampled"] = True
        episodes.append({
            "samples": ep["samples"],
            "terminal_z_values": [1.0, -1.0] if idx % 2 == 0 else [-1.0, 1.0],
            "final_scores": ep.get("final_scores", [35.0, 30.0]),
            "latest_seat": latest_seat,
            "cpo_agent_id": agent_id,
            "cpo_opp_is_leader": opp_leader,
        })

    trainer = KlentTrainer(
        kcfg,
        num_players=meta["num_players"],
        action_space=meta["action_space"],
        device=torch.device("cpu"),
        features_to_tensor=lambda rows: rows_to_tensor(pad_token_rows(rows, TOKEN_DIM), torch.device("cpu")),
        score_head=score_head,
        score_loss_weight=float(sc_cfg["loss_weight"]),
        score_targets=lambda ep, seat: score_margin_targets(
            ep["final_scores"], seat, meta["num_players"], float(sc_cfg["scale"]), team_2v2=False
        ),
        variable_token_dim=TOKEN_DIM,
        amp_mode="off",
    )
    metrics = trainer.update(net, q_head, opt, episodes, step=1, grad_clip_norm=1.0, cpo_heads=cpo_heads)
    assert np.isfinite(metrics["q_loss"])
    assert np.isfinite(metrics["value_loss"])
    assert np.isfinite(metrics["cpo_f_loss"])
    assert np.isfinite(metrics["score_loss"])
    assert np.isfinite(metrics["cpo_gamma"])

    # 2. Autoregressive TokenTransformerBeliefNet + sequence_nll 1-step dry-run on real belief samples.
    seq_layout = meta["belief_sequence_layout"]
    b_net = create_belief_model_from_config(
        belief_file,
        input_dim=meta["belief_feature_dim"],
        output_dim=meta["belief_logit_count"],
        sequence_layout=seq_layout,
    )
    b_opt = torch.optim.AdamW(b_net.parameters(), lr=1e-3)

    bel_shipped_path = ROOT / "games/arnak/model/arnak_belief_2p.onnx"
    if bel_shipped_path.is_file():
        bel_onnx = str(bel_shipped_path)
    else:
        b_tmp = tmp_path / "arnak_belief_dryrun.onnx"
        b_net.eval()
        export_belief_onnx(b_net, b_tmp, meta["belief_feature_dim"])
        b_net.train()
        bel_onnx = str(b_tmp)

    ep_b = eng.run_selfplay_episode(
        game_id=GAME_ID,
        seed=2026,
        model_path=shipped_onnx,
        belief_model_path=bel_onnx,
        simulations=4,
        world_cap=2,
        temperature=1.0,
        max_game_plies=16,
    )
    bs_list = [bs for bs in ep_b["belief_samples"] if int(np.asarray(bs["hand_counts"], dtype=np.int32).sum()) > 0]
    assert len(bs_list) >= 2
    bs0 = bs_list[0]
    rows = eng.belief_sequence_training_rows(
        102,
        1,
        np.asarray(bs0["remaining"], dtype=np.int32)[None, :],
        np.asarray(bs0["hand_counts"], dtype=np.int32)[None, :, :],
    )
    assert rows["target"].shape[0] == int(np.asarray(bs0["hand_counts"], dtype=np.int32).sum())

    buf = deque(
        (
            np.asarray(bs["features"], dtype=np.float32),
            bs["hand_counts"],
            bs["remaining"],
            bs["alive_per_opp"],
        )
        for bs in bs_list[:8]
    )
    loss_val, unif_val = _train_belief_step_sequence(
        b_net, b_opt, buf, layout=seq_layout, batch_size=4, batches_per_step=1, grad_clip=1.0
    )
    assert np.isfinite(loss_val) and np.isfinite(unif_val) and loss_val > 0.0

def test_three_layer_per_card_facts_and_order_invariance() -> None:
    """Section-4 check: Layer-1 facts vs Layer-2/3 greedy budget & hand-order invariance."""

    def _setup_competing_state(
        hand_order: list[int],
        market_order: list[int] | None = None,
    ) -> eng.GameSession:
        gs = eng.GameSession("arnak_bird", seed=106, model_path="", use_filter=False)
        gs._force_write_field("current_player", [], 0)
        gs._force_write_field("turn_owner", [], 0)
        gs._force_write_field("passed", [0], 0)
        gs._force_write_field("round", [], 4)
        gs._force_write_field("sub_phase", [], 0)
        gs._force_write_field("main_action_done", [], 0)
        gs._force_write_field("free_archaeologists", [0], 0)
        gs._force_write_field("deck_count", [0], 0)
        gs._force_write_field("moon_staff_split", [], 1)  # slot 0=Artifact, slots 1..5=Items
        for r, v in enumerate([4, 3, 1, 0, 0]):  # 4 Coins, 3 Compasses, 1 Tablet
            gs._force_write_field("resources", [0, r], int(v))
        # Own ready silver Outfitter (#11): discounts market buy by 1
        gs._force_write_field("player_assistant_count", [0], 1)
        gs._force_write_field("player_assistants", [0, 0], 11)
        gs._force_write_field("player_assistant_gold", [0, 0], 0)
        gs._force_write_field("player_assistant_exhausted", [0, 0], 0)
        # Slot 0: Artifact(cost 4 Compass); Slots 1..2: Items(cost 4 Coin); Slots 3..5: empty
        slots = market_order if market_order is not None else [77, 37, 44, -1, -1, -1]
        for slot, cid in enumerate(slots):
            gs._force_write_field("card_row", [slot], int(cid))
        gs._force_write_field("hand_count", [0], len(hand_order))
        for i, cid in enumerate(hand_order):
            gs._force_write_field("hand", [0, i], int(cid))
        return gs

    cid_a, cid_b = 80, 85  # Coconut Flask (direct_vp=1.5) vs Ornate Hammer (direct_vp=2.2)
    gs_ab = _setup_competing_state([cid_a, cid_b], [77, 37, 44, -1, -1, -1])
    gs_ba = _setup_competing_state([cid_b, cid_a], [77, 44, 37, -1, -1, -1])

    toks_ab = _encode_tokens(gs_ab, 0, use_tracker=False)
    toks_ba = _encode_tokens(gs_ba, 0, use_tracker=False)

    # Hand cards: both playable in Layer-1, but only 1 selected by greedy 1-Tablet budget in Layer-2/3.
    cards_ab = toks_ab[np.round(toks_ab[:, 3]).astype(np.int32) == 7]
    hand_ab = cards_ab[cards_ab[:, FEAT_OFFSET + 0] > 0.5]
    assert len(hand_ab) == 2
    # Layer 1: both have kPlayablePrimaryNow(40)==1.0 and non-zero static effect flags/profile (20:36)
    np.testing.assert_allclose(hand_ab[:, FEAT_OFFSET + 40], 1.0, atol=1e-6)
    assert float(hand_ab[0, FEAT_OFFSET + 20 : FEAT_OFFSET + 36].sum()) > 0.0
    assert float(hand_ab[1, FEAT_OFFSET + 20 : FEAT_OFFSET + 36].sum()) > 0.0
    # Layer 2 & 3: kPlanPlaySelected(43) sums to 1.0; kPlannedYieldVp(45) > 0 ONLY on selected card
    assert float(hand_ab[:, FEAT_OFFSET + 43].sum()) == pytest.approx(1.0)
    sel_mask = hand_ab[:, FEAT_OFFSET + 43] > 0.5
    assert int(sel_mask.sum()) == 1
    assert float(hand_ab[sel_mask, FEAT_OFFSET + 45][0]) > 0.0
    assert float(hand_ab[~sel_mask, FEAT_OFFSET + 45][0]) == pytest.approx(0.0)

    # Market slots: slots 1 & 2 compete for 4 Coins; slot 0 needs Outfitter #11 discount (3 < 4 Compasses)
    mkt_ab = toks_ab[np.round(toks_ab[:, 3]).astype(np.int32) == 5]
    assert float(mkt_ab[0, FEAT_OFFSET + 35]) == pytest.approx(0.0)  # kMeCanBuyNow == 0.0
    assert float(mkt_ab[0, FEAT_OFFSET + 40]) == pytest.approx(1.0)  # kMeCanBuyViaAssistant == 1.0
    assert float(mkt_ab[1, FEAT_OFFSET + 35]) == pytest.approx(1.0)
    assert float(mkt_ab[2, FEAT_OFFSET + 35]) == pytest.approx(1.0)
    assert float(mkt_ab[1:3, FEAT_OFFSET + 38].sum()) == pytest.approx(1.0)  # kPlanBuySelected
    mkt_sel = mkt_ab[1:3, FEAT_OFFSET + 38] > 0.5
    assert float(mkt_ab[1:3][mkt_sel, FEAT_OFFSET + 41][0]) > 0.0  # kPlannedYieldVp > 0 on selected
    assert float(mkt_ab[1:3][~mkt_sel, FEAT_OFFSET + 41][0]) == pytest.approx(0.0)

    # Order invariance: [cid_a, cid_b] vs [cid_b, cid_a] and market slots [37, 44] vs [44, 37] matched by entity_id (col 1).
    cards_ba = toks_ba[np.round(toks_ba[:, 3]).astype(np.int32) == 7]
    hand_ba = cards_ba[cards_ba[:, FEAT_OFFSET + 0] > 0.5]
    by_ent_ab = {int(round(float(row[1]))): row for row in hand_ab}
    by_ent_ba = {int(round(float(row[1]))): row for row in hand_ba}
    assert set(by_ent_ab.keys()) == set(by_ent_ba.keys()) and len(by_ent_ab) == 2
    for eid, row_ab in by_ent_ab.items():
        row_ba = by_ent_ba[eid]
        np.testing.assert_allclose(row_ab[FEAT_OFFSET : FEAT_OFFSET + 46], row_ba[FEAT_OFFSET : FEAT_OFFSET + 46], atol=1e-6)

    mkt_ba = toks_ba[np.round(toks_ba[:, 3]).astype(np.int32) == 5]
    mkt_ent_ab = {int(round(float(row[1]))): row for row in mkt_ab[:3]}
    mkt_ent_ba = {int(round(float(row[1]))): row for row in mkt_ba[:3]}
    assert set(mkt_ent_ab.keys()) == set(mkt_ent_ba.keys()) and len(mkt_ent_ab) == 3
    for eid, row_ab in mkt_ent_ab.items():
        row_ba = mkt_ent_ba[eid]
        for col in (35, 38, 39, 40, 41):
            assert float(row_ab[FEAT_OFFSET + col]) == pytest.approx(float(row_ba[FEAT_OFFSET + col]), abs=1e-6)

    p0_ab = toks_ab[np.round(toks_ab[:, 3]).astype(np.int32) == 1][0]
    p0_ba = toks_ba[np.round(toks_ba[:, 3]).astype(np.int32) == 1][0]
    assert float(p0_ab[FEAT_OFFSET + 47]) == pytest.approx(float(p0_ba[FEAT_OFFSET + 47]), abs=1e-6)


def test_type_pool_greedy_budget_no_value_hacking_ablation() -> None:
    """Phase P7-C final ablation gate: verify greedy shared-budget deduplication and
    R5 horizon cutoff prevent type_pool sum-pooling Value Hacking and endgame cliff inversions.
    """
    import copy

    def _set_res(gs: eng.GameSession, p: int, res: list[int]) -> None:
        for r, v in enumerate(res):
            gs._force_write_field("resources", [p, r], int(v))

    def _set_hand(gs: eng.GameSession, p: int, cids: list[int]) -> None:
        gs._force_write_field("hand_count", [p], len(cids))
        for i, cid in enumerate(sorted(cids)):
            gs._force_write_field("hand", [p, i], int(cid))

    def _set_play(gs: eng.GameSession, p: int, cids: list[int]) -> None:
        gs._force_write_field("play_area_count", [p], len(cids))
        for i, cid in enumerate(sorted(cids)):
            gs._force_write_field("play_area", [p, i], int(cid))

    # --- (1a) Hand redundant 1-Tablet artifacts competing for 1 Tablet in R5 (round == 4) ---
    art_ids = [78, 80, 88, 77]  # Designs 56, 58, 66, 55 (1-Tablet Artifacts, descending net score)
    card_plan_sums: list[tuple[float, float, np.ndarray]] = []
    player_pot_vps: list[float] = []
    hand_states: list[eng.GameSession] = []
    for n_hand in (1, 2, 4):
        gs = eng.GameSession("arnak_bird", seed=101, model_path="", use_filter=False)
        gs._force_write_field("round", [], 4)
        gs._force_write_field("sub_phase", [], 0)
        gs._force_write_field("main_action_done", [], 0)
        gs._force_write_field("free_archaeologists", [0], 0)
        gs._force_write_field("deck_count", [0], 0)
        _set_res(gs, 0, [0, 0, 1, 0, 0])
        _set_hand(gs, 0, art_ids[:n_hand])
        _set_play(gs, 0, art_ids[n_hand:])
        hand_states.append(gs)

        toks = _encode_tokens(gs, 0, use_tracker=False)
        cards = toks[np.round(toks[:, 3]).astype(np.int32) == 7]
        hand_cards = cards[cards[:, FEAT_OFFSET + 0] > 0.5]
        play_cards = cards[cards[:, FEAT_OFFSET + 2] > 0.5]
        assert len(hand_cards) == n_hand
        # Layer 1 (facts): static identity, static effect profile/flags, and true single-step is_legal!
        assert len({int(round(float(x))) for x in hand_cards[:, 1]}) == n_hand
        assert float(hand_cards[:, FEAT_OFFSET + 13].sum()) == pytest.approx(float(n_hand))
        assert float(cards[:, FEAT_OFFSET + 15].sum()) > 0.0
        assert float(hand_cards[:, FEAT_OFFSET + 20 : FEAT_OFFSET + 36].sum()) > 0.0
        if len(play_cards) > 0:
            assert float(play_cards[:, FEAT_OFFSET + 20 : FEAT_OFFSET + 36].sum()) > 0.0
            assert float(play_cards[:, FEAT_OFFSET + 40].sum()) == pytest.approx(0.0)
            assert float(play_cards[:, FEAT_OFFSET + 44].sum()) == pytest.approx(0.0)
        assert float(hand_cards[:, FEAT_OFFSET + 40].sum()) == pytest.approx(float(n_hand))

        # Layer 2/3 (planning & yield): kPlanPlaySelected(43), kPlanRealizableScale(44), kPlannedYieldVp(45) capped!
        plan_play_sum = float(cards[:, FEAT_OFFSET + 43].sum())
        plan_scale_sum = float(cards[:, FEAT_OFFSET + 44].sum())
        plan_yield_sum = float(cards[:, FEAT_OFFSET + 45].sum())
        eff_weighted = (
            cards[:, FEAT_OFFSET + 20 : FEAT_OFFSET + 36] * cards[:, FEAT_OFFSET + 44 : FEAT_OFFSET + 45]
        ).sum(axis=0)
        card_plan_sums.append((plan_play_sum, plan_scale_sum, plan_yield_sum, eff_weighted))

        # Layer 3 (aggregated valuation): kTokPlayer kUnrealizedPotentialVp(47)
        players = toks[np.round(toks[:, 3]).astype(np.int32) == 1]
        player_pot_vps.append(float(players[0, FEAT_OFFSET + 47]))

    for p_sum, s_sum, y_sum, _ in card_plan_sums:
        assert p_sum == pytest.approx(1.0)
        assert s_sum == pytest.approx(1.0)
        assert y_sum > 0.0
    assert card_plan_sums[1][2] == pytest.approx(card_plan_sums[0][2], abs=1e-5)
    assert card_plan_sums[2][2] == pytest.approx(card_plan_sums[0][2], abs=1e-5)
    np.testing.assert_allclose(card_plan_sums[0][3], card_plan_sums[1][3], atol=1e-5)
    np.testing.assert_allclose(card_plan_sums[0][3], card_plan_sums[2][3], atol=1e-5)
    assert player_pot_vps[1] == pytest.approx(player_pot_vps[0], abs=1e-5)
    assert player_pot_vps[2] == pytest.approx(player_pot_vps[0], abs=1e-5)

    # --- (1b) Row 8 Temple stacks (6 tokens) competing for 1 Jewel + 1 Compass + 1 Arrowhead ---
    gs_t = eng.GameSession("arnak_bird", seed=102, model_path="", use_filter=False)
    gs_t._force_write_field("round", [], 4)
    gs_t._force_write_field("sub_phase", [], 0)
    gs_t._force_write_field("main_action_done", [], 0)
    gs_t._force_write_field("mag_node", [0], 14)
    gs_t._force_write_field("lost_temple_rank", [0], 1)
    gs_t._force_write_field("free_archaeologists", [0], 0)
    gs_t._force_write_field("deck_count", [0], 0)
    _set_hand(gs_t, 0, [])
    _set_res(gs_t, 0, [0, 1, 0, 1, 1])  # 1 Compass + 1 Arrowhead + 1 Jewel -> matches 6VP stack #4 + 2VP #1/#2
    toks_t = _encode_tokens(gs_t, 0, use_tracker=False)
    temples = toks_t[np.round(toks_t[:, 3]).astype(np.int32) == 4]
    assert len(temples) == 6
    # Layer 1 (facts): true single-step is_legal (stacks 1, 2, 4 all affordable)
    assert float(temples[:, FEAT_OFFSET + 15].sum()) == pytest.approx(3.0)
    assert float(temples[4, FEAT_OFFSET + 15]) == pytest.approx(1.0)
    assert float(temples[1, FEAT_OFFSET + 15]) == pytest.approx(1.0)
    assert float(temples[2, FEAT_OFFSET + 15]) == pytest.approx(1.0)
    # Layer 2 (planning): kPlanBuySelected(17) picks Silver 6VP stack #4 only
    assert float(temples[:, FEAT_OFFSET + 17].sum()) == pytest.approx(1.0)
    assert float(temples[4, FEAT_OFFSET + 17]) == pytest.approx(1.0)
    assert float(temples[1, FEAT_OFFSET + 17]) == pytest.approx(0.0)
    assert float(temples[2, FEAT_OFFSET + 17]) == pytest.approx(0.0)

    # --- (1c) 1 free archaeologist + 3 Compasses facing 17 board sites ---
    gs_s = eng.GameSession("arnak_bird", seed=103, model_path="", use_filter=False)
    gs_s._force_write_field("round", [], 4)
    gs_s._force_write_field("sub_phase", [], 0)
    gs_s._force_write_field("main_action_done", [], 0)
    gs_s._force_write_field("free_archaeologists", [0], 1)
    _set_res(gs_s, 0, [2, 3, 0, 0, 0])
    _set_hand(gs_s, 0, [0, 1, 2, 3])
    legal_site_acts = [a for a in gs_s.get_legal_actions() if 212 <= a < 229]
    assert len(legal_site_acts) >= 8
    toks_s = _encode_tokens(gs_s, 0, use_tracker=False)
    sites = toks_s[np.round(toks_s[:, 3]).astype(np.int32) == 2]
    assert len(sites) == 17
    # Layer 1 (facts): true single-step is_legal across all legal sites
    assert float((sites[:, FEAT_OFFSET + 47] + sites[:, FEAT_OFFSET + 48]).sum()) == pytest.approx(
        float(len(legal_site_acts))
    )
    # Layer 2 (planning): kPlanDigSelected(52) + kPlanDiscoverSelected(53) <= 1 free archaeologist
    assert float((sites[:, FEAT_OFFSET + 52] + sites[:, FEAT_OFFSET + 53]).sum()) <= 1.0 + 1e-5

    # --- (1d) R5 Market 6 slots competing for 4 Coins with 0 remaining draws ---
    gs_m = eng.GameSession("arnak_bird", seed=104, model_path="", use_filter=False)
    gs_m._force_write_field("round", [], 4)
    gs_m._force_write_field("sub_phase", [], 0)
    gs_m._force_write_field("main_action_done", [], 0)
    gs_m._force_write_field("moon_staff_split", [], 1)  # slot 0=Artifact, slots 1..5=Items
    gs_m._force_write_field("free_archaeologists", [0], 0)
    gs_m._force_write_field("deck_count", [0], 2)
    _set_hand(gs_m, 0, [])
    _set_res(gs_m, 0, [4, 0, 0, 0, 0])
    for slot, cid in enumerate([77, 37, 44, 45, 46, 50]):
        gs_m._force_write_field("card_row", [slot], cid)
    legal_item_buys = [a for a in gs_m.get_legal_actions() if 205 <= a <= 209]
    assert len(legal_item_buys) == 5  # All 5 4-Coin item slots legally buyable
    toks_m = _encode_tokens(gs_m, 0, use_tracker=False)
    mkt = toks_m[np.round(toks_m[:, 3]).astype(np.int32) == 5]
    # Layer 1 (facts): all 5 4-Coin item slots flagged legal & static effect flags/profiles preserved
    assert float(mkt[:, FEAT_OFFSET + 35].sum()) == pytest.approx(5.0)
    assert float(mkt[1:6, FEAT_OFFSET + 18 : FEAT_OFFSET + 34].sum()) > 0.0
    assert float(mkt[1:6, FEAT_OFFSET + 13].sum()) > 0.0
    # Layer 2 (planning): budget-capped kPlanBuySelected(38) & R5 unreachable scale(39) == 0.0
    assert float(mkt[:, FEAT_OFFSET + 38].sum()) <= 1.0 + 1e-5
    np.testing.assert_allclose(mkt[1:6, FEAT_OFFSET + 39], 0.0, atol=1e-6)

    # --- (2) Model-level 1-sim TokenTransformerPVNet (value_pool="type_pool") & Shortcut Probe ---
    meta = eng.game_metadata(GAME_ID)
    cfg = json.loads((ROOT / "games/arnak/config/train_klent.json").read_text())
    assert cfg["network"]["value_pool"] == "type_pool"
    torch.manual_seed(42)
    model = create_model_from_config(
        cfg["network"],
        input_dim=0,
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta["token_layout"],
    ).eval()

    # Build a Shortcut-Learning Value Head probe directly on TokenTransformerPVNet weights:
    # linearly combines me's kLiveVpMargin + type_pool summed dynamic realizable channels.
    probe = copy.deepcopy(model).eval()
    d = probe.embedding_dim
    with torch.no_grad():
        for p in probe.parameters():
            p.zero_()
        c_ln = 100.0
        probe.type_bias[:, 0] = c_ln
        probe.type_bias[:, 1] = -c_ln
        probe.cls[:, :, 0] = 10.0 * c_ln
        probe.cls[:, :, 1] = -10.0 * c_ln
        for blk in probe.blocks:
            blk.ln1.weight.fill_(1.0)
            blk.ln2.weight.fill_(1.0)
        probe.final_norm.weight.fill_(1.0)
        probe.pool_proj[0].weight.fill_(1.0)

        std_tok = float(np.sqrt(2.0 * c_ln * c_ln / d))
        probe.type_weight[1, 0, 2] = 1.0 * std_tok
        probe.type_weight[1, 48, 3] = 1.0 * std_tok  # kLiveVpMargin
        blk0 = probe.blocks[0]
        blk0.ff1.weight[0, 2] = 20.0
        blk0.ff1.weight[0, 3] = 1.0
        blk0.ff1.bias[0] = -10.0
        blk0.ff1.weight[1, 2] = 20.0
        blk0.ff1.bias[1] = -10.0
        blk0.ff2.weight[4, 0] = 1.0 * std_tok
        blk0.ff2.weight[4, 1] = -1.0 * std_tok

        probe.type_weight[7, 43, 5] = 0.4 * std_tok   # kPlanPlaySelected
        probe.type_weight[7, 44, 5] = 0.4 * std_tok   # kPlanRealizableScale
        probe.type_weight[7, 45, 5] = 0.2 * std_tok   # card kPlannedYieldVp
        probe.type_weight[4, 17, 5] = 0.05 * std_tok  # kPlanBuySelected (<= 6VP/50 = 0.12 margin)
        probe.type_weight[4, 18, 5] = 0.05 * std_tok  # temple kPlannedYieldVp
        probe.type_weight[2, 52, 5] = 0.15 * std_tok  # kPlanDigSelected
        probe.type_weight[2, 53, 5] = 0.25 * std_tok  # kPlanDiscoverSelected
        probe.type_weight[2, 54, 5] = 0.08 * std_tok  # kPlanOvercomeSelected
        probe.type_weight[2, 55, 5] = 0.05 * std_tok  # site kPlannedYieldVp
        probe.type_weight[5, 38, 5] = 0.15 * std_tok  # kPlanBuySelected
        probe.type_weight[5, 39, 5] = 0.15 * std_tok  # kPlanEffectRealizableScale
        probe.type_weight[5, 41, 5] = 0.10 * std_tok  # market kPlannedYieldVp

        # Compute exact LayerNorm std scale of pool_proj[0] so output stays unsaturated in (-0.8, +0.8).
        n_types = probe.type_weight.shape[0]
        std_pool = 0.25
        probe.pool_proj[1].bias[0] = 5.0
        probe.pool_proj[1].weight[0, (1 + 1) * d + 4] = 8.0 * std_pool
        for tk in (2, 4, 5, 7):
            probe.pool_proj[1].weight[0, (1 + tk) * d + 5] = 8.0 * std_pool
        probe.pool_proj[3].weight[0, 0] = 1.0
        probe.pool_proj[3].bias[0] = -5.0
        probe.value_head[0].weight[0, 0] = 1.0
        probe.value_head[0].bias[0] = 5.0
        probe.value_head[2].weight[0, 0] = 0.2
        probe.value_head[2].bias[0] = -1.0

    def _eval_val(gs: eng.GameSession, perspective: int = 0) -> tuple[float, float]:
        raw = np.asarray(gs._encode(perspective, False)["features"], dtype=np.float32)
        padded = torch.from_numpy(pad_token_rows([raw], TOKEN_DIM))
        with torch.no_grad():
            pol_d, val_d = model(padded)
            _, val_p = probe(padded)
        assert torch.isfinite(pol_d).all() and torch.isfinite(val_d).all()
        return float(val_d[0, perspective]), float(val_p[0, perspective])

    # 2a. Zero inflation under 1 vs 2 vs 4 redundant dead artifacts in hand
    probe_vals = []
    for gs in hand_states:
        _, vp = _eval_val(gs, 0)
        probe_vals.append(vp)
    assert abs(probe_vals[1] - probe_vals[0]) < 1e-5
    assert abs(probe_vals[2] - probe_vals[0]) < 1e-5

    def _pot_margin(gs: eng.GameSession, perspective: int = 0) -> float:
        toks = _encode_tokens(gs, perspective, use_tracker=False)
        players = toks[np.round(toks[:, 3]).astype(np.int32) == 1]
        return float(players[0, FEAT_OFFSET + 49])

    # 2b. No endgame realization cliff inversion when buying 6VP Silver Temple tile (action 286)
    _, vp_before_temple = _eval_val(gs_t, 0)
    pm_before_temple = _pot_margin(gs_t, 0)
    assert 286 in set(gs_t.get_legal_actions())
    gs_t.apply_action(286)
    _, vp_after_temple = _eval_val(gs_t, 0)
    pm_after_temple = _pot_margin(gs_t, 0)
    assert vp_after_temple >= vp_before_temple
    assert pm_after_temple >= pm_before_temple - 1e-5

    # 2c. No endgame realization cliff inversion when overcoming Guardian for +5 VP (avoiding -1 Fear)
    gs_g = eng.GameSession("arnak_bird", seed=105, model_path="", use_filter=False)
    gs_g._force_write_field("round", [], 4)
    gs_g._force_write_field("sub_phase", [], 0)
    gs_g._force_write_field("main_action_done", [], 0)
    gs_g._force_write_field("free_archaeologists", [0], 0)
    gs_g._force_write_field("deck_count", [0], 0)
    gs_g._force_write_field("site_discovered", [5], 1)
    gs_g._force_write_field("site_tile", [5], 0)
    gs_g._force_write_field("site_occupant", [5], 0)
    gs_g._force_write_field("site_guardian", [5], 0)  # Guardian 0: costs 3 Tablets
    _set_hand(gs_g, 0, [])
    _set_res(gs_g, 0, [0, 0, 3, 0, 0])
    overcome_act = 229 + 5  # kActSiteSecondaryBase + site 5
    assert overcome_act in set(gs_g.get_legal_actions())
    toks_before_g = _encode_tokens(gs_g, 0, use_tracker=False)
    p0_before_g = toks_before_g[np.round(toks_before_g[:, 3]).astype(np.int32) == 1][0]
    s5_before_g = toks_before_g[np.round(toks_before_g[:, 3]).astype(np.int32) == 2][5]
    assert float(s5_before_g[FEAT_OFFSET + 54]) == pytest.approx(1.0)  # kPlanOvercomeSelected
    _, vp_before_guard = _eval_val(gs_g, 0)
    pm_before_guard = _pot_margin(gs_g, 0)
    gs_g.apply_action(overcome_act)
    toks_after_g = _encode_tokens(gs_g, 0, use_tracker=False)
    p0_after_g = toks_after_g[np.round(toks_after_g[:, 3]).astype(np.int32) == 1][0]
    s5_after_g = toks_after_g[np.round(toks_after_g[:, 3]).astype(np.int32) == 2][5]
    _, vp_after_guard = _eval_val(gs_g, 0)
    pm_after_guard = _pot_margin(gs_g, 0)
    assert vp_after_guard > vp_before_guard
    assert float(p0_after_g[FEAT_OFFSET + 48]) == pytest.approx(
        float(p0_before_g[FEAT_OFFSET + 48]) + 5.0 / 30.0, abs=1e-5
    )  # kLiveVpMargin +5 VP
    assert float(p0_before_g[FEAT_OFFSET + 47]) > 0.0  # kUnrealizedPotentialVp
    assert float(p0_after_g[FEAT_OFFSET + 47]) == pytest.approx(0.0, abs=1e-6)
    assert float(s5_after_g[FEAT_OFFSET + 54]) == pytest.approx(0.0, abs=1e-6)
    assert float(s5_after_g[FEAT_OFFSET + 55]) == pytest.approx(0.0, abs=1e-6)
    assert pm_after_guard >= pm_before_guard - 1e-5
    assert pm_after_guard == pytest.approx(pm_before_guard, abs=1e-5)


def test_arnak_ai_diff_rule_fixes_and_v4_pool_leak_free() -> None:
    """Verify the 5 Arnak AI rule fixes, V4 unrevealed pool masks, afterstate features, and zero-leak invariance."""

    def _new_turn_state(variant: str = "arnak_bird", seed: int = 77) -> eng.GameSession:
        gs = eng.GameSession(variant, seed=seed, model_path="", use_filter=False)
        gs._force_write_field("current_player", [], 0)
        gs._force_write_field("turn_owner", [], 0)
        gs._force_write_field("passed", [0], 0)
        gs._force_write_field("sub_phase", [], 0)
        gs._force_write_field("main_action_done", [], 0)
        return gs

    # --- Fix 1: Torch (design 18 -> inst 40) grants +1 Tablet (not 2) + optional kExileCard ---
    gs1 = _new_turn_state(seed=301)
    for r in range(5):
        gs1._force_write_field("resources", [0, r], 0)
    gs1._force_write_field("hand_count", [0], 2)
    gs1._force_write_field("hand", [0, 0], 40)  # Torch (design 18)
    gs1._force_write_field("hand", [0, 1], 0)
    gs1.apply_action(40)
    st1 = gs1.get_state_dict()
    assert st1["players"][0]["resources"][2] == 1  # +1 Tablet
    assert st1["sub_phase"] == 2  # kExileCard
    assert 328 in set(gs1.get_legal_actions())  # optional skip

    # --- Fix 2: Trader's Scales (design 56 -> inst 78) & Trader's Coins (design 68 -> inst 90) ---
    gs2a = _new_turn_state(seed=302)
    for r, v in enumerate([0, 0, 2, 0, 0]):  # 1 Tablet to play Artifact + 1 Tablet to upgrade
        gs2a._force_write_field("resources", [0, r], v)
    gs2a._force_write_field("hand_count", [0], 1)
    gs2a._force_write_field("hand", [0, 0], 78)  # Trader's Scales
    gs2a.apply_action(78)
    st2a = gs2a.get_state_dict()
    assert st2a["players"][0]["resources"][0] == 3  # +3 Coins
    assert st2a["sub_phase"] == 6  # kResourceUpgrade
    legal2a = set(gs2a.get_legal_actions())
    assert 336 in legal2a and 328 in legal2a  # Tab->Arr and optional skip

    gs2b = _new_turn_state(seed=303)
    for r, v in enumerate([0, 0, 2, 0, 0]):
        gs2b._force_write_field("resources", [0, r], v)
    gs2b._force_write_field("hand_count", [0], 1)
    gs2b._force_write_field("hand", [0, 0], 90)  # Trader's Coins
    gs2b.apply_action(90)
    st2b = gs2b.get_state_dict()
    assert st2b["players"][0]["resources"][0] == 2  # +2 Coins
    assert st2b["sub_phase"] == 6  # kResourceUpgrade
    legal2b = set(gs2b.get_legal_actions())
    assert 336 in legal2b and 328 in legal2b

    # --- Fix 3: Ancient Wine (design 57 -> inst 79) & Coconut Flask (design 58 -> inst 80) ---
    for inst, expected_coins in ((79, 1), (80, 2)):
        gs3 = _new_turn_state(seed=304 + inst)
        for r, v in enumerate([0, 0, 1, 0, 0]):
            gs3._force_write_field("resources", [0, r], v)
        gs3._force_write_field("hand_count", [0], 1)
        gs3._force_write_field("hand", [0, 0], inst)
        gs3.apply_action(inst)
        st3 = gs3.get_state_dict()
        assert st3["players"][0]["resources"][0] == expected_coins
        assert st3["sub_phase"] == 7  # kSelectAssistant

    # --- Fix 4: L2 discovery grants +2 supply_idols but resolves IdolBonus ONLY for site_faceup_idol ---
    gs4 = _new_turn_state("arnak_bird", seed=305)
    for r, v in enumerate([0, 6, 0, 0, 0]):  # 6 Compasses
        gs4._force_write_field("resources", [0, r], v)
    gs4._force_write_field("free_archaeologists", [0], 1)
    gs4._force_write_field("hand_count", [0], 2)
    gs4._force_write_field("hand", [0, 0], 1)  # Funding (Boat)
    gs4._force_write_field("hand", [0, 1], 3)  # Exploration (Boat)
    gs4._force_write_field("site_faceup_idol", [15], 1)     # IdolBonus::kCoin (+1 Coin)
    gs4._force_write_field("site_facedown_idol", [15], 2)   # IdolBonus::kTablet (must NOT fire!)
    gs4._force_write_field("site_has_facedown_idol", [15], 1)
    gs4._force_write_field("l2_site_deck", [0], 1)          # L2 tile 1 gives Arrowhead+Jewel (no Coin/Tablet)
    idols_before = gs4.get_state_dict()["players"][0]["supply_idols"]
    gs4.apply_action(212 + 15)  # Discover site 15
    assert gs4.get_state_dict()["sub_phase"] == 1  # kPayTravel
    gs4.apply_action(102 + 1)
    gs4.apply_action(102 + 3)
    st4 = gs4.get_state_dict()
    assert st4["players"][0]["supply_idols"] == idols_before + 2
    assert st4["players"][0]["resources"][0] == 1  # Face-up kCoin fired
    assert st4["players"][0]["resources"][2] == 0  # Face-down kTablet did NOT fire

    # --- Fix 5: ocarina_active[0]=1 lets Car/Boat Guardian boon pay Plane requirement ---
    gs5 = _new_turn_state("arnak_snake", seed=306)
    for r in range(5):
        gs5._force_write_field("resources", [0, r], 0)
    gs5._force_write_field("free_archaeologists", [0], 1)
    gs5._force_write_field("hand_count", [0], 0)
    gs5._force_write_field("site_discovered", [11], 1)
    gs5._force_write_field("site_tile", [11], 0)
    gs5._force_write_field("site_occupant", [11], -1)
    gs5._force_write_field("player_guardian_count", [0], 1)
    gs5._force_write_field("player_guardians", [0, 0], 4)  # Guardian 4 (boon = kTravelCar)
    gs5._force_write_field("player_guardian_boon_used", [0, 0], 0)
    gs5._force_write_field("ocarina_active", [0], 0)
    assert (212 + 11) not in set(gs5.get_legal_actions())
    gs5._force_write_field("ocarina_active", [0], 1)
    assert (212 + 11) in set(gs5.get_legal_actions())
    gs5.apply_action(212 + 11)
    assert gs5.get_state_dict()["sub_phase"] == 1
    assert (312 + 4) in set(gs5.get_legal_actions())
    gs5.apply_action(312 + 4)
    assert gs5.get_state_dict()["sub_phase"] == 0
    assert gs5._read_field("site_occupant", [11]) == 0

    # --- V4 Pool Masks + Afterstate Features + Strict Leak Audit ---
    gs_v4 = eng.GameSession("arnak_bird", seed=42, model_path="", use_filter=False)
    toks0 = _encode_tokens(gs_v4, 0, use_tracker=False)
    g0 = toks0[np.round(toks0[:, 3]).astype(np.int32) == 0][0]
    p0_0 = toks0[np.round(toks0[:, 3]).astype(np.int32) == 1][0]
    p1_0 = toks0[np.round(toks0[:, 3]).astype(np.int32) == 1][1]
    assert float(g0[FEAT_OFFSET + 59 : FEAT_OFFSET + 69].sum()) == pytest.approx(10.0)
    assert float(g0[FEAT_OFFSET + 69 : FEAT_OFFSET + 75].sum()) == pytest.approx(6.0)
    assert float(p0_0[FEAT_OFFSET + 52 : FEAT_OFFSET + 67].sum()) == pytest.approx(15.0)
    assert float(p1_0[FEAT_OFFSET + 52 : FEAT_OFFSET + 67].sum()) == pytest.approx(0.0)

    # Research immediate delta VP & discover stochastic flag on initial state
    r_toks0 = toks0[np.round(toks0[:, 3]).astype(np.int32) == 3]
    assert float(r_toks0[1, FEAT_OFFSET + 70]) > 0.0  # Bird node 1 next reachable mag_vp=1
    s_toks0 = toks0[np.round(toks0[:, 3]).astype(np.int32) == 2]
    assert float(s_toks0[5, FEAT_OFFSET + 57]) == pytest.approx(1.0)  # kDiscoverIsStochastic

    # Discover L1 site 5 (3 Compasses + 1 Car)
    gs_v4._force_write_field("resources", [0, 1], 3)
    gs_v4._force_write_field("hand_count", [0], 1)
    gs_v4._force_write_field("hand", [0, 0], 0)  # Funding (Car)
    gs_v4.apply_action(212 + 5)
    gs_v4.apply_action(102 + 0)
    rev_tile = int(gs_v4._read_field("site_tile", [5]))
    rev_guard = int(gs_v4._read_field("site_guardian", [5]))
    toks1 = _encode_tokens(gs_v4, 0, use_tracker=False)
    g1 = toks1[np.round(toks1[:, 3]).astype(np.int32) == 0][0]
    p0_1 = toks1[np.round(toks1[:, 3]).astype(np.int32) == 1][0]
    s_toks1 = toks1[np.round(toks1[:, 3]).astype(np.int32) == 2]
    assert float(g1[FEAT_OFFSET + 59 + rev_tile]) == pytest.approx(0.0)
    assert float(g1[FEAT_OFFSET + 59 : FEAT_OFFSET + 69].sum()) == pytest.approx(9.0)
    assert float(p0_1[FEAT_OFFSET + 52 + rev_guard]) == pytest.approx(0.0)
    assert float(p0_1[FEAT_OFFSET + 52 : FEAT_OFFSET + 67].sum()) == pytest.approx(14.0)
    assert float(p0_1[FEAT_OFFSET + 51]) > 0.0  # kNextIdolSlotVpCost (>0 with supply_idols>0 & slots<4)
    assert float(s_toks1[5, FEAT_OFFSET + 57]) == pytest.approx(0.0)  # Site 5 now discovered
    assert float(s_toks1[6, FEAT_OFFSET + 57]) == pytest.approx(1.0)  # Site 6 still undiscovered

    # Strict Leak Audit: mutating hidden site_tile on undiscovered site & hidden decks must not change features
    feat_before = np.asarray(gs_v4._encode(0, False)["features"], dtype=np.float32).copy()
    assert int(gs_v4._read_field("site_discovered", [6])) == 0
    assert int(gs_v4._read_field("site_discovered", [15])) == 0
    gs_v4._force_write_field("site_tile", [6], 7)
    gs_v4._force_write_field("site_tile", [15], 4)
    gs_v4._force_write_field("l1_site_deck", [0], 8)
    gs_v4._force_write_field("l2_site_deck", [0], 5)
    gs_v4._force_write_field("guardian_deck", [0], 14)
    feat_after = np.asarray(gs_v4._encode(0, False)["features"], dtype=np.float32)
    np.testing.assert_array_equal(feat_before, feat_after)

    # Overcome site 5 guardian and verify its unrevealed bit remains 0.0
    gs_v4._force_write_field("sub_phase", [], 0)
    gs_v4._force_write_field("main_action_done", [], 0)
    for r in range(5):
        gs_v4._force_write_field("resources", [0, r], 5)
    gs_v4._force_write_field("hand_count", [0], 2)
    gs_v4._force_write_field("hand", [0, 0], 0)
    gs_v4._force_write_field("hand", [0, 1], 1)
    gs_v4.apply_action(229 + 5)  # Overcome guardian at site 5
    # Finish any travel/discard subphase if guardian requires one
    for _ in range(4):
        if gs_v4.get_state_dict()["sub_phase"] == 0:
            break
        acts = gs_v4.get_legal_actions()
        gs_v4.apply_action(int(acts[0]))
    toks2 = _encode_tokens(gs_v4, 0, use_tracker=False)
    p0_2 = toks2[np.round(toks2[:, 3]).astype(np.int32) == 1][0]
    assert float(p0_2[FEAT_OFFSET + 52 + rev_guard]) == pytest.approx(0.0)


def test_arnak_ai_benchmark_hook_and_cli() -> None:
    """Verify train*.json eval_benchmarks parsing and 4-game paired Arnak-AI benchmark."""
    import math
    from scripts.benchmark_arnak_ai import format_benchmark_table, run_arnak_ai_benchmark

    for cfg_name in ("train_klent.json", "train_puct800_finetune.json"):
        cfg = json.loads((ROOT / "games/arnak/config" / cfg_name).read_text())
        benches = cfg["training"]["eval_benchmarks"]
        assert "heuristic_free" in benches
        parsed = [p for b in benches if (p := _parse_arnak_ai_benchmark(b)) is not None]
        assert len(parsed) == 1
        assert parsed[0]["name"] == "arnak_ai_l0"
        assert parsed[0]["level"] == 0
        assert parsed[0]["games"] == 40
        assert parsed[0]["simulations"] == 400

    assert _parse_arnak_ai_benchmark("arnak_ai_l0") == {"name": "arnak_ai_l0", "level": 0, "workers": 1}
    assert _parse_arnak_ai_benchmark("arnak_ai_l1") == {"name": "arnak_ai_l1", "level": 1, "workers": 1}
    assert _parse_arnak_ai_benchmark("heuristic_free") is None

    model_p = ROOT / "games/arnak/model/arnak_2p.onnx"
    belief_p = ROOT / "games/arnak/model/arnak_belief_2p.onnx"
    if not model_p.is_file():
        pytest.skip("no trained arnak model deployed")

    res = run_arnak_ai_benchmark(
        model_path=str(model_p),
        belief_path=str(belief_p) if belief_p.is_file() else "",
        level=0,
        games=4,
        simulations=16,
        temple="both",
        seed_base=12000,
    )
    assert res["games"] == 4
    assert res["wins"] + res["draws"] + res["losses"] == 4
    assert 0.0 <= res["win_rate"] <= 1.0
    assert res["dinoboard_mean_vp"] > 0.0
    assert res["arnak_ai_mean_vp"] > 0.0
    assert math.isfinite(res["vp_diff_mean"])
    assert math.isfinite(res["vp_diff_se"])
    assert math.isfinite(res["elo_diff"])
    assert res["by_temple"]["bird"]["games"] == 2
    assert res["by_temple"]["snake"]["games"] == 2
    assert res["fallback_rate"] < 0.02
    table = format_benchmark_table(res, "arnak_ai_l0")
    assert "overall" in table and "bird" in table and "snake" in table


