"""Checklist acceptance tests for Terraforming Mars (Base + Corporate Era + Prelude + 4 Maps)."""
from __future__ import annotations

import numpy as np
import pytest

import dinoboard_engine as eng

VARIANTS = (
    "terraformingmars",
    "terraformingmars_2p",
    "terraformingmars_arena",
    "terraformingmars_base",
)


@pytest.mark.parametrize("game_id", VARIANTS)
def test_variants_deterministic_reset_and_full_game(game_id: str) -> None:
    s1 = eng.GameSession(game_id, seed=42, model_path="", use_filter=False)
    s2 = eng.GameSession(game_id, seed=42, model_path="", use_filter=False)
    s3 = eng.GameSession(game_id, seed=43, model_path="", use_filter=False)
    assert s1.state_hash_for_perspective(0) == s2.state_hash_for_perspective(0)
    assert s1.get_state_dict() == s2.get_state_dict()
    assert s1.state_hash_for_perspective(0) != s3.state_hash_for_perspective(0)

    plies = 0
    while not s1.is_terminal and plies < 2000:
        legal = s1.get_legal_actions()
        assert legal
        act = s1.get_heuristic_action("rule_v1", temperature=0.0)["action"]
        assert act in legal
        s1.apply_action(act)
        plies += 1
    assert s1.is_terminal, f"{game_id} did not reach terminal within {plies} plies"
    assert s1.winner in (0, 1, -1)


def test_arena_4_maps_prelude_phases_and_all_heuristics() -> None:
    seen_maps: set[int] = set()
    seed_by_map: dict[int, int] = {}
    for seed in range(1, 80):
        gs = eng.GameSession("terraformingmars_arena", seed=seed, model_path="", use_filter=False)
        st = gs.get_state_dict()
        assert st["prelude"] is True
        mid = int(st["map_id"])
        assert mid in (0, 1, 2, 3)
        assert len(st["milestone_names"]) == 5 and len(st["award_names"]) == 5
        if mid not in seen_maps:
            seen_maps.add(mid)
            seed_by_map[mid] = seed
        if len(seen_maps) == 4:
            break
    assert seen_maps == {0, 1, 2, 3}, f"Expected all 4 maps, got {seen_maps}"

    # Step through SetupCorp (0) -> SetupPrelude (1) -> SetupKeep (2) -> PlayPrelude (3) -> Main (6)
    # on each of the 4 standard maps, exercising all 4 registered heuristics.
    heuristics = ("rule_v1", "beam_3x8", "mc_beam", "mc_beam_5s")
    for mid, seed in sorted(seed_by_map.items()):
        gs = eng.GameSession("terraformingmars_arena", seed=seed, model_path="", use_filter=False)
        visited_phases: set[int] = set()
        tested_mc_5s = False
        for step in range(80):
            if gs.is_terminal:
                break
            st = gs.get_state_dict()
            ph = int(st["phase"])
            visited_phases.add(ph)
            legal = gs.get_legal_actions()
            assert legal
            if ph == 1:  # kPhaseSetupPrelude
                assert all(155 <= a < 190 for a in legal)
            elif ph == 3:  # kPhasePlayPrelude
                assert any(155 <= a < 190 or a == 20 for a in legal)

            if (
                ph == 6
                and st["free_card_play_flag"] == 0
                and not st["players"][0]["prelude_hand"]
                and not st["players"][1]["prelude_hand"]
            ):
                assert 1 <= st["players"][0]["played_prelude_count"] <= 3
                assert 1 <= st["players"][1]["played_prelude_count"] <= 3
                for h_name in heuristics:
                    if h_name == "mc_beam_5s" and (mid != 0 or tested_mc_5s):
                        continue
                    act_h = gs.get_heuristic_action(h_name, temperature=0.0)["action"]
                    assert act_h in legal, f"{h_name} returned illegal action {act_h}"
                    if h_name == "mc_beam_5s":
                        tested_mc_5s = True
                break

            h_pick = heuristics[step % 3]  # cycle rule_v1 / beam_3x8 / mc_beam during setup & prelude
            act = gs.get_heuristic_action(h_pick, temperature=0.0)["action"]
            assert act in legal
            gs.apply_action(act)

        assert {0, 1, 2, 3, 6}.issubset(visited_phases), (
            f"map {mid} missed prelude/setup phases: {visited_phases}"
        )


def test_token_layout_relation_bias_and_suspect_emission() -> None:
    meta = eng.game_metadata("terraformingmars")
    assert meta["action_space"] == 1360
    tl = meta["token_layout"]
    assert tl["variable_tokens"] is True
    assert tl["token_dim"] == 128
    assert tl["num_token_types"] == 8
    assert tl["num_pointer_heads"] == 4
    assert tl["relation_max_id"] == 80
    assert tl["num_anchor_ids"] == 777

    routed = {a for a in tl["anchor_action"] if a >= 0}
    for base, count in (
        (21, 5),    # Milestone
        (26, 5),    # Award
        (37, 5),    # TargetPlayer
        (73, 64),   # Hex
        (137, 18),  # Corp
        (155, 35),  # Prelude
        (190, 215), # AcquireCard
        (405, 215), # PlayCard
        (620, 215), # DiscardCard
        (835, 215), # TargetCard
        (1050, 215),# ActivateCard
        (1265, 18), # ActivateCorp
    ):
        for a in range(base, base + count):
            assert a in routed, f"action {a} missing from TokenLayout anchor_action"

    gt = eng.GameSession("terraformingmars_arena", seed=17, model_path="", use_filter=False)
    obs = gt.extract_initial_observation(0)
    st = gt.get_state_dict()
    used = set(st["players"][0]["setup_deal"]) | set(st["players"][0]["hand"])
    cohort_cards = [c for c in range(215) if c not in used][:4]
    obs["tracker_init"] = {
        "current_gen": 1,
        "cohorts": [1, 1, 2, 4, 0, 1, 4, *cohort_cards],
    }
    vis = eng.GameSession("terraformingmars_arena", seed=999, model_path="", use_filter=False)
    vis.apply_initial_observation(0, obs)

    used_tracker = True
    try:
        enc = vis._encode(0, use_tracker=True)
    except TypeError:
        used_tracker = False
        enc = vis._encode(0)
    toks = np.asarray(enc["features"], dtype=np.float32).reshape(-1, 128)
    assert toks.shape[0] <= 384
    tok_types = toks[:, 3].astype(int)

    rel_keys = toks[:, 123].astype(int)
    rel_links = toks[:, 124:128].astype(int)
    nonzero_keys = {int(k) for k in rel_keys if k > 0}
    nonzero_links = {int(l) for l in rel_links.ravel() if l > 0}
    assert nonzero_keys
    assert max(nonzero_keys | nonzero_links) <= 80
    if used_tracker:
        assert 4 in tok_types, "kTokOppSuspectCard (type=4) was not emitted for cohort"
        assert nonzero_links
        assert nonzero_keys & nonzero_links, "RelationBias must share non-zero edges"
    else:
        assert vis.get_belief_snapshot()["cohorts"] == obs["tracker_init"]["cohorts"]


def test_belief_tracker_cohort_randomize_and_14592_no_leak() -> None:
    meta = eng.game_metadata("terraformingmars")
    assert meta["has_belief_extractor"] is True
    assert meta["belief_feature_dim"] == 14592
    assert meta["belief_logit_count"] == 215

    gt_a = eng.GameSession("terraformingmars_arena", seed=11, model_path="", use_filter=False)
    obs_a = gt_a.extract_initial_observation(0)
    used = set(gt_a.get_state_dict()["players"][0]["setup_deal"])
    c_cards = [c for c in range(215) if c not in used][:3]
    obs_a["tracker_init"] = {"current_gen": 1, "cohorts": [1, 1, 2, 3, 0, 1, 3, *c_cards]}

    s_a = eng.GameSession("terraformingmars_arena", seed=101, model_path="", use_filter=False)
    s_b = eng.GameSession("terraformingmars_arena", seed=202, model_path="", use_filter=False)
    s_a.apply_initial_observation(0, obs_a)
    s_b.apply_initial_observation(0, obs_a)

    fa = s_a.belief_features(0)
    fb = s_b.belief_features(0)
    assert len(fa) == 14592
    assert fa == fb, "belief_features(0) leaked underlying hidden seed state"
    snap = s_a.get_belief_snapshot()
    assert snap["cohorts"] == [1, 1, 2, 3, 0, 1, 3, *c_cards]

    # Verify card-slot cohort probability feature (offset 8 = 2/3)
    for cid in c_cards:
        assert fa[cid * 64 + 7] == pytest.approx(1.0)
        assert fa[cid * 64 + 8] == pytest.approx(2.0 / 3.0, abs=1e-4)

    res = eng.test_belief_tracker("terraformingmars_arena", seed=7, plies=6, randomize_trials=6)
    orig = res["original_state"]
    obs_seen = set(orig["players"][0]["setup_deal"]) | set(orig["players"][0]["hand"])
    obs_pre = set(orig["players"][0]["prelude_deal"]) | set(orig["players"][0]["prelude_hand"])
    for ts in res["trial_states"]:
        assert ts["players"][1]["hand_count"] == orig["players"][1]["hand_count"]
        opp_cards = set(ts["players"][1]["hand"]) | set(ts["players"][1]["setup_deal"])
        assert obs_seen.isdisjoint(opp_cards)
        opp_pre = set(ts["players"][1]["prelude_deal"]) | set(ts["players"][1]["prelude_hand"])
        assert obs_pre.isdisjoint(opp_pre)


def test_score_breakdown_sum_and_mc_tiebreak() -> None:
    meta = eng.game_metadata("terraformingmars")
    assert meta["score_breakdown_categories"] == 9
    ep = eng.run_heuristic_episode(
        "terraformingmars_arena", seed=23, temperature=0.0, max_game_plies=2000,
        heuristic_selector="rule_v1",
    )
    bd = ep["final_score_breakdown"]
    scores = ep["final_scores"]
    assert len(bd) == 18 and len(scores) == 2
    assert sum(bd[:9]) == pytest.approx(scores[0], abs=1e-4)
    assert sum(bd[9:]) == pytest.approx(scores[1], abs=1e-4)

    gs = eng.GameSession("terraformingmars_arena", seed=5, model_path="", use_filter=False)
    gs._force_write_field("phase", [], 17)  # kPhaseGameOver
    gs._force_write_field("game_over", [], 1)
    gs._force_write_field("res", [0, 0], 28)
    gs._force_write_field("res", [1, 0], 14)
    assert gs.winner == 0
    gs._force_write_field("res", [1, 0], 35)
    assert gs.winner == 1
    gs._force_write_field("res", [1, 0], 28)
    assert gs.winner == -1


def test_heuristic_and_masked_serialization_no_leak() -> None:
    gs = eng.GameSession("terraformingmars_arena", seed=31, model_path="", use_filter=False)
    act = gs.get_heuristic_action("rule_v1", temperature=0.0)["action"]
    assert act in gs.get_legal_actions()

    pub0 = gs.get_public_state_dict(viewer=0)
    assert len(pub0["players"][0]["setup_corps"]) == 2
    assert len(pub0["players"][0]["setup_deal"]) == 10
    assert len(pub0["players"][0]["prelude_deal"]) == 4
    assert pub0["players"][1]["setup_corps"] == []
    assert pub0["players"][1]["setup_deal"] == []
    assert pub0["players"][1]["prelude_deal"] == []
    assert pub0["players"][1]["prelude_hand"] == []
    assert pub0["players"][1]["hand"] == []
    assert gs.seat_sees_more_than(0, 1) is True
    assert any(name == "hand" and idx[0] == 1 for name, idx in gs._hidden_slots(0))
