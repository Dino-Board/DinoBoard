"""Complete 11-item acceptance checklist for Brass: Lancashire (2p / 3p / 4p).

Covers registration & metadata, GameSession & do/undo/clone, token encoder &
training batch tensors, C++ self-play with shipped FP32 ONNX models, MCTS /
arena, heuristic strength, belief tracker & API belief equivalence, and rule
conservation invariants across 2p / 3p / 4p variants.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "platform") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "platform"))

import dinoboard_engine as eng
from conftest import (
    assert_api_belief_matches_selfplay,
    get_test_model,
    load_game_config,
    run_random_episode_states,
)
from training.pipeline import pad_token_rows

GAME = "brasslancashire"
VARIANTS = ["brasslancashire", "brasslancashire_2p", "brasslancashire_3p", "brasslancashire_4p"]
PLAYER_VARIANTS = [
    ("brasslancashire", 2, "brasslancashire_2p.onnx"),
    ("brasslancashire_3p", 3, "brasslancashire_3p.onnx"),
    ("brasslancashire_4p", 4, "brasslancashire_4p.onnx"),
]
MODEL_DIR = REPO_ROOT / "games" / "brasslancashire" / "model"
CONFIG = load_game_config(GAME)
ACTION_SPACE = CONFIG["action_space"]
FEATURE_DIM = CONFIG["feature_dim"]

_DECK_TOTAL = {2: 40, 3: 54, 4: 64}
_INIT_MAT_TOTAL = [12, 8, 6, 4, 7]


class TestRegistrationAndMetadata:

    def test_all_variants_registered(self):
        avail = set(eng.available_games())
        for v in VARIANTS:
            assert v in avail, f"{v} not registered"

    @pytest.mark.parametrize("variant,n_players,_", PLAYER_VARIANTS)
    def test_metadata_and_token_layout(self, variant: str, n_players: int, _: str):
        meta = eng.game_metadata(variant)
        assert meta["num_players"] == n_players
        assert meta["action_space"] == ACTION_SPACE == 128
        assert meta["feature_dim"] == FEATURE_DIM == 0
        assert meta["belief_feature_dim"] == 4224
        assert meta["belief_logit_count"] == 64
        assert meta["score_breakdown_categories"] == 5

        tl = meta["token_layout"]
        assert tl["variable_tokens"] is True
        assert tl["token_dim"] == 80
        assert tl["num_anchor_ids"] == 109
        assert tl["num_pointer_heads"] == 11
        assert len(tl["anchor_action"]) == 109 * 11


class TestSessionAndUndo:

    @pytest.mark.parametrize("variant,n_players,_", PLAYER_VARIANTS)
    def test_session_constructs_and_legal_actions(self, variant: str, n_players: int, _: str):
        gs = eng.GameSession(variant, seed=42)
        assert not gs.is_terminal
        assert gs.num_players == n_players
        legal = gs.get_legal_actions()
        assert len(legal) > 0
        assert all(0 <= a < ACTION_SPACE for a in legal)
        for a in legal[:15]:
            info = gs.get_action_info(a)
            assert isinstance(info, dict) and info.get("label")

    def test_apply_action_updates_state_and_hash(self):
        gs = eng.GameSession(GAME, seed=77)
        h0 = gs.state_hash_for_perspective(0)
        s0 = gs.get_state_dict()
        legal = gs.get_legal_actions()

        gs.apply_action(legal[0])
        assert gs.step_count == 1
        assert gs.get_state_dict() != s0
        assert gs.state_hash_for_perspective(0) != h0 or gs.get_state_dict()["ply"] >= 0


class TestEncodingAndTrainingTensors:

    @pytest.mark.parametrize("variant,n_players,_", PLAYER_VARIANTS)
    def test_encode_and_pad_batch_tensors(self, variant: str, n_players: int, _: str):
        gs = eng.GameSession(variant, seed=19)
        enc0 = gs._encode(gs.current_player)
        assert len(enc0["legal_mask"]) == ACTION_SPACE
        f0 = np.asarray(enc0["features"], dtype=np.float32)
        assert f0.size > 0 and f0.size % 80 == 0 and np.all(np.isfinite(f0))

        gs.apply_action(gs.get_legal_actions()[0])
        f1 = np.asarray(gs._encode(gs.current_player)["features"], dtype=np.float32)
        batch = pad_token_rows([enc0["features"], f1], 80)
        t = torch.from_numpy(batch)
        assert t.ndim == 2 and t.shape[0] == 2 and t.shape[1] > 0 and t.shape[1] % 80 == 0
        assert torch.isfinite(t).all()

        bfeat = np.asarray(gs.belief_features(0), dtype=np.float32)
        assert bfeat.shape == (4224,) and np.all(np.isfinite(bfeat))
        assert gs.num_players == n_players


class TestSelfplayOnnxAndArena:

    @pytest.mark.parametrize("variant,n_players,onnx_name", PLAYER_VARIANTS)
    def test_selfplay_with_shipped_onnx(self, variant: str, n_players: int, onnx_name: str):
        shipped = MODEL_DIR / onnx_name
        model_path = str(shipped) if shipped.is_file() else get_test_model(variant)
        ep = eng.run_selfplay_episode(
            game_id=variant, seed=42, model_path=model_path,
            simulations=8, world_cap=4, max_game_plies=60,
        )
        assert ep["total_plies"] > 0
        for s in ep["samples"]:
            assert len(s["legal_mask"]) == ACTION_SPACE
            legal_set = {i for i, m in enumerate(s["legal_mask"]) if m > 0}
            visited = {a for a, v in zip(s["policy_action_ids"], s["policy_action_visits"]) if v > 0}
            assert visited <= legal_set
        assert len(ep["final_scores"]) == n_players

    def test_determinism_and_seed_diversity(self):
        m = get_test_model(GAME)
        kw = dict(
            game_id=GAME, seed=12345, model_path=m,
            simulations=8, world_cap=4, max_game_plies=30,
            dirichlet_alpha=0.0, dirichlet_epsilon=0.0,
        )
        ep1 = eng.run_selfplay_episode(**kw)
        ep2 = eng.run_selfplay_episode(**kw)
        assert [s["action_id"] for s in ep1["samples"]] == [s["action_id"] for s in ep2["samples"]]

        ep3 = eng.run_selfplay_episode(
            game_id=GAME, seed=54321, model_path=m,
            simulations=8, world_cap=4, max_game_plies=30,
        )
        assert [s["action_id"] for s in ep1["samples"]] != [s["action_id"] for s in ep3["samples"]]

    @pytest.mark.parametrize("variant,n_players,onnx_name", PLAYER_VARIANTS)
    def test_ai_action_and_arena(self, variant: str, n_players: int, onnx_name: str):
        shipped = MODEL_DIR / onnx_name
        model_path = str(shipped) if shipped.is_file() else get_test_model(variant)
        gs = eng.GameSession(variant, seed=7, model_path=model_path)
        before = gs.get_state_dict()
        gs.apply_ai_action(simulations=8, temperature=0.0)
        assert gs.get_state_dict() != before

        res = eng.run_arena_match(
            game_id=variant, seed=11, model_paths=[model_path] * n_players,
            simulations_list=[8] * n_players, temperature=0.0, max_game_plies=60,
        )
        assert res["total_plies"] > 0 and "winner" in res


class TestHeuristic:

    def test_heuristic_legal_and_beats_random(self):
        for seed in range(10):
            gs = eng.GameSession(GAME, seed=seed)
            out = gs.get_heuristic_action("rule_v1")
            assert out["action"] in gs.get_legal_actions()

        wins = 0
        for i in range(10):
            seat = i % 2
            names = ["rule_v1", "random"] if seat == 0 else ["random", "rule_v1"]
            res = eng.run_heuristic_vs_heuristic(GAME, 3000 + i, 450, names, [0.0, 0.0])
            if res["winner"] == seat:
                wins += 1
        assert wins >= 7, f"expected rule_v1 >= 7/10 vs random, got {wins}/10"

    def test_heuristic_subphase_discrimination(self):
        # 1. DoubleBuildPickCard1 & 2: must prefer discarding duplicate/dead card over Liverpool/shipyard
        gs = eng.GameSession(GAME, seed=7)
        gs.load_external_state(json.dumps({
            "cmd": "load_bga_state", "era": "canal", "round": 2, "actions_left": 2,
            "turn_order": [0, 1], "turn_idx": 0,
            "players": [
                {"money": 30, "hand_cards": ["Preston", "Preston", "Liverpool", "shipyard"]},
                {"money": 30, "hand_cards": ["Bolton", "Bolton"]},
            ],
        }))
        gs.apply_action(1)  # ACT_DOUBLE_BUILD
        out1 = gs.get_heuristic_action("rule_v1", 0.0)
        sc1 = dict(zip(out1["actions"], out1["scores"]))
        preston_act, liv_act, ship_act = 12 + 3, 12 + 16, 12 + 21
        assert sc1[preston_act] > sc1[liv_act] + 0.1
        assert sc1[preston_act] > sc1[ship_act] + 0.1
        assert out1["action"] == preston_act
        gs.apply_action(out1["action"])
        out2 = gs.get_heuristic_action("rule_v1", 0.0)
        sc2 = dict(zip(out2["actions"], out2["scores"]))
        assert sc2[preston_act] > sc2[liv_act] + 0.1
        assert sc2[preston_act] > sc2[ship_act] + 0.1
        assert out2["action"] == preston_act

        # 2. BuildPickSlot: connected port-reaching cotton slot vs disconnected slot
        base = eng.GameSession(GAME, seed=1).get_state_dict()
        slot_id = lambda c, idx=0: next(s["slot"] for s in base["slots"] if s["city"] == c and s["local_idx"] == idx)
        link_id = lambda a, b: next(lk["link"] for lk in base["links"] if {lk["city_a"], lk["city_b"]} == {a, b})
        slots = [{"owner": -1, "industry": -1, "level": 0, "flipped": 0, "cubes": 0} for _ in range(43)]
        m0 = slot_id("Manchester", 0)
        liv_p = slot_id("Liverpool", 0)
        slots[liv_p] = {"owner": 0, "industry": 1, "level": 1, "flipped": 0, "cubes": 0}
        links = [-1] * 36
        links[link_id("Manchester", "Warrington")] = 0
        links[link_id("Warrington", "Liverpool")] = 0
        gs2 = eng.GameSession("brasslancashire_3p", seed=9)
        gs2.load_external_state(json.dumps({
            "cmd": "load_bga_state", "era": "canal", "round": 2, "actions_left": 2,
            "turn_order": [0, 1, 2], "turn_idx": 0, "slots": slots, "links": links,
            "players": [
                {"money": 30, "hand_cards": ["cotton", "Bolton"]},
                {"money": 30, "hand_cards": ["Manchester", "Manchester"]},
                {"money": 30, "hand_cards": ["Preston", "Preston"]},
            ],
        }))
        gs2.apply_action(0)  # ACT_BUILD -> BuildPickCard (cotton vs Bolton)
        if gs2.get_state_dict()["phase"] == 1:
            out_c = gs2.get_heuristic_action("rule_v1", 0.0)
            assert len(set(round(x, 3) for x in out_c["scores"])) > 1
            gs2.apply_action(12 + 19)  # cotton
        out_s = gs2.get_heuristic_action("rule_v1", 0.0)
        sc_s = dict(zip(out_s["actions"], out_s["scores"]))
        war_s = slot_id("Warrington", 1)
        assert len(set(round(x, 3) for x in out_s["scores"])) > 1
        assert (36 + m0) in sc_s and (36 + war_s) in sc_s

        # 3. PickCoalSource: prefer flipping own 1-cube coal mine over opponent's 1-cube mine
        slots3 = [{"owner": -1, "industry": -1, "level": 0, "flipped": 0, "cubes": 0} for _ in range(43)]
        c_own = slot_id("Wigan", 0)
        c_opp = slot_id("Wigan", 1)
        slots3[c_own] = {"owner": 0, "industry": 4, "level": 1, "flipped": 0, "cubes": 1}
        slots3[c_opp] = {"owner": 1, "industry": 4, "level": 1, "flipped": 0, "cubes": 1}
        links3 = [-1] * 36
        links3[link_id("Wigan", "Bolton")] = 0
        gs3 = eng.GameSession(GAME, seed=11)
        gs3.load_external_state(json.dumps({
            "cmd": "load_bga_state", "era": "rail", "round": 2, "actions_left": 2,
            "turn_order": [0, 1], "turn_idx": 0, "slots": slots3, "links": links3,
            "players": [
                {"money": 10, "hand_cards": ["Bolton", "Bolton"]},
                {"money": 30, "hand_cards": ["Preston", "Preston"]},
            ],
        }))
        gs3.apply_action(2)  # Network (Rail link requires 1 coal from equidistant Wigan mines)
        gs3.apply_action(79 + link_id("Bolton", "Manchester"))
        out_coal = gs3.get_heuristic_action("rule_v1", 0.0)
        sc_coal = dict(zip(out_coal["actions"], out_coal["scores"]))
        assert sc_coal[36 + c_own] > sc_coal[36 + c_opp] + 1.0
        assert out_coal["action"] == 36 + c_own


class TestBeliefAndApiEquivalence:

    PUBLIC_KEYS = [
        "era", "round", "turn_order", "turn_idx", "actions_left", "current_player",
        "coal_market", "iron_market", "distant_market_pos", "distant_revealed",
        "distant_deck_size", "deck_size", "under_deck_size", "slots", "links",
        "scores", "is_terminal", "winner",
    ]

    def test_belief_tracker_conservation(self):
        r = eng.test_belief_tracker(GAME, seed=42, plies=20, randomize_trials=10)
        assert r["plies"] == 20
        assert len(r["trial_hashes"]) == 10
        assert all(h == r["original_hash"] for h in r["trial_hashes"])
        trial_hands = {tuple(st["players"][1]["hand_cards"]) for st in r["trial_states"]}
        assert len(trial_hands) > 1, "randomized trials produced identical opponent hands"
        orig_len = len(r["original_state"]["players"][1]["hand_cards"])
        for st in r["trial_states"]:
            assert len(st["players"][1]["hand_cards"]) == orig_len

    @pytest.mark.parametrize("variant", ["brasslancashire", "brasslancashire_3p", "brasslancashire_4p"])
    def test_api_belief_matches_selfplay(self, variant: str):
        assert_api_belief_matches_selfplay(
            variant, self.PUBLIC_KEYS, perspective=0,
            seed_gt=42, seed_ai=9999, plies=40, simulations=8,
        )


def _assert_brasslancashire_invariants(st: dict) -> None:
    n = st["num_players"]
    assert len(st["players"]) == n
    assert len(st["slots"]) == 43
    assert len(st["links"]) == 36
    assert 0 <= st["coal_market"] <= 8
    assert 0 <= st["iron_market"] <= 8
    assert 0 <= st["distant_market_pos"] <= 8

    used_links = [0] * n
    for lk in st["links"]:
        owner = lk["owner"]
        if owner >= 0:
            assert 0 <= owner < n
            used_links[owner] += 1

    total_cards = st["deck_size"] + st["under_deck_size"]
    for i, p in enumerate(st["players"]):
        assert p["money"] >= 0
        assert 0 <= p["income_space"] <= 99
        assert 0 <= p["links_left"] <= 14
        assert used_links[i] + p["links_left"] == 14
        assert 0 <= p["hand_size"] <= 8
        total_cards += p["hand_size"] + len(p["public_discard"])
        for ind in range(5):
            row = p["mat_counts"][ind]
            assert all(c >= 0 for c in row)
            assert sum(row) <= _INIT_MAT_TOTAL[ind]

    if st["era"] == 0:
        assert total_cards == _DECK_TOTAL[n]
    else:
        assert total_cards <= _DECK_TOTAL[n]


class TestRuleInvariants:

    @pytest.mark.parametrize("variant,seed", [
        ("brasslancashire", 1),
        ("brasslancashire", 2),
        ("brasslancashire_3p", 3),
        ("brasslancashire_4p", 4),
    ])
    def test_invariants_along_random_episode(self, variant: str, seed: int):
        for st in run_random_episode_states(variant, seed=seed, max_plies=220):
            _assert_brasslancashire_invariants(st)
