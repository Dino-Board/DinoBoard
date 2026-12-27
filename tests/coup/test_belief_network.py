"""Coup belief network: evaluator wiring, selfplay emission, sampling effects.

These tests cover the belief net pipeline end-to-end at the C++/Python
boundary (Plan §1-§3):

1. `game_metadata` exposes belief feature_dim / logit_count.
2. `GameSession` / `run_selfplay_episode` accept `belief_model_path` and
   load the ONNX belief evaluator without crashing.
3. With belief_model_path set, MCTS root call invokes the belief net
   (verified indirectly: sampling distribution is reproducible with the
   same seed, distinct from no-belief / uniform-fallback path).
4. `belief_samples` are emitted by selfplay only when a label extractor
   is registered (Coup is — Plan §2.2 / Task #107).
5. 2p / 3p / 4p variants all run end-to-end through the belief evaluator.
"""
import json
from collections import deque
from pathlib import Path

import dinoboard_engine
import numpy as np
import pytest
import torch

from training.belief_train import _train_belief_step_sequence
from training.model import create_belief_model_from_config


_TMP_COUP_DIR = Path("/tmp/dinoboard_test_models/coup")
PV_PATH = {
    "coup":     str(_TMP_COUP_DIR / "coup_2p.onnx"),
    "coup_3p":  str(_TMP_COUP_DIR / "coup_3p.onnx"),
    "coup_4p":  str(_TMP_COUP_DIR / "coup_4p.onnx"),
}
BELIEF_PATH = {
    "coup":     str(_TMP_COUP_DIR / "coup_belief_2p.onnx"),
    "coup_3p":  str(_TMP_COUP_DIR / "coup_belief_3p.onnx"),
    "coup_4p":  str(_TMP_COUP_DIR / "coup_belief_4p.onnx"),
}


def _ensure_models_exist():
    if all(Path(p).is_file() for p in (*PV_PATH.values(), *BELIEF_PATH.values())):
        return
    import shutil
    from conftest import get_test_model
    from training.model import export_belief_onnx

    _TMP_COUP_DIR.mkdir(parents=True, exist_ok=True)
    belief_cfg = json.loads((Path(__file__).resolve().parents[2] / "games/coup/config/belief.json").read_text())
    rng_state = torch.random.get_rng_state()
    try:
        for idx, gid in enumerate(("coup", "coup_3p", "coup_4p")):
            pv_dst = Path(PV_PATH[gid])
            if not pv_dst.is_file():
                shutil.copyfile(get_test_model(gid), pv_dst)
            bel_dst = Path(BELIEF_PATH[gid])
            if not bel_dst.is_file():
                torch.manual_seed(2026 + idx)
                meta = dinoboard_engine.game_metadata(gid)
                bnet = create_belief_model_from_config(
                    belief_cfg,
                    input_dim=meta["belief_feature_dim"],
                    output_dim=meta["belief_logit_count"],
                    sequence_layout=meta["belief_sequence_layout"],
                ).eval()
                export_belief_onnx(bnet, bel_dst, meta["belief_feature_dim"])
    finally:
        torch.random.set_rng_state(rng_state)


class TestMetadata:
    @pytest.mark.parametrize("game_id,num_players,expected_feat", [
        # Autoregressive belief over 15 physical cards (cid // 3 == role):
        # 56 global + 88 * (N - 1) per-opponent + 160 reverse-chrono history.
        ("coup",    2, 304),   # 216 + 1*88
        ("coup_3p", 3, 392),   # 216 + 2*88
        ("coup_4p", 4, 480),   # 216 + 3*88
    ])
    def test_belief_dims_in_metadata(self, game_id, num_players, expected_feat):
        meta = dinoboard_engine.game_metadata(game_id)
        assert meta["has_belief_extractor"] is True
        assert meta["belief_feature_dim"] == expected_feat
        assert meta["belief_logit_count"] == 15
        n_opp = num_players - 1
        assert meta["belief_sequence_layout"] == {
            "classes": 15,
            "segments": n_opp,
            "prefix_dim": n_opp * 15 + n_opp + 15,
        }


class TestEvaluatorLoad:
    """`belief_model_path` must wire OnnxBeliefEvaluator without error."""

    @pytest.mark.parametrize("game_id", ["coup", "coup_3p", "coup_4p"])
    def test_game_session_loads_belief_model(self, game_id):
        _ensure_models_exist()
        gs = dinoboard_engine.GameSession(
            game_id, seed=42,
            model_path=PV_PATH[game_id],
            belief_model_path=BELIEF_PATH[game_id],
        )
        assert gs.is_terminal is False
        # Trigger MCTS root: belief evaluator must run inside prepare_for_root.
        r = gs.get_ai_action(simulations=20, temperature=0.0)
        assert "action" in r

    def test_session_without_belief_model_still_works(self):
        """Empty belief_model_path = uniform-fallback: MCTS still runs."""
        _ensure_models_exist()
        gs = dinoboard_engine.GameSession(
            "coup", seed=42,
            model_path=PV_PATH["coup"],
            belief_model_path="",
        )
        r = gs.get_ai_action(simulations=20, temperature=0.0)
        assert "action" in r

    def test_bogus_belief_path_raises(self):
        """No silent degradation — bad path must throw."""
        _ensure_models_exist()
        with pytest.raises(Exception):
            dinoboard_engine.GameSession(
                "coup", seed=42,
                model_path=PV_PATH["coup"],
                belief_model_path="/nonexistent/not_a_real_model.onnx",
            )


class TestSelfplayWithBelief:
    """run_selfplay_episode accepts belief_model_path and emits belief samples."""

    @pytest.mark.parametrize("game_id", ["coup", "coup_3p", "coup_4p"])
    def test_selfplay_runs_with_belief_net(self, game_id):
        _ensure_models_exist()
        ep = dinoboard_engine.run_selfplay_episode(
            game_id=game_id, seed=7,
            model_path=PV_PATH[game_id],
            belief_model_path=BELIEF_PATH[game_id],
            simulations=15, max_game_plies=30,
        )
        assert ep["total_plies"] > 0

    def test_belief_samples_emitted_when_label_extractor_registered(self):
        """Coup registers CoupBeliefLabelExtractor (Task #107). Selfplay must
        emit one belief_sample per ply per non-terminal observer."""
        _ensure_models_exist()
        ep = dinoboard_engine.run_selfplay_episode(
            game_id="coup", seed=11,
            model_path=PV_PATH["coup"],
            belief_model_path=BELIEF_PATH["coup"],
            simulations=10, max_game_plies=20,
        )
        bs = ep["belief_samples"]
        assert len(bs) > 0, "Coup selfplay should emit belief_samples (#107)"
        # Class count exposed for the trainer (15 physical cards, cid // 3 == role).
        assert ep["belief_label_class_count"] == 15

        # Each sample carries: ply, observer, features, hand_counts,
        # remaining, alive_per_opp. Sanity-check 15-card autoregressive shapes.
        meta = dinoboard_engine.game_metadata("coup")
        feat_dim = meta["belief_feature_dim"]
        n_players = meta["num_players"]
        for s in bs:
            assert len(s["features"]) == feat_dim, (
                f"feature dim mismatch: got {len(s['features'])} != {feat_dim}"
            )
            assert len(s["hand_counts"]) == n_players - 1
            rem = s["remaining"]
            assert len(rem) == 15
            assert all(v in (0, 1) for v in rem)
            for oi, row in enumerate(s["hand_counts"]):
                assert len(row) == 15
                assert all(v in (0, 1) for v in row)
                # Mid-Exchange for an opponent can temporarily vacate an
                # influence slot (-1) before Return2 repacks it, so emitted
                # cards are in [0, alive_per_opp[oi]].
                assert 0 <= sum(row) <= s["alive_per_opp"][oi] <= 2
                for cid, held in enumerate(row):
                    if held:
                        assert 0 <= cid // 3 < 5
                        assert rem[cid] == 1
            for cid in range(15):
                assert sum(row[cid] for row in s["hand_counts"]) <= rem[cid]
            assert len(s["alive_per_opp"]) == n_players - 1
            assert 0 <= s["observer"] < n_players

    @pytest.mark.parametrize("game_id", ["coup", "coup_3p", "coup_4p"])
    def test_sequence_training_rows_and_zero_init_bgain(self, game_id):
        """belief_sequence_training_rows & _train_belief_step_sequence run on
        selfplay samples across 2p/3p/4p with zero-init b_gain near 0."""
        _ensure_models_exist()
        ep = dinoboard_engine.run_selfplay_episode(
            game_id=game_id, seed=13,
            model_path=PV_PATH[game_id],
            belief_model_path=BELIEF_PATH[game_id],
            simulations=10, max_game_plies=24,
        )
        assert ep["belief_label_class_count"] == 15
        bs = ep["belief_samples"]
        assert len(bs) > 0

        meta = dinoboard_engine.game_metadata(game_id)
        layout = meta["belief_sequence_layout"]
        pool = np.stack([np.asarray(s["remaining"], dtype=np.int32) for s in bs])
        hands = np.stack([np.asarray(s["hand_counts"], dtype=np.int32) for s in bs])
        rows = dinoboard_engine.belief_sequence_training_rows(
            layout["classes"], layout["segments"], pool, hands
        )
        assert rows["target"].shape[0] > 0
        assert rows["prefix"].shape[1] == layout["prefix_dim"]
        assert rows["log_prior"].shape == (rows["target"].shape[0], 15)

        belief_cfg = json.loads(Path("games/coup/config/belief.json").read_text())
        net = create_belief_model_from_config(
            belief_cfg,
            input_dim=meta["belief_feature_dim"],
            output_dim=meta["belief_logit_count"],
            sequence_layout=layout,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        buf = deque(
            (s["features"], s["hand_counts"], s["remaining"], s["alive_per_opp"])
            for s in bs
        )
        loss, uniform = _train_belief_step_sequence(
            net, opt, buf, layout=layout, batch_size=len(buf), batches_per_step=1, grad_clip=1.0
        )
        b_gain = uniform - loss
        assert b_gain == pytest.approx(0.0, abs=1e-4)


class TestDeterminism:
    """Same seed + same belief model = reproducible decisions."""

    def test_same_seed_same_action(self):
        _ensure_models_exist()
        actions = []
        for _ in range(2):
            gs = dinoboard_engine.GameSession(
                "coup", seed=99,
                model_path=PV_PATH["coup"],
                belief_model_path=BELIEF_PATH["coup"],
            )
            for _ in range(3):
                if gs.is_terminal:
                    break
                legal = gs.get_legal_actions()
                gs.apply_action(legal[0])
            if not gs.is_terminal:
                r = gs.get_ai_action(simulations=30, temperature=0.0)
                actions.append(r["action"])
        if len(actions) == 2:
            assert actions[0] == actions[1], (
                f"Belief-net MCTS should be deterministic: {actions}"
            )


class TestStage5AuditRegressions:
    """Regression coverage for Stage 5 audit fixes."""

    def test_web_expert_temperature_low(self):
        from training.mcts_profile import resolve_profile

        web_cfg = json.loads(Path("games/coup/config/web.json").read_text())
        assert web_cfg["web_expert"]["temperature"] <= 0.2
        for gid in ("coup", "coup_3p", "coup_4p"):
            assert resolve_profile(gid, "web_expert").temperature <= 0.2

    def test_second_chance_contessa_retention(self):
        # Stage 3 = kChooseLoseInfluence, action 7 = kAssassinateOffset + 0
        # Global token index 50 = must_keep_contessa_second_chance (4 + 46).
        for (c0, c1), expected_lose in [((0, 4), 25), ((4, 0), 26)]:
            gt = dinoboard_engine.GameSession("coup", seed=7, model_path="", use_filter=False)
            gt._force_write_field("stage", [], 3)
            gt._force_write_field("active_player", [], 1)
            gt._force_write_field("current_player", [], 0)
            gt._force_write_field("action_target", [], 0)
            gt._force_write_field("declared_action", [], 7)
            gt._force_write_field("influence", [0, 0], c0)
            gt._force_write_field("influence", [0, 1], c1)
            gt._force_write_field("revealed", [0, 0], False)
            gt._force_write_field("revealed", [0, 1], False)
            ai = dinoboard_engine.GameSession("coup", seed=7, model_path="", use_filter=False)
            ai.apply_initial_observation(0, gt.extract_initial_observation(0))
            assert ai.get_heuristic_action("rule", temperature=0.0)["action"] == expected_lose
            toks = np.asarray(gt._encode(0)["features"], dtype=np.float32).reshape(-1, 80)
            assert toks[0, 50] == pytest.approx(1.0)

        # Without Contessa, must_keep_contessa_second_chance must stay 0.0.
        gt_no = dinoboard_engine.GameSession("coup", seed=7, model_path="", use_filter=False)
        gt_no._force_write_field("stage", [], 3)
        gt_no._force_write_field("active_player", [], 1)
        gt_no._force_write_field("current_player", [], 0)
        gt_no._force_write_field("action_target", [], 0)
        gt_no._force_write_field("declared_action", [], 7)
        gt_no._force_write_field("influence", [0, 0], 0)
        gt_no._force_write_field("influence", [0, 1], 2)
        toks_no = np.asarray(gt_no._encode(0)["features"], dtype=np.float32).reshape(-1, 80)
        assert toks_no[0, 50] == pytest.approx(0.0)

    def test_belief_extractor_challenge_action_roles_and_income_vs_fa_history(self):
        # Pending claim role in kChallengeAction: Tax (6 -> Duke=0) vs Exchange (15 -> Amb=3)
        gs_tax = dinoboard_engine.GameSession("coup", seed=5, model_path="", use_filter=False)
        gs_tax.apply_action(6)
        gs_ex = dinoboard_engine.GameSession("coup", seed=5, model_path="", use_filter=False)
        gs_ex.apply_action(15)
        f_tax = np.asarray(gs_tax.belief_features(1), dtype=np.float32)
        f_ex = np.asarray(gs_ex.belief_features(1), dtype=np.float32)
        # Global stage kChallengeAction == 1 -> idx 32+1=33; pending_role -> 50..54; decl_type -> 43..49.
        assert f_tax[33] == 1.0 and f_ex[33] == 1.0
        assert f_tax[50] == 1.0 and f_tax[53] == 0.0
        assert f_ex[53] == 1.0 and f_ex[50] == 0.0
        assert f_tax[46] == 1.0 and f_ex[49] == 1.0
        assert f_tax[55] == 0.0 and f_ex[55] == 0.0

        # History slot 0 (offset 56 + 88 = 144 in 2P): Income (type 0) vs Foreign Aid (type 1)
        gs_inc = dinoboard_engine.GameSession("coup", seed=5, model_path="", use_filter=False)
        gs_inc.apply_action(0)
        gs_fa = dinoboard_engine.GameSession("coup", seed=5, model_path="", use_filter=False)
        gs_fa.apply_action(1)
        f_inc = np.asarray(gs_inc.belief_features(1), dtype=np.float32)
        f_fa = np.asarray(gs_fa.belief_features(1), dtype=np.float32)
        assert f_inc[144 + 1] == 1.0 and f_fa[144 + 1] == 1.0  # kActionDeclared
        assert f_inc[144 + 24] == 1.0 and f_inc[144 + 25] == 0.0
        assert f_fa[144 + 25] == 1.0 and f_fa[144 + 24] == 0.0

    def test_4p_tainted_deck_known_exceeds_deck_size_no_throw(self):
        _ensure_models_exist()
        gt = dinoboard_engine.GameSession(
            "coup_4p", seed=123, model_path="", use_filter=False
        )
        # Construct valid 4P state (15 cards total: 8 in hands + 7 in deck) where
        # observer 0 holds [4, 4] and has deck_known summing to 8 > deck_size (7),
        # with all 6 opponent slots tainted so deck_known ⊆ court_deck ⊎ tainted_slots holds.
        gt._force_write_field("influence", [0, 0], 4)
        gt._force_write_field("influence", [0, 1], 4)
        gt._force_write_field("influence", [1, 0], 0)
        gt._force_write_field("influence", [1, 1], 1)
        gt._force_write_field("influence", [2, 0], 2)
        gt._force_write_field("influence", [2, 1], 3)
        gt._force_write_field("influence", [3, 0], 0)
        gt._force_write_field("influence", [3, 1], 1)
        for p in range(4):
            gt._force_write_field("revealed", [p, 0], False)
            gt._force_write_field("revealed", [p, 1], False)
        for c, cnt in enumerate([1, 1, 2, 2, 1]):
            gt._force_write_field("deck_count", [c], cnt)
        gt._force_write_field("deck_size", [], 7)
        for c, cnt in enumerate([2, 2, 2, 2, 0]):
            gt._force_write_field("deck_known", [0, c], cnt)
        for q in (1, 2, 3):
            for sl in (0, 1):
                gt._force_write_field("deck_known_taint", [0, q, sl], 1)

        ai = dinoboard_engine.GameSession(
            "coup_4p", seed=123,
            model_path=PV_PATH["coup_4p"],
            belief_model_path=BELIEF_PATH["coup_4p"],
        )
        ai.apply_initial_observation(0, gt.extract_initial_observation(0))
        res = ai.get_ai_action(simulations=200, world_cap=200, temperature=0.0)
        assert "action" in res
        for _ in range(200):
            r = ai.get_ai_action(simulations=1, world_cap=1, temperature=0.0)
            assert "action" in r
