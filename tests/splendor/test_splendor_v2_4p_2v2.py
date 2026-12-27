"""Comprehensive unit tests for Splendor V2 4-player 2v2 (`splendor_tok_v2_4p_2v2` / `splendor_v2_4p_2v2`).

Covers:
  a) Classic 4p setup (7 gems / 5 gold, 5 nobles, 155 actions) and equal-turn final-round completion.
  b) 2v2 team win/loss/tie-break rules (1st-place team wins) and `SplendorV2Team2v2ValueModel`.
  c) Strict no-partner-card-leakage across masked state, TokenEncoder (1110), FeatureEncoder (430),
     and BeliefFeatureExtractor (5632), plus 9-segment `BeliefTracker::randomize_unseen` consistency.
  d) Parsing of all three 4p 2v2 training configs and ONNX inference in `GameSession`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import dinoboard_engine as engine
from training.cli import find_belief_config, find_game_config
from training.config import (
    parse_algorithm,
    parse_compact_replay,
    parse_klent_q_warmstart,
    parse_midgame_start,
    parse_opening_exploration,
    parse_replay_schedule,
    parse_selfplay_search,
)
from training.klent import parse_klent_config
from training.mcts_profile import apply_profile_overrides, resolve_profile
from training.model import (
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_onnx,
    export_onnx,
    validate_belief_config,
)
from training.optimizer import parse_optimizer_config
from training.search_schema import validate_search_dict

ROOT = Path(__file__).resolve().parents[2]
CFG_DIR = ROOT / "games" / "splendor" / "config"
MODEL_DIR = ROOT / "games" / "splendor" / "model"
PV_ONNX = MODEL_DIR / "splendor_tok_v2_4p_2v2.onnx"
BELIEF_ONNX = MODEL_DIR / "splendor_belief_tok_v2_4p_2v2.onnx"


@pytest.fixture(scope="module", autouse=True)
def _ensure_splendor_4p_2v2_onnx():
    import torch
    global PV_ONNX, BELIEF_ONNX
    if PV_ONNX.is_file() and BELIEF_ONNX.is_file():
        return
    tmp_dir = Path("/tmp/dinoboard_test_models/splendor_4p_2v2")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pv_tmp = tmp_dir / "pv_4p_2v2.onnx"
    bel_tmp = tmp_dir / "belief_4p_2v2.onnx"
    if not (pv_tmp.is_file() and bel_tmp.is_file()):
        meta = engine.game_metadata("splendor_tok_v2_4p_2v2")
        train_cfg = json.loads((CFG_DIR / "train_cpo_klent_4p_2v2.json").read_text(encoding="utf-8"))
        bcfg, _ = find_belief_config("splendor_tok_v2_4p_2v2")
        net_cfg = {**train_cfg["network"], "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128}
        b_small = {**bcfg, "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128}
        rng_state = torch.random.get_rng_state()
        try:
            torch.manual_seed(20260422)
            pv_net = create_model_from_config(
                net_cfg,
                input_dim=meta["feature_dim"],
                policy_dim=meta["action_space"],
                num_players=meta["num_players"],
                token_layout=meta["token_layout"],
            ).eval()
            b_net = create_belief_model_from_config(
                b_small,
                input_dim=meta["belief_feature_dim"],
                output_dim=meta["belief_logit_count"],
                sequence_layout=meta["belief_sequence_layout"],
            ).eval()
            export_onnx(pv_net, pv_tmp, meta["feature_dim"])
            export_belief_onnx(b_net, bel_tmp, meta["belief_feature_dim"])
        finally:
            torch.random.set_rng_state(rng_state)
    PV_ONNX = pv_tmp
    BELIEF_ONNX = bel_tmp


RESERVE_DECK_OFF = 24
TAKE_THREE_OFF = 30
PASS_ACTION = 154


def _assert_token_conservation_4p(state: dict) -> None:
    bank = state["bank"]
    for c in range(5):
        total = bank[c] + sum(p["gems"][c] for p in state["players"])
        assert total == 7, f"color {c} total {total} != 7"
        assert bank[c] >= 0 and all(p["gems"][c] >= 0 for p in state["players"])
    total_gold = bank[5] + sum(p["gems"][5] for p in state["players"])
    assert total_gold == 5 and bank[5] >= 0 and all(p["gems"][5] >= 0 for p in state["players"])


def _filter_events_for_observer(events: list[dict], observer: int) -> list[dict]:
    """Drop owner-private events when delivering traces to another seat."""
    out = []
    for ev in events:
        kind = ev["kind"]
        actor = ev["payload"].get("player")
        if kind in ("self_reserve_deck", "opp_buy_reserved_reveal") and actor != observer:
            continue
        out.append(ev)
    return out


# ---------------------------------------------------------------------------
# a) Classic 4p setup & equal-turn final round
# ---------------------------------------------------------------------------

class TestClassic4pSetupAndFinalRound:

    def test_metadata_and_classic_4p_components(self):
        games = set(engine.available_games())
        assert "splendor_v2_4p_2v2" in games
        assert "splendor_tok_v2_4p_2v2" in games

        meta_flat = engine.game_metadata("splendor_v2_4p_2v2")
        assert meta_flat["feature_dim"] == 430
        assert meta_flat["action_space"] == 155
        assert meta_flat["num_players"] == 4
        assert meta_flat["token_layout"] is None

        meta_tok = engine.game_metadata("splendor_tok_v2_4p_2v2")
        assert meta_tok["feature_dim"] == 1110
        assert meta_tok["action_space"] == 155
        assert meta_tok["num_players"] == 4
        assert meta_tok["has_belief_extractor"] is True
        assert meta_tok["belief_feature_dim"] == 5632
        assert meta_tok["belief_logit_count"] == 90
        assert meta_tok["belief_sequence_layout"] == {"classes": 90, "segments": 9, "prefix_dim": 909}
        lay = meta_tok["token_layout"]
        assert lay["num_tokens"] == 37 and lay["token_dim"] == 30
        assert lay["num_tokens"] * lay["token_dim"] == 1110

        gs = engine.GameSession("splendor_tok_v2_4p_2v2", seed=11)
        st = gs.get_state_dict()
        assert st["num_players"] == 4
        assert st["bank"] == [7, 7, 7, 7, 7, 5]
        assert len(st["nobles"]) == 5
        assert [len(t) for t in st["tableau"]] == [4, 4, 4]
        assert len(st["_test_all_deck_ids"]) == 90 - 12

        for _ in range(60):
            if gs.is_terminal:
                break
            act = gs.get_heuristic_action("rule_v1")["action"]
            gs.apply_action(act)
            _assert_token_conservation_4p(gs.get_state_dict())

    @pytest.mark.parametrize("trigger_seat", [0, 1, 2, 3])
    def test_15_points_completes_round_so_all_4_seats_take_equal_turns(self, trigger_seat):
        gs = engine.GameSession("splendor_tok_v2_4p_2v2", seed=37)
        turn_counts = [0, 0, 0, 0]

        while gs.current_player != trigger_seat or turn_counts[trigger_seat] == 0:
            cp = gs.current_player
            assert gs.get_state_dict()["stage"] == 0
            takes = [a for a in gs.get_legal_actions() if TAKE_THREE_OFF <= a < 60]
            gs.apply_action(takes[0] if takes else gs.get_legal_actions()[0])
            if gs.get_state_dict()["stage"] == 0:
                turn_counts[cp] += 1

        gs._force_write_field("player_points", [trigger_seat], 15)
        cp = gs.current_player
        assert cp == trigger_seat
        takes = [a for a in gs.get_legal_actions() if TAKE_THREE_OFF <= a < 60]
        gs.apply_action(takes[0])
        assert gs.get_state_dict()["stage"] == 0
        turn_counts[cp] += 1

        expected_rem = (0 + 4 - 1 - trigger_seat) % 4
        if expected_rem > 0:
            assert not gs.is_terminal
            assert gs.get_state_dict()["final_round_remaining"] == expected_rem
            while not gs.is_terminal:
                cur = gs.current_player
                assert gs.get_state_dict()["stage"] == 0
                leg = gs.get_legal_actions()
                takes = [a for a in leg if TAKE_THREE_OFF <= a < 60]
                gs.apply_action(takes[0] if takes else PASS_ACTION)
                if gs.get_state_dict()["stage"] == 0:
                    turn_counts[cur] += 1
        assert gs.is_terminal
        assert gs.get_state_dict()["final_round_remaining"] == 0
        assert len(set(turn_counts)) == 1, f"unequal turn counts at terminal: {turn_counts}"


# ---------------------------------------------------------------------------
# b) 2v2 team win/loss/tie-break & SplendorV2Team2v2ValueModel
# ---------------------------------------------------------------------------

def _eval_terminal_2v2_case(points: list[int], cards: list[int]) -> tuple[engine.GameSession, list[float]]:
    """Set up a 1-ply-to-terminal 4p 2v2 state, probe state_value_model via MCTS, then step to terminal."""
    gt = engine.GameSession("splendor_tok_v2_4p_2v2", seed=19)
    for _ in range(3):
        takes = [a for a in gt.get_legal_actions() if TAKE_THREE_OFF <= a < 60]
        gt.apply_action(takes[0])
    assert gt.current_player == 3 and gt.get_state_dict()["stage"] == 0

    # Ensure P3 cannot buy a card or claim a noble on the final move.
    for t in range(6):
        gt._force_write_field("player_gems", [3, t], 0)
    for c in range(5):
        gt._force_write_field("player_bonuses", [3, c], 0)
    for p in range(4):
        gt._force_write_field("player_points", [p], points[p])
        gt._force_write_field("player_cards_count", [p], cards[p])
    gt._force_write_field("final_round_remaining", [], 1)

    obs3 = engine.GameSession("splendor_tok_v2_4p_2v2", seed=19, model_path=str(PV_ONNX))
    obs3.apply_initial_observation(3, gt.extract_initial_observation(3))
    ai = obs3.get_ai_action(simulations=64, temperature=0.0, world_cap=1)
    action_values = ai["stats"]["action_values"]
    chosen = ai["action"]
    assert chosen in action_values and len(action_values[chosen]) == 4
    z_vec = [float(v) for v in action_values[chosen]]

    gt.apply_action(chosen)
    assert gt.is_terminal
    assert gt.winner == -1
    return gt, z_vec


class TestTeam2v2WinAndValueModel:

    @pytest.mark.parametrize(
        "points,cards,exp_winners,exp_losers,exp_z",
        [
            # 1) Single 1st-place player wins for their team even if teammate has 0 pts and enemy sum is higher
            ([16, 14, 0, 14], [5, 3, 2, 3], [0, 2], [1, 3], [1.0, -1.0, 1.0, -1.0]),
            ([14, 17, 14, 0], [3, 5, 3, 2], [1, 3], [0, 2], [-1.0, 1.0, -1.0, 1.0]),
            # 2) Same-team tie for 1st place -> that team wins
            ([16, 15, 16, 15], [4, 2, 4, 2], [0, 2], [1, 3], [1.0, -1.0, 1.0, -1.0]),
            ([15, 16, 15, 16], [2, 4, 2, 4], [1, 3], [0, 2], [-1.0, 1.0, -1.0, 1.0]),
            # 3) Cross-team tie on max points -> fewer purchased dev cards wins for that player's team
            ([16, 16, 5, 5], [6, 4, 3, 3], [1, 3], [0, 2], [-1.0, 1.0, -1.0, 1.0]),
            ([5, 17, 17, 5], [3, 7, 5, 3], [0, 2], [1, 3], [1.0, -1.0, 1.0, -1.0]),
            # 4) Cross-team tie on BOTH max points and fewest purchased dev cards -> draw
            ([16, 16, 10, 10], [5, 5, 4, 4], [], [], [0.0, 0.0, 0.0, 0.0]),
        ],
    )
    def test_2v2_terminal_winners_and_state_value_model(self, points, cards, exp_winners, exp_losers, exp_z):
        gs, z_vec = _eval_terminal_2v2_case(points, cards)
        assert gs.winners == exp_winners
        assert gs.losers == exp_losers
        assert gs.get_state_dict()["scores"] == [int(v) for v in exp_z]
        np.testing.assert_allclose(z_vec, exp_z, atol=1e-5)

    def test_selfplay_episode_2v2_terminal_z_values_contract(self):
        ep = engine.run_selfplay_episode(
            game_id="splendor_tok_v2_4p_2v2",
            seed=7,
            model_path=str(PV_ONNX),
            belief_model_path=str(BELIEF_ONNX),
            simulations=4,
            max_game_plies=400,
        )
        tz = [float(v) for v in ep["terminal_z_values"]]
        assert len(tz) == 4
        assert tz in ([1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0], [0.0, 0.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# c) Strict no partner card leakage & 9-segment randomize_unseen
# ---------------------------------------------------------------------------

class TestNoPartnerLeakageAnd9SegmentBelief:

    @pytest.mark.parametrize("me,tier", [(0, 0), (1, 1), (2, 2), (3, 0)])
    def test_partner_blind_reserve_hidden_and_byte_invariant_across_encoders(self, me, tier):
        opp = (me + 1) % 4
        partner = (me + 2) % 4
        seed = 100 + me * 10 + tier

        def drive_to_both_blind_reserves(sess: engine.GameSession, observer_sess: engine.GameSession | None = None) -> None:
            opp_done = False
            partner_done = False
            while not (opp_done and partner_done):
                cp = sess.current_player
                if cp == opp and not opp_done:
                    act = RESERVE_DECK_OFF + tier
                    opp_done = True
                elif cp == partner and not partner_done:
                    act = RESERVE_DECK_OFF + tier
                    partner_done = True
                else:
                    takes = [a for a in sess.get_legal_actions() if TAKE_THREE_OFF <= a < 60]
                    act = takes[0]
                if observer_sess is not None:
                    tr = sess.apply_action_with_trace(act, me)
                    ev = _filter_events_for_observer(tr["events"], me)
                    snap = sess.extract_initial_observation(me)["public_snapshot"]
                    observer_sess.apply_observation(tr["action"], ev, snap)
                else:
                    sess.apply_action(act)

        gt = engine.GameSession("splendor_tok_v2_4p_2v2", seed=seed)
        obs_inc = engine.GameSession("splendor_tok_v2_4p_2v2", seed=500 + me)
        obs_inc.apply_initial_observation(me, gt.extract_initial_observation(me))
        drive_to_both_blind_reserves(gt, obs_inc)

        slot = 0
        partner_cid = int(gt._read_field("reserved", [partner, slot]))
        opp_cid = int(gt._read_field("reserved", [opp, slot]))
        assert partner_cid >= 0 and opp_cid >= 0 and partner_cid != opp_cid
        assert gt.seat_sees_more_than(partner, me)

        # 1) Masked state & public state dict hide partner's blind card ID.
        assert int(obs_inc._read_field("reserved", [partner, slot])) == -1
        obs_res_slot = obs_inc.get_state_dict()["players"][partner]["reserved"][slot]
        assert obs_res_slot["visible"] is False
        assert obs_res_slot["tier"] == tier + 1
        assert "bonus" not in obs_res_slot and "points" not in obs_res_slot and "cost" not in obs_res_slot

        pub_res_slot = gt.get_public_state_dict(me)["players"][partner]["reserved"][slot]
        assert pub_res_slot["visible"] is False
        assert "bonus" not in pub_res_slot and "points" not in pub_res_slot and "cost" not in pub_res_slot

        # 2) Swap partner's blind-reserve truth with opp's same-tier unseen card (conserving all 90 cards).
        gt_b = engine.GameSession("splendor_tok_v2_4p_2v2", seed=seed)
        drive_to_both_blind_reserves(gt_b)
        assert int(gt_b._read_field("reserved", [partner, slot])) == partner_cid
        assert int(gt_b._read_field("reserved", [opp, slot])) == opp_cid
        gt_b._force_write_field("reserved", [partner, slot], opp_cid)
        gt_b._force_write_field("reserved", [opp, slot], partner_cid)

        assert gt.state_hash_for_perspective(me) == gt_b.state_hash_for_perspective(me)
        assert gt.get_public_state_dict(me) == gt_b.get_public_state_dict(me)

        obs_a = engine.GameSession("splendor_tok_v2_4p_2v2", seed=701)
        obs_b = engine.GameSession("splendor_tok_v2_4p_2v2", seed=702)
        obs_a.apply_initial_observation(me, gt.extract_initial_observation(me))
        obs_b.apply_initial_observation(me, gt_b.extract_initial_observation(me))

        # TokenEncoder (1110)
        tok_inc = np.asarray(obs_inc._encode(me)["features"], dtype=np.float32)
        tok_a = np.asarray(obs_a._encode(me)["features"], dtype=np.float32)
        tok_b = np.asarray(obs_b._encode(me)["features"], dtype=np.float32)
        assert tok_a.shape == (1110,)
        assert tok_a.tobytes() == tok_b.tobytes()
        assert tok_inc.tobytes() == tok_a.tobytes()
        # Partner token (rel=2 -> 1 + 4 + 12 + 2*3 + 0 = 23) has entity_id == 0.0 and hidden flag == 1.0
        tok_mat = tok_a.reshape(37, 30)
        assert tok_mat[23, 1] == 0.0
        assert tok_mat[23, 2 + 6] == 1.0

        # FeatureEncoder (430)
        feat_a = engine.GameSession("splendor_v2_4p_2v2", seed=801)
        feat_b = engine.GameSession("splendor_v2_4p_2v2", seed=802)
        feat_a.apply_initial_observation(me, gt.extract_initial_observation(me))
        feat_b.apply_initial_observation(me, gt_b.extract_initial_observation(me))
        fv_a = np.asarray(feat_a._encode(me)["features"], dtype=np.float32)
        fv_b = np.asarray(feat_b._encode(me)["features"], dtype=np.float32)
        assert fv_a.shape == (430,)
        assert fv_a.tobytes() == fv_b.tobytes()

        # BeliefFeatureExtractor (5632)
        bf_inc = np.asarray(obs_inc.belief_features(me), dtype=np.float32)
        bf_a = np.asarray(obs_a.belief_features(me), dtype=np.float32)
        bf_b = np.asarray(obs_b.belief_features(me), dtype=np.float32)
        assert bf_a.shape == (5632,)
        assert bf_a.tobytes() == bf_b.tobytes()
        assert bf_inc.tobytes() == bf_a.tobytes()
        bf_mat = bf_a.reshape(176, 32)
        assert bf_mat[partner_cid, 14] == 1.0
        assert bf_mat[opp_cid, 14] == 1.0

    def test_randomize_unseen_9_segments_no_duplicates_and_tier_valid(self):
        gt = engine.GameSession("splendor_tok_v2_4p_2v2", seed=77)
        obs0 = engine.GameSession(
            "splendor_tok_v2_4p_2v2",
            seed=901,
            model_path=str(PV_ONNX),
            belief_model_path=str(BELIEF_ONNX),
        )
        obs0.apply_initial_observation(0, gt.extract_initial_observation(0))

        blind_targets = {1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
        while any(blind_targets.values()):
            cp = gt.current_player
            leg = gt.get_legal_actions()
            if cp in blind_targets and blind_targets[cp] and (RESERVE_DECK_OFF + blind_targets[cp][0]) in leg:
                act = RESERVE_DECK_OFF + blind_targets[cp].pop(0)
            else:
                takes = [a for a in leg if TAKE_THREE_OFF <= a < 60]
                act = takes[0] if takes else leg[0]
            tr = gt.apply_action_with_trace(act, 0)
            ev = _filter_events_for_observer(tr["events"], 0)
            snap = gt.extract_initial_observation(0)["public_snapshot"]
            obs0.apply_observation(tr["action"], ev, snap)

        bf0 = np.asarray(obs0.belief_features(0), dtype=np.float32).reshape(176, 32)
        assert np.isfinite(bf0).all()
        ai = obs0.get_ai_action(simulations=32, temperature=0.0, world_cap=16)
        assert ai["action"] in obs0.get_legal_actions()

        for seed in (5, 13, 29):
            res = engine.test_belief_tracker("splendor_tok_v2_4p_2v2", seed=seed, plies=28, randomize_trials=15)
            orig_hash = res["original_hash"]
            tableau_set = set(res["tableau_cards"])
            for t_idx, (th, tdeck, tst) in enumerate(
                zip(res["trial_hashes"], res["trial_decks"], res["trial_states"])
            ):
                assert th == orig_hash, f"seed={seed} trial={t_idx}: randomize_unseen altered observer-0 hash"
                assert len(tdeck) == len(set(tdeck)), f"seed={seed} trial={t_idx}: duplicate cards in sampled deck"
                assert tableau_set.isdisjoint(tdeck)
                for p in range(4):
                    for slot in tst["players"][p]["reserved"]:
                        assert slot["tier"] in (1, 2, 3)

        ep = engine.run_selfplay_episode(
            game_id="splendor_tok_v2_4p_2v2",
            seed=43,
            model_path=str(PV_ONNX),
            belief_model_path=str(BELIEF_ONNX),
            simulations=8,
            max_game_plies=60,
        )
        assert len(ep["belief_samples"]) > 0
        for bs in ep["belief_samples"]:
            rem = np.asarray(bs["remaining"], dtype=np.int32)
            hands = np.asarray(bs["hand_counts"], dtype=np.int32)
            assert rem.shape == (90,) and hands.shape == (9, 90)
            assert np.all(hands >= 0)
            assert np.all(hands.sum(axis=0) <= rem), "duplicate card assigned across the 9 belief segments"
            for rel in range(3):
                assert not hands[rel * 3 + 0, 40:].any()
                assert not hands[rel * 3 + 1, :40].any() and not hands[rel * 3 + 1, 70:].any()
                assert not hands[rel * 3 + 2, :70].any()


# ---------------------------------------------------------------------------
# d) Training configs & exported ONNX inference
# ---------------------------------------------------------------------------

class TestTrainingConfigsAndOnnxInference:

    @pytest.mark.parametrize(
        "cfg_name,exp_algo",
        [
            ("train_puct_warmstart_4p_2v2.json", "alphazero"),
            ("train_cpo_klent_4p_2v2.json", "klent"),
            ("train_puct800_finetune_4p_2v2.json", "alphazero"),
        ],
    )
    def test_training_configs_parse_cleanly(self, cfg_name, exp_algo):
        game_cfg = find_game_config("splendor_tok_v2_4p_2v2")
        max_plies = int(game_cfg["max_game_plies"])
        cfg = json.loads((CFG_DIR / cfg_name).read_text(encoding="utf-8"))
        tcfg = cfg["training"]

        assert parse_algorithm(tcfg) == exp_algo
        assert parse_opening_exploration(tcfg, max_plies) is not None
        assert parse_midgame_start(tcfg, max_plies) is not None
        parse_compact_replay(tcfg)
        parse_optimizer_config(tcfg)
        parse_selfplay_search(tcfg)
        eval_prof = apply_profile_overrides(
            "splendor_tok_v2_4p_2v2",
            resolve_profile("splendor_tok_v2_4p_2v2", "eval"),
            tcfg["mcts_eval_overrides"],
        )
        assert eval_prof.world_cap == 64

        if exp_algo == "klent":
            kcfg = parse_klent_config(tcfg)
            assert kcfg is not None and kcfg.cpo is not None
            assert kcfg.cpo.num_followers == 3
            parse_replay_schedule(tcfg, require_pv=False, require_belief=True)
        else:
            parse_replay_schedule(tcfg, require_pv=True, require_belief=True)
            sp = apply_profile_overrides(
                "splendor_tok_v2_4p_2v2",
                resolve_profile("splendor_tok_v2_4p_2v2", "selfplay"),
                tcfg["mcts_selfplay_overrides"],
            )
            assert sp.search == {}
            if "warmstart" in cfg_name:
                assert parse_klent_q_warmstart(tcfg) is not None

    def test_online_search_and_mcts_json_compat(self):
        mcts_cfg = json.loads((CFG_DIR / "mcts.json").read_text(encoding="utf-8"))
        assert mcts_cfg["world_cap"] == 256

        online = json.loads((CFG_DIR / "online_search.json").read_text(encoding="utf-8"))
        for prof_name in ("tok_v2_4p_2v2_puct", "tok_v2_4p_2v2_gumbel"):
            prof = online["profiles"][prof_name]
            assert prof["variant"] == "splendor_tok_v2_4p_2v2"
            assert prof["world_cap"] == 64
            assert prof["endgame_solver"]["tail_solve_enabled"] is False
            if prof["search"]:
                validate_search_dict(prof["search"], where=prof_name, require_algorithm=True, for_selfplay=False)

    def test_exported_onnx_models_infer_in_gamesession(self, tmp_path):
        assert PV_ONNX.is_file() and BELIEF_ONNX.is_file()
        gs = engine.GameSession(
            "splendor_tok_v2_4p_2v2",
            seed=2026,
            model_path=str(PV_ONNX),
            belief_model_path=str(BELIEF_ONNX),
        )
        for _ in range(8):
            if gs.is_terminal:
                break
            res = gs.get_ai_action(simulations=16, temperature=0.0, world_cap=8)
            assert res["action"] in gs.get_legal_actions()
            assert res["stats"]["simulations"] == 16
            gs.apply_action(res["action"])

        meta = engine.game_metadata("splendor_tok_v2_4p_2v2")
        train_cfg = json.loads((CFG_DIR / "train_cpo_klent_4p_2v2.json").read_text(encoding="utf-8"))
        bcfg, _ = find_belief_config("splendor_tok_v2_4p_2v2")
        validate_belief_config(bcfg)

        pv_net = create_model_from_config(
            train_cfg["network"],
            input_dim=meta["feature_dim"],
            policy_dim=meta["action_space"],
            num_players=meta["num_players"],
            token_layout=meta["token_layout"],
        ).eval()
        b_net = create_belief_model_from_config(
            bcfg,
            input_dim=meta["belief_feature_dim"],
            output_dim=meta["belief_logit_count"],
            sequence_layout=meta["belief_sequence_layout"],
        ).eval()

        pv_tmp = tmp_path / "pv_4p_2v2.onnx"
        b_tmp = tmp_path / "belief_4p_2v2.onnx"
        export_onnx(pv_net, pv_tmp, meta["feature_dim"])
        export_belief_onnx(b_net, b_tmp, meta["belief_feature_dim"])

        gs2 = engine.GameSession(
            "splendor_tok_v2_4p_2v2",
            seed=99,
            model_path=str(pv_tmp),
            belief_model_path=str(b_tmp),
        )
        gs2.apply_action(RESERVE_DECK_OFF + 0)
        res2 = gs2.get_ai_action(simulations=12, temperature=0.0, world_cap=4)
        assert res2["action"] in gs2.get_legal_actions()
