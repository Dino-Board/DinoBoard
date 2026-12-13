"""Splendor V2 comprehensive tests:
1. Variant registration, metadata, and TokenLayout contract (2p/tok/3p/4p)
2. Single-step combination token return (83 actions: 6 + 21 + 56)
3. Two-step purchase & 6 payment modes (pay_normal + 5 gold-for-color replacements)
4. Hidden info & mid-game bootstrap consistency at every ply (incl. blind reserve & stage 3)
5. Token encoder stage-3 pending card features, slot-permutation equivariance (stages 0..3),
   and end-to-end selfplay / heuristic / tail_solve.
"""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
import torch

import dinoboard_engine as engine
from conftest import get_test_model
from training.model import TokenTransformerPVNet, create_model_from_config

BUY_FACEUP_OFF = 0
RESERVE_FACEUP_OFF = 12
RESERVE_DECK_OFF = 24
BUY_RESERVED_OFF = 27
TAKE_THREE_OFF = 30
CHOOSE_NOBLE_OFF = 60
PAY_OFF = 63
RETURN1_OFF = 69
RETURN2_OFF = 75
RETURN3_OFF = 96
PASS_ACTION_2P = 152

RETURN2_COMBOS = list(itertools.combinations_with_replacement(range(6), 2))
RETURN3_COMBOS = list(itertools.combinations_with_replacement(range(6), 3))
assert len(RETURN2_COMBOS) == 21 and len(RETURN3_COMBOS) == 56

BANK_PER_COLOR = {2: 4, 3: 5, 4: 7}


def _assert_token_conservation(state: dict) -> None:
    n = state["num_players"]
    bank = state["bank"]
    for c in range(5):
        total = bank[c] + sum(p["gems"][c] for p in state["players"])
        assert total == BANK_PER_COLOR[n], f"color {c} leak: {total} != {BANK_PER_COLOR[n]}"
        assert bank[c] >= 0 and all(p["gems"][c] >= 0 for p in state["players"])
    total_gold = bank[5] + sum(p["gems"][5] for p in state["players"])
    assert total_gold == 5 and bank[5] >= 0 and all(p["gems"][5] >= 0 for p in state["players"])


def _expected_return_actions(gems: list[int], k: int) -> set[int]:
    if k == 1:
        return {RETURN1_OFF + t for t in range(6) if gems[t] >= 1}
    if k == 2:
        out = set()
        for idx, (a, b) in enumerate(RETURN2_COMBOS):
            need = [0] * 6
            need[a] += 1
            need[b] += 1
            if all(gems[t] >= need[t] for t in range(6)):
                out.add(RETURN2_OFF + idx)
        return out
    if k == 3:
        out = set()
        for idx, (a, b, c) in enumerate(RETURN3_COMBOS):
            need = [0] * 6
            need[a] += 1
            need[b] += 1
            need[c] += 1
            if all(gems[t] >= need[t] for t in range(6)):
                out.add(RETURN3_OFF + idx)
        return out
    raise ValueError(k)


# ---------------------------------------------------------------------------
# 1. Variant registration & metadata + TokenLayout contract
# ---------------------------------------------------------------------------

class TestVariantsAndMetadata:

    @pytest.mark.parametrize("game_id,feat_dim,act_space,n_players,has_tok", [
        ("splendor_v2", 310, 153, 2, False),
        ("splendor_tok_v2", 810, 153, 2, True),
        ("splendor_v2_3p", 370, 154, 3, False),
        ("splendor_v2_4p", 430, 155, 4, False),
    ])
    def test_variants_registered_and_metadata(self, game_id, feat_dim, act_space, n_players, has_tok):
        assert game_id in engine.available_games()
        meta = engine.game_metadata(game_id)
        assert meta["feature_dim"] == feat_dim
        assert meta["action_space"] == act_space
        assert meta["num_players"] == n_players
        assert (meta["token_layout"] is not None) is has_tok
        enc = engine.encode_state(game_id, seed=7)
        assert len(enc["features"]) == feat_dim
        assert len(enc["legal_mask"]) == act_space

    def test_token_layout_contract(self):
        meta = engine.game_metadata("splendor_tok_v2")
        lay = meta["token_layout"]
        assert lay["num_tokens"] == 27 and lay["token_dim"] == 30
        assert lay["num_tokens"] * lay["token_dim"] == 810
        assert lay["num_token_types"] == 5 and lay["num_pointer_heads"] == 4
        assert lay["num_entity_ids"] == 103
        assert lay["token_types"] == [0] + [1] * 2 + [2] * 18 + [3] * 3 + [4] * 3
        at, ah = lay["action_token"], lay["action_head"]
        assert len(at) == 153 and len(ah) == 153
        for i in range(12):
            assert (at[i], ah[i]) == (3 + i, 0)
            assert (at[12 + i], ah[12 + i]) == (3 + i, 1)
        for t in range(3):
            assert (at[24 + t], ah[24 + t]) == (24 + t, 2)
            assert (at[27 + t], ah[27 + t]) == (15 + t, 0)
        for i in range(3):
            assert (at[60 + i], ah[60 + i]) == (21 + i, 3)
        for a in list(range(30, 60)) + list(range(63, 153)):
            assert (at[a], ah[a]) == (-1, -1)


# ---------------------------------------------------------------------------
# 2. Single-step combination token return (83 actions: 6 + 21 + 56)
# ---------------------------------------------------------------------------

RETURN_TRAJECTORIES = {
    1: [30, 24, 30, 24, 24, 24, 24, 39, 30],              # P0 reaches 11: [3,3,3,0,0,2]
    2: [30, 24, 30, 24, 24, 39, 24, 39, 24, 24, 31],      # P0 reaches 12: [3,3,2,1,0,3]
    3: [30, 24, 30, 24, 31, 39, 24, 24, 30],              # P0 reaches 13: [4,4,3,1,0,1]
}


class TestSingleStepComboReturn:

    @pytest.mark.parametrize("target_k", [1, 2, 3])
    def test_combo_return_exact_multiset_and_one_step_completion(self, target_k):
        seq = RETURN_TRAJECTORIES[target_k]
        gs = engine.GameSession("splendor_v2", seed=19)
        for a in seq:
            assert a in gs.get_legal_actions()
            gs.apply_action(a)
        st = gs.get_state_dict()
        p0_gems = st["players"][0]["gems"]
        assert st["current_player"] == 0 and st["stage"] == 1
        assert st["pending_returns"] == target_k and sum(p0_gems) == 10 + target_k
        legal = set(gs.get_legal_actions())
        expected = _expected_return_actions(p0_gems, target_k)
        assert legal == expected and len(legal) > 0
        if target_k >= 2:
            # Verify double-same-color and gold-containing combos are both present
            has_same_pair = any(len(set( gs.get_action_info(a)["tokens"] )) < target_k for a in legal)
            has_gold = any(5 in gs.get_action_info(a)["tokens"] for a in legal)
            assert has_same_pair and has_gold
        for ret_act in sorted(legal):
            g2 = engine.GameSession("splendor_v2", seed=19)
            for a in seq:
                g2.apply_action(a)
            toks = g2.get_action_info(ret_act)["tokens"]
            g2.apply_action(ret_act)
            st2 = g2.get_state_dict()
            assert st2["stage"] == 0 and st2["pending_returns"] == 0 and st2["current_player"] == 1
            assert sum(st2["players"][0]["gems"]) == 10
            for t in range(6):
                assert st2["players"][0]["gems"][t] == p0_gems[t] - toks.count(t)
            _assert_token_conservation(st2)


# ---------------------------------------------------------------------------
# 3. Fixed two-step purchase & 6 payment modes
# ---------------------------------------------------------------------------

def _replay(seed: int, seq: list[int], game_id: str = "splendor_v2"):
    gs = engine.GameSession(game_id, seed=seed)
    for a in seq:
        gs.apply_action(a)
    return gs


def _pick_gem_action_toward(gs, cost: list[int], gems: list[int]) -> int:
    legal = gs.get_legal_actions()
    if gs.get_state_dict()["stage"] == 1:
        best = max(legal, key=lambda a: sum(max(0, gems[t] - cost[t]) if t < 5 else 0
                                            for t in gs.get_action_info(a)["tokens"]))
        return best
    take_acts = [a for a in legal if 30 <= a < 60]
    return take_acts[0] if take_acts else legal[0]


class TestTwoStepBuyAndSixPaymentModes:

    def test_step1_defers_deduction_and_replenish_and_no_spare_gold(self):
        gs = engine.GameSession("splendor_v2", seed=11)
        while True:
            st0 = gs.get_state_dict()
            legal = gs.get_legal_actions()
            if st0["current_player"] == 0 and st0["stage"] == 0:
                buys = [a for a in legal if 0 <= a < 4]
                if buys:
                    buy_act = buys[0]
                    break
                target_cost = st0["tableau"][0][0]["cost"]
                gs.apply_action(_pick_gem_action_toward(gs, target_cost, st0["players"][0]["gems"]))
            else:
                gs.apply_action(legal[-1] if st0["stage"] == 1 else [a for a in legal if a >= 30][0])
        card = st0["tableau"][0][buy_act]
        assert st0["players"][0]["gems"][5] == 0  # spare_gold == 0
        gs.apply_action(buy_act)
        st1 = gs.get_state_dict()
        assert st1["stage"] == 3 and st1["current_player"] == 0
        assert st1["players"][0]["gems"] == st0["players"][0]["gems"] and st1["bank"] == st0["bank"]
        assert st1["deck_sizes"] == st0["deck_sizes"] and st1["tableau"] == st0["tableau"]
        assert gs.get_legal_actions() == [PAY_OFF]
        gs.apply_action(PAY_OFF)
        st2 = gs.get_state_dict()
        assert st2["deck_sizes"][0] == st0["deck_sizes"][0] - 1 and len(st2["tableau"][0]) == 4
        assert st2["players"][0]["bonuses"][card["bonus"]] == st0["players"][0]["bonuses"][card["bonus"]] + 1
        assert st2["players"][0]["points"] >= st0["players"][0]["points"] + card["points"]
        _assert_token_conservation(st2)

    def test_spare_gold_replacement_modes_and_bonus_only_free_buy(self):
        seq: list[int] = [12, 39, 24, 39, 24, 39]  # P0 reserves slot 0 + 2 deck cards -> 3 golds
        gs = _replay(23, seq)
        card = gs.get_state_dict()["players"][0]["reserved"][0]
        while True:
            st = gs.get_state_dict()
            legal = gs.get_legal_actions()
            p0 = st["players"][0]
            use_gem = [min(max(0, card["cost"][c] - p0["bonuses"][c]), p0["gems"][c]) for c in range(5)]
            mand_gold = sum(max(0, card["cost"][c] - p0["bonuses"][c]) - use_gem[c] for c in range(5))
            if st["current_player"] == 0 and st["stage"] == 0 and 27 in legal:
                if p0["gems"][5] - mand_gold >= 1 and sum(u >= 1 for u in use_gem) >= 1:
                    break
            if st["current_player"] == 0:
                if st["stage"] == 1:
                    non_gold = [a for a in legal if 5 not in gs.get_action_info(a)["tokens"]]
                    act = max(non_gold or legal, key=lambda a: sum(
                        1 for t in gs.get_action_info(a)["tokens"] if t < 5 and p0["gems"][t] > card["cost"][t]))
                else:
                    need_c = {c for c in range(5) if p0["gems"][c] < card["cost"][c]}
                    take = [a for a in legal if 30 <= a < 55]
                    act = max(take, key=lambda a: sum(c in need_c for c in gs.get_action_info(a).get("colors", [])))
            else:
                act = [a for a in legal if a >= 30][0]
            seq.append(act)
            gs.apply_action(act)
        st_pre = gs.get_state_dict()
        gs.apply_action(27)
        st_mid = gs.get_state_dict()
        assert st_mid["stage"] == 3 and st_mid["players"][0]["gems"] == st_pre["players"][0]["gems"]
        assert len(st_mid["players"][0]["reserved"]) == len(st_pre["players"][0]["reserved"])
        expected_pays = [PAY_OFF] + [PAY_OFF + 1 + r for r in range(5) if use_gem[r] >= 1]
        assert gs.get_legal_actions() == expected_pays and len(expected_pays) >= 2
        g_norm = _replay(23, seq + [27, PAY_OFF])
        st_norm = g_norm.get_state_dict()
        _assert_token_conservation(st_norm)
        for r in [c for c in range(5) if use_gem[c] >= 1]:
            g_rep = _replay(23, seq + [27, PAY_OFF + 1 + r])
            st_rep = g_rep.get_state_dict()
            assert st_rep["players"][0]["gems"][r] == st_norm["players"][0]["gems"][r] + 1
            assert st_rep["players"][0]["gems"][5] == st_norm["players"][0]["gems"][5] - 1
            for c in range(5):
                if c != r:
                    assert st_rep["players"][0]["gems"][c] == st_norm["players"][0]["gems"][c]
            assert len(st_rep["players"][0]["reserved"]) == len(st_pre["players"][0]["reserved"]) - 1
            _assert_token_conservation(st_rep)
        # Free bonus-covered purchase with spare_gold >= 1 -> only pay_normal
        found_free_with_gold = False
        for s in range(30):
            gf = engine.GameSession("splendor_v2", seed=100 + s)
            for _ in range(120):
                if gf.is_terminal:
                    break
                stf = gf.get_state_dict()
                cp = stf["current_player"]
                pf = stf["players"][cp]
                leg = gf.get_legal_actions()
                if stf["stage"] == 0 and pf["gems"][5] == 0 and 24 in leg and len(pf["reserved"]) == 0:
                    gf.apply_action(24)
                    continue
                if stf["stage"] == 0 and pf["gems"][5] >= 1:
                    free_buys = [a for a in leg if 0 <= a < 12 and a % 4 < len(stf["tableau"][a // 4])
                                 and all(stf["tableau"][a // 4][a % 4]["cost"][c] <= pf["bonuses"][c] for c in range(5))]
                    if free_buys:
                        gf.apply_action(free_buys[0])
                        assert gf.get_state_dict()["stage"] == 3 and gf.get_legal_actions() == [PAY_OFF]
                        found_free_with_gold = True
                        break
                gf.apply_action(gf.get_heuristic_action("rule_v1")["action"])
            if found_free_with_gold:
                break
        assert found_free_with_gold


# ---------------------------------------------------------------------------
# 4. Hidden info & mid-game bootstrap consistency (incl. blind reserve & stage 3)
# ---------------------------------------------------------------------------

class TestHiddenInfoAndMidgameBootstrap:

    @pytest.mark.parametrize("seed", [5, 17, 42])
    @pytest.mark.parametrize("observer_seat", [0, 1])
    def test_midgame_bootstrap_matches_streamed_every_ply(self, seed, observer_seat):
        gt = engine.GameSession("splendor_v2", seed=seed)
        streamed = engine.GameSession("splendor_v2", seed=seed + 1000)
        streamed.apply_initial_observation(observer_seat, gt.extract_initial_observation(observer_seat))
        saw_blind = [False, False]
        saw_stage3_blind_buy = [False, False]
        blind_pending = [False, False]
        for ply in range(55):
            if gt.is_terminal:
                break
            st = gt.get_state_dict()
            cp = st["current_player"]
            leg = gt.get_legal_actions()
            p_cp = st["players"][cp]
            if st["stage"] == 0 and not saw_blind[cp] and 24 in leg:
                act = 24
                saw_blind[cp] = True
                blind_pending[cp] = True
            elif st["stage"] == 0 and blind_pending[cp] and 27 in leg:
                act = 27
            elif st["stage"] == 0 and blind_pending[cp] and p_cp["reserved"]:
                rcost = p_cp["reserved"][0]["cost"]
                need_c = {c for c in range(5) if p_cp["gems"][c] + p_cp["bonuses"][c] < rcost[c]}
                take = [a for a in leg if 30 <= a < 55]
                act = max(take, key=lambda a: sum(
                    c in need_c for c in gt.get_action_info(a).get("colors", []))) if take else leg[0]
            else:
                act = gt.get_heuristic_action("rule_v1")["action"]
            was_blind_buy = (st["stage"] == 0 and act == 27 and blind_pending[cp])
            trace = gt.apply_action_with_trace(act, observer_seat)
            streamed.apply_observation(trace["action"], trace["events"], trace["public_snapshot"])
            st_after = gt.get_state_dict()
            if was_blind_buy:
                assert st_after["stage"] == 3
                saw_stage3_blind_buy[cp] = True
                blind_pending[cp] = False
            attached_obs = engine.GameSession("splendor_v2", seed=seed + 2000 + ply)
            attached_obs.apply_initial_observation(observer_seat, gt.extract_initial_observation(observer_seat))
            assert attached_obs.get_belief_snapshot() == streamed.get_belief_snapshot(), (
                f"seed={seed} obs={observer_seat} ply={ply} stage={st_after['stage']} belief mismatch")
            if not gt.is_terminal:
                decide_seat = gt.current_player
                if decide_seat == observer_seat:
                    assert attached_obs.get_legal_actions() == streamed.get_legal_actions() == gt.get_legal_actions()
                attached_cur = engine.GameSession("splendor_v2", seed=seed + 3000 + ply)
                attached_cur.apply_initial_observation(decide_seat, gt.extract_initial_observation(decide_seat))
                assert attached_cur.get_legal_actions() == gt.get_legal_actions()
        assert all(saw_blind) and all(saw_stage3_blind_buy)


# ---------------------------------------------------------------------------
# 5. Token encoding (stage 3), slot-permutation equivariance (stages 0..3), E2E
# ---------------------------------------------------------------------------

class TestTokenEncoderEquivarianceAndEngineE2E:

    def test_stage3_global_token_and_slot_equivariance_all_stages(self):
        meta = engine.game_metadata("splendor_tok_v2")
        lay = meta["token_layout"]
        T, F, A = lay["num_tokens"], lay["token_dim"], meta["action_space"]

        # Verify stage == 3 Global Token f[13] == 1.0 and pending card attrs (faceup & reserved)
        for from_reserve in (False, True):
            gs = engine.GameSession("splendor_tok_v2", seed=31)
            events: list[tuple[int, int]] = []
            if from_reserve:
                gs.apply_action(12)
                events.append((0, 12))
            while True:
                st = gs.get_state_dict()
                cp = st["current_player"]
                leg = gs.get_legal_actions()
                target_acts = ([27] if from_reserve else [0, 1, 2, 3])
                hit = [a for a in target_acts if cp == 0 and st["stage"] == 0 and a in leg]
                if hit:
                    buy_a = hit[0]
                    card = st["players"][0]["reserved"][0] if from_reserve else st["tableau"][0][buy_a]
                    bonuses = st["players"][0]["bonuses"]
                    gs.apply_action(buy_a)
                    events.append((0, buy_a))
                    break
                act = gs.get_heuristic_action("rule_v1")["action"]
                gs.apply_action(act)
                events.append((cp, act))
            assert gs.get_state_dict()["stage"] == 3
            tok = np.asarray(engine.encode_state_for_perspective(
                "splendor_tok_v2", 31, 0, -1, events)["features"], dtype=np.float32).reshape(T, F)
            assert tok[0, 0] == 1.0
            f = tok[0, 2:]
            assert f[13] == 1.0 and f[8] == 0.0 and f[9] == 0.0 and f[10] == 0.0
            for c in range(5):
                assert np.isclose(f[14 + c], max(0, card["cost"][c] - bonuses[c]) / 7.0)
                assert f[19 + c] == (1.0 if card["bonus"] == c else 0.0)
            assert np.isclose(f[24], card["points"] / 5.0) and np.isclose(f[25], card["tier"] / 3.0)
            assert f[26] == (1.0 if from_reserve else 0.0)

        # Collect frames covering stages 0, 1, 2, 3 and verify TokenTransformerPVNet equivariance
        frames_by_stage: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: [], 3: []}
        ev_ret = [(i % 2, a) for i, a in enumerate(RETURN_TRAJECTORIES[2])]
        frames_by_stage[1].append(np.asarray(engine.encode_state_for_perspective(
            "splendor_tok_v2", 19, 0, -1, ev_ret)["features"], dtype=np.float32))
        for s in range(15):
            gs = engine.GameSession("splendor_tok_v2", seed=50 + s)
            evs: list[tuple[int, int]] = []
            for _ in range(220):
                if gs.is_terminal:
                    break
                st = gs.get_state_dict()
                stg, cp = st["stage"], st["current_player"]
                if len(frames_by_stage[stg]) < 4:
                    frames_by_stage[stg].append(np.asarray(engine.encode_state_for_perspective(
                        "splendor_tok_v2", 50 + s, cp, -1, evs)["features"], dtype=np.float32))
                leg = gs.get_legal_actions()
                act = None
                if stg == 0 and st["nobles"]:
                    req = st["nobles"][0]["requirements"]
                    bon = st["players"][cp]["bonuses"]
                    want_b = {c for c in range(5) if bon[c] < req[c]}
                    t1_buys = [a for a in leg if 0 <= a < 8 and a % 4 < len(st["tableau"][a // 4])
                                and st["tableau"][a // 4][a % 4]["bonus"] in want_b]
                    if t1_buys:
                        act = t1_buys[0]
                    else:
                        cands = [st["tableau"][0][j]["cost"] for j in range(len(st["tableau"][0]))
                                 if st["tableau"][0][j]["bonus"] in want_b]
                        if cands:
                            need_g = {c for c in range(5) if st["players"][cp]["gems"][c] + bon[c] < cands[0][c]}
                            takes = [a for a in leg if 30 <= a < 55]
                            if takes and need_g:
                                act = max(takes, key=lambda a: sum(
                                    c in need_g for c in gs.get_action_info(a).get("colors", [])))
                if act is None:
                    act = gs.get_heuristic_action("rule_v1")["action"]
                gs.apply_action(act)
                evs.append((cp, act))
            if all(len(v) >= 2 for k, v in frames_by_stage.items() if k != 1):
                break
        assert all(len(v) >= 1 for v in frames_by_stage.values()), f"missing stages: {[k for k, v in frames_by_stage.items() if not v]}"
        torch.manual_seed(0)
        net = create_model_from_config(
            {"type": "token_transformer", "d_model": 64, "num_layers": 2, "num_heads": 4, "ffn_dim": 128},
            input_dim=meta["feature_dim"], policy_dim=A, num_players=2, token_layout=lay).eval()
        rng = np.random.default_rng(123)
        for stg, xs in frames_by_stage.items():
            for x in xs:
                tok = x.reshape(T, F)
                slot_perm, act_perm = np.arange(T), np.arange(A)
                for tier in range(3):
                    p = rng.permutation(4)
                    for j in range(4):
                        slot_perm[3 + tier * 4 + j] = 3 + tier * 4 + p[j]
                        act_perm[tier * 4 + j] = tier * 4 + p[j]
                        act_perm[12 + tier * 4 + j] = 12 + tier * 4 + p[j]
                p = rng.permutation(3)
                for j in range(3):
                    slot_perm[15 + j] = 15 + p[j]
                    act_perm[27 + j] = 27 + p[j]
                p = rng.permutation(3)
                for j in range(3):
                    slot_perm[21 + j] = 21 + p[j]
                    act_perm[60 + j] = 60 + p[j]
                xp = tok[slot_perm].reshape(-1)
                with torch.no_grad():
                    pol, val = net(torch.from_numpy(np.stack([x, xp])))
                torch.testing.assert_close(val[1], val[0], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(pol[1], pol[0][torch.from_numpy(act_perm)], atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("game_id", ["splendor_v2", "splendor_tok_v2"])
    def test_selfplay_heuristic_and_tailsolve_e2e(self, game_id):
        gs = engine.GameSession(game_id, seed=7)
        for _ in range(20):
            if gs.is_terminal:
                break
            h = gs.get_heuristic_action("rule_v1")
            assert h["action"] in gs.get_legal_actions()
            gs.apply_action(h["action"])
        ts = engine.tail_solve(game_id=game_id, seed=7, perspective_player=0, depth_limit=2, node_budget=500)
        assert "value" in ts and "budget_exceeded" in ts
        ep = engine.run_selfplay_episode(
            game_id=game_id, seed=7, model_path=get_test_model(game_id),
            simulations=8, max_game_plies=35, tail_solve_enabled=True,
            tail_solve_depth_limit=2, tail_solve_node_budget=200)
        assert ep["total_plies"] > 0 and len(ep["samples"]) > 0
        assert ep["tail_solve_successes"] <= ep["tail_solve_completed"] <= ep["tail_solve_attempts"]
