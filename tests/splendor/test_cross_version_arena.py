"""Cross-version Splendor V2 vs V1 arena tests (83-combo bijection, V1==V1 equiv, V2 vs trained V1)."""
from __future__ import annotations

import itertools
import dinoboard_engine as engine
from scripts import splendor_v2_vs_v1_arena as arena


def _check_tokens(state_dict: dict) -> None:
    bank = state_dict["bank"]
    players = state_dict["players"]
    for c in range(5):
        assert bank[c] + sum(p["gems"][c] for p in players) == 4
        assert bank[c] >= 0 and all(p["gems"][c] >= 0 for p in players)
    assert bank[5] + sum(p["gems"][5] for p in players) == 5
    assert bank[5] >= 0 and all(p["gems"][5] >= 0 for p in players)


def test_return_combo_bidirectional_bijection() -> None:
    gs = engine.GameSession("splendor_tok_v2", seed=1)
    seen_multisets: set[tuple[int, ...]] = set()
    for act in range(arena.V2_RETURN1_OFF, arena.V2_RETURN_END):
        toks = arena.decode_v2_return_combo(act)
        assert toks == sorted(toks) and 1 <= len(toks) <= 3
        assert gs.get_action_info(act)["tokens"] == toks
        for perm in set(itertools.permutations(toks)):
            v1_seq = [arena.V1_RETURN_OFF + t for t in perm]
            decoded_from_v1 = [a - arena.V1_RETURN_OFF for a in v1_seq]
            assert arena.encode_v2_return_combo(decoded_from_v1) == act
        seen_multisets.add(tuple(toks))
    assert len(seen_multisets) == 83  # 6 + 21 + 56


def test_v1_vs_v1_equivalence_under_v2_referee() -> None:
    saw_multi_return, saw_buy = False, False
    for seed in (19, 23, 37, 51):
        v1_native = engine.GameSession("splendor_tok", seed, "", False)
        v1_obs0 = engine.GameSession("splendor_tok", seed + 500, "", False)
        v1_obs1 = engine.GameSession("splendor_tok", seed + 600, "", False)
        gt0 = engine.GameSession("splendor_tok_v2", seed, "", False)
        gt1 = engine.GameSession("splendor_tok_v2", seed, "", False)
        v1_plies = 0
        for seat, obs, gt in ((0, v1_obs0, gt0), (1, v1_obs1, gt1)):
            init = gt.extract_initial_observation(seat)
            obs.apply_initial_observation(seat, {
                "public_snapshot": arena.v2_snap_to_v1(init["public_snapshot"], 0),
                "tracker_init": init["tracker_init"],
            })

        forced_prefix = [30, 24, 30, 24, 31, 39, 24, 24, 30] if seed == 19 else []
        turn_idx = 0
        while not v1_native.is_terminal and not gt0.is_terminal:
            cp_now, leg_nat = v1_native.current_player, sorted(v1_native.get_legal_actions())
            act_obs, pas_obs = (v1_obs0, v1_obs1) if cp_now == 0 else (v1_obs1, v1_obs0)
            assert sorted(act_obs.get_legal_actions()) == leg_nat
            assert [a for a in sorted(pas_obs.get_legal_actions()) if not (27 <= a < 30)] == [a for a in leg_nat if not (27 <= a < 30)]
            assert sorted(arena.map_v2_turn_legal_to_v1(gt0.get_legal_actions())) == leg_nat
            a1 = forced_prefix[turn_idx] if (turn_idx < len(forced_prefix) and forced_prefix[turn_idx] in leg_nat) \
                else v1_native.get_heuristic_action("rule_v1")["action"]
            turn_idx += 1
            v1_native.apply_action(a1)
            a2 = arena.V2_PASS_ACTION if (gt0.get_state_dict()["stage"] == 0 and a1 == arena.V1_PASS_ACTION) else a1
            if gt0.get_state_dict()["stage"] == 0 and arena.is_buy_action(a1):
                saw_buy = True
                t0_1, t1_1 = gt0.apply_action_with_trace(a2, 0), gt1.apply_action_with_trace(a2, 1)
                t0_2 = gt0.apply_action_with_trace(arena.V2_PAY_NORMAL, 0)
                t1_2 = gt1.apply_action_with_trace(arena.V2_PAY_NORMAL, 1)
                v1_plies += 1
                v1_obs0.apply_observation(a1, list(t0_1["events"]) + list(t0_2["events"]),
                                          arena.v2_snap_to_v1(t0_2["public_snapshot"], v1_plies))
                v1_obs1.apply_observation(a1, list(t1_1["events"]) + list(t1_2["events"]),
                                          arena.v2_snap_to_v1(t1_2["public_snapshot"], v1_plies))
            else:
                t0, t1 = gt0.apply_action_with_trace(a2, 0), gt1.apply_action_with_trace(a2, 1)
                v1_plies += 1
                s0 = arena.v2_snap_to_v1(t0["public_snapshot"], v1_plies)
                s1 = arena.v2_snap_to_v1(t1["public_snapshot"], v1_plies)
                v1_obs0.apply_observation(a1, t0["events"], s0)
                v1_obs1.apply_observation(a1, t1["events"], s1)
                k_ret = gt0.get_state_dict()["pending_returns"]
                if gt0.get_state_dict()["stage"] == 1 and k_ret > 0:
                    if k_ret >= 2:
                        saw_multi_return = True
                    cp, toks = gt0.current_player, []
                    for idx in range(k_ret):
                        assert sorted(v1_obs0.get_legal_actions()) == sorted(v1_native.get_legal_actions())
                        ra = v1_native.get_heuristic_action("rule_v1")["action"]
                        v1_native.apply_action(ra)
                        tok = ra - arena.V1_RETURN_OFF
                        toks.append(tok)
                        v1_plies += 1
                        if idx < k_ret - 1:
                            s0 = arena.make_v1_inter_return_snap(s0, cp, tok, v1_plies)
                            s1 = arena.make_v1_inter_return_snap(s1, cp, tok, v1_plies)
                            v1_obs0.apply_observation(ra, [], s0)
                            v1_obs1.apply_observation(ra, [], s1)
                        else:
                            rc = arena.encode_v2_return_combo(toks)
                            tr0, tr1 = gt0.apply_action_with_trace(rc, 0), gt1.apply_action_with_trace(rc, 1)
                            v1_obs0.apply_observation(ra, tr0["events"], arena.v2_snap_to_v1(tr0["public_snapshot"], v1_plies))
                            v1_obs1.apply_observation(ra, tr1["events"], arena.v2_snap_to_v1(tr1["public_snapshot"], v1_plies))
            _check_tokens(gt0.get_state_dict())
        assert v1_native.is_terminal == gt0.is_terminal and v1_native.winner == gt0.winner
    assert saw_multi_return and saw_buy


def test_v2_net_and_active_gold_replace_vs_trained_v1_models() -> None:
    combo_returns = 0

    def force_gold_and_combo_v2(gs, legal: list[int]) -> int | None:
        nonlocal combo_returns
        st = gs.get_state_dict()
        stg, cp = st["stage"], st["current_player"]
        me = st["players"][cp]
        if stg == 3:
            gold_modes = [a for a in legal if a > arena.V2_PAY_NORMAL]
            return gold_modes[0] if gold_modes else arena.V2_PAY_NORMAL
        if stg == 1:
            if any(a >= arena.V2_RETURN2_OFF for a in legal):
                combo_returns += 1
            non_gold = [a for a in legal if 5 not in gs.get_action_info(a)["tokens"]]
            return non_gold[0] if non_gold else legal[0]
        if stg == 0 and me["gems"][5] < 2 and st["bank"][5] > 0:
            res = [a for a in legal if 24 <= a < 27] or [a for a in legal if 12 <= a < 16]
            if res:
                return res[0]
        return None

    gold_total = 0
    for v1_model in ("games/splendor/model/splendor_tok_2p.onnx", "games/splendor/model/splendor_2p.onnx"):
        r_rand = arena.run_match("random", v1_model, seed=101, sims=32, seat_v2=0)
        assert r_rand["v2_plies"] > 10 and r_rand["v1_plies"] > 10
        for idx, seed in enumerate((202, 203)):
            r_gold = arena.run_match("random", v1_model, seed=seed, sims=32,
                                     seat_v2=idx % 2, v2_override=force_gold_and_combo_v2)
            gold_total += r_gold["voluntary_gold_replacements"]
    assert gold_total >= 2 and combo_returns >= 1
