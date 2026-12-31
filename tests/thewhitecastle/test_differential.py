"""Full-step differential tests between C++ WhiteCastle engine and RefWhiteCastleEngine."""
from __future__ import annotations

import os
import random
from typing import Dict, List, Tuple

import pytest

import dinoboard_engine as eng
from tests.thewhitecastle.ref_engine import RefWhiteCastleEngine


def _game_counts() -> Dict[int, int]:
    raw = os.environ.get("TWC_DIFF_GAMES", "").strip()
    if not raw or raw == "100":
        return {2: 60, 3: 20, 4: 20}
    if raw == "1050":
        return {2: 850, 3: 100, 4: 100}
    total = int(raw)
    n2 = max(1, (total * 8) // 10)
    rem = max(0, total - n2)
    n3 = rem // 2
    n4 = rem - n3
    return {2: n2, 3: n3, 4: n4}


def _assert_state_matches(
    session: eng.GameSession,
    d: dict,
    ref: RefWhiteCastleEngine,
    n_players: int,
    ctx: str,
) -> None:
    cpp_legal = session.get_legal_actions()
    ref_legal = ref.legal_actions()
    assert len(cpp_legal) == len(set(cpp_legal)), f"[{ctx}] duplicate C++ legal actions: {cpp_legal}"
    assert set(cpp_legal) == set(ref_legal), (
        f"[{ctx}] legal_actions mismatch: cpp={sorted(cpp_legal)} vs ref={sorted(ref_legal)}"
    )

    assert int(d["current_player"]) == ref.current_player == int(session.current_player), (
        f"[{ctx}] current_player mismatch: cpp_dict={d['current_player']} "
        f"cpp_prop={session.current_player} ref={ref.current_player}"
    )
    assert int(d["round"]) == ref.round, f"[{ctx}] round mismatch: {d['round']} vs {ref.round}"
    assert int(d["phase"]) == ref.phase, f"[{ctx}] phase mismatch: {d['phase']} vs {ref.phase}"
    assert list(d["turn_order"])[:n_players] == ref.turn_order[:n_players], (
        f"[{ctx}] turn_order mismatch: {d['turn_order'][:n_players]} vs {ref.turn_order[:n_players]}"
    )
    assert bool(d["terminal"]) == ref.terminal == bool(session.is_terminal), (
        f"[{ctx}] terminal mismatch: dict={d['terminal']} prop={session.is_terminal} ref={ref.terminal}"
    )

    assert int(d["bridge_single_right_mask"]) == ref.bridge_single_right_mask, (
        f"[{ctx}] bridge_single_right_mask mismatch: {d['bridge_single_right_mask']} vs {ref.bridge_single_right_mask}"
    )
    assert [list(b) for b in d["bridge_dice"]] == ref.bridge_dice, (
        f"[{ctx}] bridge_dice mismatch: {d['bridge_dice']} vs {ref.bridge_dice}"
    )
    assert [list(sp) for sp in d["action_space_dice"]] == ref.action_space_dice, (
        f"[{ctx}] action_space_dice mismatch: {d['action_space_dice']} vs {ref.action_space_dice}"
    )
    assert list(d["well_dice"]) == ref.well_dice, (
        f"[{ctx}] well_dice mismatch: {d['well_dice']} vs {ref.well_dice}"
    )
    assert list(d["steward_slots"]) == ref.steward_slots, (
        f"[{ctx}] steward_slots mismatch: {d['steward_slots']} vs {ref.steward_slots}"
    )
    assert list(d["diplomat_slots"]) == ref.diplomat_slots, (
        f"[{ctx}] diplomat_slots mismatch: {d['diplomat_slots']} vs {ref.diplomat_slots}"
    )
    assert int(d["steward_deck_len"]) == ref.steward_deck_len, (
        f"[{ctx}] steward_deck_len mismatch: {d['steward_deck_len']} vs {ref.steward_deck_len}"
    )
    assert int(d["diplomat_deck_len"]) == ref.diplomat_deck_len, (
        f"[{ctx}] diplomat_deck_len mismatch: {d['diplomat_deck_len']} vs {ref.diplomat_deck_len}"
    )
    assert list(d["daimyo_slot_owner"]) == ref.daimyo_slot_owner, (
        f"[{ctx}] daimyo_slot_owner mismatch: {d['daimyo_slot_owner']} vs {ref.daimyo_slot_owner}"
    )
    assert [list(r)[:n_players] for r in d["courtiers_in_room"]] == [
        r[:n_players] for r in ref.courtiers_in_room
    ], f"[{ctx}] courtiers_in_room mismatch: {d['courtiers_in_room']} vs {ref.courtiers_in_room}"
    assert list(d["garden_occupants"])[:6] == ref.garden_occupants[:6], (
        f"[{ctx}] garden_occupants mismatch: {d['garden_occupants']} vs {ref.garden_occupants}"
    )
    assert [list(y)[:n_players] for y in d["yard_warriors"]] == [
        y[:n_players] for y in ref.yard_warriors
    ], f"[{ctx}] yard_warriors mismatch: {d['yard_warriors']} vs {ref.yard_warriors}"

    for p in range(n_players):
        cp = d["players"][p]
        rp = ref.players[p]
        for attr in (
            "food",
            "iron",
            "pearl",
            "coins",
            "seals",
            "courtiers_supply",
            "gardeners_supply",
            "warriors_supply",
            "action_card_kind",
            "action_card_id",
            "passage_pos",
            "passage_prio",
            "vp_during_game",
            "decree_mask",
        ):
            assert int(cp[attr]) == getattr(rp, attr), (
                f"[{ctx}] P{p}.{attr} mismatch: cpp={cp[attr]} vs ref={getattr(rp, attr)}"
            )
        assert list(cp["lantern_counts"]) == rp.lantern_counts, (
            f"[{ctx}] P{p}.lantern_counts mismatch: {cp['lantern_counts']} vs {rp.lantern_counts}"
        )
        assert list(cp["domain_dice"]) == rp.domain_dice, (
            f"[{ctx}] P{p}.domain_dice mismatch: {cp['domain_dice']} vs {rp.domain_dice}"
        )
        assert list(cp["domain_row_used_die"]) == rp.domain_row_used_die, (
            f"[{ctx}] P{p}.domain_row_used_die mismatch: {cp['domain_row_used_die']} vs {rp.domain_row_used_die}"
        )
        assert list(cp["domain_row_used_bonus"]) == rp.domain_row_used_bonus, (
            f"[{ctx}] P{p}.domain_row_used_bonus mismatch: {cp['domain_row_used_bonus']} vs {rp.domain_row_used_bonus}"
        )


def _choose_action(
    session: eng.GameSession,
    legal: List[int],
    rng: random.Random,
    policy_mode: int,
) -> int:
    # Mode 0: mostly rule_v1 (deep climbing, 5-iron double yard, EOR gardens, empty decks)
    # Mode 1: 60% rule_v1 / 40% uniform random
    # Mode 2: uniform random
    if policy_mode == 0:
        if rng.random() < 0.90:
            return int(session.get_heuristic_action("rule_v1", 0.25)["action"])
        return rng.choice(legal)
    if policy_mode == 1:
        if rng.random() < 0.60:
            return int(session.get_heuristic_action("rule_v1", 0.60)["action"])
        return rng.choice(legal)
    return rng.choice(legal)


def _run_differential_batch(n_players: int, num_games: int) -> Tuple[int, int]:
    total_steps = 0
    base_seed = n_players * 100000 + 20261225
    for idx in range(num_games):
        seed = base_seed + idx
        rng = random.Random(seed ^ 0x9E3779B9)
        if n_players == 2 and idx % 5 == 0:
            game_id = "thewhitecastle"
        else:
            game_id = f"thewhitecastle_{n_players}p"

        # 50% rule_v1-heavy, 30% mixed, 20% pure random
        r_mod = idx % 10
        policy_mode = 0 if r_mod < 5 else (1 if r_mod < 8 else 2)

        session = eng.GameSession(game_id, seed=seed, model_path="", use_filter=False)
        d = session.get_state_dict()
        ref = RefWhiteCastleEngine(d)

        step = 0
        last_act = None
        while not session.is_terminal:
            ctx = f"{game_id} seed={seed} step={step} last_act={last_act} mode={policy_mode}"
            _assert_state_matches(session, d, ref, n_players, ctx)
            legal = session.get_legal_actions()
            act = _choose_action(session, legal, rng, policy_mode)
            session.apply_action(act)
            ref.apply_action(act)
            d = session.get_state_dict()
            ref.sync_random_reveals(d)
            last_act = act
            step += 1
            total_steps += 1
            assert step < 600, f"[{ctx}] exceeded max step limit"

        end_ctx = f"{game_id} seed={seed} TERMINAL step={step} last_act={last_act}"
        _assert_state_matches(session, d, ref, n_players, end_ctx)
        assert ref.legal_actions() == []
        assert session.get_legal_actions() == []

        for p in range(n_players):
            cpp_sb = list(d["players"][p]["score_breakdown"])
            ref_sb = ref.compute_score_breakdown(p)
            assert cpp_sb == ref_sb, f"[{end_ctx}] P{p} score_breakdown mismatch: cpp={cpp_sb} vs ref={ref_sb}"
            cpp_tot = int(d["players"][p]["total_score"])
            ref_tot = int(ref.final_vp[p])
            assert cpp_tot == ref_tot, f"[{end_ctx}] P{p} total_score mismatch: cpp={cpp_tot} vs ref={ref_tot}"

        assert int(d["winner"]) == int(session.winner) == int(ref.winner), (
            f"[{end_ctx}] winner mismatch: dict={d['winner']} prop={session.winner} ref={ref.winner}"
        )

    return num_games, total_steps


@pytest.mark.parametrize("n_players", [2, 3, 4])
def test_white_castle_differential(n_players: int) -> None:
    counts = _game_counts()
    num_games = counts[n_players]
    games, steps = _run_differential_batch(n_players, num_games)
    print(f"\n[TWC diff {n_players}P] games={games}, total_steps={steps}, mismatches=0")
