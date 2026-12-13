"""Stage 3A-1: typed public events + CoupBeliefTracker V2 memory.

Covers:
  * pending_* is cleared on EVERY resolution, including refuted claims and
    refuted blocks (V1 left it dangling after a caught bluff);
  * the V2 counters land where spec §2.2 puts them (action vs block claims,
    desperation Contessa, Income, caught bluffs, passed blocks);
  * mid-game `extract_initial_observation` restores the full tracker memory
    (pack_init_payload ↔ init round trip) for every seat.
"""
import random

import pytest

import dinoboard_engine

INCOME, FOREIGN_AID, TAX, EXCHANGE = 0, 1, 6, 15
CHALLENGE, ALLOW = 16, 17
BLOCK_DUKE, BLOCK_CONTESSA = 18, 19
ALLOW_NO_BLOCK = 22
REVEAL_SLOT0, REVEAL_SLOT1 = 23, 24
DUKE, CONTESSA = 0, 4
NUM_CHARS = 5


def _row(snap, key, p):
    return list(snap[key][p * NUM_CHARS:(p + 1) * NUM_CHARS])


def _random_games(game_id, games, seed):
    rng = random.Random(seed)
    for g in range(games):
        gs = dinoboard_engine.GameSession(
            game_id, seed=seed + g, model_path="", use_filter=False)
        while not gs.is_terminal:
            action = rng.choice(list(gs.get_legal_actions()))
            yield gs, action


@pytest.mark.parametrize("game_id", ["coup_2p", "coup_3p", "coup_4p"])
def test_pending_cleared_after_every_resolution(game_id):
    """After any reveal in a resolve-challenge stage the pending claim is gone."""
    seen = 0
    for gs, action in _random_games(game_id, 40, 900):
        stage = gs.get_state_dict()["stage"]
        gs.apply_action(action)
        if stage in (2, 6) and action in (REVEAL_SLOT0, REVEAL_SLOT1):
            snap = gs.get_belief_snapshot()
            assert snap["pending_claimer"] == -1
            assert snap["pending_claim_role"] == -1
            assert snap["pending_challenged"] is False
            seen += 1
    assert seen > 10


def test_income_and_action_claim_counters():
    gs = dinoboard_engine.GameSession("coup_2p", seed=1, model_path="")
    gs.apply_action(INCOME)              # P0 Income
    snap = gs.get_belief_snapshot()
    assert list(snap["post_income_taken"]) == [1, 0]
    gs.apply_action(TAX)                 # P1 claims Duke
    snap = gs.get_belief_snapshot()
    assert _row(snap, "post_action_claims", 1)[DUKE] == 1
    assert _row(snap, "post_block_claims", 1) == [0] * NUM_CHARS
    assert _row(snap, "post_claim_counts", 1)[DUKE] == 1


def test_block_claim_and_passed_fa():
    gs = dinoboard_engine.GameSession("coup_2p", seed=1, model_path="")
    gs.apply_action(FOREIGN_AID)         # P0 Foreign Aid
    gs.apply_action(BLOCK_DUKE)          # P1 blocks with Duke
    snap = gs.get_belief_snapshot()
    assert _row(snap, "post_block_claims", 1)[DUKE] == 1
    assert _row(snap, "post_action_claims", 1) == [0] * NUM_CHARS
    assert snap["pending_claimer"] == 1 and snap["pending_is_block"] is True
    gs.apply_action(ALLOW)               # P0 lets the block stand
    snap = gs.get_belief_snapshot()
    assert snap["pending_claimer"] == -1

    gs2 = dinoboard_engine.GameSession("coup_2p", seed=1, model_path="")
    gs2.apply_action(FOREIGN_AID)
    gs2.apply_action(ALLOW_NO_BLOCK)     # P1 declines to block FA
    snap = gs2.get_belief_snapshot()
    assert list(snap["post_passed_block_fa"]) == [0, 1]


def test_history_bounded_to_five():
    for gs, action in _random_games("coup_4p", 3, 77):
        gs.apply_action(action)
        hist = list(gs.get_belief_snapshot()["history_flat"])
        assert len(hist) % 9 == 0 and len(hist) // 9 <= 5


@pytest.mark.parametrize("game_id", ["coup_2p", "coup_3p", "coup_4p"])
@pytest.mark.parametrize("seed", [5, 31])
def test_midgame_bootstrap_restores_tracker(game_id, seed):
    gt = dinoboard_engine.GameSession(game_id, seed=seed, model_path="")
    streamed = dinoboard_engine.GameSession(game_id, seed=seed + 1000, model_path="")
    streamed.apply_initial_observation(0, gt.extract_initial_observation(0))
    rng = random.Random(seed)
    for ply in range(60):
        if gt.is_terminal:
            break
        trace = gt.apply_action_with_trace(rng.choice(list(gt.get_legal_actions())), 0)
        streamed.apply_observation(
            trace["action"], trace["events"], trace["public_snapshot"])
        if ply < 3:
            continue
        seat = gt.current_player
        attached = dinoboard_engine.GameSession(
            game_id, seed=seed + 2000 + ply, model_path="")
        attached.apply_initial_observation(seat, gt.extract_initial_observation(seat))
        assert attached.get_legal_actions() == gt.get_legal_actions()
        assert attached.get_belief_snapshot() == streamed.get_belief_snapshot(), (
            f"{game_id} seed={seed} ply={ply}: tracker memory diverged")
