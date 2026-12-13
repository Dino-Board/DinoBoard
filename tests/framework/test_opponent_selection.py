"""ISMCTS opponent_selection mode regression tests.

`opponent_selection="prior"` mitigates strategy fusion / opponent
omniscience: at non-root opponent decision nodes, ISMCTS replaces the
PUCT bandit with a multinomial sample from the policy head's frozen
prior. Two invariants that must hold:

  1. **Root unchanged.** The acting player's own root decision must
     still go through PUCT — otherwise we're dropping bandit on the
     player who matters. This is enforced by the `cur_idx != 0` guard
     in `engine/search/net_mcts.cpp`.
  2. **Self-consistency / no crash.** With both modes available, all
     downstream wiring (selfplay, GameSession, API) must accept the
     kwarg, route it through to NetMctsConfig, and run a full episode
     without throwing. Bad pybind plumbing surfaces here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / "platform"))

import dinoboard_engine as engine
from conftest import get_test_model


# Deterministic + hidden-info coverage. TicTacToe is fully public so
# opponent_selection="prior" effectively still acts on observable state;
# it's mainly there to confirm the kwarg pipeline.
_GAMES = ["tictactoe", "loveletter"]


@pytest.mark.parametrize("game_id", _GAMES)
@pytest.mark.parametrize("opp_sel", ["puct", "prior"])
def test_selfplay_runs_with_opponent_selection(game_id, opp_sel):
    """run_selfplay_episode accepts opponent_selection and produces a
    well-formed episode for both modes."""
    model_path = get_test_model(game_id)
    ep = engine.run_selfplay_episode(
        game_id=game_id,
        seed=42,
        model_path=model_path,
        simulations=20,
        max_game_plies=40,
        temperature=0.0,
        opponent_selection=opp_sel,
    )
    assert ep["total_plies"] > 0
    assert "samples" in ep


@pytest.mark.parametrize("game_id", _GAMES)
def test_invalid_opponent_selection_raises(game_id):
    """Unknown mode strings must raise — silent fallbacks would mask config typos."""
    model_path = get_test_model(game_id)
    with pytest.raises((ValueError, RuntimeError)):
        engine.run_selfplay_episode(
            game_id=game_id,
            seed=42,
            model_path=model_path,
            simulations=8,
            max_game_plies=8,
            temperature=0.0,
            opponent_selection="bogus_mode",
        )


@pytest.mark.parametrize("opp_sel", ["puct", "prior"])
def test_game_session_get_ai_action_accepts_kwarg(opp_sel):
    """GameSession.get_ai_action(opponent_selection=...) must run end-to-end."""
    game_id = "tictactoe"
    model_path = get_test_model(game_id)
    gs = engine.GameSession(game_id, seed=7, model_path=model_path, use_filter=False)
    res = gs.get_ai_action(20, 0.0, opponent_selection=opp_sel)
    assert "action" in res


def test_one_simulation_root_action_matches_prior_argmax():
    """With simulations=1, MCTS expands the root + does one descent. The
    root's own action selection is PUCT (acting player) regardless of the
    mode — that's the `cur_idx != 0` guard in net_mcts.cpp. The first sim
    therefore picks the prior-argmax root edge in both modes (PUCT with
    visits=0 reduces to prior selection). Backup of one rollout doesn't
    change the argmax visit count after sim 1 (the picked edge has visits=1,
    everyone else 0). Both modes must agree on the chosen action.

    A regression that drops the `cur_idx != 0` guard would make "prior"
    mode sample the root, possibly choosing a non-argmax edge → divergence.
    """
    game_id = "tictactoe"
    model_path = get_test_model(game_id)

    res_puct = engine.GameSession(
        game_id, seed=42, model_path=model_path, use_filter=False
    ).get_ai_action(1, 0.0, opponent_selection="puct")
    res_prior = engine.GameSession(
        game_id, seed=42, model_path=model_path, use_filter=False
    ).get_ai_action(1, 0.0, opponent_selection="prior")

    assert res_puct["action"] == res_prior["action"], (
        f"sim=1 root action diverged: puct={res_puct['action']} "
        f"prior={res_prior['action']}; the cur_idx==0 PUCT guard may be missing")


_GUMBEL_SEARCH = {
    "algorithm": "gumbel",
    "gumbel_num_considered": 6,
    "gumbel_c_visit": 50.0,
    "gumbel_c_scale": 1.0,
    "gumbel_batch_slices": True,
}

_TURN_GUMBEL_SEARCH = {
    "algorithm": "turn_gumbel",
    "gumbel_num_considered": 6,
    "gumbel_c_visit": 50.0,
    "gumbel_c_scale": 1.0,
    "turn_batch_slices": True,
    "turn_dag_share": True,
    "turn_max_tau": 6.0,
    "turn_max_mix": 0.25,
    "turn_max_shrink": 8.0,
}


@pytest.mark.parametrize("game_id", _GAMES)
@pytest.mark.parametrize("opp_sel", ["puct", "prior"])
@pytest.mark.parametrize("search_cfg", [_GUMBEL_SEARCH, _TURN_GUMBEL_SEARCH])
def test_gumbel_and_turn_gumbel_accept_opponent_selection(game_id, opp_sel, search_cfg):
    """Both `gumbel` and `turn_gumbel` must run end-to-end with
    `opponent_selection` in {'puct', 'prior'} across GameSession, selfplay,
    and concurrent arena."""
    model_path = get_test_model(game_id)

    gs1 = engine.GameSession(game_id, seed=19, model_path=model_path, use_filter=False)
    r1 = gs1.get_ai_action(
        32, 0.0, opponent_selection=opp_sel, world_cap=4,
        leaf_batch_size=4, search=search_cfg,
    )
    gs2 = engine.GameSession(game_id, seed=19, model_path=model_path, use_filter=False)
    r2 = gs2.get_ai_action(
        32, 0.0, opponent_selection=opp_sel, world_cap=4,
        leaf_batch_size=4, search=search_cfg,
    )
    assert r1["action"] == r2["action"]
    assert r1["stats"]["root_action_visits"] == r2["stats"]["root_action_visits"]

    ep = engine.run_concurrent_selfplay_step(
        game_id=game_id,
        seeds=[51, 52],
        latest_model_path=model_path,
        pool_paths=[],
        num_self_threads=1,
        num_pool_threads=0,
        simulations=16,
        max_game_plies=24,
        tail_solve_enabled=False,
        dirichlet_alpha=0.0,
        dirichlet_epsilon=0.0,
        opponent_selection=opp_sel,
        world_cap=4,
        batch_size=16,
        max_queue_size=64,
        intra_op_num_threads=1,
        leaf_batch_size=2,
        search=search_cfg,
    )["episodes"]
    assert all(e["total_plies"] > 0 for e in ep)

    seat = {
        "model_path": model_path,
        "simulations": 16,
        "temperature": 0.0,
        "opponent_selection": opp_sel,
        "world_cap": 4,
        "leaf_batch_size": 4,
        **search_cfg,
    }
    arena_res = engine.run_concurrent_arena_batch(
        game_id, [{"seed": 77, "seat_configs": [seat, seat]}],
        1, 24, 16, 50, 64, 1, 1, [], [], False,
    )["results"]
    assert arena_res[0]["total_plies"] > 0


def test_gumbel_frozen_prior_keeps_root_gumbel_and_samples_opponent_across_capped_worlds():
    """Verify two core algorithmic properties of `gumbel` + `opponent_selection='prior'`:
      1. At `simulations=1`, root action selection still uses Gumbel (cur_idx==0
         guard holds), matching `opponent_selection='puct'`.
      2. Even with `world_cap=2` (`num_slices >> world_cap`), opponent response
         nodes draw independent samples across slices (`mcts.prior` seeded by
         slice slot rather than locked to cached `world_rng`), visiting multiple
         opponent replies instead of collapsing to 1 deterministic reply per world.
    """
    game_id = "tictactoe"
    model_path = get_test_model(game_id)
    g1_puct = engine.GameSession(
        game_id, seed=123, model_path=model_path, use_filter=False
    ).get_ai_action(1, 0.0, opponent_selection="puct", search=_GUMBEL_SEARCH)
    g1_prior = engine.GameSession(
        game_id, seed=123, model_path=model_path, use_filter=False
    ).get_ai_action(1, 0.0, opponent_selection="prior", search=_GUMBEL_SEARCH)
    assert g1_puct["action"] == g1_prior["action"]

    # With num_considered=2 and simulations=128 on TicTacToe (8 legal opponent
    # replies with roughly uniform random-net priors), each surviving root move
    # gets 64 visits across 64 slices while world_cap=2 reuses only 2 world_rngs.
    # Slice-seeded prior_rng must sample multiple distinct opponent replies.
    narrow_gumbel = {
        "algorithm": "gumbel",
        "gumbel_num_considered": 2,
        "gumbel_c_visit": 50.0,
        "gumbel_c_scale": 1.0,
        "gumbel_batch_slices": False,
    }
    res = engine.GameSession(
        game_id, seed=123, model_path=model_path, use_filter=False
    ).get_ai_action(
        128, 0.0, opponent_selection="prior", world_cap=2, search=narrow_gumbel
    )
    child_visits = res["stats"]["best_child_action_visits"]
    visited_replies = sum(1 for v in child_visits if v > 0)
    assert visited_replies >= 4, (
        f"Expected frozen-prior opponent under world_cap=2 to sample across "
        f"multiple legal replies, got visits={child_visits}"
    )
