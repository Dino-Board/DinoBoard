"""Unit & regression tests for Batch 1 search improvements:
  - Plain `gumbel` stage-boundary batching (`gumbel_batch_slices`) & zero-alloc sigma_q
  - `turn_gumbel` Empirical-Bayes shrinkage (`turn_max_shrink`)
  - New `turn_puct` algorithm (live DAG Q-sharing, Root-Edge-Aligned CRN,
    collision early flush + node-level VL, Shrinkage turn_max, turn_c_puct,
    interior turn_dag_dedup, root warmstart, and visits/lcb/var_lcb/q_filtered
    root selection + time_limit_ms + selfplay compatibility).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "platform"))

import dinoboard_engine as engine
from tests.conftest import get_test_model
from training.search_schema import (
    registered_search_algorithms,
    validate_search_dict,
)


def _run_ai(game_id: str, seed: int, search: dict, **kwargs) -> dict:
    model_path = get_test_model(game_id)
    gs = engine.GameSession(game_id, seed=seed, model_path=model_path,
                            use_filter=False)
    return gs.get_ai_action(search=search, **kwargs)


# ---------------------------------------------------------------------------
# 1. Schema & C++ parameter validation
# ---------------------------------------------------------------------------

def test_turn_puct_and_gumbel_batch_registered_in_schema():
    algos = registered_search_algorithms()
    assert "turn_puct" in algos
    assert "gumbel" in algos
    assert "turn_gumbel" in algos

    out_g = validate_search_dict(
        {
            "algorithm": "gumbel",
            "gumbel_num_considered": 8,
            "gumbel_c_visit": 50.0,
            "gumbel_c_scale": 0.5,
            "gumbel_batch_slices": True,
        },
        where="test",
        require_algorithm=True,
        for_selfplay=True,
    )
    assert out_g["gumbel_batch_slices"] is True

    out_tg = validate_search_dict(
        {
            "algorithm": "turn_gumbel",
            "gumbel_num_considered": 8,
            "gumbel_c_visit": 50.0,
            "gumbel_c_scale": 0.5,
            "turn_max_tau": 8.0,
            "turn_max_mix": 0.25,
            "turn_max_shrink": 12.0,
            "turn_batch_slices": True,
            "turn_dag_share": True,
        },
        where="test",
        require_algorithm=True,
        for_selfplay=True,
    )
    assert out_tg["turn_max_shrink"] == 12.0

    out_tp = validate_search_dict(
        {
            "algorithm": "turn_puct",
            "turn_dag_share": True,
            "turn_max_tau": 6.0,
            "turn_max_mix": 0.25,
            "turn_max_shrink": 8.0,
            "turn_c_puct": 0.75,
            "turn_crn_worlds": True,
            "turn_collision_flush": True,
            "turn_dag_dedup": 0.5,
            "turn_root_warmstart_k": 4,
            "turn_root_warmstart_visits": 2,
            "turn_root_select": "var_lcb",
            "turn_lcb_z": 1.2,
            "turn_q_filter_alpha": 0.25,
        },
        where="test",
        require_algorithm=True,
        for_selfplay=True,
    )
    assert out_tp["turn_root_select"] == "var_lcb"


@pytest.mark.parametrize(
    "bad_search",
    [
        {"algorithm": "turn_puct", "turn_root_select": "unknown_mode"},
        {"algorithm": "turn_puct", "turn_dag_dedup": 1.5},
        {"algorithm": "turn_puct", "turn_max_mix": 1.5},
        {"algorithm": "turn_puct", "turn_max_shrink": -1.0},
        {"algorithm": "turn_puct", "turn_q_filter_alpha": 0.0},
        {"algorithm": "turn_puct", "turn_root_warmstart_k": -1},
        {"algorithm": "turn_puct", "turn_root_warmstart_visits": 0},
        {"algorithm": "turn_puct", "gumbel_num_considered": 4},
        {"algorithm": "turn_gumbel", "turn_max_shrink": -2.0},
    ],
)
def test_cpp_rejects_invalid_turn_params(bad_search):
    with pytest.raises((ValueError, RuntimeError)):
        _run_ai("tictactoe", seed=1, search=bad_search, simulations=16, temperature=0.0)


# ---------------------------------------------------------------------------
# 2. Bit-exact equivalence: turn_puct(all off) == bare puct
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("game_id", ["tictactoe", "harmonies_tok", "burgundy", "sevenwondersduel"])
def test_turn_puct_all_off_matches_bare_puct_bit_exact(game_id):
    if game_id not in engine.available_games():
        pytest.skip(f"{game_id} not registered")
    all_off = {
        "algorithm": "turn_puct",
        "turn_dag_share": False,
        "turn_max_tau": 0.0,
        "turn_max_mix": 0.0,
        "turn_max_shrink": 0.0,
        "turn_c_puct": 0.0,
        "turn_crn_worlds": False,
        "turn_collision_flush": False,
        "turn_dag_dedup": 0.0,
        "turn_root_warmstart_k": 0,
        "turn_root_select": "visits",
    }
    for seed in (3, 17):
        r_puct = _run_ai(
            game_id, seed=seed, search={"algorithm": "puct"},
            simulations=96, leaf_batch_size=16, world_cap=8, c_puct=0.9, temperature=0.0,
        )
        r_tp = _run_ai(
            game_id, seed=seed, search=all_off,
            simulations=96, leaf_batch_size=16, world_cap=8, c_puct=0.9, temperature=0.0,
        )
        assert r_tp["action"] == r_puct["action"]
        assert r_tp["stats"]["simulations"] == r_puct["stats"]["simulations"] == 96
        assert r_tp["stats"]["best_value"] == r_puct["stats"]["best_value"]
        assert r_tp["stats"]["dag_reuse_hits"] == r_puct["stats"]["dag_reuse_hits"]
        assert r_tp["stats"]["max_depth_reached"] == r_puct["stats"]["max_depth_reached"]
        assert r_tp["stats"]["root_action_visits"] == r_puct["stats"]["root_action_visits"]


# ---------------------------------------------------------------------------
# 3. Plain gumbel stage-boundary batching (`gumbel_batch_slices`)
# ---------------------------------------------------------------------------

def test_gumbel_batch_slices_determinism_and_budget():
    game_id = "splendor_tok" if "splendor_tok" in engine.available_games() else "tictactoe"
    cfg_batched = {
        "algorithm": "gumbel",
        "gumbel_num_considered": 8,
        "gumbel_c_visit": 50.0,
        "gumbel_c_scale": 0.3,
        "gumbel_batch_slices": True,
    }
    r1 = _run_ai(game_id, seed=42, search=cfg_batched,
                 simulations=128, leaf_batch_size=32, world_cap=8, temperature=0.0)
    r2 = _run_ai(game_id, seed=42, search=cfg_batched,
                 simulations=128, leaf_batch_size=32, world_cap=8, temperature=0.0)
    assert r1["action"] == r2["action"]
    assert r1["stats"]["simulations"] == 128
    assert r1["stats"]["best_value"] == r2["stats"]["best_value"]
    assert r1["stats"]["expanded_nodes"] >= 90


# ---------------------------------------------------------------------------
# 4. turn_puct mechanisms: CRN worlds, collision flush, warmstart, root_select,
#    Shrinkage turn_max, turn_c_puct, turn_dag_dedup, time_limit_ms, selfplay
# ---------------------------------------------------------------------------

def test_turn_puct_crn_worlds_amortizes_and_matches_timed():
    game_id = "6nimmit"
    if game_id not in engine.available_games():
        pytest.skip("6nimmit not registered")
    crn_cfg = {
        "algorithm": "turn_puct",
        "turn_dag_share": True,
        "turn_crn_worlds": True,
    }
    # world_cap=0 and world_cap=12 both deterministic
    r0a = _run_ai(game_id, seed=11, search=crn_cfg,
                  simulations=160, leaf_batch_size=16, world_cap=0, temperature=0.0)
    r0b = _run_ai(game_id, seed=11, search=crn_cfg,
                  simulations=160, leaf_batch_size=16, world_cap=0, temperature=0.0)
    assert r0a["action"] == r0b["action"]
    assert r0a["stats"]["best_value"] == r0b["stats"]["best_value"]

    ru = _run_ai(game_id, seed=11, search=crn_cfg,
                 simulations=160, leaf_batch_size=16, world_cap=12, temperature=0.0)
    rt = _run_ai(game_id, seed=11, search=crn_cfg,
                 simulations=160, leaf_batch_size=16, world_cap=12, temperature=0.0,
                 time_limit_ms=60_000.0)
    assert ru["action"] == rt["action"]
    assert ru["stats"]["simulations"] == rt["stats"]["simulations"] == 160
    assert ru["stats"]["dag_reuse_hits"] == rt["stats"]["dag_reuse_hits"]
    assert ru["stats"]["dag_reuse_hits"] > 50


def test_turn_puct_collision_flush_prevents_batch_waste():
    game_id = "burgundy" if "burgundy" in engine.available_games() else "tictactoe"
    r_no_flush = _run_ai(
        game_id, seed=5,
        search={"algorithm": "turn_puct", "turn_dag_share": True, "turn_collision_flush": False},
        simulations=256, leaf_batch_size=128, world_cap=8, c_puct=0.5, temperature=0.0,
    )
    r_flush = _run_ai(
        game_id, seed=5,
        search={"algorithm": "turn_puct", "turn_dag_share": True, "turn_collision_flush": True},
        simulations=256, leaf_batch_size=128, world_cap=8, c_puct=0.5, temperature=0.0,
    )
    assert r_flush["stats"]["simulations"] == 256
    assert r_flush["stats"]["expanded_nodes"] >= r_no_flush["stats"]["expanded_nodes"]


def test_turn_puct_warmstart_covers_top_k_priors():
    game_id = "burgundy" if "burgundy" in engine.available_games() else "tictactoe"
    k_ws = 4
    v_ws = 3
    res = _run_ai(
        game_id, seed=9,
        search={
            "algorithm": "turn_puct",
            "turn_dag_share": True,
            "turn_crn_worlds": True,
            "turn_root_warmstart_k": k_ws,
            "turn_root_warmstart_visits": v_ws,
        },
        simulations=64, leaf_batch_size=16, world_cap=8, c_puct=0.2, temperature=0.0,
    )
    visits = res["stats"]["root_action_visits"]
    # At least min(k_ws, num_legal) root actions must have >= v_ws visits.
    expected_k = min(k_ws, len(visits))
    covered = sum(1 for v in visits if v >= v_ws)
    assert covered >= expected_k


@pytest.mark.parametrize("mode", ["visits", "lcb", "var_lcb", "q_filtered"])
def test_turn_puct_all_root_select_modes_and_features(mode):
    game_id = "sevenwondersduel" if "sevenwondersduel" in engine.available_games() else "tictactoe"
    cfg = {
        "algorithm": "turn_puct",
        "turn_dag_share": True,
        "turn_max_tau": 6.0,
        "turn_max_mix": 0.25,
        "turn_max_shrink": 12.0,
        "turn_c_puct": 0.65,
        "turn_crn_worlds": True,
        "turn_collision_flush": True,
        "turn_dag_dedup": 0.5,
        "turn_root_warmstart_k": 4,
        "turn_root_warmstart_visits": 2,
        "turn_root_select": mode,
        "turn_lcb_z": 1.0,
        "turn_q_filter_alpha": 0.25,
    }
    r1 = _run_ai(game_id, seed=21, search=cfg,
                 simulations=96, leaf_batch_size=16, world_cap=8, c_puct=1.0, temperature=0.0)
    r2 = _run_ai(game_id, seed=21, search=cfg,
                 simulations=96, leaf_batch_size=16, world_cap=8, c_puct=1.0, temperature=0.0)
    assert r1["action"] == r2["action"]
    assert r1["stats"]["simulations"] == 96
    actions = r1["stats"]["root_actions"]
    visits = r1["stats"]["root_action_visits"]
    idx = actions.index(r1["action"])
    assert visits[idx] >= 1


def test_turn_gumbel_with_shrinkage_runs_deterministically():
    game_id = "harmonies_tok" if "harmonies_tok" in engine.available_games() else "tictactoe"
    cfg = {
        "algorithm": "turn_gumbel",
        "gumbel_num_considered": 4,
        "gumbel_c_visit": 50.0,
        "gumbel_c_scale": 0.5,
        "turn_max_tau": 8.0,
        "turn_max_mix": 0.25,
        "turn_max_shrink": 12.0,
        "turn_batch_slices": True,
        "turn_dag_share": True,
    }
    r1 = _run_ai(game_id, seed=7, search=cfg,
                 simulations=64, leaf_batch_size=16, world_cap=4, temperature=0.0)
    r2 = _run_ai(game_id, seed=7, search=cfg,
                 simulations=64, leaf_batch_size=16, world_cap=4, temperature=0.0)
    assert r1["action"] == r2["action"]
    assert r1["stats"]["simulations"] == 64


def test_turn_puct_time_limit_and_selfplay_support():
    game_id = "tictactoe"
    model_path = get_test_model(game_id)
    # 1. time_limit_ms works cleanly
    t0 = time.perf_counter()
    r_timed = _run_ai(
        game_id, seed=33,
        search={"algorithm": "turn_puct", "turn_dag_share": True, "turn_crn_worlds": True},
        simulations=50000, leaf_batch_size=16, time_limit_ms=60.0, temperature=0.0,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r_timed["stats"]["simulations"] >= 1
    assert r_timed["stats"]["simulations"] < 50000
    assert elapsed_ms < 1000.0

    # 2. run_concurrent_selfplay_step accepts turn_puct (with Dirichlet + temperature)
    #    and plain gumbel with gumbel_batch_slices=True.
    sp_tp = engine.run_concurrent_selfplay_step(
        game_id=game_id,
        seeds=[101, 102],
        latest_model_path=model_path,
        pool_paths=[],
        num_self_threads=2,
        num_pool_threads=0,
        simulations=16,
        max_game_plies=20,
        tail_solve_enabled=False,
        dirichlet_alpha=0.3,
        dirichlet_epsilon=0.25,
        batch_size=32,
        max_queue_size=64,
        intra_op_num_threads=1,
        leaf_batch_size=4,
        search={
            "algorithm": "turn_puct",
            "turn_dag_share": True,
            "turn_crn_worlds": True,
            "turn_c_puct": 0.8,
            "turn_root_select": "visits",
        },
    )
    assert len(sp_tp["episodes"]) == 2
    assert all(len(ep["samples"]) >= 5 for ep in sp_tp["episodes"])

    sp_gb = engine.run_concurrent_selfplay_step(
        game_id=game_id,
        seeds=[103, 104],
        latest_model_path=model_path,
        pool_paths=[],
        num_self_threads=2,
        num_pool_threads=0,
        simulations=16,
        max_game_plies=20,
        tail_solve_enabled=False,
        dirichlet_alpha=0.0,
        dirichlet_epsilon=0.0,
        batch_size=32,
        max_queue_size=64,
        intra_op_num_threads=1,
        leaf_batch_size=8,
        search={
            "algorithm": "gumbel",
            "gumbel_num_considered": 4,
            "gumbel_c_visit": 50.0,
            "gumbel_c_scale": 0.3,
            "gumbel_batch_slices": True,
        },
    )
    assert len(sp_gb["episodes"]) == 2
    assert all(len(ep["samples"]) >= 5 for ep in sp_gb["episodes"])
