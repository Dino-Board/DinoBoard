"""Structural invariants for per-game `online_search.json` and 100-sim PUCT `web.json`.

Design contract (see `CLAUDE.md` Rules 7-8, `docs/INFERENCE_OPTIMIZATION.md` §4,
and `.agents/skills/game-config/reference.md`):
  1. Every game directory under `games/<game>/config/` MUST maintain an
     `online_search.json` recording its optimal 3.0s online deployment search
     parameters (including `gpu.leaf_batch_size`, `cpu.leaf_batch_size`,
     `world_cap`, `c_puct`, `search`, model paths, and endgame solver rules).
  2. Built-in web play (`games/<game>/config/web.json`) MUST stay on stable,
     single-leaf 100-simulation PUCT (`simulations == 100`, `search == {}`)
     without parallel Gumbel slice batching.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.mcts_profile import clear_cache, resolve_profile, validate_opponent_selection
from training.search_schema import validate_search_dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GAMES_DIR = PROJECT_ROOT / "games"

_VALID_STATUS = {"tuned_3s_gumbel", "calibrated_3s_gumbel", "timed_puct_baseline"}
_VALID_BUDGET_MODES = {"fixed_simulations", "wall_clock_ms"}


def _all_game_dirs() -> list[Path]:
    return sorted(p.parent.parent for p in GAMES_DIR.glob("*/config/game.json"))


@pytest.fixture(autouse=True)
def _reset_cache():
    clear_cache()
    yield
    clear_cache()


@pytest.mark.parametrize("game_dir", _all_game_dirs(), ids=lambda p: p.name)
def test_every_game_has_valid_online_search_json(game_dir: Path):
    gid = game_dir.name
    online_path = game_dir / "config" / "online_search.json"
    assert online_path.is_file(), (
        f"Missing {online_path}: every game must record its optimal 3.0s online "
        f"search parameters in games/<game>/config/online_search.json"
    )
    data = json.loads(online_path.read_text(encoding="utf-8"))
    game_cfg = json.loads((game_dir / "config" / "game.json").read_text(encoding="utf-8"))
    known_variants = set(game_cfg["variants"].keys())

    assert data["game_id"] == gid
    assert float(data["target_move_budget_sec"]) > 0
    assert isinstance(data["reference_hardware"], str) and data["reference_hardware"].strip()
    profiles = data["profiles"]
    assert isinstance(profiles, dict) and profiles
    assert data["default_profile"] in profiles

    for prof_name, prof in profiles.items():
        where = f"{gid}::online_search.json::profiles.{prof_name}"
        assert prof["status"] in _VALID_STATUS, f"{where}: invalid status {prof['status']!r}"
        assert prof["variant"] in known_variants, (
            f"{where}: variant {prof['variant']!r} not in game.json variants {sorted(known_variants)}"
        )
        if prof.get("model"):
            model_path = PROJECT_ROOT / prof["model"]
            assert model_path.is_file(), f"{where}: shipped model {model_path} not found"
        if prof.get("belief_model"):
            b_path = PROJECT_ROOT / prof["belief_model"]
            assert b_path.is_file(), f"{where}: shipped belief_model {b_path} not found"

        mode = prof["budget_mode"]
        assert mode in _VALID_BUDGET_MODES, f"{where}: invalid budget_mode {mode!r}"
        if mode == "fixed_simulations":
            assert isinstance(prof["simulations_3s"], int) and prof["simulations_3s"] >= 1000
            assert prof["time_limit_ms"] == 0
            assert prof["gpu"]["sims_per_sec"] > 0
            assert prof["cpu"]["sims_per_sec"] > 0
        else:
            assert prof["time_limit_ms"] > 0
            assert isinstance(prof["simulation_ceiling"], int) and prof["simulation_ceiling"] >= 10000

        assert isinstance(prof["world_cap"], int) and prof["world_cap"] >= 0
        assert float(prof["c_puct"]) > 0
        validate_opponent_selection(prof["opponent_selection"], where=f"{where}.opponent_selection")
        assert 1 <= int(prof["gpu"]["leaf_batch_size"]) <= 2048
        assert 1 <= int(prof["cpu"]["leaf_batch_size"]) <= 2048

        search_block = prof["search"]
        assert isinstance(search_block, dict)
        if search_block:
            validate_search_dict(
                search_block,
                where=f"{where}.search",
                require_algorithm=True,
                for_selfplay=False,
            )


@pytest.mark.parametrize("game_dir", _all_game_dirs(), ids=lambda p: p.name)
def test_web_json_stays_100_sim_single_leaf_puct(game_dir: Path):
    gid = game_dir.name
    game_cfg = json.loads((game_dir / "config" / "game.json").read_text(encoding="utf-8"))
    # Some games (e.g. maskmen) only register 3p/4p variants without a bare 2p game_id.
    target_id = gid if gid in game_cfg["variants"] else sorted(game_cfg["variants"].keys())[0]

    for prof_name in ("web_expert", "analysis"):
        prof = resolve_profile(target_id, prof_name)
        assert prof.simulations == 100, (
            f"{gid} ({prof_name}): web play must use 100 simulations, got {prof.simulations}. "
            f"Record high-budget 3.0s parameters in config/online_search.json instead."
        )
        assert prof.search == {}, (
            f"{gid} ({prof_name}): web play must use plain PUCT (search={{}}), got {prof.search!r}. "
            f"Record Gumbel / parallel slice parameters in config/online_search.json instead."
        )
    casual = resolve_profile(target_id, "web_casual")
    assert casual.simulations <= 100
    assert casual.search == {}
