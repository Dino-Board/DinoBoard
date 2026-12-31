"""Mathematical property & profile-validation tests for kMmd opponent selection.

Tests three core guarantees of `opponent_selection="mmd"` (`NetMcts` in
`engine/search/net_mcts.cpp`) plus `training/mcts_profile.py` schema checks:

  1. **No over-pessimism on tiny information leaks**: when an opponent has a
     high-prior neutral line `b_0` (`prior=0.80`, opp value `0.0`) and a rare
     line `b_1` (`prior=0.02`, slight opp gain `+0.10`), `"puct"` collapses most
     opponent visits onto `b_1` and depresses our root value, whereas
     `"mmd:0.20:4.0"` keeps `b_1` sampling `< 10%` and root value near `0.0`.
  2. **Multi-step kill detection**: when an opponent has a losing high-prior
     move `b_0` (`prior=0.75`, opp value `-0.80`) and a 2-move combo kill
     `b_1 -> ... -> b_2` (`prior=0.25` at each opponent step, terminal-like
     opp win `+1.00`), `"prior"` over-estimates our root value (`> +0.50`),
     whereas `"mmd:0.20:4.0"` locks onto the combo and drives our root
     `action_values` `< -0.85`.
  3. **Asymptotic limits & `mcts_profile` validation**: `"mmd:100.0:0.0"`
     approaches `"prior"`, `"mmd:0.01:0.0"` approaches extreme `"puct"`, and
     `mcts_profile` accepts valid `"mmd"` / `"mmd:<tau>"` / `"mmd:<tau>:<shrink>"`
     while raising `ValueError` on malformed specs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import dinoboard_engine as engine
import pytest
import torch
import torch.nn as nn

from training import mcts_profile as mp
from training.model import export_onnx


def _cell(r: int, c: int) -> int:
    return r * 9 + c


def _hwall(r: int, c: int) -> int:
    return 81 + r * 8 + c


def _vwall(r: int, c: int) -> int:
    return 81 + 64 + r * 8 + c


def _build_quoridor_setup(model_path: str, *, block_left: bool) -> engine.GameSession:
    """Return a Quoridor GameSession at ply 20 with walls_remaining=[0, 0].

    P0 is at (0, 4), P1 is at (8, 4), P0 to play.
    - hwall(7, 5) blocks (7,5)-(8,5) and (7,6)-(8,6).
    - When `block_left=True`, vwall(7, 3) also blocks (8,3)-(8,4), leaving P1
      at (8, 4) with strictly two legal moves: (7, 4) and (8, 5).
    """
    gs = engine.GameSession("quoridor", seed=0, model_path=model_path, use_filter=False)
    p0_walls = [
        _hw(3, 0) if False else _hwall(3, 0),
        _hwall(3, 2), _hwall(3, 4), _hwall(3, 6),
        _hwall(5, 0), _hwall(5, 2), _hwall(5, 4), _hwall(5, 6),
        _hwall(7, 5), _vwall(0, 0),
    ]
    p1_walls = [
        _hwall(4, 0), _hwall(4, 2), _hwall(4, 4), _hwall(4, 6),
        _hwall(6, 0), _hwall(6, 2), _hwall(0, 2),
        _vwall(0, 7),
        _vwall(7, 3) if block_left else _hwall(6, 6),
        _vwall(0, 1),
    ]
    for w0, w1 in zip(p0_walls, p1_walls):
        gs.apply_action(w0)
        gs.apply_action(w1)
    return gs


class _LeakFilterTestNet(nn.Module):
    """Synthetic evaluator for Test 1 (rare weak-gain leak vs mainstream neutral)."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        is_p0 = x[:, 292:293]
        p0 = is_p0 * x[:, 0:81] + (1.0 - is_p0) * x[:, 81:162]
        p1 = (1.0 - is_p0) * x[:, 0:81] + is_p0 * x[:, 81:162]

        p1_at_8_4 = p1[:, _cell(8, 4):_cell(8, 4) + 1].squeeze(1)
        col_ge_5 = sum(p1[:, _cell(r, c):_cell(r, c) + 1] for r in range(9) for c in range(5, 9))
        # Keep p0 off col 4 penalty only at root's sidestep (p0 at row 0, col 3 or 5).
        p0_root_sidestep = p0[:, _cell(0, 3):_cell(0, 3) + 1] + p0[:, _cell(0, 5):_cell(0, 5) + 1]

        logits = torch.full((b, 209), -20.0, dtype=x.dtype, device=x.device)
        # P0: stays on rows 1..2 (never reaches goal row 8!).
        p0_path = [(0, 4), (1, 4), (2, 4), (2, 5), (2, 6), (2, 7), (1, 7), (1, 6), (1, 5), (2, 5)]
        for (r0, c0), (r1, c1) in zip(p0_path, p0_path[1:]):
            logits[:, _cell(r1, c1)] = p0[:, _cell(r0, c0)] * 12.0 - 20.0 * (1.0 - p0[:, _cell(r0, c0)])

        # At P1 root (8, 4): b_0=(7,4) prior 0.80, b_1=(8,5) prior 0.02, b_2=(8,3) prior 0.18.
        logits[:, _cell(7, 4)] = p1_at_8_4 * math.log(0.80) + (1.0 - p1_at_8_4) * (-20.0)
        logits[:, _cell(8, 5)] = p1_at_8_4 * math.log(0.02) + (1.0 - p1_at_8_4) * (-20.0)
        logits[:, _cell(8, 3)] = p1_at_8_4 * math.log(0.18) + (1.0 - p1_at_8_4) * (-20.0)
        # Continuations (never reaching goal row 0!):
        # b_0: (7,4)->(6,4)->(6,3)->(6,2)->(6,1)->(6,0)
        b0_path = [(7, 4), (6, 4), (6, 3), (6, 2), (6, 1), (6, 0)]
        for (r0, c0), (r1, c1) in zip(b0_path, b0_path[1:]):
            logits[:, _cell(r1, c1)] = p1[:, _cell(r0, c0)] * 12.0 - 20.0 * (1.0 - p1[:, _cell(r0, c0)])
        # b_1: stays strictly in col >= 5 and row >= 1 so v_p1 remains +0.10 throughout.
        b1_path = [
            (8, 5), (8, 6), (8, 7), (8, 8), (7, 8), (6, 8), (5, 8), (4, 8),
            (3, 8), (2, 8), (2, 7), (2, 6), (2, 5), (1, 5), (1, 6), (1, 7),
        ]
        for (r0, c0), (r1, c1) in zip(b1_path, b1_path[1:]):
            logits[:, _cell(r1, c1)] = p1[:, _cell(r0, c0)] * 12.0 - 20.0 * (1.0 - p1[:, _cell(r0, c0)])
        logits = logits + self.dummy * 0.0

        # b_1 subtree (col >= 5) gives opp +0.10; b_0 and b_2 give 0.0; root sidestep gives p0 -1.0.
        v_p1 = 0.10 * col_ge_5 + 1.00 * p0_root_sidestep
        v_p0 = -v_p1
        v_self = is_p0 * v_p0 + (1.0 - is_p0) * v_p1
        v_opp = is_p0 * v_p1 + (1.0 - is_p0) * v_p0
        return logits, torch.cat([v_self, v_opp], dim=1)


class _MultiStepKillTestNet(nn.Module):
    """Synthetic evaluator for Test 2 & 3 (2-step combo kill hidden behind low priors)."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = x.shape[0]
        is_p0 = x[:, 292:293]
        p0 = is_p0 * x[:, 0:81] + (1.0 - is_p0) * x[:, 81:162]
        p1 = (1.0 - is_p0) * x[:, 0:81] + is_p0 * x[:, 81:162]

        p1_at_8_4 = p1[:, _cell(8, 4):_cell(8, 4) + 1].squeeze(1)
        p1_at_8_5 = p1[:, _cell(8, 5):_cell(8, 5) + 1].squeeze(1)

        p1_col_ge_6 = sum(p1[:, _cell(r, c):_cell(r, c) + 1] for r in range(9) for c in range(6, 9))
        p1_b0_sub = p1[:, _cell(7, 4):_cell(7, 4) + 1] + sum(
            p1[:, _cell(6, c):_cell(6, c) + 1] for c in range(0, 5)
        )
        # Distinguish b_2_alt ((8,5) -> (8,4) when p0 is already at row >= 2) from ply-1 (8,4).
        p0_row_ge_2 = sum(p0[:, _cell(r, c):_cell(r, c) + 1] for r in range(2, 9) for c in range(9))
        p1_retreated = sum(p1[:, _cell(8, c):_cell(8, c) + 1] for c in range(0, 5)) * p0_row_ge_2
        p0_root_sidestep = p0[:, _cell(0, 3):_cell(0, 3) + 1] + p0[:, _cell(0, 5):_cell(0, 5) + 1]

        logits = torch.full((b, 209), -20.0, dtype=x.dtype, device=x.device)
        # P0: (0,4)->(1,4)->(2,4)->... (stays at row 1..2, never reaches row 8).
        p0_path = [(0, 4), (1, 4), (2, 4), (2, 5), (2, 6), (2, 7), (1, 7), (1, 6), (1, 5), (2, 5)]
        for (r0, c0), (r1, c1) in zip(p0_path, p0_path[1:]):
            logits[:, _cell(r1, c1)] = p0[:, _cell(r0, c0)] * 12.0 - 20.0 * (1.0 - p0[:, _cell(r0, c0)])

        # P1 at (8, 4) ply 1: b_0=(7,4) prior 0.75, b_1=(8,5) prior 0.25.
        # P1 at (8, 5) ply 3: b_2=(8,6) prior 0.25, b_2_alt=(8,4) prior 0.75.
        ply1_opp = p1_at_8_4 * (1.0 - p0_row_ge_2.squeeze(1))
        logits[:, _cell(7, 4)] = ply1_opp * math.log(0.75) + (1.0 - ply1_opp) * (-20.0)
        logits[:, _cell(8, 5)] = ply1_opp * math.log(0.25) + (1.0 - ply1_opp) * (-20.0)
        logits[:, _cell(8, 6)] = p1_at_8_5 * math.log(0.25) + (1.0 - p1_at_8_5) * (-20.0)
        logits[:, _cell(8, 4)] = p1_at_8_5 * math.log(0.75) + (1.0 - p1_at_8_5) * (-20.0)

        # Continuations for b_0 ((7,4)->(6,4)->...->(6,0)) and b_2 (stays in col >= 6, row >= 1).
        b0_path = [(7, 4), (6, 4), (6, 3), (6, 2), (6, 1), (6, 0)]
        for (r0, c0), (r1, c1) in zip(b0_path, b0_path[1:]):
            logits[:, _cell(r1, c1)] = p1[:, _cell(r0, c0)] * 12.0 - 20.0 * (1.0 - p1[:, _cell(r0, c0)])
        b2_path = [
            (8, 6), (8, 7), (8, 8), (7, 8), (6, 8), (5, 8), (4, 8), (3, 8),
            (2, 8), (1, 8), (1, 7), (1, 6), (2, 6), (2, 7),
        ]
        for (r0, c0), (r1, c1) in zip(b2_path, b2_path[1:]):
            logits[:, _cell(r1, c1)] = p1[:, _cell(r0, c0)] * 12.0 - 20.0 * (1.0 - p1[:, _cell(r0, c0)])
        logits = logits + self.dummy * 0.0

        # Values:
        # - b_2 combo kill (p1 col >= 6): v_p1 = +1.00
        # - b_0 (p1 row 7, col <= 4) or b_2_alt (p1 at 8,4..0 with p0 row >= 2): v_p1 = -0.80
        # - intermediate b_1 node (p1 at 8,5): v_p1 = -0.20 (masked danger!)
        # - root sidesteps: v_p0 = -1.00 (v_p1 = +1.00) so root keeps all sims on a_0
        v_p1 = (
            1.00 * p1_col_ge_6
            - 0.80 * p1_b0_sub
            - 0.80 * p1_retreated
            - 0.20 * p1[:, _cell(8, 5):_cell(8, 5) + 1]
            + 1.00 * p0_root_sidestep
        )
        v_p0 = -v_p1
        v_self = is_p0 * v_p0 + (1.0 - is_p0) * v_p1
        v_opp = is_p0 * v_p1 + (1.0 - is_p0) * v_p0
        return logits, torch.cat([v_self, v_opp], dim=1)


def _run_search(
    model_path: str,
    opp_sel: str,
    *,
    block_left: bool,
    sims: int = 1000,
    search: dict | None = None,
) -> dict:
    gs = _build_quoridor_setup(model_path, block_left=block_left)
    return gs.get_ai_action(
        sims, 0.0, leaf_batch_size=1, opponent_selection=opp_sel, search=search or {}
    )


def test_mmd_filters_weak_leak_and_avoids_over_pessimism(tmp_path: Path):
    """Test 1: Under a rare +0.10 opponent edge (prior 0.02 vs 0.80 neutral),
    PUCT collapses visits onto b_1 and depresses root value, while mmd:0.20:4.0
    keeps b_1 < 10% and root value near 0.0."""
    model_path = str(tmp_path / "test1_leak.onnx")
    export_onnx(_LeakFilterTestNet(), Path(model_path), 295)
    a0 = _cell(1, 4)
    b1 = _cell(8, 5)

    res_puct = _run_search(model_path, "puct", block_left=False, sims=1000)
    st_puct = res_puct["stats"]
    bc_puct = dict(zip(st_puct["best_child_actions"], st_puct["best_child_action_visits"]))
    puct_b1_frac = bc_puct.get(b1, 0) / max(1, sum(bc_puct.values()))
    puct_root_val = st_puct["action_values"][a0][0]

    res_mmd = _run_search(model_path, "mmd:0.20:4.0", block_left=False, sims=1000)
    st_mmd = res_mmd["stats"]
    bc_mmd = dict(zip(st_mmd["best_child_actions"], st_mmd["best_child_action_visits"]))
    mmd_b1_frac = bc_mmd.get(b1, 0) / max(1, sum(bc_mmd.values()))
    mmd_root_val = st_mmd["action_values"][a0][0]

    assert puct_b1_frac > 0.50, f"expected PUCT to collapse onto b_1, got frac={puct_b1_frac:.3f}"
    assert puct_root_val < -0.05, f"expected PUCT root value depressed, got {puct_root_val:.4f}"
    assert mmd_b1_frac < 0.10, f"expected MMD b_1 frac < 10%, got {mmd_b1_frac:.3f}"
    assert abs(mmd_root_val) < 0.05, f"expected MMD root value near 0.0, got {mmd_root_val:.4f}"


def test_mmd_detects_multistep_opponent_kill(tmp_path: Path):
    """Test 2: On a 2-step combo kill (prior=0.25 each step, opp +1.00),
    'prior' stays overly optimistic (> +0.50) whereas 'mmd:0.20:4.0' locks
    onto the kill line and pushes root action_values < -0.85."""
    model_path = str(tmp_path / "test2_kill.onnx")
    export_onnx(_MultiStepKillTestNet(), Path(model_path), 295)
    a0 = _cell(1, 4)

    res_prior = _run_search(model_path, "prior", block_left=True, sims=1000)
    prior_root_val = res_prior["stats"]["action_values"][a0][0]

    res_mmd = _run_search(model_path, "mmd:0.20:4.0", block_left=True, sims=1000)
    mmd_root_val = res_mmd["stats"]["action_values"][a0][0]

    assert prior_root_val > 0.50, f"expected prior root value > +0.50, got {prior_root_val:.4f}"
    assert mmd_root_val < -0.85, f"expected MMD root value < -0.85, got {mmd_root_val:.4f}"


def test_mmd_asymptotic_limits(tmp_path: Path):
    """Test 3a: Large temperature 'mmd:100.0:0.0' approaches 'prior';
    tiny temperature 'mmd:0.01:0.0' approaches extreme 'puct'."""
    leak_model = str(tmp_path / "test3_leak.onnx")
    kill_model = str(tmp_path / "test3_kill.onnx")
    export_onnx(_LeakFilterTestNet(), Path(leak_model), 295)
    export_onnx(_MultiStepKillTestNet(), Path(kill_model), 295)
    a0 = _cell(1, 4)
    b1 = _cell(8, 5)

    # High-tau limit -> approaches "prior" on both leak & kill trees.
    prior_kill_val = _run_search(kill_model, "prior", block_left=True, sims=1000)["stats"]["action_values"][a0][0]
    high_tau_kill_val = _run_search(kill_model, "mmd:100.0:0.0", block_left=True, sims=1000)["stats"]["action_values"][a0][0]
    assert high_tau_kill_val > 0.50
    assert abs(high_tau_kill_val - prior_kill_val) < 0.10, (
        f"mmd:100.0:0.0 ({high_tau_kill_val:.4f}) diverged from prior ({prior_kill_val:.4f})"
    )

    st_high_tau_leak = _run_search(leak_model, "mmd:100.0:0.0", block_left=False, sims=1000)["stats"]
    bc_high = dict(zip(st_high_tau_leak["best_child_actions"], st_high_tau_leak["best_child_action_visits"]))
    high_tau_b1_frac = bc_high.get(b1, 0) / max(1, sum(bc_high.values()))
    assert high_tau_b1_frac < 0.05

    # Low-tau limit -> approaches extreme "puct" (argmax-Q lock-in).
    st_low_tau_leak = _run_search(leak_model, "mmd:0.01:0.0", block_left=False, sims=1000)["stats"]
    bc_low = dict(zip(st_low_tau_leak["best_child_actions"], st_low_tau_leak["best_child_action_visits"]))
    low_tau_b1_frac = bc_low.get(b1, 0) / max(1, sum(bc_low.values()))
    assert low_tau_b1_frac > 0.85, f"expected mmd:0.01:0.0 to lock onto b_1, got {low_tau_b1_frac:.3f}"

    low_tau_kill_val = _run_search(
        kill_model, "mmd:0.01:0.0", block_left=True, sims=1000
    )["stats"]["action_values"][a0][0]
    assert low_tau_kill_val < -0.90, f"expected mmd:0.01:0.0 kill val < -0.90, got {low_tau_kill_val:.4f}"


def _write_fake_game(tmp_path: Path, opp_sel) -> None:
    cfg_dir = tmp_path / "games" / "fakegame" / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "game.json").write_text(json.dumps({
        "game_id": "fakegame",
        "max_game_plies": 10,
    }))
    (cfg_dir / "mcts.json").write_text(json.dumps({
        "simulations": 100,
        "c_puct": 1.4,
        "temperature": 0.0,
        "opponent_selection": opp_sel,
    }))
    (cfg_dir / "train.json").write_text(json.dumps({
        "mcts": {"selfplay": {}, "eval": {}},
    }))
    (cfg_dir / "web.json").write_text(json.dumps({
        "web_expert": {}, "web_casual": {}, "analysis": {},
    }))


@pytest.mark.parametrize("valid_spec", [
    "puct",
    "prior",
    "mmd",
    "mmd:0.20",
    "mmd:0.20:4.0",
    "mmd:100.0:0.0",
    "mmd:0.01:0",
])
def test_mcts_profile_accepts_valid_opponent_selection(tmp_path: Path, monkeypatch, valid_spec: str):
    """Test 3b: mcts_profile accepts puct, prior, mmd, mmd:<tau>, mmd:<tau>:<shrink>."""
    _write_fake_game(tmp_path, valid_spec)
    monkeypatch.setattr(mp, "_PROJECT_ROOT", tmp_path)
    mp.clear_cache()

    prof = mp.resolve_profile("fakegame", "eval")
    assert prof.opponent_selection == valid_spec
    assert mp.profile_as_dict(prof)["opponent_selection"] == valid_spec
    assert mp.profile_to_seat_config(prof, model_path="m.onnx")["opponent_selection"] == valid_spec

    overridden = mp.apply_profile_overrides("fakegame", prof, {"opponent_selection": "mmd:0.35:2.0"})
    assert overridden.opponent_selection == "mmd:0.35:2.0"


@pytest.mark.parametrize("invalid_spec", [
    "bogus",
    "mmd:",
    "mmd::4.0",
    "mmd:0",
    "mmd:0.0",
    "mmd:-0.2",
    "mmd:nan",
    "mmd:inf",
    "mmd:0.2:-1.0",
    "mmd:0.2:nan",
    "mmd:0.2:inf",
    "mmd:0.2:",
    "mmd:0.2:4.0:1.0",
    "mmd: 0.2",
    "mmd:0.2: 4.0",
    "mmd:1_0:4.0",
    "mmd:abc",
    123,
    None,
])
def test_mcts_profile_rejects_invalid_opponent_selection(tmp_path: Path, monkeypatch, invalid_spec):
    """Test 3c: malformed or out-of-range opponent_selection specs strictly raise ValueError."""
    _write_fake_game(tmp_path, invalid_spec)
    monkeypatch.setattr(mp, "_PROJECT_ROOT", tmp_path)
    mp.clear_cache()

    with pytest.raises(ValueError):
        mp.resolve_profile("fakegame", "eval")
