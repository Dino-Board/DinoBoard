"""Exact expectimax oracle and edge-case tests for Carcassonne C++ endgame solver."""
from __future__ import annotations

import random
import dinoboard_engine as de
import pytest

_POOL = [de.GameSession("carcassonne", 1) for _ in range(16)]
_PROBE = de.GameSession("carcassonne", 1)
_INF = 1e9


def _read_bag(s: de.GameSession) -> tuple[int, ...]:
    return tuple(s._read_field("bag_counts", [i]) for i in range(24))


def _write_bag(s: de.GameSession, bag) -> None:
    for i, c in enumerate(bag):
        s._force_write_field("bag_counts", [i], int(c))
    s._force_write_field("deck_count", [], int(sum(bag)))


def _is_placeable(obs, tile_id: int) -> bool:
    _PROBE.apply_initial_observation(0, obs)
    _PROBE._force_write_field("stage", [], 0)
    _PROBE._force_write_field("terminal", [], False)
    _PROBE._force_write_field("current_tile", [], tile_id)
    return len(_PROBE.get_legal_actions()) > 0


def _term_eval(s: de.GameSession, persp: int, tie_as_draw: bool, use_margin: bool) -> tuple[float, float, float]:
    s0, s1 = s._read_field("scores", [0]), s._read_field("scores", [1])
    sp, so = (s0, s1) if persp == 0 else (s1, s0)
    mg = float(sp - so)
    wr = (1.0 if sp > so else (0.0 if sp < so else 0.5)) if tie_as_draw else (1.0 if s.winner == persp else 0.0)
    return ((wr * 16384.0 + mg) if use_margin else wr), wr, mg


def _eval_chance(obs, a: int, cur_bag: tuple[int, ...], orig_dc: int, live: dict[int, bool],
                 depth: int, persp: int, tad: bool, use_margin: bool, ca: float, cb: float) -> tuple[float, float, float]:
    w = _POOL[depth]
    tot = sum(cur_bag)
    if tot == 0:
        w.apply_initial_observation(0, obs)
        if orig_dc != 0:
            _write_bag(w, (0,) * 24)
        w.apply_action(a)
        return _term_eval(w, persp, tad, use_margin)
    ew, em = 0.0, 0.0
    lo, hi = (-_INF, _INF) if use_margin else (0.0, 1.0)
    for t, cnt in enumerate(cur_bag):
        if cnt == 0:
            continue
        rem = tuple(c - (1 if i == t else 0) for i, c in enumerate(cur_bag))
        sa, sb = (ca, cb) if cnt == tot else (lo, hi)
        if live[t]:
            w.apply_initial_observation(0, obs)
            _write_bag(w, [1 if i == t else 0 for i in range(24)])
            w.apply_action(a)
            _write_bag(w, rem)
            _, sw, sm = _oracle(w, depth + 1, persp, tad, use_margin, sa, sb)
        else:
            _, sw, sm = _eval_chance(obs, a, rem, orig_dc, live, depth, persp, tad, use_margin, sa, sb)
        ew += (cnt / tot) * sw
        em += (cnt / tot) * sm
    return ((ew * 16384.0 + em) if use_margin else ew), ew, em


def _oracle(s: de.GameSession, depth: int, persp: int, tad: bool, use_margin: bool,
            alpha: float | None = None, beta: float | None = None) -> tuple[float, float, float]:
    if s.is_terminal:
        return _term_eval(s, persp, tad, use_margin)
    if alpha is None or beta is None:
        alpha, beta = (-_INF, _INF) if use_margin else (0.0, 1.0)
    maximizing = s.current_player == persp
    stage, dc = s._read_field("stage", []), s._read_field("deck_count", [])
    acts = s.get_legal_actions()
    obs = s.extract_initial_observation(0)
    w = _POOL[depth]
    best = (-_INF, 0.0, 0.0) if maximizing else (_INF, 1.0, 0.0)

    if stage == 0 and dc == 0:
        w2 = _POOL[depth + 1]
        for a in acts:
            w.apply_initial_observation(0, obs)
            w.apply_action(a)
            m_acts = w.get_legal_actions()
            sub = (-_INF, 0.0, 0.0) if maximizing else (_INF, 1.0, 0.0)
            for idx_m, m in enumerate(m_acts):
                target = w if idx_m == len(m_acts) - 1 else w2
                if target is w2:
                    w2.apply_initial_observation(0, obs)
                    w2.apply_action(a)
                target.apply_action(m)
                ev = _term_eval(target, persp, tad, use_margin)
                if (ev[0] > sub[0]) if maximizing else (ev[0] < sub[0]):
                    sub = ev
                if (sub[0] >= beta) if maximizing else (sub[0] <= alpha):
                    break
            if (sub[0] > best[0]) if maximizing else (sub[0] < best[0]):
                best = sub
            alpha, beta = (max(alpha, best[0]), beta) if maximizing else (alpha, min(beta, best[0]))
            if alpha >= beta:
                break
        return best

    bag = () if stage == 0 or dc == 0 else _read_bag(s)
    live = {t: _is_placeable(obs, t) for t, cnt in enumerate(bag) if cnt > 0} if bag else {}
    for a in acts:
        if stage == 0:
            w.apply_initial_observation(0, obs)
            w.apply_action(a)
            cand = _oracle(w, depth + 1, persp, tad, use_margin, alpha, beta)
        elif dc == 0:
            w.apply_initial_observation(0, obs)
            w.apply_action(a)
            cand = _term_eval(w, persp, tad, use_margin)
        else:
            cand = _eval_chance(obs, a, bag, dc, live, depth, persp, tad, use_margin, alpha, beta)
        if (cand[0] > best[0]) if maximizing else (cand[0] < best[0]):
            best = cand
        alpha, beta = (max(alpha, best[0]), beta) if maximizing else (alpha, min(beta, best[0]))
        if alpha >= beta:
            break
    return best


def _rollout_to(seed: int, target_dc: int, target_stage: int, save_prob: float = 0.0) -> de.GameSession:
    rng = random.Random(seed * 9973 + target_dc * 37 + target_stage)
    s = de.GameSession("carcassonne", seed)
    while not s.is_terminal:
        dc, stg = s._read_field("deck_count", []), s._read_field("stage", [])
        if dc == target_dc and stg == target_stage:
            return s
        acts = s.get_legal_actions()
        s.apply_action(1600 if (stg == 1 and 1600 in acts and rng.random() < save_prob) else rng.choice(acts))
    raise RuntimeError(f"seed={seed} reached terminal early")


def _verify_position(s: de.GameSession, tie_as_draw: bool) -> None:
    res = s.solve_endgame(max_bag_tiles=4, time_limit_ms=30000.0, tie_as_draw=tie_as_draw)
    assert res["eligible"] and res["completed"] and not res["timed_out"]
    assert sorted(ev["action"] for ev in res["actions"]) == sorted(s.get_legal_actions())
    persp, stage, dc = s.current_player, s._read_field("stage", []), s._read_field("deck_count", [])
    obs = s.extract_initial_observation(0)
    bag = _read_bag(s) if stage == 1 else ()
    live = {t: _is_placeable(obs, t) for t, cnt in enumerate(bag) if cnt > 0} if stage == 1 else {}

    for ev in res["actions"]:
        a, use_mg = ev["action"], bool(ev["has_margin"])
        lo, hi = (-_INF, _INF) if use_mg else (0.0, 1.0)
        if stage == 0:
            _POOL[0].apply_initial_observation(0, obs)
            _POOL[0].apply_action(a)
            _, wr, mg = _oracle(_POOL[0], 1, persp, tie_as_draw, use_mg, lo, hi)
        else:
            _, wr, mg = _eval_chance(obs, a, bag, dc, live, 0, persp, tie_as_draw, use_mg, lo, hi)
        assert ev["win_rate"] == pytest.approx(wr, abs=1e-9)
        assert ev["value"] == pytest.approx(2.0 * wr - 1.0, abs=1e-9)
        assert res["action_win_rates"][a] == pytest.approx(wr, abs=1e-9)
        if use_mg:
            assert ev["score_margin"] == pytest.approx(mg, abs=1e-9)
    best_ev = max(res["actions"], key=lambda e: (e["win_rate"], e["score_margin"] if e["has_margin"] else 0.0))
    chosen = next(e for e in res["actions"] if e["action"] == res["best_action"])
    assert chosen["win_rate"] == pytest.approx(best_ev["win_rate"], abs=1e-9)
    if best_ev["has_margin"]:
        assert chosen["score_margin"] == pytest.approx(best_ev["score_margin"], abs=1e-9)


@pytest.mark.parametrize("dc,seeds,save_prob", [(0, range(101, 107), 0.6), (1, (1, 3, 5, 7, 11, 22), 0.0), (2, (1, 22, 33), 0.0)])
@pytest.mark.parametrize("stage", [0, 1])
@pytest.mark.parametrize("tie_as_draw", [False, True])
def test_endgame_solver_matches_expectimax_oracle(dc, seeds, save_prob, stage, tie_as_draw):
    for seed in seeds:
        _verify_position(_rollout_to(seed, dc, stage, save_prob), tie_as_draw)


@pytest.mark.parametrize("bag_dict", [{2: 1}, {2: 2}, {2: 1, 20: 1}, {2: 1, 4: 1}])
@pytest.mark.parametrize("tie_as_draw", [False, True])
def test_dead_and_revivable_dead_tiles(bag_dict, tie_as_draw):
    base = de.GameSession("carcassonne", 42)
    base._force_write_field("current_tile", [], 4)
    base.apply_action(762)
    assert not _is_placeable(base.extract_initial_observation(0), 2)
    _write_bag(base, [bag_dict.get(i, 0) for i in range(24)])
    _verify_position(base, tie_as_draw)


def test_solver_guards_and_budgets():
    with pytest.raises(RuntimeError, match="only supported for carcassonne"):
        de.GameSession("tictactoe", 1).solve_endgame()
    assert not de.GameSession("carcassonne", 1).solve_endgame(max_bag_tiles=5)["eligible"]
    s4 = _rollout_to(42, 4, 0, 0.5)
    assert s4.solve_endgame(max_bag_tiles=4, node_budget=5)["timed_out"]
    assert s4.solve_endgame(max_bag_tiles=4, time_limit_ms=0.0001)["timed_out"]

    for dc, stg in [(1, 0), (2, 1)]:
        gs = _rollout_to(55, dc, stg, 0.4)
        res = gs.solve_endgame(max_bag_tiles=4, time_limit_ms=2500.0)
        assert res["eligible"] and res["completed"] and not res["timed_out"]
        legal = gs.get_legal_actions()
        assert res["best_action"] in legal
        assert set(res["action_win_rates"].keys()) == set(legal)
        assert 0.0 <= res["best_win_rate"] <= 1.0
