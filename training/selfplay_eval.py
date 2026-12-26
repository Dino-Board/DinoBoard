"""Self-play workers, concurrent batched self-play, arena matches, and heuristic evaluation."""
from __future__ import annotations

import copy
import logging
import os
import random
import threading
import time
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    TimeoutError,
    as_completed,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np

from .config import selfplay_exploration_args
from .game_ids import is_team_2v2_game
from .mcts_profile import MctsProfile, apply_profile_overrides, profile_as_dict
from .opponent_pool import OpponentPool

logger = logging.getLogger("training.pipeline.selfplay_eval")

_COMPAT_ONNX_TOKEN_DIM_CACHE: dict[tuple[str, int], int | None] = {}
_COMPAT_ONNX_LOCK = threading.Lock()


def _detect_onnx_token_dim(model_path: str) -> int | None:
    """Inspect a TokenTransformer ONNX file once (cached by `(resolved_path, mtime_ns)`)
    and return its per-token input dimension (e.g. `56` for V1 vs `72` for V2), or None."""
    if not model_path:
        return None
    p = Path(model_path)
    if not p.is_file():
        alt = Path(__file__).resolve().parents[1] / model_path
        if alt.is_file():
            p = alt
        else:
            return None
    try:
        resolved = str(p.resolve())
        mtime_ns = p.stat().st_mtime_ns
    except OSError:
        return None

    cache_key = (resolved, mtime_ns)
    with _COMPAT_ONNX_LOCK:
        if cache_key in _COMPAT_ONNX_TOKEN_DIM_CACHE:
            return _COMPAT_ONNX_TOKEN_DIM_CACHE[cache_key]

    tok_dim: int | None = None
    try:
        import onnx
        from onnx import numpy_helper

        m = onnx.load(resolved, load_external_data=False)
        for init in m.graph.initializer:
            if (
                init.name == "type_weight"
                or init.name.endswith(".type_weight")
                or init.name.endswith("/type_weight")
            ):
                dims = list(init.dims)
                if len(dims) == 3 and dims[1] > 0:
                    tok_dim = int(dims[1]) + 4
                    break
                if len(dims) == 2 and dims[0] in (7 * 52, 7 * 68):
                    tok_dim = (int(dims[0]) // 7) + 4
                    break

        if tok_dim is None:
            const_ints: dict[str, list[int]] = {}
            for init in m.graph.initializer:
                if int(np.prod(init.dims or [1])) <= 4:
                    arr = numpy_helper.to_array(init)
                    if np.issubdtype(arr.dtype, np.integer):
                        const_ints[init.name] = [int(x) for x in arr.reshape(-1)]
            for node in m.graph.node:
                if node.op_type == "Constant" and node.output:
                    for attr in node.attribute:
                        if attr.type == onnx.AttributeProto.TENSOR:
                            if int(np.prod(attr.t.dims or [1])) <= 4:
                                arr = numpy_helper.to_array(attr.t)
                                if np.issubdtype(arr.dtype, np.integer):
                                    const_ints[node.output[0]] = [int(x) for x in arr.reshape(-1)]
            if const_ints.get("/Constant_3_output_0") in ([56], [72]):
                tok_dim = const_ints["/Constant_3_output_0"][0]
            elif m.graph.input:
                in0 = m.graph.input[0].name
                concat_by_out = {
                    node.output[0]: node
                    for node in m.graph.node
                    if node.op_type == "Concat" and node.output
                }
                for node in m.graph.node:
                    if node.op_type == "Reshape" and len(node.input) >= 2 and node.input[0] == in0:
                        shape_in = node.input[1]
                        if shape_in in const_ints and const_ints[shape_in] and const_ints[shape_in][-1] > 0:
                            tok_dim = const_ints[shape_in][-1]
                            break
                        cnode = concat_by_out.get(shape_in)
                        if cnode is not None and cnode.input:
                            last_in = cnode.input[-1]
                            if last_in in const_ints and const_ints[last_in] and const_ints[last_in][-1] > 0:
                                tok_dim = const_ints[last_in][-1]
                                break
    except Exception:
        tok_dim = None

    with _COMPAT_ONNX_LOCK:
        _COMPAT_ONNX_TOKEN_DIM_CACHE[cache_key] = tok_dim
    return tok_dim


def infer_compatible_encoder_variant(game_id: str, model_path: str) -> str:
    """Return a compatible legacy encoder variant (e.g. `'forestshuffle_v1'`) when
    `model_path` is a 56-dim V1 Forest Shuffle ONNX evaluated on a V2 `forestshuffle*` game."""
    if (
        not model_path
        or not game_id.startswith("forestshuffle")
        or game_id.startswith("forestshuffle_v1")
    ):
        return ""
    if _detect_onnx_token_dim(model_path) == 56:
        return "forestshuffle_v1"
    return ""


def policy_diversity_stats(samples: list[dict[str, Any]]) -> dict[str, float] | None:
    """Step averages of the engine's per-ply search-diversity read-out over
    `samples` (selfplay sample dicts; those without `has_policy_stats` are
    skipped). None when no sample carries it, e.g. a fully heuristic-guided
    step. Keys: prior_ent / search_ent (entropy in nats of the network prior
    and of the root visit distribution), prior_top1 (largest prior),
    policy_kl (KL from visits to prior)."""
    rows = [s for s in samples if s["has_policy_stats"]]
    if not rows:
        return None
    n = len(rows)
    return {
        "prior_ent": sum(s["prior_entropy"] for s in rows) / n,
        "prior_top1": sum(s["prior_top1"] for s in rows) / n,
        "search_ent": sum(s["visit_entropy"] for s in rows) / n,
        "policy_kl": sum(s["policy_kl"] for s in rows) / n,
    }


def _worker_selfplay_batch(args: tuple) -> list[dict[str, Any]]:
    """Run one selfplay episode in C++.

    args:
        (game_id, seeds, model_paths_per_seat, latest_seat, cfg,
         belief_paths_per_seat)

    `seeds` is a singleton list (one task = one episode). The C++
    `run_selfplay_episodes_batch` binding accepts a list, so the wrapper
    layer is identical for mirror and pool tasks.

    `latest_seat` is None for mirror tasks and an int for pool tasks.
    For pool tasks it is forwarded to C++ so the latest seat's MCTS
    installs a SplitPolicyValueEvaluator (opponent network for prior at
    opponent nodes, latest network for value everywhere). Mirror tasks
    forward `-1` and the C++ side skips the wrapper.

    `belief_paths_per_seat` is a list[str] of length num_players (or
    empty for the legacy mirror-belief path). Empty entries fall back to
    uniform sampling for that seat. For pool tasks the latest seat gets
    the latest belief and opponent seats get the belief paired with the
    chosen pool checkpoint.

    Sample filtering by latest_seat is caller-side; the worker just tags
    each episode dict so the caller knows which seat (if any) to keep.
    """
    import dinoboard_engine
    game_id, seeds, model_paths_per_seat, latest_seat, cfg, belief_paths_per_seat = args
    if cfg["temperature_schedule_enabled"]:
        t_initial = cfg["temperature_initial"]
        t_final = cfg["temperature_final"]
        t_halflife = cfg["temperature_halflife_plies"]
    else:
        t_initial = -1.0
        t_final = -1.0
        t_halflife = 0.0
    out = dinoboard_engine.run_selfplay_episodes_batch(
        game_id=game_id,
        seeds=seeds,
        model_paths=model_paths_per_seat,
        simulations=cfg["simulations"],
        world_cap=cfg["world_cap"],
        c_puct=cfg["c_puct"],
        temperature=cfg["temperature"],
        dirichlet_alpha=cfg["dirichlet_alpha"],
        dirichlet_epsilon=cfg["dirichlet_epsilon"],
        dirichlet_on_first_n_plies=cfg["dirichlet_on_first_n_plies"],
        max_game_plies=cfg["max_game_plies"],
        tail_solve_enabled=cfg["tail_solve_enabled"],
        tail_solve_depth_limit=cfg["tail_solve_depth_limit"],
        tail_solve_node_budget=cfg["tail_solve_node_budget"],
        tail_solve_auxiliary_weight=cfg["tail_solve_auxiliary_weight"],
        temperature_initial=t_initial,
        temperature_final=t_final,
        temperature_halflife_plies=t_halflife,
        heuristic_guidance_ratio=cfg["heuristic_guidance_ratio"],
        heuristic_temperature=cfg["heuristic_temperature"],
        training_filter_ratio=cfg["training_filter_ratio"],
        opponent_selection=cfg["opponent_selection"],
        belief_model_path=cfg["belief_model_path"],
        heuristic_selector=cfg["heuristic_selector"],
        latest_seat=latest_seat if latest_seat is not None else -1,
        safe_mode=cfg["safe_mode"],
        top_k=cfg["top_k"],
        belief_model_paths=belief_paths_per_seat or [],
        fpu_reduction=cfg["fpu_reduction"],
        uct2_arrival_visits=cfg["uct2_arrival_visits"],
        exploration=selfplay_exploration_args(cfg),
    )
    episodes = out["episodes"]
    opponent = (None if latest_seat is None else
                next(p for s, p in enumerate(model_paths_per_seat) if s != latest_seat))
    for ep in episodes:
        ep["latest_seat"] = latest_seat
        ep["pool_opponent"] = opponent
    return episodes


class PersistentPool:
    """Long-lived ProcessPoolExecutor with auto-rebuild on broken state.

    WSL randomly SIGSEGV/SIGKILLs worker processes; once that happens
    ProcessPoolExecutor enters its `_broken` state and every subsequent
    submit raises BrokenProcessPool. Rebuilding a pool every step (the
    old behavior) avoided this but spawned N×steps×3 processes per
    training run — sheer process churn was its own instability source.

    This wrapper keeps one executor across the whole training loop and
    only rebuilds when broken. Callers detect breakage via two paths:
      - `pool.get()` checks `_broken` proactively before returning the executor
      - `pool.mark_broken()` for callers that catch BrokenProcessPool from
        future.result()
    """

    def __init__(self, max_workers: int):
        self._max_workers = max_workers
        self._executor: ProcessPoolExecutor | None = None

    def get(self) -> ProcessPoolExecutor:
        ex = self._executor
        if ex is None or getattr(ex, "_broken", False):
            if ex is not None:
                try:
                    ex.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
            ex = ProcessPoolExecutor(max_workers=self._max_workers)
            self._executor = ex
        return ex

    def mark_broken(self) -> None:
        ex = self._executor
        self._executor = None
        if ex is not None:
            try:
                ex.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

    def close(self) -> None:
        ex = self._executor
        self._executor = None
        if ex is not None:
            try:
                ex.shutdown(wait=True)
            except Exception:
                pass


def _collect_pool_paths(models_dir: Path) -> list[tuple[str, str]]:
    """All `model_step_*.onnx` checkpoints paired with their belief sibling.

    Returns (pv_path, belief_path) tuples sorted by step number.
    belief_path is "" when the corresponding belief_step_*.onnx does not
    exist (games without belief, or steps before belief was enabled).

    Excludes `model_latest.onnx` and `model_init.onnx` by glob pattern.
    Returns [] before the first checkpoint is saved.
    """
    pv_paths = sorted(models_dir.glob("model_step_*.onnx"))
    result: list[tuple[str, str]] = []
    for pv in pv_paths:
        belief = pv.parent / pv.name.replace("model_step_", "belief_step_")
        result.append((str(pv), str(belief) if belief.exists() else ""))
    return result


def _worker_arena(args: tuple) -> dict[str, Any]:
    """Run a single arena match in a worker process.

    Task tuple format: (game_id, seed, max_plies, seat_configs, belief_model_path, safe_mode).
    seat_configs is the per-seat AI config list — see profile_to_seat_config.
    """
    import dinoboard_engine
    game_id, seed, max_plies, seat_configs, belief_model_path, safe_mode = args
    return dinoboard_engine.run_arena_match(
        game_id=game_id, seed=seed,
        max_game_plies=max_plies,
        seat_configs=seat_configs,
        belief_model_path=belief_model_path,
        safe_mode=safe_mode,
    )


def _worker_eval_vs_heuristic(args: tuple) -> dict[str, Any]:
    """Run a single eval game vs heuristic in a worker process."""
    import dinoboard_engine
    (game_id, seed, model_path, simulations, world_cap, c_puct, temperature,
     model_is_player, constrained, h_temp, opp_sel,
     tail_solve_enabled, tail_solve_depth_limit, tail_solve_node_budget,
     tail_solve_auxiliary_weight,
     belief_model_path, heuristic_selector, safe_mode, top_k, max_game_plies,
     fpu_reduction, uct2_arrival_visits) = args
    return dinoboard_engine.run_constrained_eval_vs_heuristic(
        game_id=game_id,
        seed=seed,
        model_path=model_path,
        max_game_plies=max_game_plies,
        simulations=simulations,
        world_cap=world_cap,
        c_puct=c_puct,
        temperature=temperature,
        model_is_player=model_is_player,
        constrained=constrained,
        heuristic_temperature=h_temp,
        opponent_selection=opp_sel,
        tail_solve_enabled=tail_solve_enabled,
        tail_solve_depth_limit=tail_solve_depth_limit,
        tail_solve_node_budget=tail_solve_node_budget,
        tail_solve_auxiliary_weight=tail_solve_auxiliary_weight,
        belief_model_path=belief_model_path,
        heuristic_selector=heuristic_selector,
        safe_mode=safe_mode,
        top_k=top_k,
        fpu_reduction=fpu_reduction,
        uct2_arrival_visits=uct2_arrival_visits,
    )


def _run_selfplay_batch_concurrent(
    *,
    game_id: str,
    model_path: str,
    pool_paths: list[tuple[str, str]],
    num_episodes: int,
    base_seed: int,
    train_cfg: dict,
    sc_cfg: dict,
    num_players: int,
    n_self_workers: int,
    n_pool_workers: int,
    pool_size: int,
    pool_enabled: bool,
    compact_fp16: bool = False,
    fused_num_heads: int = 1,
    episode_cpo_agent_ids: list[int] | None = None,
    episode_cpo_opp_modes: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Phase 1 batched/threaded selfplay runner.

    Single-process, multi-thread C++ binding (`run_concurrent_selfplay_step`).
    Replaces the legacy ProcessPoolExecutor path when
    train.json::training.selfplay_concurrency.enabled=true.

    Self/pool partition is reused unchanged: `n_self_workers + n_pool_workers`
    are interpreted as C++ thread counts (same number — meaning shifts from
    "process" to "thread"). Episodes are work-stolen by threads; each thread
    runs in its fixed mode (self/pool). EvaluatorPool dedups model paths so
    `latest` and each opp checkpoint share one BatchedEvaluator across all
    sampling threads.
    """
    import dinoboard_engine

    if train_cfg["temperature_schedule_enabled"]:
        t_initial = train_cfg["temperature_initial"]
        t_final = train_cfg["temperature_final"]
        t_halflife = train_cfg["temperature_halflife_plies"]
    else:
        t_initial = -1.0
        t_final = -1.0
        t_halflife = 0.0

    seeds = list(range(base_seed, base_seed + num_episodes))
    ev_cfg = sc_cfg["evaluator"]

    # If pool is disabled or has no entries, force pool threads → 0.
    # pool_paths is list[(pv, belief)]; C++ wants list[str] for PV and
    # a separate list[str] for belief (paired by index).
    eff_pool_tuples = pool_paths if (pool_enabled and pool_paths) else []
    eff_pool_pv = [pv for pv, _belief in eff_pool_tuples]
    eff_pool_belief = [belief for _pv, belief in eff_pool_tuples]
    if fused_num_heads > 1:
        eff_pool_threads = 0
        eff_self_threads = n_self_workers + n_pool_workers
    else:
        eff_pool_threads = n_pool_workers if eff_pool_pv else 0
        eff_self_threads = n_self_workers if eff_pool_pv else (n_self_workers + n_pool_workers)

    out = dinoboard_engine.run_concurrent_selfplay_step(
        game_id=game_id,
        seeds=seeds,
        latest_model_path=model_path,
        pool_paths=eff_pool_pv,
        num_self_threads=eff_self_threads,
        num_pool_threads=eff_pool_threads,
        opponent_pool_max_distinct=int(sc_cfg.get("opponent_pool_max_distinct", 3)),
        simulations=train_cfg["simulations"],
        world_cap=train_cfg["world_cap"],
        c_puct=train_cfg["c_puct"],
        temperature=train_cfg["temperature"],
        dirichlet_alpha=train_cfg["dirichlet_alpha"],
        dirichlet_epsilon=train_cfg["dirichlet_epsilon"],
        dirichlet_on_first_n_plies=train_cfg["dirichlet_on_first_n_plies"],
        max_game_plies=train_cfg["max_game_plies"],
        tail_solve_enabled=train_cfg["tail_solve_enabled"],
        tail_solve_depth_limit=train_cfg["tail_solve_depth_limit"],
        tail_solve_node_budget=train_cfg["tail_solve_node_budget"],
        tail_solve_auxiliary_weight=train_cfg["tail_solve_auxiliary_weight"],
        temperature_initial=t_initial,
        temperature_final=t_final,
        temperature_halflife_plies=t_halflife,
        # Guidance: forward the same fields the legacy ProcessPool path
        # forwarded to run_selfplay_episodes_batch. mcts_pv heuristics with
        # model_path get hot-swapped onto the shared BatchedEvaluator pool
        # inside the C++ binding so guidance MCTS calls batch with selfplay.
        heuristic_guidance_ratio=float(train_cfg["heuristic_guidance_ratio"]),
        heuristic_temperature=float(train_cfg["heuristic_temperature"]),
        heuristic_selector=str(train_cfg["heuristic_selector"]),
        training_filter_ratio=train_cfg["training_filter_ratio"],
        opponent_selection=train_cfg["opponent_selection"],
        belief_model_path=train_cfg["belief_model_path"],
        batch_size=int(ev_cfg["batch_size"]),
        batch_timeout_us=int(ev_cfg["batch_timeout_us"]),
        max_queue_size=int(ev_cfg["max_queue_size"]),
        intra_op_num_threads=int(ev_cfg["intra_op_num_threads"]),
        num_inference_threads=int(ev_cfg["num_inference_threads"]),
        providers=list(ev_cfg.get("providers", []) or []),
        devices=list(ev_cfg.get("devices", [])),
        safe_mode=train_cfg["safe_mode"],
        top_k=train_cfg["top_k"],
        pool_belief_paths=eff_pool_belief,
        leaf_batch_size=int(sc_cfg["leaf_batch_size"]),
        fast_simulations=int(train_cfg.get("fast_simulations", 0)),
        full_search_prob=float(train_cfg.get("full_search_prob", 1.0)),
        fpu_reduction=train_cfg["fpu_reduction"],
        compact_samples=bool(train_cfg.get("compact_samples", False)),
        compact_fp16=bool(compact_fp16 or train_cfg.get("compact_fp16", False)),
        fused_num_heads=int(fused_num_heads),
        episode_cpo_agent_ids=list(episode_cpo_agent_ids) if episode_cpo_agent_ids is not None else [],
        episode_cpo_opp_modes=list(episode_cpo_opp_modes) if episode_cpo_opp_modes is not None else [],
        uct2_arrival_visits=train_cfg["uct2_arrival_visits"],
        exploration=selfplay_exploration_args(train_cfg),
        search=train_cfg.get("search", {}),
        disable_cuda_graph=bool(ev_cfg.get("disable_cuda_graph", False)),
    )
    episodes = out["episodes"]
    # Pipeline downstream expects latest_seat=None for mirror, int>=0 for pool.
    # The C++ binding emits -1 (and pool_opponent "") for mirror, normalize here.
    for ep in episodes:
        if ep.get("latest_seat", -1) < 0:
            ep["latest_seat"] = None
            ep["pool_opponent"] = None
    n_self_done = sum(1 for ep in episodes if ep["latest_seat"] is None)
    n_pool_done = len(episodes) - n_self_done

    stats = {
        "n_self": n_self_done,
        "n_pool": n_pool_done,
        "n_self_workers": eff_self_threads,
        "n_pool_workers": eff_pool_threads,
        "pool_size": pool_size,
        "pool_enabled": pool_enabled,
        "dropped": num_episodes - len(episodes),
    }
    return episodes, stats


def run_selfplay_batch(
    game_id: str,
    model_path: str,
    num_episodes: int,
    base_seed: int,
    train_cfg: dict,
    max_workers: int,
    *,
    pool: PersistentPool | None = None,
    pool_paths: list[tuple[str, str]] | None = None,
    num_players: int | None = None,
    pool_enabled: bool = True,
    self_ratio: float = 0.5,
    compact_fp16: bool = False,
    fused_num_heads: int = 1,
    episode_cpo_agent_ids: list[int] | None = None,
    episode_cpo_opp_modes: list[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run a step's worth of selfplay, split between mirror and pool modes.

    Workers are partitioned by mode, not episodes. `self_ratio` controls
    the **worker** split: `n_self_workers = round(max_workers *
    self_ratio)`, the rest are pool workers. Each worker keeps pulling
    same-mode episodes from a shared remaining-episode counter until the
    counter reaches zero. A slow mode (e.g. pool with split evaluator)
    naturally produces fewer episodes for the step — fast workers don't
    wait for slow ones, and pool latency doesn't dictate self-mode
    sample volume.

    Mirror episode = all seats use latest model. Pool episode = latest
    on a randomly chosen `latest_seat`, one frozen pool opponent on the
    rest, drawn from `random.Random(base_seed)` so two pool episodes in
    the same step don't share an opponent unless the RNG repeats.

    `pool_enabled=False` (training cfg `opponent_pool_enabled: false`)
    or empty `pool_paths` ⇒ every worker runs mirror.

    `self_ratio` ∈ [0, 1] is read from training cfg
    `opponent_pool_self_ratio`.

    Returns (episodes, stats) where stats = {"n_self": ..., "n_pool":
    ..., "pool_size": ..., "pool_enabled": ..., "dropped": ...}.
    `n_self` / `n_pool` are observed episode counts (not configured).
    Each episode dict carries `latest_seat: int | None` (None for
    mirror episodes; the chosen seat for pool episodes).
    """
    if pool_paths is None:
        pool_paths = []
    if not pool_enabled:
        pool_paths = []
    pool_size = len(pool_paths)

    if num_players is None:
        import dinoboard_engine
        num_players = dinoboard_engine.game_metadata(game_id)["num_players"]

    if not (0.0 <= self_ratio <= 1.0):
        raise ValueError(
            f"run_selfplay_batch: opponent_pool_self_ratio must be in [0, 1], "
            f"got {self_ratio}"
        )

    if num_episodes <= 0:
        return [], {
            "n_self": 0, "n_pool": 0,
            "n_self_workers": 0, "n_pool_workers": 0,
            "pool_size": pool_size, "pool_enabled": pool_enabled, "dropped": 0,
        }

    # Worker-mode partition: split the worker pool by `self_ratio`, not
    # episodes. With pool_size==0, every worker is a self worker.
    if pool_size == 0:
        n_self_workers = max_workers
        n_pool_workers = 0
    else:
        n_self_workers = round(max_workers * self_ratio)
        n_self_workers = max(0, min(max_workers, n_self_workers))
        # Edge cases: ratio > 0 but rounded to 0 → keep 1 self worker,
        # likewise for pool. Skip when total workers would exceed
        # max_workers (e.g. max_workers == 1 with mid ratio).
        if n_self_workers == 0 and self_ratio > 0.0 and max_workers >= 2:
            n_self_workers = 1
        n_pool_workers = max_workers - n_self_workers
        if n_pool_workers == 0 and self_ratio < 1.0 and max_workers >= 2:
            n_pool_workers = 1
            n_self_workers = max_workers - 1

    # ---------------------------------------------------------------
    # Phase 1 short-circuit: if train.json::training.selfplay_concurrency
    # has enabled=true, dispatch the entire step to the C++ batched runner
    # instead of the legacy ProcessPoolExecutor. Same self/pool worker split
    # is reused (now interpreted as thread counts inside one process).
    # ---------------------------------------------------------------
    sc_cfg = train_cfg.get("selfplay_concurrency") or {}
    if sc_cfg.get("enabled", False):
        return _run_selfplay_batch_concurrent(
            game_id=game_id,
            model_path=model_path,
            pool_paths=pool_paths,
            num_episodes=num_episodes,
            base_seed=base_seed,
            train_cfg=train_cfg,
            sc_cfg=sc_cfg,
            num_players=num_players,
            n_self_workers=n_self_workers,
            n_pool_workers=n_pool_workers,
            pool_size=pool_size,
            pool_enabled=pool_enabled,
            compact_fp16=compact_fp16,
            fused_num_heads=fused_num_heads,
            episode_cpo_agent_ids=episode_cpo_agent_ids,
            episode_cpo_opp_modes=episode_cpo_opp_modes,
        )
    if train_cfg.get("search"):
        raise ValueError(
            "selfplay search options (gumbel / policy_sampling) need "
            "training.selfplay_concurrency.enabled=true")

    rng = random.Random(base_seed)
    # Shared episode counters: each mode has its own remaining counter so
    # one mode burning through its share doesn't starve the other. We
    # don't pre-allocate per-mode budgets — total budget is `num_episodes`,
    # and the modes consume in proportion to their wallclock throughput.
    seed_counter = [0]  # mutable closure: monotonic seed per dispatched task

    # Belief routing for the legacy ProcessPool path:
    #  - mirror task: every seat shares the latest belief in `train_cfg
    #    ["belief_model_path"]`. Pass [] so C++ falls back to its single-
    #    evaluator legacy branch (cheaper than per-seat dedup with N
    #    identical paths).
    #  - pool task: latest seat → latest belief, opponent seats → the
    #    belief.onnx paired with the chosen pool checkpoint. Empty when
    #    the pool entry has no sibling belief file (older steps before
    #    belief was enabled, or games without belief).
    latest_belief_path = train_cfg["belief_model_path"]

    def make_self_task() -> tuple:
        s = base_seed + seed_counter[0]
        seed_counter[0] += 1
        return (
            game_id,
            [s],
            [model_path] * num_players,
            None,
            train_cfg,
            [],
        )

    def make_pool_task() -> tuple:
        s = base_seed + seed_counter[0]
        seed_counter[0] += 1
        team_2v2 = is_team_2v2_game(game_id) and num_players == 4
        latest_seat = rng.randrange(2) if team_2v2 else rng.randrange(num_players)
        pool_pv, pool_belief = rng.choice(pool_paths)
        is_latest_seat = (
            (lambda seat: (seat % 2) == latest_seat) if team_2v2
            else (lambda seat: seat == latest_seat)
        )
        paths_per_seat = [
            model_path if is_latest_seat(seat) else pool_pv
            for seat in range(num_players)
        ]
        # Per-seat belief routing. When the latest belief is empty (belief
        # disabled for this game) we still send [] so C++ skips the
        # per-seat path entirely.
        if latest_belief_path:
            belief_paths_per_seat = [
                latest_belief_path if is_latest_seat(seat) else pool_belief
                for seat in range(num_players)
            ]
        else:
            belief_paths_per_seat = []
        return (
            game_id,
            [s],
            paths_per_seat,
            latest_seat,
            train_cfg,
            belief_paths_per_seat,
        )

    results: list[dict[str, Any]] = []
    n_self_done = 0
    n_pool_done = 0
    batch_timeout = float(train_cfg.get("selfplay_batch_timeout_seconds", 0.0) or 0.0)
    deadline = time.monotonic() + batch_timeout if batch_timeout > 0.0 else None
    timed_out = False
    pool_broken = False
    crashed = 0
    owned_pool = pool is None
    if owned_pool:
        pool = PersistentPool(max_workers)
    executor = pool.get()

    # future -> mode tag ("self"/"pool") so we know which factory to use
    # when refilling. Initial fill: one task per worker, mode-bound.
    in_flight: dict[Any, str] = {}
    remaining = num_episodes

    def submit(mode: str) -> None:
        nonlocal remaining
        if remaining <= 0:
            return
        task = make_self_task() if mode == "self" else make_pool_task()
        fut = executor.submit(_worker_selfplay_batch, task)
        in_flight[fut] = mode
        remaining -= 1

    for _ in range(n_self_workers):
        submit("self")
    for _ in range(n_pool_workers):
        submit("pool")

    try:
        while in_flight:
            timeout_left = None
            if deadline is not None:
                timeout_left = deadline - time.monotonic()
                if timeout_left <= 0:
                    raise TimeoutError()
            done, _pending = wait(
                list(in_flight.keys()),
                timeout=timeout_left,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                # wait() returned with empty done set ⇒ timeout
                raise TimeoutError()
            for future in done:
                mode = in_flight.pop(future)
                try:
                    eps = future.result()
                    results.extend(eps)
                    if mode == "self":
                        n_self_done += len(eps)
                    else:
                        n_pool_done += len(eps)
                except BrokenProcessPool:
                    pool_broken = True
                    break
                except Exception as exc:
                    crashed += 1
                    logger.warning(
                        "selfplay worker crashed; skipping episode (%s: %s)",
                        type(exc).__name__, exc,
                    )
                # Refill: same-mode replacement so the worker stays bound
                # to its mode for the rest of the step.
                submit(mode)
            if pool_broken:
                break
    except TimeoutError:
        timed_out = True
    finally:
        if timed_out or pool_broken:
            for future in list(in_flight.keys()):
                future.cancel()
            in_flight.clear()
        if pool_broken:
            pool.mark_broken()
        if owned_pool:
            pool.close()

    dropped = num_episodes - len(results)
    if timed_out:
        logger.warning(
            "selfplay batch timed out after %.1fs; keeping %d completed episodes, "
            "dropping %d unfinished (of which %d crashed)",
            batch_timeout, len(results), dropped, crashed,
        )
    elif pool_broken:
        logger.warning(
            "selfplay pool became broken; kept %d completed episodes, dropped %d "
            "(persistent pool will be rebuilt on next call)",
            len(results), dropped,
        )
    elif crashed > 0:
        logger.warning(
            "selfplay batch had %d crashed worker(s); kept %d completed episodes",
            crashed, len(results),
        )

    stats = {
        "n_self": n_self_done,
        "n_pool": n_pool_done,
        "n_self_workers": n_self_workers,
        "n_pool_workers": n_pool_workers,
        "pool_size": pool_size,
        "pool_enabled": pool_enabled,
        "dropped": dropped,
    }
    return results, stats


def run_eval_vs_heuristic(
    game_id: str,
    model_path: str,
    num_games: int,
    base_seed: int,
    simulations: int,
    world_cap: int,
    constrained: bool,
    heuristic_temperature: float,
    max_workers: int,
    opponent_selection: str,
    *,
    max_game_plies: int,
    c_puct: float = 1.4,
    temperature: float = 0.0,
    tail_solve_enabled: bool = False,
    tail_solve_depth_limit: int = 10,
    tail_solve_node_budget: int = 200_000,
    tail_solve_auxiliary_weight: float = 0.0,
    pool: PersistentPool | None = None,
    belief_model_path: str = "",
    heuristic_selector: str = "",
    concurrent_cfg: dict | None = None,
    safe_mode: bool = False,
    top_k: int = 0,
    fpu_reduction: float | None = None,
    uct2_arrival_visits: bool = True,
    search: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import dinoboard_engine
    num_players = dinoboard_engine.game_metadata(game_id)["num_players"]
    team_2v2 = is_team_2v2_game(game_id) and num_players == 4
    num_sides = 2 if team_2v2 else num_players

    # Single-process batched path: run all games on `num_threads` OS threads
    # sharing ONE BatchedPolicyValueEvaluator (one ONNX session, batched leaf
    # inference). This avoids the ProcessPool path's fork-load of a full ONNX
    # stack per worker — the cause of the 30GB-box OOM at high worker counts —
    # and lets eval ride the same GPU batching as selfplay. The batched binding
    # now supports `constrained=true` (FilteredRulesWrapper for the model side)
    # and hot-swaps mcts_pv heuristic evaluators onto the shared pool too.
    if concurrent_cfg is not None:
        batched_tasks = [
            {"seed": base_seed + i, "model_is_player": i % num_players}
            for i in range(num_games)
        ]
        out = dinoboard_engine.run_concurrent_eval_vs_heuristic_batch(
            game_id=game_id,
            model_path=model_path,
            heuristic_selector=heuristic_selector,
            tasks=batched_tasks,
            simulations=simulations,
            world_cap=world_cap,
            c_puct=c_puct,
            temperature=temperature,
            heuristic_temperature=heuristic_temperature,
            max_game_plies=max_game_plies,
            tail_solve_enabled=tail_solve_enabled,
            tail_solve_depth_limit=tail_solve_depth_limit,
            tail_solve_node_budget=tail_solve_node_budget,
            tail_solve_auxiliary_weight=tail_solve_auxiliary_weight,
            opponent_selection=opponent_selection,
            belief_model_path=belief_model_path,
            num_threads=int(concurrent_cfg["num_threads"]),
            batch_size=int(concurrent_cfg["batch_size"]),
            batch_timeout_us=int(concurrent_cfg["batch_timeout_us"]),
            max_queue_size=int(concurrent_cfg["max_queue_size"]),
            intra_op_num_threads=int(concurrent_cfg["intra_op_num_threads"]),
            num_inference_threads=int(concurrent_cfg["num_inference_threads"]),
            providers=list(concurrent_cfg["providers"]),
            devices=list(concurrent_cfg["devices"]),
            constrained=constrained,
            safe_mode=safe_mode,
            top_k=top_k,
            leaf_batch_size=int(concurrent_cfg["leaf_batch_size"]),
            fpu_reduction=fpu_reduction,
            uct2_arrival_visits=uct2_arrival_visits,
            search=dict(search) if search else {},
        )
        # win_rate = mean candidate share over games, where each game's
        # candidate share = (z_candidate + 1) / N (see the selfplay log
        # block for the full rationale). For 2p winner-takes-all this
        # collapses to wins/(games) with draws contributing 0.5 each;
        # for liarsdice 3+ loser-pays a candidate that ducks every
        # challenge gets share 0.5 per game (non-loser bonus).
        # wins/losses/draws kept as descriptive integer columns: a "win"
        # is share > 1/N (above null baseline), "loss" is < 1/N, "draw"
        # is exactly = 1/N (true terminal draws + winner-takes-all draws).
        share_sum = 0.0
        wins = losses = draws = 0
        baseline = 1.0 / num_sides
        for idx, r in enumerate(out["results"]):
            cand_seat = idx % num_players
            z = r["terminal_z_values"]
            if not z:
                # Defensive: shouldn't happen for terminal results.
                draws += 1
                share_sum += baseline
                continue
            # share = (z+1)/N per the per-seat candidate share formula.
            # For 2p winner_takes z∈{-1,0,+1} → share∈{0,0.5,1}; baseline=0.5.
            # For 4p 2v2 zero-sum teams z∈{-1,0,+1} → num_sides=2, share∈{0,0.5,1}.
            # For Np loser_pays a winner gets z=+1/(N-1) → share>baseline → W;
            # the loser gets z=-1 → share=0 < baseline → L. The earlier
            # `max(0.0, z)` clamp silently mapped every loss (z=-1) to
            # share=0 → counted as a draw, hiding all real losses.
            share = (float(z[cand_seat]) + 1.0) / num_sides
            share_sum += share
            if share > baseline + 1e-6:
                wins += 1
            elif share < baseline - 1e-6:
                losses += 1
            else:
                draws += 1
        total = max(1, wins + losses + draws)
        win_rate = share_sum / total
        return {"wins": wins, "losses": losses, "draws": draws, "win_rate": win_rate}

    tasks = []
    for i in range(num_games):
        # Rotate the model's seat across all N players so each seat carries
        # the same number of games. `i % 2` would only test seats 0 and 1,
        # leaving 3p/4p seats 2/3 unmeasured.
        model_side = i % num_players
        tasks.append((
            game_id, base_seed + i, model_path, simulations, world_cap,
            c_puct, temperature,
            model_side, constrained, heuristic_temperature,
            opponent_selection,
            tail_solve_enabled, tail_solve_depth_limit, tail_solve_node_budget,
            tail_solve_auxiliary_weight,
            belief_model_path, heuristic_selector, safe_mode, top_k,
            max_game_plies, fpu_reduction, uct2_arrival_visits,
        ))

    wins = losses = draws = 0
    share_sum = 0.0
    baseline = 1.0 / num_sides
    owned_pool = pool is None
    if owned_pool:
        pool = PersistentPool(max_workers)
    try:
        executor = pool.get()
        futures = [executor.submit(_worker_eval_vs_heuristic, t) for t in tasks]
        pool_broken = False
        for idx, future in enumerate(futures):
            if pool_broken:
                future.cancel()
                continue
            try:
                r = future.result()
            except BrokenProcessPool:
                pool_broken = True
                pool.mark_broken()
                logger.warning(
                    "eval pool became broken; skipping remaining %d games",
                    len(futures) - idx,
                )
                continue
            except Exception as exc:
                logger.warning(
                    "eval worker crashed; skipping game (%s: %s)",
                    type(exc).__name__, exc,
                )
                continue
            # tasks tuple layout (see tasks.append above / _worker_eval_vs_heuristic
            # unpack): [5]=c_puct, [6]=temperature, [7]=model_side. Index 7 is the
            # seat the model occupies — using [5] (c_puct, a float) made `w ==
            # model_side` never match, scoring every non-draw as a loss.
            model_side = tasks[idx][7]
            z = r["terminal_z_values"]
            if not z:
                draws += 1
                share_sum += baseline
                continue
            # share = (z+1)/N — see the matching block above (~L1237) for
            # why the earlier `max(0.0, z)` form hid every loss as a draw.
            share = (float(z[model_side]) + 1.0) / num_sides
            share_sum += share
            if share > baseline + 1e-6:
                wins += 1
            elif share < baseline - 1e-6:
                losses += 1
            else:
                draws += 1
    finally:
        if owned_pool:
            pool.close()

    total = max(1, wins + losses + draws)
    win_rate = share_sum / total
    return {"wins": wins, "losses": losses, "draws": draws, "win_rate": win_rate}


def run_eval_batch(
    game_id: str,
    candidate_path: str,
    opponent_path: str,
    num_games: int,
    base_seed: int,
    sims_candidate: int,
    sims_opponent: int,
    world_cap_candidate: int,
    world_cap_opponent: int,
    max_workers: int,
    max_plies: int,
    c_puct: float,
    temperature: float,
    opponent_selection: str,
    tail_solve_enabled: bool,
    tail_solve_depth_limit: int,
    tail_solve_node_budget: int,
    tail_solve_auxiliary_weight: float,
    *,
    pool: PersistentPool | None = None,
    belief_model_path: str = "",
    belief_model_path_opponent: str = "",
    encoder_variant: str = "",
    encoder_variant_opponent: str = "",
    encoder_variant_candidate: str = "",
    concurrent_cfg: dict | None = None,
    safe_mode: bool = False,
    top_k: int = 0,
    fpu_reduction: float | None = None,
    uct2_arrival_visits: bool = True,
    search: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import dinoboard_engine
    meta = dinoboard_engine.game_metadata(game_id)
    num_players = meta["num_players"]
    team_2v2 = is_team_2v2_game(game_id) and num_players == 4
    num_sides = 2 if team_2v2 else num_players

    # Effective opponent belief: fall back to candidate's belief when not
    # specified, so callers that don't care about per-seat belief just pass
    # one path (the old behavior).
    eff_belief_opponent = belief_model_path_opponent or belief_model_path
    eff_variant_candidate = (
        encoder_variant_candidate
        or infer_compatible_encoder_variant(game_id, candidate_path)
    )
    eff_variant_opponent = (
        encoder_variant_opponent
        or encoder_variant
        or infer_compatible_encoder_variant(game_id, opponent_path)
    )

    # Per-seat AI config: candidate vs opponent share every MCTS knob except
    # model_path / simulations / world_cap. tail_solve_enabled is identical
    # on both sides — A/B comparisons of tail_solve live in stand-alone tools
    # (scripts/eval_tail_solve.py), not in this eval batch.
    def _make_seat_config(
        model_path: str, sims: int, wcap: int,
        belief_model_path: str = "",
        seat_encoder_variant: str = "",
    ) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "model_path": model_path,
            "simulations": sims,
            "world_cap": wcap,
            "c_puct": c_puct,
            "fpu_reduction": fpu_reduction,
            "uct2_arrival_visits": uct2_arrival_visits,
            "temperature": temperature,
            "opponent_selection": opponent_selection,
            "tail_solve_enabled": tail_solve_enabled,
            "tail_solve_depth_limit": tail_solve_depth_limit,
            "tail_solve_node_budget": tail_solve_node_budget,
            "tail_solve_auxiliary_weight": tail_solve_auxiliary_weight,
            "top_k": top_k,
            "safe_mode": safe_mode,
        }
        if belief_model_path:
            cfg["belief_model_path"] = belief_model_path
        if seat_encoder_variant:
            cfg["encoder_variant"] = seat_encoder_variant
        if search:
            cfg.update(search)
        return cfg

    def _build_match_seat_configs(game_idx: int) -> tuple[list[dict[str, Any]], int]:
        cand_cfg = _make_seat_config(
            candidate_path, sims_candidate, world_cap_candidate,
            belief_model_path=belief_model_path,
            seat_encoder_variant=eff_variant_candidate,
        )
        opp_cfg = _make_seat_config(
            opponent_path, sims_opponent, world_cap_opponent,
            belief_model_path=eff_belief_opponent,
            seat_encoder_variant=eff_variant_opponent,
        )
        if team_2v2:
            team = game_idx % 2
            seat_configs = [
                dict(cand_cfg if (s % 2 == team) else opp_cfg)
                for s in range(num_players)
            ]
            return seat_configs, team
        seat = game_idx % num_players
        seat_configs = [dict(opp_cfg) for _ in range(num_players)]
        seat_configs[seat] = cand_cfg
        return seat_configs, seat

    # Single-process batched path (see run_eval_vs_heuristic for rationale):
    # all matches share one BatchedPolicyValueEvaluator pool across num_threads
    # OS threads — each distinct model is loaded ONCE, not once-per-worker.
    # This is the direct fix for the arena OOM: the ProcessPool path fork-loads
    # candidate + opponent + belief in every worker, and at 100 workers that
    # blew past a 30GB box.
    if concurrent_cfg is not None:
        batched_tasks = []
        candidate_seats = []
        for i in range(num_games):
            seat_configs, seat = _build_match_seat_configs(i)
            for sc in seat_configs:
                sc["leaf_batch_size"] = int(concurrent_cfg["leaf_batch_size"])
            # Per-task belief_model_path: use the candidate's belief for the
            # match. C++ `run_concurrent_arena_batch` uses one belief evaluator
            # per task (shared across all seats in that match).
            batched_tasks.append({
                "seed": base_seed + i,
                "seat_configs": seat_configs,
                "belief_model_path": belief_model_path,
            })
            candidate_seats.append(seat)
        out = dinoboard_engine.run_concurrent_arena_batch(
            game_id=game_id,
            tasks=batched_tasks,
            num_threads=int(concurrent_cfg["num_threads"]),
            max_game_plies=max_plies,
            batch_size=int(concurrent_cfg["batch_size"]),
            batch_timeout_us=int(concurrent_cfg["batch_timeout_us"]),
            max_queue_size=int(concurrent_cfg["max_queue_size"]),
            intra_op_num_threads=int(concurrent_cfg["intra_op_num_threads"]),
            num_inference_threads=int(concurrent_cfg["num_inference_threads"]),
            providers=list(concurrent_cfg["providers"]),
            devices=list(concurrent_cfg["devices"]),
            safe_mode=safe_mode,
        )
        share_sum = 0.0
        wins = losses = draws = 0
        baseline = 1.0 / num_sides
        for idx, r in enumerate(out["results"]):
            z = r["terminal_z_values"]
            if not z:
                draws += 1
                share_sum += baseline
                continue
            # share = (z+1)/N — see L1237 block for why the prior
            # `max(0.0, z)` clamp counted every loss as a draw.
            share = (float(z[candidate_seats[idx]]) + 1.0) / num_sides
            share_sum += share
            if share > baseline + 1e-6:
                wins += 1
            elif share < baseline - 1e-6:
                losses += 1
            else:
                draws += 1
        total = max(1, wins + losses + draws)
        win_rate = share_sum / total
        return {"wins": wins, "losses": losses, "draws": draws, "win_rate": win_rate}

    tasks = []
    candidate_seats = []
    for i in range(num_games):
        seat_configs, seat = _build_match_seat_configs(i)
        tasks.append((game_id, base_seed + i, max_plies, seat_configs, belief_model_path, safe_mode))
        candidate_seats.append(seat)

    wins = losses = draws = 0
    share_sum = 0.0
    baseline = 1.0 / num_sides
    owned_pool = pool is None
    if owned_pool:
        pool = PersistentPool(max_workers)
    try:
        executor = pool.get()
        futures = [executor.submit(_worker_arena, t) for t in tasks]
        pool_broken = False
        for idx, future in enumerate(futures):
            if pool_broken:
                future.cancel()
                continue
            try:
                r = future.result()
            except BrokenProcessPool:
                pool_broken = True
                pool.mark_broken()
                logger.warning(
                    "arena pool became broken; skipping remaining %d games",
                    len(futures) - idx,
                )
                continue
            except Exception as exc:
                logger.warning(
                    "arena worker crashed; skipping game (%s: %s)",
                    type(exc).__name__, exc,
                )
                continue
            z = r["terminal_z_values"]
            if not z:
                draws += 1
                share_sum += baseline
                continue
            # share = (z+1)/N — see L1237 block for why the prior
            # `max(0.0, z)` clamp counted every loss as a draw.
            share = (float(z[candidate_seats[idx]]) + 1.0) / num_sides
            share_sum += share
            if share > baseline + 1e-6:
                wins += 1
            elif share < baseline - 1e-6:
                losses += 1
            else:
                draws += 1
    finally:
        if owned_pool:
            pool.close()

    total = max(1, wins + losses + draws)
    win_rate = share_sum / total
    return {"wins": wins, "losses": losses, "draws": draws, "win_rate": win_rate}


def eval_benchmark_setup(game_id: str, eval_profile: MctsProfile, heuristic_name: str | None,
                         heuristic_temperature: float, leaf_batch_size: int) -> dict[str, Any]:
    """What each side of `eval vs heuristic` searches with. The candidate uses
    the eval MCTS profile (as do both sides of a model-vs-model eval); the opponent is the
    named heuristic as the engine instantiates it (None = no heuristic
    benchmark). The two need not match (simulation budget, tail solver, FPU),
    so the win rate is only comparable between runs with the same pair of
    settings."""
    import dinoboard_engine
    candidate = {
        "simulations": eval_profile.simulations,
        "world_cap": eval_profile.world_cap,
        "c_puct": eval_profile.c_puct,
        "fpu_reduction": eval_profile.fpu_reduction,
        "uct2_arrival_visits": eval_profile.uct2_arrival_visits,
        "temperature": eval_profile.temperature,
        "opponent_selection": eval_profile.opponent_selection,
        "tail_solve_enabled": eval_profile.tail_solve_enabled,
        "tail_solve_depth_limit": eval_profile.tail_solve_depth_limit,
        "tail_solve_node_budget": eval_profile.tail_solve_node_budget,
        "tail_solve_auxiliary_weight": eval_profile.tail_solve_auxiliary_weight,
        "top_k": eval_profile.top_k,
        "leaf_batch_size": leaf_batch_size,
    }
    if eval_profile.search:
        candidate["search"] = dict(eval_profile.search)
    opponent = None
    if heuristic_name is not None:
        opponent = dict(dinoboard_engine.heuristic_settings(game_id, heuristic_name))
        opponent["temperature"] = heuristic_temperature
    return {"candidate": candidate, "heuristic_opponent": opponent}


def executed_simulations(episodes: list[dict[str, Any]]) -> int:
    """MCTS simulations the selfplay search actually ran for these episodes:
    the engine's per-ply counts (full or playout-cap fast budget; 0 for forced
    and tail-solved plies). Heuristic-guided plies count 0 here; see
    heuristic_simulations."""
    return sum(s["simulations"] for ep in episodes for s in ep["samples"])


def heuristic_simulations(episodes: list[dict[str, Any]]) -> int:
    """Simulations run inside the guiding heuristic on heuristic-guided plies
    (an mcts_pv heuristic searches with its own network and budget; rule
    heuristics report 0)."""
    return sum(s["heuristic_simulations"] for ep in episodes for s in ep["samples"])


def outcome_label(terminal_value: float) -> str:
    """'win' / 'loss' / 'draw' of one seat from its own terminal value.
    Terminal values are zero-sum with 0 = all tied, so the sign is the seat's
    result whatever the number of players: sharing first place among 3-4
    players is a win (+1/nw), finishing behind tied leaders a loss (-1/nl).
    Same rule as the eval tallies in this module, which compare the
    share (z + 1) / N with the 1 / N baseline."""
    if terminal_value > 1e-6:
        return "win"
    if terminal_value < -1e-6:
        return "loss"
    return "draw"


def rotate_z_values(z_values: list[float], player: int, num_players: int = 0) -> list[float]:
    if not z_values:
        raise ValueError("z_values is empty — C++ must always populate z_values for every sample")
    n = len(z_values)
    return [z_values[(player + i) % n] for i in range(n)]


def format_match_result(r: dict) -> str:
    """`win_rate` is (W + D/2) / games. `share` is r["win_rate"], the mean
    candidate share that guidance thresholds compare against; it
    differs from win_rate when terminal values are not +-1 (score margins,
    loser-pays)."""
    games = max(1, r["wins"] + r["losses"] + r["draws"])
    win_rate = (r["wins"] + 0.5 * r["draws"]) / games
    return (f"win_rate={win_rate:.1%} (W={r['wins']}, L={r['losses']}, D={r['draws']}, "
            f"share={r['win_rate']:.1%})")
