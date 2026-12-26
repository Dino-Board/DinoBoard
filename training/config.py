"""Centralized training configuration parsing, validation, and schedules."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

VALID_ALGORITHMS: tuple[str, ...] = ("alphazero", "ppo", "klent")


def parse_algorithm(train_cfg: dict) -> str:
    """Validate and return `training.algorithm` (defaults to 'alphazero')."""
    algorithm = train_cfg.get("algorithm", "alphazero")
    if algorithm not in VALID_ALGORITHMS:
        valid = ", ".join(repr(a) for a in VALID_ALGORITHMS)
        raise ValueError(f"training.algorithm must be one of ({valid}), got {algorithm!r}")
    return str(algorithm)


_OPENING_EXPLORATION_KEYS = {"episode_ratio", "min_plies", "max_plies", "temperature", "uniform_mix"}
_MIDGAME_START_KEYS = {
    "episode_ratio", "min_plies", "max_plies", "temperature",
    "fork_min_choices", "fork_max_choices",
}


def parse_opening_exploration(train_cfg: dict, game_max_plies: int) -> dict | None:
    """Validate `training.opening_exploration` (random starting positions).

    Absent block = disabled (None). With probability `episode_ratio` a selfplay
    episode opens with uniform{min_plies..max_plies} plies sampled from the raw
    policy (`temperature`, mixed with `uniform_mix` of uniform-random) instead
    of searched; those plies are never training samples. See
    runtime::OpeningExploration in engine/runtime/selfplay_runner.h.
    `episode_ratio: 0` keeps the block but switches it off (for
    --config-override, which can change keys but not delete them).
    """
    block = train_cfg.get("opening_exploration")
    if block is None:
        return None
    if not isinstance(block, dict) or set(block) != _OPENING_EXPLORATION_KEYS:
        raise ValueError(
            f"training.opening_exploration must be an object with exactly "
            f"{sorted(_OPENING_EXPLORATION_KEYS)}, got {block!r}")
    for key in ("min_plies", "max_plies"):
        if isinstance(block[key], bool) or not isinstance(block[key], int):
            raise ValueError(
                f"training.opening_exploration.{key} must be an integer, got {block[key]!r}")
    ratio = float(block["episode_ratio"])
    min_plies, max_plies = block["min_plies"], block["max_plies"]
    temperature = float(block["temperature"])
    uniform_mix = float(block["uniform_mix"])
    if not (math.isfinite(ratio) and 0.0 <= ratio <= 1.0):
        raise ValueError(f"training.opening_exploration.episode_ratio must be in [0, 1], got {ratio}")
    if not 1 <= min_plies <= max_plies:
        raise ValueError(
            f"training.opening_exploration needs 1 <= min_plies <= max_plies, "
            f"got {min_plies}, {max_plies}")
    if max_plies >= game_max_plies:
        raise ValueError(
            f"training.opening_exploration.max_plies ({max_plies}) must be below the "
            f"game's max_game_plies ({game_max_plies}): the prefix would be the whole game")
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"training.opening_exploration.temperature must be > 0, got {temperature}")
    if not (math.isfinite(uniform_mix) and 0.0 <= uniform_mix <= 1.0):
        raise ValueError(f"training.opening_exploration.uniform_mix must be in [0, 1], got {uniform_mix}")
    return {"episode_ratio": ratio, "min_plies": min_plies, "max_plies": max_plies,
            "temperature": temperature, "uniform_mix": uniform_mix}


def parse_midgame_start(train_cfg: dict, game_max_plies: int) -> dict | None:
    """Validate `training.midgame_start` (midgame fast-forward + KataGo fork).

    Absent block = disabled (None). With probability `episode_ratio` (drawn
    mutually exclusively against `opening_exploration`), a selfplay episode
    fast-forwards `uniform{min_plies..max_plies}` unsearched plies from the raw
    policy at `temperature` (typically 0.65-0.8), optionally taking a tournament
    fork move (`fork_min_choices..fork_max_choices`) on the final prefix ply,
    and then runs normal MCTS selfplay from that midgame position. Prefix plies
    are dropped from training. `episode_ratio: 0` disables the block.
    """
    block = train_cfg.get("midgame_start")
    if block is None:
        return None
    if not isinstance(block, dict) or set(block) != _MIDGAME_START_KEYS:
        raise ValueError(
            f"training.midgame_start must be an object with exactly "
            f"{sorted(_MIDGAME_START_KEYS)}, got {block!r}")
    for key in ("min_plies", "max_plies", "fork_min_choices", "fork_max_choices"):
        if isinstance(block[key], bool) or not isinstance(block[key], int):
            raise ValueError(
                f"training.midgame_start.{key} must be an integer, got {block[key]!r}")
    ratio = float(block["episode_ratio"])
    min_plies, max_plies = block["min_plies"], block["max_plies"]
    temperature = float(block["temperature"])
    fork_min, fork_max = block["fork_min_choices"], block["fork_max_choices"]
    if not (math.isfinite(ratio) and 0.0 <= ratio <= 1.0):
        raise ValueError(f"training.midgame_start.episode_ratio must be in [0, 1], got {ratio}")
    if not 1 <= min_plies <= max_plies:
        raise ValueError(
            f"training.midgame_start needs 1 <= min_plies <= max_plies, "
            f"got {min_plies}, {max_plies}")
    if max_plies >= game_max_plies:
        raise ValueError(
            f"training.midgame_start.max_plies ({max_plies}) must be below the "
            f"game's max_game_plies ({game_max_plies}): the prefix would be the whole game")
    if not (math.isfinite(temperature) and temperature > 0):
        raise ValueError(f"training.midgame_start.temperature must be > 0, got {temperature}")
    fork_off = (fork_min == 0 and fork_max == 0)
    fork_on = (1 <= fork_min <= fork_max)
    if not (fork_off or fork_on):
        raise ValueError(
            f"training.midgame_start fork_min_choices / fork_max_choices must both "
            f"be 0 or satisfy 1 <= fork_min_choices <= fork_max_choices, "
            f"got {fork_min}, {fork_max}")
    return {
        "episode_ratio": ratio,
        "min_plies": min_plies,
        "max_plies": max_plies,
        "temperature": temperature,
        "fork_min_choices": fork_min,
        "fork_max_choices": fork_max,
    }


from .search_schema import (
    selfplay_search_allowed_keys,
    validate_search_dict,
)

_SELFPLAY_SEARCH_KEYS = selfplay_search_allowed_keys()


def parse_selfplay_search(train_cfg: dict) -> dict:
    """training.selfplay_search: the search selfplay runs, forwarded to the
    engine as the `search` dict. Absent = PUCT. Schema is shared with
    `training/mcts_profile.py` via `training/search_schema.py`."""
    block = train_cfg.get("selfplay_search")
    if block is None:
        return {}
    out = validate_search_dict(
        block,
        where="training.selfplay_search",
        require_algorithm=True,
        for_selfplay=True,
    )
    sc_block = train_cfg.get("selfplay_concurrency")
    if not (sc_block and sc_block.get("enabled")):
        raise ValueError("training.selfplay_search requires training.selfplay_concurrency.enabled=true")
    return out


def selfplay_exploration_args(cfg: dict) -> dict:
    """The `exploration` argument of the selfplay bindings, from a selfplay cfg
    (the resolved selfplay MctsProfile as a dict, plus optional
    `opening_exploration` / `midgame_start` blocks)."""
    out = {
        "dirichlet_total_alpha": cfg["dirichlet_total_alpha"],
        "dirichlet_shaped": cfg["dirichlet_shaped"],
        "root_policy_temperature_initial": cfg["root_policy_temperature_initial"],
        "root_policy_temperature_final": cfg["root_policy_temperature_final"],
        "root_policy_temperature_halflife_plies": cfg["root_policy_temperature_halflife_plies"],
    }
    if "opening_exploration" in cfg:
        out["opening_exploration"] = cfg["opening_exploration"]
    if "midgame_start" in cfg:
        out["midgame_start"] = cfg["midgame_start"]
    return out


def parse_compact_replay(train_cfg: dict) -> np.dtype | None:
    """training.compact_replay = {"features_dtype": "float16" | "float32"}:
    replay rows hold ndarray features in that dtype, a uint8 legal mask and
    sparse policies instead of Python float lists. Absent = list rows."""
    block = train_cfg.get("compact_replay")
    if block is None:
        return None
    if not isinstance(block, dict) or set(block) != {"features_dtype"}:
        raise ValueError(f"training.compact_replay must be an object with exactly 'features_dtype', got {block!r}")
    if block["features_dtype"] not in ("float16", "float32"):
        raise ValueError(
            f"training.compact_replay.features_dtype must be 'float16' or 'float32', got {block['features_dtype']!r}")
    sc_block = train_cfg.get("selfplay_concurrency")
    if not (sc_block and sc_block.get("enabled")):
        raise ValueError("training.compact_replay requires training.selfplay_concurrency.enabled=true")
    return np.dtype(block["features_dtype"])


def compute_schedule_ratio(
    step: int,
    decay_end_step: int,
    initial_ratio: float,
    hold_steps: int = 0,
) -> float:
    """Three-segment schedule: hold → linear decay → zero.

    - step <= hold_steps                       → initial_ratio
    - step >= decay_end_step                   → 0.0
    - hold_steps < step < decay_end_step       → linear interpolation

    decay_end_step <= 0 disables the schedule (always 0). Configuration
    error if 0 < decay_end_step <= hold_steps — caller must validate.
    """
    if decay_end_step <= 0:
        return 0.0
    if decay_end_step <= hold_steps:
        raise ValueError(
            f"compute_schedule_ratio: decay_end_step ({decay_end_step}) must be "
            f"> hold_steps ({hold_steps})"
        )
    if step <= hold_steps:
        return initial_ratio
    if step >= decay_end_step:
        return 0.0
    span = decay_end_step - hold_steps
    return initial_ratio * (decay_end_step - step) / span


def adaptive_guidance_ratio(
    step: int, trigger_step: int | None, initial_ratio: float, decay_steps: int,
) -> float:
    """heuristic_guidance.until_win_rate: initial_ratio until the eval trigger
    fires at trigger_step, then linear decay to 0 over decay_steps."""
    if trigger_step is None:
        return initial_ratio
    return compute_schedule_ratio(
        step, trigger_step + decay_steps, initial_ratio, hold_steps=trigger_step)


def _parse_optional_positive_float(train_cfg: dict, key: str) -> float | None:
    raw = train_cfg.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"training.{key} must be a positive number, got {raw!r}")
    val = float(raw)
    if not (math.isfinite(val) and val > 0.0):
        raise ValueError(f"training.{key} must be finite and > 0, got {raw!r}")
    return val


def parse_replay_schedule(
    train_cfg: dict,
    *,
    require_pv: bool = True,
    require_belief: bool = False,
) -> tuple[float | None, float | None, int | None]:
    """Parse replay-buffer batch scheduling from `training`.

    Supports either static `train_batches_per_step` (int >= 1) or dynamic
    `target_replay_ratio` (sample draws per newly recorded replay sample,
    automatically adapting to `playout_cap.full_search_prob`, opponent-pool
    `latest_seat` filtering, exploration prefixes, and shifting game length).
    `belief_target_replay_ratio` optionally overrides `target_replay_ratio` for
    the belief buffer (which records all plies even under `playout_cap`).
    """
    pv_ratio = _parse_optional_positive_float(train_cfg, "target_replay_ratio")
    belief_ratio = _parse_optional_positive_float(train_cfg, "belief_target_replay_ratio")
    if belief_ratio is None:
        belief_ratio = pv_ratio

    raw_static = train_cfg.get("train_batches_per_step")
    static_batches: int | None = None
    if raw_static is not None:
        if isinstance(raw_static, bool) or not isinstance(raw_static, int) or raw_static < 1:
            raise ValueError(
                f"training.train_batches_per_step must be int >= 1, got {raw_static!r}"
            )
        static_batches = int(raw_static)

    if require_pv and pv_ratio is None and static_batches is None:
        raise KeyError(
            "training must specify either 'target_replay_ratio' (> 0) or "
            "'train_batches_per_step' (int >= 1)"
        )
    if require_belief and belief_ratio is None and static_batches is None:
        raise KeyError(
            "belief training requires 'training.target_replay_ratio', "
            "'training.belief_target_replay_ratio', or 'training.train_batches_per_step'"
        )
    return pv_ratio, belief_ratio, static_batches


def schedule_replay_batches(
    new_samples: int,
    buffer_len: int,
    batch_size: int,
    target_replay_ratio: float | None,
    static_batches: int | None,
    debt: float = 0.0,
) -> tuple[int, float]:
    """Compute `(batches_this_step, next_debt)` for a replay buffer update.

    When `target_replay_ratio` is set, uses nearest-integer error-diffusion
    quantization against `eff_batch = min(batch_size, buffer_len)` so long-run
    cumulative sample draws match `sum(new_samples) * target_replay_ratio`
    within +/- 0.5 batch regardless of `playout_cap` or game-length drift.
    """
    if target_replay_ratio is None:
        if static_batches is None:
            raise ValueError("schedule_replay_batches requires target_replay_ratio or static_batches")
        return int(static_batches), 0.0
    next_debt = float(debt) + max(0, int(new_samples)) * float(target_replay_ratio)
    if buffer_len <= 0 or batch_size <= 0:
        return 0, next_debt
    eff_batch = min(int(batch_size), int(buffer_len))
    batches = max(0, int(math.floor(next_debt / eff_batch + 0.5)))
    next_debt -= batches * eff_batch
    return batches, next_debt


_KLENT_Q_WARMSTART_KEYS = {"enabled", "loss_weight", "zero_init_q"}


def parse_klent_q_warmstart(train_cfg: dict) -> dict[str, Any] | None:
    """Parse optional `training.klent_q_warmstart` for Stage-0 AlphaZero warmstarts.

    Trains a `KlentQHead` (and its EMA shadow when `training.ema` is enabled)
    on full-root-action MCTS Completed-Q targets during `algorithm='alphazero'`
    so a subsequent `--resume` / `--init-from` transition into `algorithm='klent'`
    starts with calibrated counterfactual Q(s, a) across both visited and
    unvisited actions instead of a zero-initialized Q-head wipeout shock.

    Accepted forms:
      - absent / None / False -> None (disabled)
      - True -> {"loss_weight": 1.0, "zero_init_q": True}
      - {"loss_weight": float > 0, "zero_init_q": bool (default True), "enabled": bool (default True)}
    """
    raw = train_cfg.get("klent_q_warmstart")
    if raw is None or raw is False:
        return None
    algorithm = parse_algorithm(train_cfg)
    if isinstance(raw, bool):
        if algorithm != "alphazero":
            raise ValueError(
                f"training.klent_q_warmstart only applies to training.algorithm='alphazero' "
                f"(got {algorithm!r}); KLENT trains klent_q_head natively via training.klent"
            )
        return {"loss_weight": 1.0, "zero_init_q": True}
    if not isinstance(raw, dict):
        raise ValueError(
            f"training.klent_q_warmstart must be a bool or object, got {raw!r}"
        )
    extra = set(raw) - _KLENT_Q_WARMSTART_KEYS
    if extra:
        raise ValueError(
            f"training.klent_q_warmstart has unknown keys {sorted(extra)}; "
            f"allowed={sorted(_KLENT_Q_WARMSTART_KEYS)}"
        )
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(
            f"training.klent_q_warmstart.enabled must be a bool, got {enabled!r}"
        )
    if not enabled:
        return None
    if algorithm != "alphazero":
        raise ValueError(
            f"training.klent_q_warmstart only applies to training.algorithm='alphazero' "
            f"(got {algorithm!r}); KLENT trains klent_q_head natively via training.klent"
        )
    lw_raw = raw.get("loss_weight", 1.0)
    if isinstance(lw_raw, bool) or not isinstance(lw_raw, (int, float)):
        raise ValueError(
            f"training.klent_q_warmstart.loss_weight must be a positive number, got {lw_raw!r}"
        )
    loss_weight = float(lw_raw)
    if not (math.isfinite(loss_weight) and loss_weight > 0.0):
        raise ValueError(
            f"training.klent_q_warmstart.loss_weight must be finite > 0, got {loss_weight}"
        )
    zero_init_q = raw.get("zero_init_q", True)
    if not isinstance(zero_init_q, bool):
        raise ValueError(
            f"training.klent_q_warmstart.zero_init_q must be a bool, got {zero_init_q!r}"
        )
    return {"loss_weight": loss_weight, "zero_init_q": zero_init_q}
