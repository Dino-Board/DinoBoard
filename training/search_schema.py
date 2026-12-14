"""Single source of truth for search algorithm parameter schemas in Python.

Shared by `training/config.py` (selfplay_search) and `training/mcts_profile.py`
(profile.search for eval / arena / web / inference). New specialized search
algorithms only need to be registered here on the Python side (and as an
`ISearchAlgorithm` on the C++ side) — runners and pybind forward their params
opaquely without knowing any algorithm-specific field.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

ParamKind = Literal["int", "float", "bool", "str"]


@dataclass(frozen=True)
class SearchParamSpec:
    kind: ParamKind
    required_in_selfplay: bool = False
    min_value: float | None = None
    strict_min: bool = False


@dataclass(frozen=True)
class SearchAlgorithmSchema:
    name: str
    supports_selfplay: bool
    params: dict[str, SearchParamSpec] = field(default_factory=dict)


_SEARCH_SCHEMAS: dict[str, SearchAlgorithmSchema] = {}

# Extra keys allowed in `training.selfplay_search` that belong to the selfplay
# runner rather than a specific search algorithm.
#
# WARNING — DO NOT add `value_target_td_lambda` or any bootstrapped V_search
# value target here! Every episodic board game in DinoBoard (60-150+ plies)
# MUST train its value head on pure terminal outcomes `z`. TD(lambda) < 1
# starves opening/midgame plies of terminal signal and causes severe bootstrap
# value collapse (see docs/TRAINING_ALGORITHMS.md).
SELFPLAY_RUNNER_SEARCH_KEYS: frozenset[str] = frozenset()


def register_search_schema(schema: SearchAlgorithmSchema, *, overwrite: bool = False) -> None:
    if schema.name in _SEARCH_SCHEMAS and not overwrite:
        raise ValueError(f"search schema {schema.name!r} is already registered")
    _SEARCH_SCHEMAS[schema.name] = schema


def unregister_search_schema(name: str) -> None:
    _SEARCH_SCHEMAS.pop(name, None)


def get_search_schema(name: str) -> SearchAlgorithmSchema | None:
    return _SEARCH_SCHEMAS.get(name)


def registered_search_algorithms() -> tuple[str, ...]:
    return tuple(sorted(_SEARCH_SCHEMAS))


def all_search_param_specs() -> dict[str, SearchParamSpec]:
    out: dict[str, SearchParamSpec] = {}
    for schema in _SEARCH_SCHEMAS.values():
        out.update(schema.params)
    return out


def selfplay_search_allowed_keys() -> set[str]:
    keys: set[str] = {"algorithm", "params_json"} | set(SELFPLAY_RUNNER_SEARCH_KEYS)
    for schema in _SEARCH_SCHEMAS.values():
        if schema.supports_selfplay:
            keys.update(schema.params.keys())
    return keys


def profile_search_allowed_keys() -> set[str]:
    keys: set[str] = {"algorithm", "params_json"}
    for schema in _SEARCH_SCHEMAS.values():
        keys.update(schema.params.keys())
    return keys


def _is_finite_number(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _validate_param_value(key: str, value: Any, spec: SearchParamSpec, where: str) -> Any:
    if spec.kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{where}: {key} must be bool, got {value!r}.")
        return value
    if spec.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}: {key} must be int, got {value!r}.")
        if spec.min_value is not None:
            ok = (value > spec.min_value) if spec.strict_min else (value >= spec.min_value)
            if not ok:
                op = ">" if spec.strict_min else ">="
                raise ValueError(f"{where}: {key} must be {op} {spec.min_value:g}, got {value!r}.")
        return int(value)
    if spec.kind == "float":
        if not _is_finite_number(value):
            raise ValueError(f"{where}: {key} must be a finite number, got {value!r}.")
        fv = float(value)
        if spec.min_value is not None:
            ok = (fv > spec.min_value) if spec.strict_min else (fv >= spec.min_value)
            if not ok:
                op = ">" if spec.strict_min else ">="
                raise ValueError(f"{where}: {key} must be {op} {spec.min_value:g}, got {value!r}.")
        return fv
    if spec.kind == "str":
        if not isinstance(value, str):
            raise ValueError(f"{where}: {key} must be str, got {value!r}.")
        return value
    raise ValueError(f"{where}: unsupported param kind {spec.kind!r} for {key}")


def validate_search_dict(
    search: Any,
    *,
    where: str,
    require_algorithm: bool = False,
    for_selfplay: bool = False,
) -> dict[str, Any]:
    """Validate and normalize a search dict (used by both config.py and mcts_profile.py)."""
    if search is None:
        return {}
    if not isinstance(search, dict):
        raise ValueError(f"{where}: must be a JSON object, got {type(search).__name__}.")
    if not search:
        if require_algorithm:
            raise ValueError(f"{where}: missing required 'algorithm' field.")
        return {}

    allowed_top = selfplay_search_allowed_keys() if for_selfplay else profile_search_allowed_keys()
    extra_top = set(search.keys()) - allowed_top
    if extra_top:
        raise ValueError(
            f"{where}: unknown key(s) {sorted(extra_top)}. Allowed: {sorted(allowed_top)}."
        )

    out: dict[str, Any] = {}
    algo_name: str | None = None
    if "algorithm" in search:
        raw_algo = search["algorithm"]
        valid_algos = sorted(
            name for name, sc in _SEARCH_SCHEMAS.items() if (sc.supports_selfplay or not for_selfplay)
        )
        if not isinstance(raw_algo, str) or raw_algo not in valid_algos:
            raise ValueError(
                f"{where}: search.algorithm must be one of {valid_algos}, got {raw_algo!r}."
            )
        algo_name = raw_algo
        out["algorithm"] = algo_name
    elif require_algorithm:
        raise ValueError(f"{where}: missing required 'algorithm' field.")

    if "params_json" in search:
        pj = search["params_json"]
        if not isinstance(pj, str):
            raise ValueError(f"{where}: params_json must be a JSON object string, got {pj!r}.")
        if pj.strip():
            try:
                parsed = json.loads(pj)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid params_json: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"{where}: params_json must decode to a JSON object.")
        out["params_json"] = pj

    if "value_target_td_lambda" in search:
        raise ValueError(
            f"{where}: value_target_td_lambda has been removed — episodic board "
            "games in DinoBoard must always train on pure terminal outcomes z "
            "(TD(lambda) causes bootstrap value collapse)."
        )

    if algo_name is not None:
        schema = _SEARCH_SCHEMAS[algo_name]
        param_keys = set(search.keys()) - {"algorithm", "params_json"} - SELFPLAY_RUNNER_SEARCH_KEYS
        bad = param_keys - set(schema.params.keys())
        if bad:
            raise ValueError(
                f"{where}: unexpected keys {sorted(bad)} for algorithm {algo_name!r}."
            )
        if for_selfplay and "params_json" not in search:
            missing = sorted(
                k for k, sp in schema.params.items()
                if sp.required_in_selfplay and k not in search
            )
            if missing:
                raise ValueError(
                    f"{where}: algorithm {algo_name!r} needs {missing}."
                )
        for k in param_keys:
            out[k] = _validate_param_value(k, search[k], schema.params[k], where)
    else:
        all_specs = all_search_param_specs()
        for k, v in search.items():
            if k in ("algorithm", "params_json") or k in SELFPLAY_RUNNER_SEARCH_KEYS:
                continue
            out[k] = _validate_param_value(k, v, all_specs[k], where)

    return out


# --- Built-in search algorithm schemas ---
register_search_schema(SearchAlgorithmSchema(
    name="puct",
    supports_selfplay=True,
    params={},
))

register_search_schema(SearchAlgorithmSchema(
    name="gumbel",
    supports_selfplay=True,
    params={
        "gumbel_num_considered": SearchParamSpec("int", required_in_selfplay=True, min_value=1),
        "gumbel_c_visit": SearchParamSpec("float", required_in_selfplay=True, min_value=0.0),
        "gumbel_c_scale": SearchParamSpec("float", required_in_selfplay=True, min_value=0.0, strict_min=True),
        "gumbel_rescale_values": SearchParamSpec("bool", required_in_selfplay=False),
        "gumbel_noise": SearchParamSpec("bool", required_in_selfplay=False),
        "gumbel_batch_slices": SearchParamSpec("bool", required_in_selfplay=False),
    },
))

register_search_schema(SearchAlgorithmSchema(
    name="rollout",
    supports_selfplay=False,
    params={
        "rollout_depth": SearchParamSpec("int", min_value=0),
        "rollout_rollouts_per_action": SearchParamSpec("int", min_value=1),
        "rollout_max_candidates": SearchParamSpec("int", min_value=0),
        "rollout_mmd_eta": SearchParamSpec("float", min_value=0.0),
        "rollout_mmd_alpha": SearchParamSpec("float", min_value=0.0),
        "rollout_policy_temperature": SearchParamSpec("float", min_value=0.0, strict_min=True),
        "rollout_sample_action": SearchParamSpec("bool"),
    },
))

register_search_schema(SearchAlgorithmSchema(
    name="exact_bag",
    supports_selfplay=True,
    params={
        "exact_bag_tile_k": SearchParamSpec("int", min_value=1),
        "exact_bag_bag_k": SearchParamSpec("int", min_value=1),
        "exact_bag_meeple_k": SearchParamSpec("int", min_value=1),
        "exact_bag_fast_bag_k": SearchParamSpec("int", min_value=0),
        "exact_bag_fast_meeple_k": SearchParamSpec("int", min_value=0),
        "exact_bag_deep_k": SearchParamSpec("int", min_value=0),
        "exact_bag_reply_k": SearchParamSpec("int", min_value=1),
        "exact_bag_c_visit": SearchParamSpec("float", min_value=0.0),
        "exact_bag_c_scale": SearchParamSpec("float", min_value=0.0, strict_min=True),
        "exact_bag_rescale_values": SearchParamSpec("bool"),
    },
))

register_search_schema(SearchAlgorithmSchema(
    name="turn_gumbel",
    supports_selfplay=True,
    params={
        "gumbel_num_considered": SearchParamSpec("int", required_in_selfplay=True, min_value=1),
        "gumbel_c_visit": SearchParamSpec("float", required_in_selfplay=True, min_value=0.0),
        "gumbel_c_scale": SearchParamSpec("float", required_in_selfplay=True, min_value=0.0, strict_min=True),
        "gumbel_rescale_values": SearchParamSpec("bool", required_in_selfplay=False),
        "gumbel_noise": SearchParamSpec("bool", required_in_selfplay=False),
        "turn_max_tau": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_max_mix": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_max_shrink": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_batch_slices": SearchParamSpec("bool", required_in_selfplay=False),
        "turn_dag_share": SearchParamSpec("bool", required_in_selfplay=False),
    },
))

register_search_schema(SearchAlgorithmSchema(
    name="turn_puct",
    supports_selfplay=True,
    params={
        "turn_dag_share": SearchParamSpec("bool", required_in_selfplay=False),
        "turn_max_tau": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_max_mix": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_max_shrink": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_c_puct": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_crn_worlds": SearchParamSpec("bool", required_in_selfplay=False),
        "turn_collision_flush": SearchParamSpec("bool", required_in_selfplay=False),
        "turn_dag_dedup": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_root_warmstart_k": SearchParamSpec("int", required_in_selfplay=False, min_value=0),
        "turn_root_warmstart_visits": SearchParamSpec("int", required_in_selfplay=False, min_value=1),
        "turn_root_select": SearchParamSpec("str", required_in_selfplay=False),
        "turn_lcb_z": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0),
        "turn_q_filter_alpha": SearchParamSpec("float", required_in_selfplay=False, min_value=0.0, strict_min=True),
    },
))

register_search_schema(SearchAlgorithmSchema(
    name="turn_beam",
    supports_selfplay=False,
    params={
        "turn_beam_root_k": SearchParamSpec("int", min_value=0),
        "turn_beam_width": SearchParamSpec("int", min_value=1),
        "turn_beam_branch_k": SearchParamSpec("int", min_value=1),
        "turn_beam_min_per_root": SearchParamSpec("int", min_value=0),
        "turn_beam_max_plies": SearchParamSpec("int", min_value=1),
        "turn_beam_prior_weight": SearchParamSpec("float"),
        "turn_beam_rerank_k": SearchParamSpec("int", min_value=0),
        "turn_beam_worlds": SearchParamSpec("int", min_value=1),
        "turn_beam_opp_plies": SearchParamSpec("int", min_value=0),
        "turn_beam_opp_width": SearchParamSpec("int", min_value=1),
        "turn_beam_opp_branch_k": SearchParamSpec("int", min_value=1),
        "turn_beam_opp_prior_weight": SearchParamSpec("float"),
        "turn_beam_dedup": SearchParamSpec("bool"),
        "turn_beam_root_prior_bonus": SearchParamSpec("float"),
    },
))
