"""Self-play training pipeline: selfplay -> collect samples -> train -> export -> repeat.

Core training loop orchestration. Configuration parsing, optimizers, belief
training steps, and selfplay/evaluation runners live in dedicated sibling
modules (`config`, `optimizer`, `belief_train`, `selfplay_eval`) and are
re-exported here for backwards compatibility.
"""
from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import queue
import random
import shutil
import signal
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .belief_train import (
    _BELIEF_BRANCH1_BASE,
    _BELIEF_BRANCH1_SIZE,
    _BELIEF_BRANCH2_BASE,
    _BELIEF_BRANCH2_SIZE,
    _BELIEF_LIARSDICE_COUNT_BINS,
    _BELIEF_LIARSDICE_FACES,
    _BELIEF_LIARSDICE_K,
    _belief_feature_batch,
    _build_two_card_id_table,
    _hand_counts_to_multiset_id,
    _train_belief_step,
    _train_belief_step_bce_multihot,
    _train_belief_step_coup_two_branch,
    _train_belief_step_flat_onehot,
    _train_belief_step_per_face_onehot,
    _train_belief_step_sequence,
)
from .config import (
    _MIDGAME_START_KEYS,
    _OPENING_EXPLORATION_KEYS,
    _SELFPLAY_SEARCH_KEYS,
    VALID_ALGORITHMS,
    adaptive_guidance_ratio,
    compute_schedule_ratio,
    parse_algorithm,
    parse_compact_replay,
    parse_klent_q_warmstart,
    parse_midgame_start,
    parse_opening_exploration,
    parse_replay_schedule,
    parse_selfplay_search,
    schedule_replay_batches,
    selfplay_exploration_args,
)
from .cpo import (
    CpoFollowerHeads,
    FusedKlentCpoSelfplayWrapper,
    KlentCpoFollowerSelfplayWrapper,
    PpoCpoFollowerSelfplayWrapper,
    split_cpo_episodes,
)
from .klent import KlentQHead, KlentSelfplayWrapper, KlentTrainer, compute_klent_alpha, parse_klent_config
from .game_ids import is_team_2v2_game
from .mcts_profile import MctsProfile, apply_profile_overrides, max_game_plies, profile_as_dict, resolve_profile
from .model import (
    BELIEF_SEQUENCE_LOSS,
    AuxHead,
    FastOnnxExporter,
    PVNet,
    convert_onnx_fp16,
    create_belief_model_from_config,
    create_model_from_config,
    export_belief_encoder_onnx,
    export_belief_onnx,
    export_belief_step_onnx,
    export_onnx,
    padded_token_count,
)
from .on_policy_runtime import resolve_amp_mode
from .opponent_pool import OpponentPool, SeatIngestConfig, format_pool_step, parse_pool_config
from .optimizer import (
    _LEGACY_GROUP_NAMES,
    _OPTIMIZER_KEYS,
    MuonAdamW,
    _supports_fused_adamw,
    build_optimizer,
    build_pv_optimizer,
    compute_lr,
    ema_update,
    muon_parameter_names,
    parse_optimizer_config,
)
from .ppo import PpoTrainer, parse_ppo_config
from .replay_io import (
    BELIEF_BUFFER_FILENAME,
    REPLAY_BUFFER_FILENAME,
    load_belief_buffer,
    load_replay_buffer,
    save_belief_buffer,
    save_replay_buffer,
)
from .selfplay_eval import (
    PersistentPool,
    _collect_pool_paths,
    _run_selfplay_batch_concurrent,
    _worker_arena,
    _worker_eval_vs_heuristic,
    _worker_selfplay_batch,
    eval_benchmark_setup,
    executed_simulations,
    format_match_result,
    heuristic_simulations,
    infer_compatible_encoder_variant,
    outcome_label,
    policy_diversity_stats,
    rotate_z_values,
    run_eval_batch,
    run_eval_vs_heuristic,
    run_selfplay_batch,
)
from .symmetry import parse_symmetry_augmentation

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def atomic_write(path: Path):
    """Replace `path` atomically: yields a temp path in the same directory to
    write to; on normal exit the temp file is fsynced and renamed over `path`.
    A crash or kill at any point leaves the previous `path` intact (plus, at
    worst, a stale `<name>.tmp`, overwritten by the next write) — never a
    truncated file where `--resume` expects a complete one."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        yield tmp
        fd = os.open(tmp, os.O_RDWR)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if os.name == "posix":
        # Make the rename itself durable (directory fds cannot be opened on Windows).
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)



def normalize_policy(action_ids: list[int], visits: list[int], action_space: int) -> list[float]:
    total = sum(max(0, v) for v in visits)
    policy = [0.0] * action_space
    if total <= 0:
        return policy
    for aid, v in zip(action_ids, visits):
        if 0 <= aid < action_space:
            policy[aid] = max(0, v) / total
    return policy


def sparse_policy(action_ids: list[int], visits: list[int], action_space: int) -> tuple[np.ndarray, np.ndarray]:
    """`normalize_policy` as (action ids, probabilities) over the visited
    actions only; `densify_policies` turns a batch of these back into rows."""
    total = sum(max(0, v) for v in visits)
    keep = [(a, max(0, v)) for a, v in zip(action_ids, visits) if 0 <= a < action_space and v > 0]
    if total <= 0 or not keep:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    ids = np.fromiter((a for a, _ in keep), dtype=np.int64, count=len(keep))
    probs = np.fromiter((v / total for _, v in keep), dtype=np.float32, count=len(keep))
    return ids, probs


def densify_policies(rows: list[tuple[np.ndarray, np.ndarray]], action_space: int) -> np.ndarray:
    out = np.zeros((len(rows), action_space), dtype=np.float32)
    for i, (ids, probs) in enumerate(rows):
        out[i, ids] = probs
    return out


def sparse_completed_q(
    action_ids: list[int] | np.ndarray,
    q_values: list[float] | tuple[float, ...] | np.ndarray,
    action_space: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Completed-Q targets as (action ids, q_values) filtered to [0, action_space)."""
    if len(q_values) != len(action_ids) or len(action_ids) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    keep = [(int(a), float(q)) for a, q in zip(action_ids, q_values) if 0 <= int(a) < action_space]
    if not keep:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
    ids = np.fromiter((a for a, _ in keep), dtype=np.int64, count=len(keep))
    vals = np.fromiter((q for _, q in keep), dtype=np.float32, count=len(keep))
    return ids, vals


def densify_completed_q(
    rows: list[tuple[np.ndarray, np.ndarray]], action_space: int
) -> tuple[np.ndarray, np.ndarray]:
    """Turn sparse (ids, q_values) rows into dense (q_vals [B, A], q_mask [B, A])."""
    q_vals = np.zeros((len(rows), action_space), dtype=np.float32)
    q_mask = np.zeros((len(rows), action_space), dtype=np.float32)
    for i, (ids, vals) in enumerate(rows):
        if len(ids) > 0:
            q_vals[i, ids] = vals
            q_mask[i, ids] = 1.0
    return q_vals, q_mask


def rows_to_tensor(rows: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(rows).to(device=device, dtype=torch.float32, non_blocking=(torch.device(device).type == "cuda"))


def valid_feature_length(n: int, feature_dim: int, variable_token_dim: int) -> bool:
    """Mirrors IFeatureEncoder::valid_feature_length: feature_dim floats, or a
    positive multiple of token_dim for variable-length token encoders."""
    if variable_token_dim:
        return n > 0 and n % variable_token_dim == 0
    return n == feature_dim


def pad_token_rows(rows, token_dim: int) -> np.ndarray:
    """Variable-length token encodings as one [B, n * token_dim] array,
    zero-padded to padded_token_count of the longest (as the C++ evaluator does)."""
    width = padded_token_count(max(len(r) for r in rows) // token_dim) * token_dim
    out = np.zeros((len(rows), width), dtype=np.float32)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def _forward_az_losses(
    net: PVNet,
    features: torch.Tensor,
    policy_targets: torch.Tensor,
    value_targets: torch.Tensor,
    legal_mask: torch.Tensor | None,
    *,
    score_head: AuxHead | None,
    score_targets: torch.Tensor | None,
    score_loss_weight: float,
    breakdown_head: AuxHead | None,
    breakdown_targets: torch.Tensor | None,
    breakdown_loss_weight: float,
    use_amp: bool,
    q_head: KlentQHead | None = None,
    q_targets: torch.Tensor | None = None,
    q_valid_mask: torch.Tensor | None = None,
    q_loss_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    amp_enabled = use_amp and features.is_cuda
    has_aux = score_head is not None or breakdown_head is not None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        if q_head is not None:
            policy_logits, value_pred, embedding, q_pred = q_head.forward_all(net, features)
            score_pred = score_head(embedding) if score_head is not None else None
            breakdown_pred = breakdown_head(embedding) if breakdown_head is not None else None
        elif has_aux:
            policy_logits, value_pred, embedding = net.forward_with_embedding(features)
            score_pred = score_head(embedding) if score_head is not None else None
            breakdown_pred = breakdown_head(embedding) if breakdown_head is not None else None
            q_pred = None
        else:
            policy_logits, value_pred = net(features)
            score_pred = None
            breakdown_pred = None
            q_pred = None

    policy_logits = policy_logits.float()
    value_pred = value_pred.float()
    if legal_mask is not None:
        policy_logits = policy_logits.masked_fill(legal_mask == 0, -1e9)

    value_loss = torch.nn.functional.mse_loss(value_pred, value_targets)
    has_policy = policy_targets.sum(dim=-1) > 0.5
    ce_rows = -(policy_targets * torch.nn.functional.log_softmax(policy_logits, dim=-1)).sum(dim=-1)
    if has_policy.any():
        policy_loss = ce_rows[has_policy].mean()
    else:
        policy_loss = policy_logits.sum() * 0.0
    loss = policy_loss + value_loss
    score_loss = None
    if score_head is not None:
        assert score_pred is not None and score_targets is not None
        score_loss = torch.nn.functional.mse_loss(score_pred.float(), score_targets)
        loss = loss + score_loss_weight * score_loss
    breakdown_loss = None
    if breakdown_head is not None:
        assert breakdown_pred is not None and breakdown_targets is not None
        breakdown_loss = torch.nn.functional.mse_loss(breakdown_pred.float(), breakdown_targets)
        loss = loss + breakdown_loss_weight * breakdown_loss
    q_loss = None
    if q_head is not None:
        assert q_pred is not None and q_targets is not None
        mask_q = q_valid_mask.float() if q_valid_mask is not None else (
            legal_mask.float() if legal_mask is not None else torch.ones_like(q_targets)
        )
        row_cnt = mask_q.sum(dim=-1)
        row_mse = (((q_pred.float() - q_targets) ** 2) * mask_q).sum(dim=-1) / row_cnt.clamp_min(1.0)
        valid_rows = row_cnt > 0
        q_loss = row_mse[valid_rows].mean() if valid_rows.any() else row_mse.sum() * 0.0
        loss = loss + q_loss_weight * q_loss
    return loss, policy_loss, value_loss, score_loss, breakdown_loss, q_loss


def train_step(
    net: PVNet,
    optimizer: torch.optim.Optimizer,
    features: torch.Tensor,
    policy_targets: torch.Tensor,
    value_targets: torch.Tensor,
    legal_mask: torch.Tensor | None = None,
    grad_clip_norm: float = 1.0,
    *,
    score_head: AuxHead | None = None,
    score_targets: torch.Tensor | None = None,
    score_loss_weight: float = 0.0,
    breakdown_head: AuxHead | None = None,
    breakdown_targets: torch.Tensor | None = None,
    breakdown_loss_weight: float = 0.0,
    use_amp: bool = False,
) -> dict[str, float]:
    if (score_head is None) != (score_targets is None):
        raise ValueError("train_step: score_head and score_targets must be passed together")
    if (breakdown_head is None) != (breakdown_targets is None):
        raise ValueError("train_step: breakdown_head and breakdown_targets must be passed together")
    net.train()
    aux_heads = [h for h in (score_head, breakdown_head) if h is not None]
    for h in aux_heads:
        h.train()

    loss, policy_loss, value_loss, score_loss, breakdown_loss, _ = _forward_az_losses(
        net, features, policy_targets, value_targets, legal_mask,
        score_head=score_head, score_targets=score_targets, score_loss_weight=score_loss_weight,
        breakdown_head=breakdown_head, breakdown_targets=breakdown_targets, breakdown_loss_weight=breakdown_loss_weight,
        use_amp=use_amp,
    )

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip_norm > 0:
        params = list(net.parameters())
        for h in aux_heads:
            params += list(h.parameters())
        torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
    optimizer.step()
    metrics = {
        "loss": loss.item(),
        "policy_loss": policy_loss.item(),
        "value_loss": value_loss.item(),
    }
    if score_loss is not None:
        metrics["score_loss"] = score_loss.item()
    if breakdown_loss is not None:
        metrics["breakdown_loss"] = breakdown_loss.item()
    return metrics


def score_breakdown_targets(breakdown: list[float], player: int, num_players: int, categories: int,
                            scale: float) -> list[float]:
    """Seat-rotated (like the value target) final points per scoring category: the mover's
    `categories` values first, then the next seats', each divided by `scale`."""
    if len(breakdown) != num_players * categories:
        raise ValueError(
            f"final_score_breakdown has {len(breakdown)} entries, expected "
            f"{num_players} seats x {categories} categories")
    out = []
    for i in range(num_players):
        q = (player + i) % num_players
        out.extend(v / scale for v in breakdown[q * categories:(q + 1) * categories])
    return out


def score_margin_targets(final_scores: list[float], player: int, num_players: int,
                         scale: float, *, team_2v2: bool = False) -> list[float]:
    """Seat-rotated (like the value target) score margins: each seat's final
    score minus the best other seat's, divided by `scale`. For 4p 2v2
    (seats 0&2 vs 1&3), the teammate `(p + 2) % 4` is excluded."""
    if len(final_scores) != num_players:
        raise ValueError(
            f"final_scores has {len(final_scores)} entries, expected {num_players}")
    is_2v2 = bool(team_2v2 and num_players == 4)
    margins = []
    for p in range(num_players):
        if is_2v2:
            best_other = max(final_scores[(p + 1) % 4], final_scores[(p + 3) % 4])
        else:
            best_other = max(final_scores[q] for q in range(num_players) if q != p)
        margins.append((final_scores[p] - best_other) / scale)
    return rotate_z_values(margins, player, num_players)


def resolve_buffer_load_path(resume_from: str | Path, filename: str) -> Path:
    """Resolve replay/belief buffer path on resume (DINO_BUFFER_DIR first, then resume_from)."""
    env_dir = os.environ.get("DINO_BUFFER_DIR", "").strip()
    if env_dir:
        env_path = Path(env_dir) / filename
        if env_path.exists():
            return env_path
    return Path(resume_from) / filename


def resolve_buffer_save_path(output_dir: Path, filename: str, *, mkdir: bool = False) -> Path:
    """Resolve replay/belief buffer path on graceful stop (auto-mkdir DINO_BUFFER_DIR)."""
    env_dir = os.environ.get("DINO_BUFFER_DIR", "").strip()
    base = Path(env_dir) if env_dir else output_dir
    if mkdir and env_dir:
        base.mkdir(parents=True, exist_ok=True)
    return base / filename


def ingest_pv_episodes(
    episodes: list[dict[str, Any]],
    replay_buffer: deque,
    *,
    step: int,
    num_players: int,
    feature_dim: int,
    variable_token_dim: int,
    action_space: int,
    compact_dtype: np.dtype | None,
    has_score_head: bool,
    score_scale: float,
    team_2v2: bool,
    has_breakdown_head: bool,
    breakdown_categories: int,
    breakdown_scale: float,
    has_klent_q_head: bool,
    seat_ingest: SeatIngestConfig | None = None,
) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Ingest `full_search` PV samples into `replay_buffer` with optional specialist seat ingest.

    Returns `(step_samples, spec_pv_samples, spec_vo_samples, trained_samples)`.
    """
    ingest_cfg = seat_ingest or SeatIngestConfig()
    step_samples = 0
    spec_pv_samples = 0
    spec_vo_samples = 0
    trained_samples: list[dict[str, Any]] = []

    for ep in episodes:
        latest_seat = ep["latest_seat"]  # int for pool, None for mirror
        if has_score_head and "final_scores" not in ep:
            raise ValueError(
                f"step {step}: training.score_head is enabled but a selfplay "
                f"episode carries no 'final_scores'")
        if has_breakdown_head and "final_score_breakdown" not in ep:
            raise ValueError(
                f"step {step}: training.score_breakdown_head is enabled but a selfplay "
                f"episode carries no 'final_score_breakdown'")
        pool_opp_str = str(ep.get("pool_opponent") or "")
        is_matched_spec_ep = bool(
            latest_seat is not None
            and ingest_cfg.mode != "none"
            and ingest_cfg.patterns
            and any(pat in pool_opp_str for pat in ingest_cfg.patterns)
        )
        for sample in ep["samples"]:
            player = sample["player"]
            is_opp_seat = latest_seat is not None and player != latest_seat
            # Pool-mode: keep only the latest model's seat samples by default;
            # matched specialist episodes also ingest the opponent seat's
            # full_search samples according to `seat_ingest.mode`.
            if is_opp_seat and not is_matched_spec_ep:
                continue
            if not sample["full_search"]:
                continue
            feats = sample["features"]
            if not valid_feature_length(len(feats), feature_dim, variable_token_dim):
                raise ValueError(
                    f"step {step}: feature length {len(feats)} is not a whole encoding "
                    f"(feature_dim {feature_dim}, variable token_dim {variable_token_dim})")
            z_vals = sample["z_values"]
            z_rotated = rotate_z_values(z_vals, player, num_players)
            if not is_opp_seat:
                keep_policy = True
            elif ingest_cfg.mode == "full_pv":
                keep_policy = True
            elif ingest_cfg.mode == "win_policy_all_value":
                z_opp = float(z_rotated[0])
                keep_policy = z_opp > ingest_cfg.win_margin
            else:
                keep_policy = False

            if compact_dtype is not None:
                feats = np.asarray(feats, dtype=compact_dtype)
                policy = (
                    sparse_policy(
                        sample["policy_action_ids"],
                        sample["policy_action_visits"],
                        action_space,
                    )
                    if keep_policy
                    else sparse_policy([], [], action_space)
                )
            else:
                if not isinstance(feats, np.ndarray):
                    feats = np.asarray(feats, dtype=np.float32)
                policy = (
                    np.asarray(
                        normalize_policy(
                            sample["policy_action_ids"],
                            sample["policy_action_visits"],
                            action_space,
                        ),
                        dtype=np.float32,
                    )
                    if keep_policy
                    else np.zeros(action_space, dtype=np.float32)
                )
            mask = sample["legal_mask"]
            if not isinstance(mask, np.ndarray):
                mask = np.asarray(mask, dtype=np.uint8)
            score_target = (
                score_margin_targets(ep["final_scores"], player, num_players, score_scale, team_2v2=team_2v2)
                if has_score_head else None)
            breakdown_target = (
                score_breakdown_targets(ep["final_score_breakdown"], player, num_players,
                                        breakdown_categories, breakdown_scale)
                if has_breakdown_head else None)
            if has_klent_q_head:
                q_target = (
                    sparse_completed_q(
                        sample["policy_action_ids"],
                        sample.get("policy_action_q_values", ()),
                        action_space,
                    )
                    if keep_policy
                    else sparse_completed_q([], (), action_space)
                )
                replay_buffer.append((feats, policy, z_rotated, mask, score_target,
                                      breakdown_target, q_target))
            else:
                replay_buffer.append((feats, policy, z_rotated, mask, score_target,
                                      breakdown_target))
            step_samples += 1
            if is_opp_seat:
                if keep_policy:
                    spec_pv_samples += 1
                else:
                    spec_vo_samples += 1
            else:
                trained_samples.append(sample)

    return step_samples, spec_pv_samples, spec_vo_samples, trained_samples


def _parse_arnak_ai_benchmark(bench: Any) -> dict[str, Any] | None:
    """Parse an `eval_benchmarks` entry targeting Arnak-AI, or return None."""
    if isinstance(bench, dict):
        if str(bench.get("type") or "").strip().lower() != "arnak_ai":
            return None
        level = int(bench.get("level", 0))
        return {
            "name": str(bench.get("name") or f"arnak_ai_l{level}"),
            "level": level,
            "games": bench.get("games"),
            "simulations": bench.get("simulations"),
            "c_puct": bench.get("c_puct"),
            "world_cap": bench.get("world_cap"),
            "temple": bench.get("temple"),
            "workers": int(bench.get("workers", 1)),
        }
    if isinstance(bench, str):
        s = bench.strip().lower()
        if s == "arnak_ai":
            return {"name": "arnak_ai_l0", "level": 0, "workers": 1}
        if s.startswith("arnak_ai_l") and s[10:].isdigit():
            level = int(s[10:])
            return {"name": s, "level": level, "workers": 1}
    return None


def run_training_loop(
    game_id: str,
    game_config: dict,
    train_config: dict,
    output_dir: Path,
    steps: int = 1000,
    episodes_per_step: int = 200,
    eval_every: int = 50,
    eval_games: int = 40,
    eval_benchmarks: list[str | dict[str, Any]] | None = None,
    max_workers: int = 4,
    batch_size: int = 512,
    learning_rate: float = 0.001,
    seed: int = 20260323,
    save_every: int = 0,
    init_from: str | None = None,
    resume_from: str | None = None,
    resume_buffer: bool = True,
    safe_mode: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(exist_ok=True)

    train_cfg = train_config["training"]
    action_space = game_config["action_space"]
    feature_dim = game_config["feature_dim"]
    team_2v2 = is_team_2v2_game(game_id)
    if "num_players" not in game_config:
        raise KeyError(
            "game_config missing 'num_players'. Inject from engine.game_metadata(game_id) "
            "before calling run_training_loop — JSON 'players.max' is not authoritative."
        )
    num_players = game_config["num_players"]

    # MCTS profiles drive selfplay / eval. Top-level
    # max_game_plies is a game property shared across profiles.
    eval_game_id = str(train_cfg.get("eval_game") or game_id)
    if eval_game_id != game_id:
        logger.info(f"periodic eval_game override: {eval_game_id} (training game: {game_id})")
    selfplay_profile = resolve_profile(game_id, "selfplay")
    eval_profile = resolve_profile(eval_game_id, "eval")
    if "mcts_selfplay_overrides" in train_cfg:
        selfplay_profile = apply_profile_overrides(
            game_id, selfplay_profile, train_cfg["mcts_selfplay_overrides"])
        logger.info(f"mcts selfplay profile overrides: {train_cfg['mcts_selfplay_overrides']}")
    if "mcts_eval_overrides" in train_cfg:
        eval_profile = apply_profile_overrides(
            eval_game_id, eval_profile, train_cfg["mcts_eval_overrides"])
        logger.info(f"mcts eval profile overrides: {train_cfg['mcts_eval_overrides']}")
    game_max_plies = max_game_plies(game_id)
    # Selfplay seeds are seed + step*10000 + i; eval seeds live in a
    # disjoint range so eval never replays a deal that was trained on.
    eval_seed_base = seed + 1_000_000_000

    if save_every <= 0:
        save_every = eval_every if eval_every > 0 else 50
    runtime_cfg = train_config.get("runtime") or {}
    ckpt_every = int(train_cfg.get("checkpoint_every", runtime_cfg.get("checkpoint_every", 0)) or 0) or (
        1 if steps <= 200 else min(save_every, 25)
    )

    # Checkpoints stay fp32 (resume, deployment, pool); only the copies fed to
    # selfplay / eval inference are converted.
    inference_precision = train_cfg.get("inference_precision", "fp32")
    if inference_precision not in ("fp32", "fp16"):
        raise ValueError(
            f"training.inference_precision must be 'fp32' or 'fp16', got {inference_precision!r}")

    def inference_model(path: str, *, use_cache: bool = False) -> str:
        if inference_precision == "fp32":
            return path
        src = Path(path)
        dst = src.parent / "fp16" / src.name
        if use_cache and dst.exists() and (not src.exists() or dst.stat().st_mtime >= src.stat().st_mtime):
            return str(dst)
        return convert_onnx_fp16(src, dst)

    # Pick training device(s). Apple M-series → mps; NVIDIA → cuda; otherwise
    # CPU. For on-policy algorithms (PPO / KLENT) with `async_selfplay: true`
    # (or legacy `ppo_async_selfplay: true`), split GPUs between training and
    # background selfplay via `training.train_devices` or auto-allocating 1 GPU
    # to selfplay and N-1 GPUs to training.
    ppo_async_selfplay = bool(
        train_cfg.get("async_selfplay", train_cfg.get("ppo_async_selfplay", False))
    )
    explicit_train_devices = train_cfg.get("train_devices")
    sc_cfg_effective: dict[str, Any] = copy.deepcopy(train_cfg.get("selfplay_concurrency") or {})
    ev_devices_orig = list((sc_cfg_effective.get("evaluator") or {}).get("devices") or [])
    sp_cuda_indices: list[int] = [int(d) for d in ev_devices_orig]

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Explicit index: the ORT CUDA EP switches the calling thread's current
        # device to the last selfplay device, which a bare "cuda" would follow.
        if explicit_train_devices:
            train_devices = [torch.device(f"cuda:{int(d)}") for d in explicit_train_devices]
        elif (
            ppo_async_selfplay
            and train_cfg.get("algorithm", "alphazero") in ("ppo", "klent")
            and len(ev_devices_orig) >= 2
        ):
            # Empirical optimum for PPO policy-sampling selfplay: 1 GPU saturates
            # CPU-bound selfplay (~72 ep/s on 1x4090 vs ~73 ep/s on 2x4090), so
            # give N-1 GPUs to training and 1 GPU to background selfplay.
            # Users wanting another split (e.g. 2+2) can set training.train_devices
            # and selfplay_concurrency.evaluator.devices explicitly.
            train_devices = [torch.device(f"cuda:{int(d)}") for d in ev_devices_orig[:-1]]
            sp_cuda_indices = [int(ev_devices_orig[-1])]
            ev_block = sc_cfg_effective.setdefault("evaluator", {})
            ev_block["devices"] = list(sp_cuda_indices)
            nit = int(ev_block.get("num_inference_threads", 4))
            ev_block["num_inference_threads"] = max(1, min(nit, 4 * len(sp_cuda_indices)))
        else:
            train_devices = (
                [torch.device(f"cuda:{int(d)}") for d in ev_devices_orig]
                if ev_devices_orig else [torch.device("cuda:0")]
            )
        device = train_devices[0]
        train_cuda_set = {d.index if d.index is not None else 0 for d in train_devices}
        devices_disjoint = bool(sp_cuda_indices) and train_cuda_set.isdisjoint(sp_cuda_indices)
        # Keep num_inference_threads a valid positive multiple of len(sp_cuda_indices)
        # regardless of how devices were split or overridden via CLI.
        if sp_cuda_indices and sc_cfg_effective.get("enabled", False):
            ev_block = sc_cfg_effective.setdefault("evaluator", {})
            nit = int(ev_block.get("num_inference_threads", len(sp_cuda_indices)))
            n_sp = len(sp_cuda_indices)
            if nit < n_sp or nit % n_sp != 0:
                aligned = max(n_sp, ((nit + n_sp - 1) // n_sp) * n_sp)
                logger.info(
                    f"Adjusted selfplay num_inference_threads {nit} -> {aligned} "
                    f"to match {n_sp} selfplay device(s) {sp_cuda_indices}"
                )
                ev_block["num_inference_threads"] = aligned
            if ppo_async_selfplay:
                # Background selfplay shares the process with concurrent PyTorch
                # CUDA training on train_devices; ORT's cudaStreamCaptureModeGlobal
                # would conflict with concurrent PyTorch kernels/cuBLAS calls.
                ev_block["disable_cuda_graph"] = True
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        train_devices = [device]
        devices_disjoint = False
    else:
        device = torch.device("cpu")
        train_devices = [device]
        devices_disjoint = False
    logger.info(
        f"Training device: {device}"
        + (f" (multi-GPU: {[str(d) for d in train_devices]})" if len(train_devices) > 1 else "")
        + (f" | selfplay GPUs: {sp_cuda_indices} (disjoint={devices_disjoint})"
           if ppo_async_selfplay or explicit_train_devices else "")
    )

    torch.manual_seed(seed)
    import dinoboard_engine as _engine
    token_layout = _engine.game_metadata(game_id)["token_layout"]
    variable_token_dim = token_layout["token_dim"] if token_layout and token_layout["variable_tokens"] else 0
    net = create_model_from_config(
        train_config["network"],
        input_dim=feature_dim,
        policy_dim=action_space,
        num_players=num_players,
        token_layout=token_layout,
    ).to(device)

    if init_from and resume_from:
        raise ValueError("init_from and resume_from are mutually exclusive")

    init_ckpt: dict | None = None
    if init_from:
        init_path = Path(init_from)
        if not init_path.exists():
            raise FileNotFoundError(f"--init-from path does not exist: {init_path}")
        ckpt = torch.load(str(init_path), map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise ValueError(
                f"init_from checkpoint must be a dict with 'model_state_dict' key; "
                f"got top-level: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}")
        net.load_state_dict(ckpt["model_state_dict"])
        init_ckpt = ckpt
        logger.info(f"Initialized weights from {init_path} (optimizer state reset)")

    # Resume bookkeeping. Filled in below either from checkpoint.pt (preferred)
    # or by scanning models/model_step_*.onnx (fallback). Belief restore lands
    # later, after belief_net / belief_optimizer are constructed.
    resume_pv_optimizer_state: dict | None = None
    resume_ckpt: dict | None = None
    resume_belief_path: Path | None = None
    start_step: int = 1

    if resume_from:
        resume_dir = Path(resume_from)
        ckpt_path = resume_dir / "checkpoint.pt"
        if ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            net.load_state_dict(ckpt["model_state_dict"])
            if bool(train_cfg.get("reset_optimizer_on_resume", False)):
                resume_pv_optimizer_state = None
                logger.info("Resume: reset_optimizer_on_resume=true; starting with fresh optimizer state")
            else:
                resume_pv_optimizer_state = ckpt.get("optimizer_state_dict")
            resume_ckpt = ckpt
            start_step = int(ckpt["step"]) + 1
            logger.info(
                f"Resume: PV restored from {ckpt_path} (last step={ckpt['step']}, "
                f"continuing at step={start_step})"
            )
        else:
            # Fallback: scan ONNX checkpoints, pick highest step. Note ONNX
            # carries no optimizer state — Adam moments are reset.
            scan_dir = resume_dir / "models"
            onnx_steps = []
            if scan_dir.exists():
                for p in scan_dir.glob("model_step_*.onnx"):
                    try:
                        onnx_steps.append(int(p.stem.split("_")[-1]))
                    except ValueError:
                        continue
            if not onnx_steps:
                raise FileNotFoundError(
                    f"--resume {resume_dir}: no checkpoint.pt and no "
                    f"models/model_step_*.onnx found — nothing to resume from."
                )
            last_step = max(onnx_steps)
            start_step = last_step + 1
            logger.warning(
                f"Resume: checkpoint.pt missing; recovering PV weights from "
                f"models/model_step_{last_step:05d}.onnx (optimizer state reset)"
            )
            # ONNX → state_dict round-trip via the export sibling.
            from training.model import import_pv_onnx_state_dict  # local import; helper added next
            net.load_state_dict(import_pv_onnx_state_dict(
                scan_dir / f"model_step_{last_step:05d}.onnx", net))
            logger.info(
                f"Resume: PV restored from ONNX (last step={last_step}, "
                f"continuing at step={start_step})"
            )
        # Belief side restore is deferred — belief_net is constructed below.
        belief_ckpt_path = resume_dir / "belief_checkpoint.pt"
        if belief_ckpt_path.exists():
            resume_belief_path = belief_ckpt_path

    # Score-margin auxiliary head (KataGo-style score target). Absent block =
    # disabled; the trunk then trains on policy + value only, as before.
    score_head_cfg = train_cfg.get("score_head")
    score_head: AuxHead | None = None
    score_loss_weight = 0.0
    score_scale = 1.0
    if score_head_cfg is not None:
        if not isinstance(score_head_cfg, dict) or set(score_head_cfg) != {"loss_weight", "scale"}:
            raise ValueError(
                f"training.score_head must be an object with exactly 'loss_weight' and "
                f"'scale', got {score_head_cfg!r}")
        score_loss_weight = float(score_head_cfg["loss_weight"])
        score_scale = float(score_head_cfg["scale"])
        if not (math.isfinite(score_loss_weight) and score_loss_weight > 0):
            raise ValueError(f"training.score_head.loss_weight must be > 0, got {score_loss_weight}")
        if not (math.isfinite(score_scale) and score_scale > 0):
            raise ValueError(f"training.score_head.scale must be > 0, got {score_scale}")
        if not _engine.game_metadata(game_id)["has_final_score_extractor"]:
            raise ValueError(
                f"training.score_head is set but game {game_id!r} registers no "
                f"final_score_extractor in its GameBundle")
        score_head = AuxHead(net.embedding_dim, num_players).to(device)
        if resume_ckpt is not None and "score_head_state_dict" in resume_ckpt:
            score_head.load_state_dict(resume_ckpt["score_head_state_dict"])
            logger.info("Resume: score head restored")
        elif init_ckpt is not None and "score_head_state_dict" in init_ckpt:
            score_head.load_state_dict(init_ckpt["score_head_state_dict"])
            logger.info("Initialized score_head weights from --init-from checkpoint")
        else:
            logger.info("score_head: freshly initialized")

    if train_cfg.get("opponent_policy_head") is not None:
        raise ValueError(
            "training.opponent_policy_head has been removed; remove it from the training config")
    if train_cfg.get("gating_accept_win_rate") is not None:
        raise ValueError(
            "training.gating_accept_win_rate has been removed (there is no gating); "
            "remove it from the training config")
    # Final points per scoring category and seat (the game's
    # final_score_breakdown_extractor). Absent block = disabled.
    breakdown_head_cfg = train_cfg.get("score_breakdown_head")
    breakdown_head: AuxHead | None = None
    breakdown_loss_weight = 0.0
    breakdown_scale = 1.0
    breakdown_categories = 0
    if breakdown_head_cfg is not None:
        if not isinstance(breakdown_head_cfg, dict) or set(breakdown_head_cfg) != {"loss_weight", "scale"}:
            raise ValueError(
                f"training.score_breakdown_head must be an object with exactly 'loss_weight' and "
                f"'scale', got {breakdown_head_cfg!r}")
        breakdown_loss_weight = float(breakdown_head_cfg["loss_weight"])
        breakdown_scale = float(breakdown_head_cfg["scale"])
        if not (math.isfinite(breakdown_loss_weight) and breakdown_loss_weight > 0):
            raise ValueError(
                f"training.score_breakdown_head.loss_weight must be > 0, got {breakdown_loss_weight}")
        if not (math.isfinite(breakdown_scale) and breakdown_scale > 0):
            raise ValueError(f"training.score_breakdown_head.scale must be > 0, got {breakdown_scale}")
        breakdown_categories = int(_engine.game_metadata(game_id)["score_breakdown_categories"])
        if breakdown_categories <= 0:
            raise ValueError(
                f"training.score_breakdown_head is set but game {game_id!r} registers no "
                f"final_score_breakdown_extractor in its GameBundle")
        breakdown_head = AuxHead(net.embedding_dim, num_players * breakdown_categories).to(device)
        if resume_ckpt is not None and "score_breakdown_head_state_dict" in resume_ckpt:
            breakdown_head.load_state_dict(resume_ckpt["score_breakdown_head_state_dict"])
            logger.info("Resume: score breakdown head restored")
        else:
            logger.info("score_breakdown_head: freshly initialized")
    ppo_cfg = parse_ppo_config(train_cfg)
    klent_cfg = parse_klent_config(train_cfg)
    q_warm_cfg = parse_klent_q_warmstart(train_cfg)
    q_sup_weight = 0.0
    klent_q_head: KlentQHead | None = None
    if klent_cfg is not None or q_warm_cfg is not None:
        q_zero_init = klent_cfg.zero_init_q if klent_cfg is not None else q_warm_cfg["zero_init_q"]
        q_sup_weight = klent_cfg.q_loss_weight if klent_cfg is not None else q_warm_cfg["loss_weight"]
        klent_q_head = KlentQHead(net, action_space, zero_init=q_zero_init).to(device)
        if resume_ckpt is not None and "klent_q_head_state_dict" in resume_ckpt:
            klent_q_head.load_state_dict(resume_ckpt["klent_q_head_state_dict"])
            logger.info("Resume: KLENT Q-head restored")
        elif init_ckpt is not None and "klent_q_head_state_dict" in init_ckpt:
            klent_q_head.load_state_dict(init_ckpt["klent_q_head_state_dict"])
            logger.info("Initialized klent_q_head weights from --init-from checkpoint")
        else:
            logger.info(
                f"klent_q_head: freshly initialized (zero_init={q_zero_init}, "
                f"warmstart={q_warm_cfg is not None})"
            )
    cpo_cfg = (klent_cfg.cpo if klent_cfg is not None else None) or (
        ppo_cfg.cpo if ppo_cfg is not None else None
    )
    cpo_heads: CpoFollowerHeads | None = None
    if cpo_cfg is not None:
        cpo_heads = CpoFollowerHeads(
            net,
            num_followers=cpo_cfg.num_followers,
            action_space=action_space,
            num_players=num_players,
            with_q_heads=(klent_cfg is not None),
            zero_init_q=(klent_cfg.zero_init_q if klent_cfg is not None else True),
            init_noise_std=cpo_cfg.init_noise_std,
            leader_q_head=klent_q_head,
        ).to(device)
        if resume_ckpt is not None and "cpo_heads_state_dict" in resume_ckpt:
            cpo_heads.load_state_dict(resume_ckpt["cpo_heads_state_dict"])
            logger.info("Resume: CPO follower heads restored")
        else:
            logger.info(
                f"cpo_heads: freshly initialized (K={cpo_cfg.num_followers}, "
                f"mode={cpo_cfg.matchup_mode}, kl_to_leader={cpo_cfg.kl_to_leader}, "
                f"with_q={klent_cfg is not None})"
            )
    aux_heads = {n: h for n, h in (("score_head", score_head),
                                   ("score_breakdown_head", breakdown_head),
                                   ("klent_q_head", klent_q_head),
                                   ("cpo_heads", cpo_heads)) if h is not None}

    # EMA of the PV weights. When enabled, the averaged net (not the raw
    # training weights) is what gets exported for selfplay / eval.
    ema_cfg = train_cfg.get("ema")
    ema_net: torch.nn.Module | None = None
    ema_decay = 0.0
    if ema_cfg is not None:
        if not isinstance(ema_cfg, dict) or set(ema_cfg) != {"decay"}:
            raise ValueError(f"training.ema must be an object with exactly 'decay', got {ema_cfg!r}")
        ema_decay = float(ema_cfg["decay"])
        if not 0.0 < ema_decay < 1.0:
            raise ValueError(f"training.ema.decay must be in (0, 1), got {ema_decay}")
        ema_net = copy.deepcopy(net).requires_grad_(False)
        if resume_ckpt is not None and "ema_state_dict" in resume_ckpt:
            ema_net.load_state_dict(resume_ckpt["ema_state_dict"])
            logger.info("Resume: EMA weights restored")
        else:
            logger.info("ema: initialized from the current PV weights")
    ema_klent_q_head: KlentQHead | None = None
    if ema_net is not None and klent_q_head is not None:
        ema_klent_q_head = copy.deepcopy(klent_q_head).requires_grad_(False)
        if resume_ckpt is not None and "ema_klent_q_head_state_dict" in resume_ckpt:
            ema_klent_q_head.load_state_dict(resume_ckpt["ema_klent_q_head_state_dict"])
        elif init_ckpt is not None and "ema_klent_q_head_state_dict" in init_ckpt:
            ema_klent_q_head.load_state_dict(init_ckpt["ema_klent_q_head_state_dict"])
    ema_cpo_heads: CpoFollowerHeads | None = None
    if ema_net is not None and cpo_heads is not None:
        ema_cpo_heads = copy.deepcopy(cpo_heads).requires_grad_(False)
        if resume_ckpt is not None and "ema_cpo_heads_state_dict" in resume_ckpt:
            ema_cpo_heads.load_state_dict(resume_ckpt["ema_cpo_heads_state_dict"])
    export_net = ema_net if ema_net is not None else net
    export_klent_q_head = ema_klent_q_head if ema_klent_q_head is not None else klent_q_head
    export_cpo_heads = ema_cpo_heads if ema_cpo_heads is not None else cpo_heads

    weight_decay = train_cfg.get("weight_decay", 1e-4)
    optimizer_cfg = parse_optimizer_config(train_cfg)
    optimizer = build_optimizer(net, aux_heads, learning_rate, weight_decay,
                                resume_pv_optimizer_state, optimizer_cfg)
    logger.info(f"  optimizer: {optimizer_cfg}")
    if resume_pv_optimizer_state is not None:
        logger.info("Resume: PV optimizer state restored")
    lr_schedule = train_cfg.get("lr_schedule")  # None = constant lr

    make_fp16 = inference_precision == "fp16"

    def _fp16_sidecar(p: Path) -> Path | None:
        return (p.parent / "fp16" / p.name) if make_fp16 else None

    use_fused_klent_cpo = bool(
        klent_cfg is not None
        and export_klent_q_head is not None
        and cpo_cfg is not None
        and export_cpo_heads is not None
        and (train_cfg.get("selfplay_concurrency") or {}).get("enabled", False)
    )
    latest_exporter = FastOnnxExporter(export_onnx, make_fp16=make_fp16)
    cpo_fused_exporter = (
        FastOnnxExporter(export_onnx, make_fp16=make_fp16) if use_fused_klent_cpo else None
    )
    klent_exporter = (
        FastOnnxExporter(export_onnx, make_fp16=make_fp16)
        if (not use_fused_klent_cpo and klent_cfg is not None and export_klent_q_head is not None) else None
    )
    cpo_exporters = (
        [FastOnnxExporter(export_onnx, make_fp16=make_fp16) for _ in range(cpo_cfg.num_followers)]
        if (not use_fused_klent_cpo and cpo_cfg is not None and export_cpo_heads is not None) else []
    )

    initial_onnx = models_dir / "model_init.onnx"
    if resume_from:
        # Selfplay of the first resumed step must use the restored weights,
        # not the original run's random-init export.
        resumed_onnx = models_dir / "model_latest.onnx"
        latest_exporter.export(export_net, resumed_onnx, feature_dim, _fp16_sidecar(resumed_onnx))
        current_model_path = str(resumed_onnx)
    else:
        latest_exporter.export(export_net, initial_onnx, feature_dim, _fp16_sidecar(initial_onnx))
        current_model_path = str(initial_onnx)
    def _klent_alpha_for_step(target_step: int) -> float:
        assert klent_cfg is not None
        return compute_klent_alpha(klent_cfg, target_step, steps)

    initial_klent_alpha = _klent_alpha_for_step(start_step) if klent_cfg is not None else 0.0
    if klent_cfg is not None and klent_cfg.alpha_schedule is not None:
        sched = klent_cfg.alpha_schedule
        eff_end = sched.end_step if sched.end_step > 0 else steps
        logger.info(
            f"KLENT alpha_schedule: type={sched.type}, alpha={klent_cfg.alpha} -> "
            f"alpha_min={sched.alpha_min} over steps {sched.start_step}..{eff_end} "
            f"(alpha_at_start_step[{start_step}]={initial_klent_alpha:.5f})"
        )

    klent_selfplay_onnx = models_dir / "model_klent_selfplay.onnx"
    klent_selfplay_wrapper: KlentSelfplayWrapper | None = (
        KlentSelfplayWrapper(export_net, export_klent_q_head, initial_klent_alpha, klent_cfg.beta)
        if (klent_exporter is not None and klent_cfg is not None and export_klent_q_head is not None)
        else None
    )
    if klent_exporter is not None and klent_selfplay_wrapper is not None:
        klent_exporter.export(
            klent_selfplay_wrapper,
            klent_selfplay_onnx, feature_dim, _fp16_sidecar(klent_selfplay_onnx))

    klent_trainer: KlentTrainer | None = None
    initial_cpo_gamma = float(cpo_cfg.kl_to_leader) if cpo_cfg is not None else 0.0
    if (
        resume_ckpt is not None
        and cpo_cfg is not None
        and isinstance(resume_ckpt.get("klent_state"), dict)
        and "current_kl_to_leader" in resume_ckpt["klent_state"]
    ):
        initial_cpo_gamma = float(resume_ckpt["klent_state"]["current_kl_to_leader"])
        if cpo_cfg.ess_target is not None:
            initial_cpo_gamma = min(
                cpo_cfg.kl_to_leader_max, max(cpo_cfg.kl_to_leader_min, initial_cpo_gamma)
            )

    def _active_cpo_gamma() -> float:
        if klent_trainer is not None:
            return float(klent_trainer.current_kl_to_leader)
        return initial_cpo_gamma

    cpo_fused_selfplay_onnx = models_dir / "model_cpo_fused_selfplay.onnx"
    cpo_fused_wrapper: FusedKlentCpoSelfplayWrapper | None = (
        FusedKlentCpoSelfplayWrapper(
            export_net, export_klent_q_head, export_cpo_heads,
            initial_klent_alpha, klent_cfg.beta, initial_cpo_gamma, cpo_cfg.follower_scales(),
        )
        if (use_fused_klent_cpo and klent_cfg is not None and export_klent_q_head is not None
            and cpo_cfg is not None and export_cpo_heads is not None)
        else None
    )

    def _export_cpo_fused_onnx(*, alpha: float | None = None, write_fp32: bool = True) -> None:
        if cpo_fused_exporter is None or cpo_fused_wrapper is None:
            return
        assert klent_cfg is not None and cpo_cfg is not None
        eff_alpha = initial_klent_alpha if alpha is None else float(alpha)
        cpo_fused_wrapper.set_hyperparams(eff_alpha, _active_cpo_gamma())
        cpo_fused_exporter.export(
            cpo_fused_wrapper, cpo_fused_selfplay_onnx, feature_dim,
            _fp16_sidecar(cpo_fused_selfplay_onnx), write_fp32=write_fp32,
        )

    _export_cpo_fused_onnx(alpha=initial_klent_alpha, write_fp32=not make_fp16)

    def _export_cpo_followers_onnx(*, alpha: float | None = None, write_fp32: bool = True) -> list[str]:
        if use_fused_klent_cpo or cpo_cfg is None or export_cpo_heads is None:
            return []
        paths: list[str] = []
        scales = cpo_cfg.follower_scales()
        gamma = _active_cpo_gamma()
        eff_alpha = (
            (initial_klent_alpha if alpha is None else float(alpha))
            if klent_cfg is not None
            else 0.0
        )
        for fi in range(cpo_cfg.num_followers):
            fp = models_dir / f"model_cpo_follower_{fi}.onnx"
            if klent_cfg is not None:
                wrapper: torch.nn.Module = KlentCpoFollowerSelfplayWrapper(
                    export_net, export_cpo_heads, fi,
                    alpha_i=eff_alpha * scales[fi],
                    beta=klent_cfg.beta,
                    kl_to_leader=gamma,
                )
            else:
                wrapper = PpoCpoFollowerSelfplayWrapper(export_net, export_cpo_heads, fi)
            cpo_exporters[fi].export(
                wrapper, fp, feature_dim, _fp16_sidecar(fp), write_fp32=write_fp32
            )
            paths.append(str(fp))
        return paths

    cpo_follower_onnx_paths = _export_cpo_followers_onnx(alpha=initial_klent_alpha)

    # Scheduling parameters (three-segment: hold → linear decay → zero).
    # heuristic_guidance lives at train.json's top level (it is a training
    # schedule, not a runtime selector). Runtime selectors stay in
    # heuristic.json and are loaded into train_config["heuristic"].
    if "heuristic_guidance" not in train_config:
        raise KeyError(
            "train_config missing top-level 'heuristic_guidance' block. "
            "Pipeline expects training.cli to load games/<id>/config/"
            "train.json's heuristic_guidance into train_config before "
            "invoking run_training_loop.")
    if "heuristic" not in train_config:
        raise KeyError(
            "train_config missing 'heuristic' block. Pipeline expects "
            "training.cli to load games/<id>/config/heuristic.json into "
            "train_config['heuristic'] before invoking run_training_loop.")
    guidance_cfg = train_config["heuristic_guidance"]
    heuristic_guidance_hold_steps = int(guidance_cfg["hold_steps"])
    heuristic_guidance_steps = int(guidance_cfg["steps"])
    heuristic_guidance_initial = float(guidance_cfg["initial_ratio"])
    heuristic_guidance_temperature = float(guidance_cfg["temperature"])
    heuristic_guidance_name = guidance_cfg["name"]
    guidance_until = guidance_cfg.get("until_win_rate")
    guidance_trigger_step: int | None = None
    if guidance_until is not None:
        if eval_every <= 0:
            raise ValueError(
                "heuristic_guidance.until_win_rate needs eval_every > 0: the "
                "trigger reads the eval win rate.")
        bench_names = {
            (b["name"] if isinstance(b, dict) and "name" in b else b)
            for b in (eval_benchmarks or [])
            if isinstance(b, str) or (isinstance(b, dict) and "name" in b)
        }
        if guidance_until["benchmark"] not in bench_names and guidance_until["benchmark"] not in (eval_benchmarks or []):
            raise ValueError(
                f"heuristic_guidance.until_win_rate.benchmark "
                f"{guidance_until['benchmark']!r} is not in eval_benchmarks {eval_benchmarks}.")
        if resume_ckpt is not None:
            guidance_trigger_step = resume_ckpt.get("guidance_trigger_step")
    heuristic_cfg = train_config["heuristic"]
    selectors = heuristic_cfg["selectors"]
    # training.eval_heuristic: this run's eval opponent instead of the game's
    # selectors.eval_vs_heuristic (e.g. a heuristic only one variant registers).
    selector_eval = train_cfg.get("eval_heuristic", selectors["eval_vs_heuristic"]["name"])
    if selector_eval not in heuristic_cfg["named"]:
        raise ValueError(
            f"training.eval_heuristic {selector_eval!r} is not in heuristic.json::named "
            f"({sorted(heuristic_cfg['named'])})")
    eval_constrained_temperature = float(selectors["eval_vs_heuristic"].get("temperature", 0.0))
    eval_free_temperature = eval_constrained_temperature
    training_filter_hold_steps = train_cfg.get("training_filter_hold_steps", 0)
    training_filter_steps = train_cfg.get("training_filter_steps", 0)
    training_filter_initial = train_cfg.get("training_filter_initial_ratio", 0.5)

    simulations_start = train_cfg.get("simulations_start", selfplay_profile.simulations)
    simulations_full = selfplay_profile.simulations

    # Playout cap randomization (KataGo): fixed full-search size replaces the
    # profile's simulations and the simulations_start ramp.
    playout_cap = train_cfg.get("playout_cap")
    if playout_cap is not None:
        keys = {"full_simulations", "fast_simulations", "full_search_prob"}
        if set(playout_cap) != keys:
            raise ValueError(f"training.playout_cap must have exactly {sorted(keys)}, got {sorted(playout_cap)}")
        if "simulations_start" in train_cfg:
            raise ValueError("training.playout_cap and training.simulations_start are mutually exclusive")
        sc_block = train_cfg.get("selfplay_concurrency")
        if not (sc_block and sc_block.get("enabled")):
            raise ValueError("training.playout_cap requires training.selfplay_concurrency.enabled=true")
        pc_full = int(playout_cap["full_simulations"])
        pc_fast = int(playout_cap["fast_simulations"])
        pc_prob = float(playout_cap["full_search_prob"])
        if not 0 < pc_fast < pc_full:
            raise ValueError(f"training.playout_cap needs 0 < fast_simulations < full_simulations, got {pc_fast}, {pc_full}")
        if not 0.0 < pc_prob < 1.0:
            raise ValueError(f"training.playout_cap.full_search_prob must be in (0, 1), got {pc_prob}")
        simulations_start = simulations_full = pc_full

    # Random / midgame starting positions for a share of the selfplay episodes.
    # Absent block (or episode_ratio 0) = disabled.
    opening_exploration = parse_opening_exploration(train_cfg, game_max_plies)
    midgame_start = parse_midgame_start(train_cfg, game_max_plies)
    _oe_ratio = 0.0 if opening_exploration is None else opening_exploration["episode_ratio"]
    _ms_ratio = 0.0 if midgame_start is None else midgame_start["episode_ratio"]
    if _oe_ratio + _ms_ratio > 1.0 + 1e-12:
        raise ValueError(
            f"training.opening_exploration.episode_ratio ({_oe_ratio}) + "
            f"training.midgame_start.episode_ratio ({_ms_ratio}) must be <= 1.0")
    if opening_exploration is not None and opening_exploration["episode_ratio"] == 0.0:
        opening_exploration = None
    if midgame_start is not None and midgame_start["episode_ratio"] == 0.0:
        midgame_start = None

    # Opponent pool — opt-in via train.json. Default off (mirror selfplay) so
    # adding the feature didn't change any existing game's training behavior.
    # If `opponent_pool_enabled` is set without `opponent_pool_self_ratio`
    # we still throw — partial config is a bug.
    opponent_pool_enabled = train_cfg.get("opponent_pool_enabled", False)
    if opponent_pool_enabled:
        opponent_pool_self_ratio = train_cfg["opponent_pool_self_ratio"]
    else:
        opponent_pool_self_ratio = 1.0  # unused; full mirror
    pool_cfg = parse_pool_config(
        train_cfg, (train_cfg.get("selfplay_concurrency") or {}).get("opponent_pool_max_distinct", 3))
    # Scores of a fresh run start empty even if an older run left the file behind.
    pool_state_path = models_dir / "opponent_pool.json"
    seat_ingest = pool_cfg.seat_ingest
    opponent_pool = OpponentPool(
        pool_cfg,
        json.loads(pool_state_path.read_text()) if resume_from and pool_state_path.exists() else None,
        models_dir=models_dir,
    )

    replay_buffer_size = int(train_cfg.get("replay_buffer_size",
                                            episodes_per_step * 50 * 20))
    replay_buffer: deque[tuple[list, list, list, list]] = deque(maxlen=replay_buffer_size)
    compact_dtype = parse_compact_replay(train_cfg)
    augmenter = parse_symmetry_augmentation(
        train_cfg, game_id, feature_dim=feature_dim, action_space=action_space, token_layout=token_layout)
    augment_rng = np.random.default_rng(seed + 17)
    if augmenter is not None:
        logger.info(f"Symmetry augmentation: {augmenter.count} board symmetries, one drawn per sampled example")

    selfplay_search = parse_selfplay_search(train_cfg)
    if not selfplay_search and selfplay_profile.search:
        selfplay_search = dict(selfplay_profile.search)
    # `ppo_cfg` was parsed earlier (before build_optimizer) so CPO heads join optimizer.
    ppo_trainer: PpoTrainer | None = None
    if ppo_cfg is not None:
        if selfplay_search:
            raise ValueError("training.selfplay_search does not apply to training.algorithm='ppo'")
        conflicts = [name for name, on in (
            ("playout_cap", playout_cap is not None),
            ("ema", ema_net is not None),
            ("score_breakdown_head", breakdown_head is not None),
            ("symmetry_augmentation", augmenter is not None),
            ("tail_solve_enabled (mcts.selfplay)", selfplay_profile.tail_solve_enabled),
        ) if on]
        if conflicts:
            raise ValueError(f"training.algorithm='ppo' does not support {conflicts}")
        guidance = train_config["heuristic_guidance"]
        if guidance["initial_ratio"] > 0 and (
                "until_win_rate" in guidance or guidance["steps"] != guidance["hold_steps"] + 1):
            raise ValueError(
                "training.algorithm='ppo': heuristic guidance (the supervised warm start) must end "
                "in one step (steps == hold_steps + 1, no until_win_rate); PPO cannot train on "
                "guided plies")
        sc_block = train_cfg.get("selfplay_concurrency")
        if not (sc_block and sc_block.get("enabled")):
            raise ValueError("training.algorithm='ppo' requires training.selfplay_concurrency.enabled=true")

        def _ppo_features(rows: list) -> torch.Tensor:
            if variable_token_dim:
                return torch.from_numpy(pad_token_rows(rows, variable_token_dim))
            if rows and isinstance(rows[0], np.ndarray):
                return torch.from_numpy(np.stack(rows, axis=0))
            return torch.from_numpy(np.asarray(rows, dtype=np.float32))

        ppo_trainer = PpoTrainer(
            ppo_cfg, num_players=num_players, action_space=action_space, device=device,
            features_to_tensor=_ppo_features,
            score_head=score_head, score_loss_weight=score_loss_weight,
            score_targets=(lambda ep, seat: score_margin_targets(
                ep["final_scores"], seat, num_players, score_scale, team_2v2=team_2v2)) if score_head is not None else None,
            devices=train_devices,
            variable_token_dim=variable_token_dim,
            amp_mode=str(train_cfg.get("on_policy_amp", train_cfg.get("ppo_amp", "auto"))),
            microbatch_cap=int(train_cfg.get(
                "on_policy_microbatch_size",
                train_cfg.get(
                    "ppo_microbatch_size",
                    512 if variable_token_dim > 0 else max(ppo_cfg.minibatch_size, 512),
                ),
            )),
            team_2v2=team_2v2)
        if resume_ckpt is not None and "ppo_state" in resume_ckpt:
            ppo_trainer.load_state_dict(resume_ckpt["ppo_state"], net)
            logger.info(f"Resume: PPO state restored (started at step {ppo_trainer.start_step})")
    ppo_search = ({"policy_sampling": True, "policy_sampling_temperature": ppo_cfg.policy_temperature}
                  if ppo_cfg is not None else {})
    if klent_cfg is not None:
        if selfplay_search:
            raise ValueError("training.selfplay_search does not apply to training.algorithm='klent'")
        conflicts = [name for name, on in (
            ("playout_cap", playout_cap is not None),
            ("score_breakdown_head", breakdown_head is not None),
            ("tail_solve_enabled (mcts.selfplay)", selfplay_profile.tail_solve_enabled),
        ) if on]
        if conflicts:
            raise ValueError(f"training.algorithm='klent' does not support {conflicts}")
        guidance = train_config["heuristic_guidance"]
        if guidance["initial_ratio"] > 0 and (
                "until_win_rate" in guidance or guidance["steps"] != guidance["hold_steps"] + 1):
            raise ValueError(
                "training.algorithm='klent': heuristic guidance (the supervised warm start) must end "
                "in one step (steps == hold_steps + 1, no until_win_rate); KLENT cannot train on "
                "guided plies")
        sc_block = train_cfg.get("selfplay_concurrency")
        if not (sc_block and sc_block.get("enabled")):
            raise ValueError("training.algorithm='klent' requires training.selfplay_concurrency.enabled=true")

        def _klent_features(rows: list) -> torch.Tensor:
            if variable_token_dim:
                return torch.from_numpy(pad_token_rows(rows, variable_token_dim))
            if rows and isinstance(rows[0], np.ndarray):
                return torch.from_numpy(np.stack(rows, axis=0))
            return torch.from_numpy(np.asarray(rows, dtype=np.float32))

        klent_trainer = KlentTrainer(
            klent_cfg, num_players=num_players, action_space=action_space, device=device,
            features_to_tensor=_klent_features,
            score_head=score_head, score_loss_weight=score_loss_weight,
            score_targets=(lambda ep, seat: score_margin_targets(
                ep["final_scores"], seat, num_players, score_scale, team_2v2=team_2v2)) if score_head is not None else None,
            devices=train_devices,
            variable_token_dim=variable_token_dim,
            amp_mode=str(train_cfg.get("on_policy_amp", train_cfg.get("klent_amp", "auto"))),
            microbatch_cap=int(train_cfg.get(
                "on_policy_microbatch_size",
                train_cfg.get(
                    "klent_microbatch_size",
                    512 if variable_token_dim > 0 else max(klent_cfg.minibatch_size, 512),
                ),
            )),
            augmenter=augmenter,
            augment_rng=augment_rng,
            team_2v2=team_2v2)
        if resume_ckpt is not None and "klent_state" in resume_ckpt:
            klent_trainer.load_state_dict(resume_ckpt["klent_state"])
            logger.info(
                f"Resume: KLENT state restored (kl_to_leader={klent_trainer.current_kl_to_leader:.4f})"
            )
    klent_search = {"policy_sampling": True, "policy_sampling_temperature": 1.0} if klent_cfg is not None else {}
    az_use_amp = resolve_amp_mode(
        device,
        amp_mode=str(train_cfg.get("alphazero_amp", train_cfg.get("on_policy_amp", "auto"))),
        label="AlphaZero",
    )
    az_mb_cap = max(1, int(train_cfg.get("alphazero_microbatch_size", 256)))

    if resume_from and ppo_trainer is None and klent_trainer is None:
        buf_path = resolve_buffer_load_path(resume_from, REPLAY_BUFFER_FILENAME)
        if resume_buffer:
            replay_buffer.extend(
                load_replay_buffer(
                    buf_path,
                    maxlen=replay_buffer_size,
                    expected_step=start_step - 1,
                    game_id=game_id,
                    feature_dim=feature_dim,
                    variable_token_dim=variable_token_dim,
                    action_space=action_space,
                    num_players=num_players,
                    compact_dtype=compact_dtype,
                    has_score_target=score_head is not None,
                    has_breakdown_target=breakdown_head is not None,
                    breakdown_categories=breakdown_categories,
                    has_q_target=(klent_q_head is not None),
                )
            )
        elif buf_path.exists():
            logger.info(
                f"Resume: --no-resume-buffer set; skipping saved {buf_path} "
                f"(starting with empty replay buffer)"
            )

    # Belief net plumbing (Plan §2.2 / §2.3). Activated only when the game
    # registers a belief feature extractor AND a 'belief' block is present
    # (CLI loads games/<id>/config/belief.json into train_config["belief"]).
    # Capability-driven — no runtime branch on game id.
    import dinoboard_engine as _engine
    meta = _engine.game_metadata(game_id)
    belief_enabled = meta["has_belief_extractor"] and "belief" in train_config
    opponent_pool.belief_enabled = belief_enabled
    has_guided_mcts_steps = heuristic_guidance_initial > 0 and (
        guidance_until is not None or heuristic_guidance_steps > 0
    )
    require_pv_replay = (ppo_trainer is None and klent_trainer is None) or has_guided_mcts_steps
    pv_target_replay_ratio, belief_target_replay_ratio, static_train_batches = parse_replay_schedule(
        train_cfg,
        require_pv=require_pv_replay,
        require_belief=belief_enabled,
    )
    pv_replay_debt = (
        float(resume_ckpt.get("pv_replay_debt", 0.0))
        if (resume_ckpt is not None and pv_target_replay_ratio is not None)
        else 0.0
    )
    belief_replay_debt = 0.0
    warned_high_playout_cap_reuse = False
    if pv_target_replay_ratio is not None or belief_target_replay_ratio is not None:
        override_note = (
            f" (overrides static train_batches_per_step={static_train_batches})"
            if static_train_batches is not None
            else ""
        )
        logger.info(
            f"Replay schedule: target_replay_ratio={pv_target_replay_ratio}, "
            f"belief_target_replay_ratio={belief_target_replay_ratio}{override_note}"
        )
    belief_net = None
    belief_optimizer = None
    belief_buffer: deque[tuple] | None = None  # lists, or ndarrays under compact_replay
    belief_lr_schedule = None
    belief_batch_size = 1024
    belief_batches_per_step = static_train_batches or 1
    belief_class_count = meta["belief_logit_count"]  # (N-1) * K — used for shape check
    current_belief_model_path = ""
    if belief_enabled:
        belief_cfg = train_config["belief"]
        belief_in = meta["belief_feature_dim"]
        belief_out = meta["belief_logit_count"]
        belief_net = create_belief_model_from_config(
            belief_cfg, input_dim=belief_in, output_dim=belief_out,
            # Each present only when the extractor declares one.
            entity_layout=meta.get("belief_entity_layout"),
            sequence_layout=meta.get("belief_sequence_layout"),
        ).to(device)
        b_train = belief_cfg["training"]
        # Belief training schedule mirrors PV — see find_belief_config: PV-side
        # knobs (batch_size / batches_per_step / lr_schedule / lr / weight_decay)
        # are forbidden in belief.json::training so the two networks can't
        # quietly fork. Only `loss` (belief-specific kind) is read here.
        belief_lr_init = learning_rate
        belief_lr_schedule = lr_schedule
        belief_batch_size = batch_size
        belief_batches_per_step = static_train_batches or 1
        belief_loss_kind = str(b_train["loss"])
        belief_weight_decay = weight_decay
        belief_params = list(belief_net.parameters())
        belief_optimizer = torch.optim.AdamW(
            belief_params,
            lr=belief_lr_init,
            weight_decay=belief_weight_decay,
            fused=_supports_fused_adamw([{"params": belief_params}]),
        )
        belief_exporter = FastOnnxExporter(export_belief_onnx, make_fp16=False)
        belief_has_split = hasattr(belief_net, "encode_position_flat") and hasattr(belief_net, "step_from_encoded")
        belief_enc_exporter = (
            FastOnnxExporter(export_belief_encoder_onnx, make_fp16=False) if belief_has_split else None
        )
        belief_step_exporter = (
            FastOnnxExporter(export_belief_step_onnx, make_fp16=False) if belief_has_split else None
        )

        def _export_belief_with_sidecars(target_path: Path) -> None:
            assert belief_exporter is not None
            belief_exporter.export(belief_net, target_path, belief_in)
            if belief_enc_exporter is not None and belief_step_exporter is not None:
                belief_enc_exporter.export(belief_net, Path(str(target_path) + ".enc.onnx"), belief_in)
                belief_step_exporter.export(belief_net, Path(str(target_path) + ".step.onnx"), belief_in)
        belief_buffer = deque(maxlen=replay_buffer_size)
        belief_expected_step = start_step - 1
        if resume_belief_path is not None:
            b_ckpt = torch.load(str(resume_belief_path), map_location="cpu", weights_only=False)
            belief_net.load_state_dict(b_ckpt["model_state_dict"])
            belief_optimizer.load_state_dict(b_ckpt["optimizer_state_dict"])
            belief_expected_step = int(b_ckpt.get("step", start_step - 1))
            if belief_target_replay_ratio is not None:
                belief_replay_debt = float(b_ckpt.get("belief_replay_debt", 0.0))
            logger.info(
                f"Resume: belief restored from {resume_belief_path} "
                f"(last step={b_ckpt.get('step', '?')})"
            )
        elif resume_from:
            logger.warning(
                f"Resume: no belief_checkpoint.pt at {resume_from}; belief net "
                f"reinitialized from scratch (PV continues from its checkpoint)."
            )
        elif init_from:
            init_belief_path = Path(init_from).parent / "belief_checkpoint.pt"
            if init_belief_path.exists():
                b_ckpt = torch.load(str(init_belief_path), map_location="cpu", weights_only=False)
                belief_net.load_state_dict(b_ckpt["model_state_dict"])
                logger.info(
                    f"Initialized belief weights from {init_belief_path} "
                    f"(last step={b_ckpt.get('step', '?')}, optimizer state reset)"
                )
        if resume_from:
            b_buf_path = resolve_buffer_load_path(resume_from, BELIEF_BUFFER_FILENAME)
            if resume_buffer:
                belief_buffer.extend(
                    load_belief_buffer(
                        b_buf_path,
                        maxlen=replay_buffer_size,
                        expected_step=belief_expected_step,
                        game_id=game_id,
                        belief_in=belief_in,
                        belief_out=belief_out,
                        num_players=num_players,
                    )
                )
            elif b_buf_path.exists():
                logger.info(
                    f"Resume: --no-resume-buffer set; skipping saved {b_buf_path} "
                    f"(starting with empty belief buffer)"
                )
        # Initial export so the next step's selfplay can use the net via path.
        # Random-init for fresh runs; restored weights on resume — either way
        # the file reflects belief_net's current state_dict.
        belief_init_path = models_dir / "belief_init.onnx"
        _export_belief_with_sidecars(belief_init_path)
        current_belief_model_path = str(belief_init_path)
        # Per-opp character count K (kCharacterCount in C++).
        # logit_count = (N-1) * K, so K = logit_count // (N-1).
        belief_K = belief_out // max(1, num_players - 1) if num_players > 1 else belief_out
        logger.info(
            f"  belief: enabled (input_dim={belief_in}, logits={belief_out}, "
            f"K={belief_K}, batch={belief_batch_size}, "
            f"batches/step={belief_batches_per_step})"
        )
    else:
        belief_exporter = None
        belief_K = 0
        belief_loss_kind = "ce"
        logger.info(f"  belief: disabled (no extractor or no 'belief' block)")

    logger.info(f"Starting training: game={game_id}, steps={steps}, episodes/step={episodes_per_step}")
    if guidance_until is not None:
        logger.info(
            f"  heuristic_guidance: initial_ratio={heuristic_guidance_initial} until "
            f"{guidance_until['benchmark']} win_rate >= {guidance_until['threshold']} "
            f"(min hold {heuristic_guidance_hold_steps}, max hold "
            f"{guidance_until['max_hold_steps']}), then decay over "
            f"{guidance_until['decay_steps']} steps; triggered at={guidance_trigger_step}"
        )
    else:
        logger.info(
            f"  heuristic_guidance: hold={heuristic_guidance_hold_steps}, "
            f"decay_end={heuristic_guidance_steps}, initial_ratio={heuristic_guidance_initial}"
        )
    logger.info(
        f"  training_filter: hold={training_filter_hold_steps}, "
        f"decay_end={training_filter_steps}, initial_ratio={training_filter_initial}"
    )
    logger.info(f"  simulations: start={simulations_start}, full={simulations_full}")
    logger.info(f"  uct2_arrival_visits: selfplay={selfplay_profile.uct2_arrival_visits}, "
                f"eval={eval_profile.uct2_arrival_visits} "
                f"(mcts_pv heuristics are pinned to False, whatever this is)")
    logger.info(
        f"  temperature_schedule (selfplay): "
        f"enabled={selfplay_profile.temperature_schedule_enabled}, "
        f"initial={selfplay_profile.temperature_initial}, "
        f"final={selfplay_profile.temperature_final}, "
        f"halflife_plies={selfplay_profile.temperature_halflife_plies} "
        f"(fallback temperature={selfplay_profile.temperature})")
    logger.info(
        f"  root noise (selfplay): dirichlet_alpha={selfplay_profile.dirichlet_alpha}, "
        f"dirichlet_total_alpha={selfplay_profile.dirichlet_total_alpha}, "
        f"shaped={selfplay_profile.dirichlet_shaped}, "
        f"epsilon={selfplay_profile.dirichlet_epsilon}, "
        f"first_n_plies={selfplay_profile.dirichlet_on_first_n_plies}")
    logger.info(
        f"  root_policy_temperature (selfplay): "
        f"initial={selfplay_profile.root_policy_temperature_initial}, "
        f"final={selfplay_profile.root_policy_temperature_final}, "
        f"halflife_plies={selfplay_profile.root_policy_temperature_halflife_plies}")
    logger.info(f"  opening_exploration: {opening_exploration or 'disabled'}")
    logger.info(f"  midgame_start: {midgame_start or 'disabled'}")
    logger.info(f"  selfplay_search: {selfplay_search or 'puct'}")
    _algo_desc = ("ppo " + str(ppo_cfg) if ppo_cfg is not None
                  else ("klent " + str(klent_cfg) if klent_cfg is not None else "alphazero"))
    logger.info(
        f"  algorithm: {_algo_desc}"
        + (f" [devices={[str(d) for d in ppo_trainer.devices]}, amp={'bf16' if ppo_trainer.use_amp else 'fp32'}, "
           f"bucketed={ppo_trainer.variable_token_dim > 0}, microbatch_cap={ppo_trainer.microbatch_cap}]"
           if ppo_trainer is not None else
           (f" [devices={[str(d) for d in klent_trainer.devices]}, amp={'bf16' if klent_trainer.use_amp else 'fp32'}, "
            f"bucketed={klent_trainer.variable_token_dim > 0}, microbatch_cap={klent_trainer.microbatch_cap}]"
            if klent_trainer is not None else
            f" [amp={'bf16' if az_use_amp else 'fp32'}, bucketed={variable_token_dim > 0}, microbatch_cap={az_mb_cap}]"))
    )
    logger.info(f"  tail_solve (selfplay): enabled={selfplay_profile.tail_solve_enabled}")
    logger.info(f"  opponent_selection (selfplay): {selfplay_profile.opponent_selection}")
    logger.info(
        f"  opponent_pool: enabled={opponent_pool_enabled}, "
        f"self_ratio={opponent_pool_self_ratio}"
        + (f", {pool_cfg}, scores restored for {len(opponent_pool.scores)} checkpoints"
           if opponent_pool_enabled else "")
    )
    logger.info(
        f"  replay_buffer: maxlen={replay_buffer_size}, "
        f"storage={'compact/' + compact_dtype.name if compact_dtype is not None else 'lists'}"
        + (f", restored={len(replay_buffer)}" if resume_from else "")
    )
    logger.info(f"  score_head: {score_head_cfg if score_head is not None else 'disabled'}")
    logger.info(f"  score_breakdown_head: "
                f"{breakdown_head_cfg if breakdown_head is not None else 'disabled'}"
                + (f" ({breakdown_categories} categories per seat)" if breakdown_head is not None else ""))
    logger.info(f"  ema: {ema_cfg if ema_net is not None else 'disabled'}")
    if lr_schedule:
        logger.info(f"  lr_schedule: {lr_schedule} (base_lr={learning_rate})")
    else:
        logger.info(f"  lr: {learning_rate} (constant)")

    # Persistent worker pool — kept alive across all steps so we don't
    # spawn N×steps×3 processes per run (the old per-step
    # ProcessPoolExecutor was a stability risk on WSL where worker
    # processes occasionally SIGSEGV/SIGKILL during teardown).
    _sc_cfg = sc_cfg_effective
    pool_workers = max_workers
    worker_pool = PersistentPool(pool_workers)

    async_sp_enabled = bool(
        ppo_async_selfplay
        and (ppo_trainer is not None or klent_trainer is not None)
        and _sc_cfg.get("enabled", False)
    )
    if ppo_async_selfplay and not async_sp_enabled:
        logger.warning(
            "training.async_selfplay=true requires algorithm in ('ppo', 'klent') and "
            "selfplay_concurrency.enabled=true; running synchronous selfplay"
        )
    async_sp_pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="on_policy_async_sp")
        if async_sp_enabled else None
    )
    async_slot_dir = models_dir / "async_slots"
    async_slot_idx: dict[str, int] = {}

    def _alloc_async_slot(prefix: str) -> Path:
        async_slot_dir.mkdir(parents=True, exist_ok=True)
        idx = async_slot_idx.get(prefix, 0)
        slot_path = async_slot_dir / f"{prefix}_{idx}.onnx"
        async_slot_idx[prefix] = 1 - idx
        return slot_path

    def _publish_to_slot(onnx_path: str, slot_path: Path | None) -> str:
        infer_path = inference_model(onnx_path, use_cache=True)
        if slot_path is None:
            return infer_path
        tmp_path = slot_path.with_name(slot_path.name + ".tmp")
        shutil.copy2(infer_path, tmp_path)
        os.replace(tmp_path, slot_path)
        return str(slot_path)

    def publish_infer_model(onnx_path: str, prefix: str = "slot") -> str:
        """Return an inference model path safe for background selfplay.
        When async selfplay is enabled, copies into per-prefix ping-pong slots so
        the next step's export never overwrites a file ORT is currently reading."""
        slot_path = _alloc_async_slot(prefix) if async_sp_enabled else None
        return _publish_to_slot(onnx_path, slot_path)

    def publish_infer_models_batch(items: list[tuple[str, str]]) -> list[str]:
        """Publish multiple `(onnx_path, prefix)` models, parallelizing FP16
        conversion across threads while preserving deterministic slot indices."""
        if not items:
            return []
        planned = [
            (onnx_path, _alloc_async_slot(prefix) if async_sp_enabled else None)
            for onnx_path, prefix in items
        ]
        if inference_precision == "fp16" and len(planned) >= 2:
            with ThreadPoolExecutor(max_workers=min(4, len(planned))) as ex:
                futs = [ex.submit(_publish_to_slot, p, sp) for p, sp in planned]
                return [f.result() for f in futs]
        return [_publish_to_slot(p, sp) for p, sp in planned]

    active_infer_model_path = publish_infer_model(current_model_path, prefix="slot")
    active_cpo_fused_infer_path = (
        publish_infer_model(str(cpo_fused_selfplay_onnx), prefix="cpo_fused_slot")
        if use_fused_klent_cpo else ""
    )
    active_klent_infer_model_path = (
        publish_infer_model(str(klent_selfplay_onnx), prefix="klent_slot")
        if (not use_fused_klent_cpo and klent_cfg is not None and export_klent_q_head is not None) else ""
    )
    def _publish_cpo_followers(onnx_paths: list[str]) -> list[str]:
        return [
            publish_infer_model(p, prefix=f"cpo_f{fi}_slot")
            for fi, p in enumerate(onnx_paths)
        ]

    active_cpo_follower_infer_paths = _publish_cpo_followers(cpo_follower_onnx_paths)
    if async_sp_enabled:
        logger.info(
            f"  async_selfplay: enabled (1-step lag, train_devices={[str(d) for d in train_devices]}, "
            f"selfplay_devices={sp_cuda_indices}, disjoint={devices_disjoint})"
        )

    # Concurrent (single-process, multi-thread, shared-ONNX) eval routing. When
    # selfplay_concurrency is on, eval goes through the batched C++
    # bindings (run_concurrent_arena_batch / run_concurrent_eval_vs_heuristic_
    # batch) instead of the ProcessPool — one shared ONNX session per distinct
    # model rather than one stack per fork worker. num_threads can be large
    # (shared session, no per-thread ONNX cost), so it tracks selfplay
    # parallelism, NOT the memory-capped process-pool width. None → legacy
    # ProcessPool path (also used for constrained eval, which the batched
    # binding doesn't support).
    if _sc_cfg.get("enabled", False):
        _ev_eval = _sc_cfg["evaluator"]
        _orig_sc = train_cfg.get("selfplay_concurrency") or {}
        _orig_ev = _orig_sc.get("evaluator") or {}
        # Synchronous periodic eval runs with async selfplay paused, so use all
        # configured training + selfplay CUDA GPUs (even under explicit CLI
        # --train-devices 0,1,2 --devices 3 split) and allow eval_leaf_batch_size.
        _eval_provs = [str(p).lower() for p in (_ev_eval.get("providers", []) or [])]
        _uses_cuda_ep = any("cuda" in p or "tensorrt" in p for p in _eval_provs)
        if _uses_cuda_ep:
            _train_gpu_ids = [
                int(d.index) for d in train_devices if d.type == "cuda" and d.index is not None
            ]
            _eval_devices = sorted({*_train_gpu_ids, *(int(d) for d in ev_devices_orig)})
        else:
            _eval_devices = list(ev_devices_orig) if ev_devices_orig else list(_ev_eval.get("devices", []))
        _eval_nit = int(_orig_ev.get("num_inference_threads", _ev_eval["num_inference_threads"]))
        if _eval_devices:
            _n_ev = len(_eval_devices)
            if len(ev_devices_orig) < _n_ev:
                _eval_nit = max(_eval_nit, 2 * _n_ev)
            if _eval_nit < _n_ev or _eval_nit % _n_ev != 0:
                _eval_nit = max(_n_ev, ((_eval_nit + _n_ev - 1) // _n_ev) * _n_ev)
        _eval_lbs = int(_sc_cfg.get("eval_leaf_batch_size", _sc_cfg["leaf_batch_size"]))
        _eval_threads = min(max_workers, max(1, eval_games)) if eval_games > 0 else max_workers
        _eval_max_q = max(int(_ev_eval["max_queue_size"]), _eval_threads * _eval_lbs * 2)
        concurrent_eval_cfg = {
            "num_threads": _eval_threads,
            "batch_size": int(_ev_eval["batch_size"]),
            "batch_timeout_us": int(_ev_eval["batch_timeout_us"]),
            "max_queue_size": _eval_max_q,
            "intra_op_num_threads": int(_ev_eval["intra_op_num_threads"]),
            "num_inference_threads": _eval_nit,
            "providers": list(_ev_eval.get("providers", []) or []),
            "devices": _eval_devices,
            "leaf_batch_size": _eval_lbs,
        }
    else:
        concurrent_eval_cfg = None

    # Benchmark transparency: state once what eval searches with. The
    # heuristic opponent is resolved only when a heuristic benchmark will run.
    logger.info(f"  eval: benchmarks={eval_benchmarks or []}, every={eval_every} steps, "
                f"games={eval_games}")
    if eval_every > 0:
        vs_heuristic = any(b in ("heuristic_constrained", "heuristic_free")
                           for b in (eval_benchmarks or []))
        eval_setup = eval_benchmark_setup(
            game_id, eval_profile, selector_eval if vs_heuristic else None,
            eval_constrained_temperature,
            concurrent_eval_cfg["leaf_batch_size"] if concurrent_eval_cfg is not None else 1)
        logger.info(f"  eval candidate (mcts profile 'eval'): "
                    f"{eval_setup['candidate']}")
        if vs_heuristic:
            logger.info(f"  eval heuristic opponent (heuristic.json selector "
                        f"'eval_vs_heuristic'): {eval_setup['heuristic_opponent']}")

    # Graceful stop: finish the current step (incl. eval + checkpoint), then
    # exit. SIGINT alone is not enough — a process started with `cmd &` from a
    # non-interactive shell inherits SIGINT ignored and Python keeps it so.
    stop_signal: list[int] = []
    previous_handlers = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, lambda s, _f: stop_signal.append(s))

    def _compute_step_schedules(target_step: int, trigger_step: int | None):
        if guidance_until is None:
            h_ratio = compute_schedule_ratio(
                target_step,
                heuristic_guidance_steps,
                heuristic_guidance_initial,
                hold_steps=heuristic_guidance_hold_steps,
            )
            new_trigger = trigger_step
        else:
            new_trigger = trigger_step
            if new_trigger is None and target_step > guidance_until["max_hold_steps"]:
                new_trigger = target_step - 1
            h_ratio = adaptive_guidance_ratio(
                target_step, new_trigger, heuristic_guidance_initial,
                int(guidance_until["decay_steps"]))
        f_ratio = compute_schedule_ratio(
            target_step,
            training_filter_steps,
            training_filter_initial,
            hold_steps=training_filter_hold_steps,
        )
        sim_frac = min(1.0, target_step / max(1, steps * 0.3))
        sims = int(simulations_start + (simulations_full - simulations_start) * sim_frac)
        return h_ratio, f_ratio, sims, new_trigger

    def _build_selfplay_cfg(target_step: int, h_ratio: float, f_ratio: float, sims: int) -> tuple[dict[str, Any], bool]:
        eff_filter = f_ratio if selfplay_profile.ai_use_action_filter else 0.0
        cfg_d = profile_as_dict(selfplay_profile)
        cfg_d["simulations"] = sims
        cfg_d["max_game_plies"] = game_max_plies
        cfg_d["heuristic_guidance_ratio"] = h_ratio
        # Selfplay heuristic branch uses guidance temperature (high = diverse
        # exploration during warm period). Eval vs heuristic uses the
        # eval_vs_heuristic selector's temperature (low = strength benchmark).
        cfg_d["heuristic_temperature"] = heuristic_guidance_temperature
        cfg_d["heuristic_selector"] = heuristic_guidance_name
        cfg_d["training_filter_ratio"] = eff_filter
        cfg_d["belief_model_path"] = current_belief_model_path
        cfg_d["safe_mode"] = safe_mode
        if playout_cap is not None:
            cfg_d["fast_simulations"] = pc_fast
            cfg_d["full_search_prob"] = pc_prob
        if opening_exploration is not None:
            cfg_d["opening_exploration"] = opening_exploration
        if midgame_start is not None:
            cfg_d["midgame_start"] = midgame_start
        is_ppo_step = ppo_trainer is not None and h_ratio == 0.0
        is_klent_step = klent_trainer is not None and h_ratio == 0.0
        cfg_d["search"] = ppo_search if is_ppo_step else (klent_search if is_klent_step else selfplay_search)
        if _sc_cfg:
            cfg_d["selfplay_concurrency"] = _sc_cfg
        # On-policy trainers (PPO / KLENT / CPO) always benefit from C++ compact
        # ndarray transfer (eliminating tens of millions of PyFloat allocations
        # per step) even when off-policy `compact_replay` is not configured.
        cfg_d["compact_samples"] = True
        cfg_d["compact_fp16"] = bool(compact_dtype == np.float16)
        return cfg_d, is_ppo_step, is_klent_step

    def _run_sp_timed(
        infer_path: str,
        target_step: int,
        sp_cfg: dict[str, Any],
        pool_sel,
        cpo_follower_paths: list[str] | None = None,
        *,
        fused_cpo: bool = False,
    ):
        t_s = time.perf_counter()
        eff_pool_paths = [
            (inference_model(pv, use_cache=True), b) for pv, b in pool_sel.paths
        ]
        if fused_cpo and cpo_cfg is not None:
            n_leader, f_counts = split_cpo_episodes(episodes_per_step, cpo_cfg)
            cpo_rng = random.Random(seed + target_step * 10000)
            has_pool = bool(opponent_pool_enabled and eff_pool_paths)
            cpo_aids: list[int] = [-1] * n_leader
            cpo_omodes: list[int] = [
                1 if (has_pool and cpo_rng.random() >= opponent_pool_self_ratio) else 0
                for _ in range(n_leader)
            ]
            for fi, f_n in enumerate(f_counts):
                if f_n <= 0:
                    continue
                cpo_aids.extend([fi] * f_n)
                if cpo_cfg.matchup_mode == "mirror":
                    cpo_omodes.extend([0] * f_n)
                else:
                    cpo_omodes.extend(
                        2 if (cpo_rng.random() >= cpo_cfg.follower_self_ratio) else 0
                        for _ in range(f_n)
                    )
            fused_heads = 1 + cpo_cfg.num_followers
            total_n = len(cpo_aids)
            sp_sc = sp_cfg.get("selfplay_concurrency") or {}
            sp_ev = sp_sc.get("evaluator") or {}
            sp_ev_devs = list(sp_ev.get("devices") or [])
            if sp_sc.get("enabled", False) and len(sp_ev_devs) >= 2 and total_n >= 2:
                n_sp_devs = min(len(sp_ev_devs), total_n)
                dev_workers = max(1, max_workers // n_sp_devs)
                orig_ith = int(sp_ev.get("num_inference_threads", 4))
                dev_ith = max(1, orig_ith // n_sp_devs) if orig_ith > 4 else max(1, orig_ith)

                def _fused_dev_worker(di: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                    s0 = (di * total_n) // n_sp_devs
                    s1 = ((di + 1) * total_n) // n_sp_devs
                    dev_sp_cfg = copy.deepcopy(sp_cfg)
                    dev_ev = dev_sp_cfg["selfplay_concurrency"]["evaluator"]
                    dev_ev["devices"] = [sp_ev_devs[di]]
                    dev_ev["num_inference_threads"] = dev_ith
                    dev_ev["disable_cuda_graph"] = True
                    return run_selfplay_batch(
                        game_id, infer_path, s1 - s0, seed + target_step * 10000 + s0,
                        dev_sp_cfg, dev_workers, pool_paths=eff_pool_paths,
                        num_players=num_players, pool_enabled=opponent_pool_enabled,
                        self_ratio=opponent_pool_self_ratio, pool=None,
                        fused_num_heads=fused_heads,
                        episode_cpo_agent_ids=cpo_aids[s0:s1],
                        episode_cpo_opp_modes=cpo_omodes[s0:s1],
                    )

                with ThreadPoolExecutor(max_workers=n_sp_devs, thread_name_prefix="cpo_sp_gpu") as ex:
                    shard_outs = [f.result() for f in [ex.submit(_fused_dev_worker, i) for i in range(n_sp_devs)]]
                all_eps: list[dict[str, Any]] = []
                stats = dict(shard_outs[0][1])
                stats["n_self"] = sum(int(st["n_self"]) for _, st in shard_outs)
                stats["n_pool"] = sum(int(st["n_pool"]) for _, st in shard_outs)
                stats["dropped"] = sum(int(st["dropped"]) for _, st in shard_outs)
                stats["n_self_workers"] = sum(int(st["n_self_workers"]) for _, st in shard_outs)
                stats["n_pool_workers"] = sum(int(st["n_pool_workers"]) for _, st in shard_outs)
                for eps_i, _ in shard_outs:
                    all_eps.extend(eps_i)
                return all_eps, stats, time.perf_counter() - t_s

            eps, stats = run_selfplay_batch(
                game_id, infer_path, total_n,
                seed + target_step * 10000, sp_cfg, max_workers,
                pool_paths=eff_pool_paths, num_players=num_players,
                pool_enabled=opponent_pool_enabled,
                self_ratio=opponent_pool_self_ratio,
                pool=worker_pool,
                fused_num_heads=fused_heads,
                episode_cpo_agent_ids=cpo_aids,
                episode_cpo_opp_modes=cpo_omodes,
            )
            return eps, stats, time.perf_counter() - t_s
        if cpo_cfg is not None and cpo_follower_paths:
            n_leader, f_counts = split_cpo_episodes(episodes_per_step, cpo_cfg)
            leader_opp_pool = [(infer_path, current_belief_model_path)]
            # Canonical job list: (-1=Leader, 0..K-1=Followers).
            cpo_jobs: list[tuple[int, str, int, int, list[tuple[str, str]], bool, float, bool]] = [
                (
                    -1, infer_path, n_leader, seed + target_step * 10000,
                    eff_pool_paths, opponent_pool_enabled, opponent_pool_self_ratio, False,
                )
            ]
            for fi, f_n in enumerate(f_counts):
                if f_n <= 0:
                    continue
                f_seed = seed + target_step * 10000 + (fi + 1) * 1000
                if cpo_cfg.matchup_mode == "mirror":
                    cpo_jobs.append((fi, cpo_follower_paths[fi], f_n, f_seed, [], False, 1.0, False))
                else:
                    cpo_jobs.append((
                        fi, cpo_follower_paths[fi], f_n, f_seed,
                        leader_opp_pool, True, cpo_cfg.follower_self_ratio, True,
                    ))

            sp_sc = sp_cfg.get("selfplay_concurrency") or {}
            sp_ev = sp_sc.get("evaluator") or {}
            sp_ev_devs = list(sp_ev.get("devices") or [])

            results_by_aid: dict[int, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
            if sp_sc.get("enabled", False) and len(sp_ev_devs) >= 2 and len(cpo_jobs) >= 2:
                # Parallel multi-GPU CPO dispatch: bind each selfplay GPU to its own
                # single-device ORT session and dynamically pull CPO agent jobs from a
                # queue, avoiding cross-GPU session overhead and batch dilution.
                job_q: queue.Queue = queue.Queue()
                for job in cpo_jobs:
                    job_q.put(job)
                n_sp_devs = min(len(sp_ev_devs), len(cpo_jobs))
                dev_workers = max(1, max_workers // n_sp_devs)
                orig_ith = int(sp_ev.get("num_inference_threads", 4))
                dev_ith = max(1, orig_ith // n_sp_devs) if orig_ith > 4 else max(1, orig_ith)

                def _dev_worker(dev_id: int) -> list[tuple[int, list[dict[str, Any]], dict[str, Any]]]:
                    dev_sp_cfg = copy.deepcopy(sp_cfg)
                    dev_ev = dev_sp_cfg["selfplay_concurrency"]["evaluator"]
                    dev_ev["devices"] = [dev_id]
                    dev_ev["num_inference_threads"] = dev_ith
                    # Multiple single-device ORT evaluators run concurrently across
                    # GPUs in this ThreadPoolExecutor; disable ORT CUDA Graph capture
                    # (which uses cudaStreamCaptureModeGlobal and conflicts with
                    # concurrent CUDA/cuBLAS calls & cudaGraphExecDestroy on peer GPUs).
                    dev_ev["disable_cuda_graph"] = True
                    done: list[tuple[int, list[dict[str, Any]], dict[str, Any]]] = []
                    while True:
                        try:
                            aid, mp, ne, sd, pp, pe, sr, oil = job_q.get_nowait()
                        except queue.Empty:
                            break
                        eps_j, st_j = run_selfplay_batch(
                            game_id, mp, ne, sd, dev_sp_cfg, dev_workers,
                            pool_paths=pp, num_players=num_players,
                            pool_enabled=pe, self_ratio=sr, pool=None)
                        for ep in eps_j:
                            ep["cpo_agent_id"] = aid
                            ep["cpo_opp_is_leader"] = oil
                        done.append((aid, eps_j, st_j))
                    return done

                with ThreadPoolExecutor(max_workers=n_sp_devs, thread_name_prefix="cpo_sp_gpu") as ex:
                    futs = [ex.submit(_dev_worker, d) for d in sp_ev_devs[:n_sp_devs]]
                    for fut in futs:
                        for aid, eps_j, st_j in fut.result():
                            results_by_aid[aid] = (eps_j, st_j)
            else:
                for aid, mp, ne, sd, pp, pe, sr, oil in cpo_jobs:
                    eps_j, st_j = run_selfplay_batch(
                        game_id, mp, ne, sd, sp_cfg, max_workers,
                        pool_paths=pp, num_players=num_players,
                        pool_enabled=pe, self_ratio=sr, pool=worker_pool)
                    for ep in eps_j:
                        ep["cpo_agent_id"] = aid
                        ep["cpo_opp_is_leader"] = oil
                    results_by_aid[aid] = (eps_j, st_j)

            # Reassemble in canonical deterministic order [-1, 0, ..., K-1].
            all_eps: list[dict[str, Any]] = []
            _, stats = results_by_aid[-1]
            total_self = 0
            total_pool = 0
            total_dropped = 0
            for job in cpo_jobs:
                aid = job[0]
                eps_j, st_j = results_by_aid[aid]
                all_eps.extend(eps_j)
                total_self += int(st_j["n_self"])
                total_pool += int(st_j["n_pool"])
                total_dropped += int(st_j["dropped"])

            stats["n_self"] = total_self
            stats["n_pool"] = total_pool
            stats["dropped"] = total_dropped
            return all_eps, stats, time.perf_counter() - t_s

        eps, stats = run_selfplay_batch(
            game_id, infer_path, episodes_per_step,
            seed + target_step * 10000, sp_cfg, max_workers,
            pool_paths=eff_pool_paths, num_players=num_players,
            pool_enabled=opponent_pool_enabled,
            self_ratio=opponent_pool_self_ratio,
            pool=worker_pool)
        return eps, stats, time.perf_counter() - t_s

    pending_sp: tuple[int, Any, Any, float, float, int, bool, bool] | None = None
    is_burgundy = game_id.startswith("burgundy")
    burgundy_telem_every = int(train_cfg.get("checkpoint_every", runtime_cfg.get("checkpoint_every", 0)) or 25)
    prev_was_klent_step = bool(
        start_step > 1
        and klent_trainer is not None
        and _compute_step_schedules(start_step - 1, guidance_trigger_step)[0] == 0.0
    )

    try:
        for step in range(start_step, steps + 1):
            t0 = time.perf_counter()

            current_lr = compute_lr(step, steps, learning_rate, lr_schedule)
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr

            was_async = False
            if pending_sp is not None and pending_sp[0] == step:
                _, fut, pool_selection, heuristic_ratio, filter_ratio, current_sims, ppo_step, klent_step = pending_sp
                pending_sp = None
                t_wait0 = time.perf_counter()
                episodes, sp_stats, selfplay_elapsed = fut.result()
                sp_wait_elapsed = time.perf_counter() - t_wait0
                was_async = True
            else:
                prev_trigger = guidance_trigger_step
                heuristic_ratio, filter_ratio, current_sims, guidance_trigger_step = (
                    _compute_step_schedules(step, guidance_trigger_step)
                )
                if guidance_until is not None and prev_trigger is None and guidance_trigger_step is not None:
                    logger.info(
                        f"  guidance: max_hold_steps={guidance_until['max_hold_steps']} reached "
                        f"without win_rate >= {guidance_until['threshold']}; decaying from step {step}")
                selfplay_cfg, ppo_step, klent_step = _build_selfplay_cfg(
                    step, heuristic_ratio, filter_ratio, current_sims)
                # Recompute the pool every step — newly saved checkpoints automatically
                # enrol the step after they land. Empty pool ⇒ all episodes mirror.
                # Disabled via train.json `opponent_pool_enabled: false` ⇒ same.
                pool_selection = opponent_pool.select(
                    _collect_pool_paths(models_dir), step,
                    np.random.default_rng([seed, step, 0x9001]))
                is_fused_step = bool(use_fused_klent_cpo and klent_step)
                sp_infer_path = (
                    active_cpo_fused_infer_path if is_fused_step
                    else (active_klent_infer_model_path if klent_step else active_infer_model_path)
                )
                sp_cpo_paths = (
                    list(active_cpo_follower_infer_paths)
                    if (not is_fused_step and cpo_cfg is not None and (ppo_step or klent_step)) else None
                )
                episodes, sp_stats, selfplay_elapsed = _run_sp_timed(
                    sp_infer_path, step, selfplay_cfg, pool_selection, sp_cpo_paths,
                    fused_cpo=is_fused_step)
                sp_wait_elapsed = selfplay_elapsed

            # Guided plies are the heuristic's play, not the latest model's.
            # For CPO, only Leader-block episodes face opponent_pool checkpoints.
            pool_eps = (
                [ep for ep in episodes if ep.get("cpo_agent_id", -1) == -1]
                if cpo_cfg is not None else episodes
            )
            pool_results = opponent_pool.update(
                pool_selection, pool_eps, weight=1.0 - heuristic_ratio)
            if opponent_pool_enabled:
                with atomic_write(pool_state_path) as tmp:
                    tmp.write_text(json.dumps(opponent_pool.state()))
            logger.info(
                f"  pool: enabled={sp_stats['pool_enabled']}, "
                f"|P|={pool_selection.pool_size}, "
                f"workers(self/pool)={sp_stats['n_self_workers']}/"
                f"{sp_stats['n_pool_workers']}, "
                f"episodes(self/pool)={sp_stats['n_self']}/"
                f"{sp_stats['n_pool']}, "
                f"dropped={sp_stats['dropped']}"
                + (f", vs {format_pool_step(pool_selection, pool_results)}" if pool_results else "")
            )

            # In async 1-step lag PPO mode, immediately launch step+1 selfplay
            # on the dedicated selfplay GPUs using the latest published slot
            # BEFORE running step's PyTorch update on train_devices. Skip
            # overlap on eval_every steps so eval runs cleanly with no GPU
            # contention and reflects the just-trained weights.
            if (
                async_sp_enabled
                and async_sp_pool is not None
                and (ppo_step or klent_step)
                and step < steps
                and not stop_signal
                and not (eval_every > 0 and step % eval_every == 0)
            ):
                next_step = step + 1
                next_h, next_f, next_sims, _ = _compute_step_schedules(next_step, guidance_trigger_step)
                if next_h == 0.0:
                    next_sp_cfg, next_is_ppo, next_is_klent = _build_selfplay_cfg(
                        next_step, next_h, next_f, next_sims)
                    next_pool_sel = opponent_pool.select(
                        _collect_pool_paths(models_dir), next_step,
                        np.random.default_rng([seed, next_step, 0x9001]))
                    next_is_fused = bool(use_fused_klent_cpo and next_is_klent)
                    next_infer_path = (
                        active_cpo_fused_infer_path if next_is_fused
                        else (active_klent_infer_model_path if next_is_klent else active_infer_model_path)
                    )
                    next_cpo_paths = (
                        list(active_cpo_follower_infer_paths)
                        if (not next_is_fused and cpo_cfg is not None and (next_is_ppo or next_is_klent)) else None
                    )
                    fut = async_sp_pool.submit(
                        _run_sp_timed, next_infer_path, next_step,
                        next_sp_cfg, next_pool_sel, next_cpo_paths,
                        fused_cpo=next_is_fused)
                    pending_sp = (
                        next_step, fut, next_pool_sel,
                        next_h, next_f, next_sims, next_is_ppo, next_is_klent,
                    )

            # `step_samples` counts what actually entered the replay buffer
            # (after pool-mode filtering), not the raw episode-output count.
            step_samples = 0
            spec_pv_samples = 0
            spec_vo_samples = 0
            belief_step_samples = 0
            on_policy_step = ppo_step or klent_step
            trained_samples: list[dict[str, Any]] = []  # sample dicts that entered the replay buffer
            if belief_enabled:
                for ep in episodes:
                    latest_seat = ep["latest_seat"]  # int for pool, None for mirror
                    # Belief samples (Plan §2.2). One per ply per observer; pool-mode
                    # filter applies — only keep observer == latest_seat. Runs on both
                    # MCTS and on-policy (PPO / KLENT) steps so the belief net stays
                    # synchronized with the evolving policy distribution.
                    for bs in ep.get("belief_samples", []):
                        if latest_seat is not None and bs["observer"] != latest_seat:
                            continue
                        if belief_loss_kind == BELIEF_SEQUENCE_LOSS and not any(bs["alive_per_opp"]):
                            continue
                        belief_buffer.append((
                            bs["features"],
                            bs["hand_counts"],   # [N-1][K]
                            bs["remaining"],     # [K]
                            bs["alive_per_opp"], # [N-1]
                        ))
                        belief_step_samples += 1
            if not on_policy_step:
                step_samples, spec_pv_samples, spec_vo_samples, trained_samples = ingest_pv_episodes(
                    episodes,
                    replay_buffer,
                    step=step,
                    num_players=num_players,
                    feature_dim=feature_dim,
                    variable_token_dim=variable_token_dim,
                    action_space=action_space,
                    compact_dtype=compact_dtype,
                    has_score_head=score_head is not None,
                    score_scale=score_scale,
                    team_2v2=team_2v2,
                    has_breakdown_head=breakdown_head is not None,
                    breakdown_categories=breakdown_categories,
                    breakdown_scale=breakdown_scale,
                    has_klent_q_head=klent_q_head is not None,
                    seat_ingest=seat_ingest,
                )
            # Search diversity of the plies that became training samples: is
            # the policy collapsing onto single moves (prior_ent falling,
            # prior_top1 -> 1) and is search still correcting it (policy_kl)?
            diversity = policy_diversity_stats(trained_samples)
            explored_plies = [ep["opening_exploration_plies"] for ep in episodes
                              if ep["opening_exploration_plies"] > 0]
            midgame_plies_list = [ep["midgame_start_plies"] for ep in episodes
                                  if ep["midgame_start_plies"] > 0]

            # `pX=...` log column: per-seat win-share accumulated over
            # the step's episodes. Each episode contributes share =
            # (z + 1) / N from terminal_z_values to that seat's tally —
            # this turns any zero-sum z (winner-takes-all OR liarsdice
            # loser-pays) into a share ∈ [0, 1] per seat that sums to 1
            # over seats. Sum of pX over the step then equals episode
            # count (e.g. 100 for 100 episodes) and a balanced model
            # produces ~equal pX. Draws (winner < 0, z all zeros) self-
            # split at 1/N per seat, so we don't report a separate draw
            # column — it would be folded into pX evenly anyway.
            per_player_wins = [0.0] * num_players
            inv_n = 1.0 / num_players
            for ep in episodes:
                z = ep["terminal_z_values"]
                if not z:
                    continue
                for p, v in enumerate(z):
                    per_player_wins[p] += (v + 1.0) * inv_n
            plies_list = [ep["total_plies"] for ep in episodes]
            avg_plies = sum(plies_list) / max(1, len(plies_list))
            max_plies_hit = sum(1 for p in plies_list if p >= game_max_plies)

            ts_attempts = sum(ep["tail_solve_attempts"] for ep in episodes)
            ts_completed = sum(ep["tail_solve_completed"] for ep in episodes)
            ts_successes = sum(ep["tail_solve_successes"] for ep in episodes)

            if not on_policy_step and not replay_buffer:
                logger.warning(f"Step {step}: no training samples, skipping")
                continue

            ppo_metrics = None
            klent_metrics = None
            train_batches = 0
            pv_reuse = 0.0
            if not on_policy_step:
                # Sample-then-tensorize: convert ONLY the sampled minibatch to
                # tensors each step, not the whole replay buffer. Tensorizing all
                # ~replay_buffer_size rows per step — when only train_batches×
                # batch_size of them are ever used — made step time scale with
                # buffer occupancy (near-instant while the buffer was small,
                # seconds once it filled to maxlen). `list(buffer)` is a cheap
                # shallow copy that gives O(1) indexing (deque indexing is O(n)).
                buf = list(replay_buffer)
                n = len(buf)
                grad_clip = train_cfg.get("grad_clip_norm", 1.0)
                train_batches, pv_replay_debt = schedule_replay_batches(
                    step_samples,
                    n,
                    batch_size,
                    pv_target_replay_ratio,
                    static_train_batches,
                    pv_replay_debt,
                )
                pv_drawn = train_batches * min(batch_size, n)
                pv_reuse = pv_drawn / step_samples if step_samples > 0 else 0.0
                if (
                    pv_target_replay_ratio is None
                    and playout_cap is not None
                    and not warned_high_playout_cap_reuse
                    and step_samples > 0
                    and pv_reuse > 2.0
                ):
                    warned_high_playout_cap_reuse = True
                    logger.warning(
                        f"Step {step}: playout_cap (full_search_prob={playout_cap['full_search_prob']}) "
                        f"recorded {step_samples} full-search samples while static "
                        f"train_batches_per_step={train_batches} drew {pv_drawn} samples "
                        f"(reuse={pv_reuse:.2f}x > 2.0x value-overfit risk). Set "
                        f"training.target_replay_ratio (e.g. 0.8) to auto-scale batches."
                    )
                net.train()
                if score_head is not None:
                    score_head.train()
                if breakdown_head is not None:
                    breakdown_head.train()
                if klent_q_head is not None:
                    klent_q_head.train()
                az_all_params = list(net.parameters())
                if score_head is not None:
                    az_all_params.extend(score_head.parameters())
                if breakdown_head is not None:
                    az_all_params.extend(breakdown_head.parameters())
                if klent_q_head is not None:
                    az_all_params.extend(klent_q_head.parameters())
                acc_t = torch.zeros(6, device=device, dtype=torch.float64)
                t_train_start = time.perf_counter()
                for b in range(train_batches):
                    idx = torch.randint(n, (min(batch_size, n),)).tolist()
                    batch = [buf[i] for i in idx]
                    if variable_token_dim and len(batch) > az_mb_cap:
                        batch.sort(key=lambda s: len(s[0]))
                        sub_batches = [
                            batch[i:i + az_mb_cap]
                            for i in range(0, len(batch), az_mb_cap)
                        ]
                    else:
                        sub_batches = [batch]
                    optimizer.zero_grad(set_to_none=True)
                    batch_n = float(len(batch))
                    multi_sub = len(sub_batches) > 1
                    for sub in sub_batches:
                        # One random board symmetry per example, applied to its
                        # features and to every action-indexed row (policy, legal
                        # mask, completed-Q targets); values and scores are invariant.
                        sym = augmenter.sample(augment_rng, len(sub)) if augmenter is not None else None
                        if variable_token_dim:
                            feats_np = pad_token_rows([s[0] for s in sub], variable_token_dim)
                        elif isinstance(sub[0][0], np.ndarray):
                            feats_np = np.stack([s[0] for s in sub])
                        else:
                            feats_np = np.asarray([s[0] for s in sub], dtype=np.float32)
                        if compact_dtype is not None:
                            policy_np = densify_policies([s[1] for s in sub], action_space)
                        elif isinstance(sub[0][1], np.ndarray):
                            policy_np = np.stack([s[1] for s in sub])
                        else:
                            policy_np = np.asarray([s[1] for s in sub], dtype=np.float32)
                        if isinstance(sub[0][3], np.ndarray):
                            mask_np = np.stack([s[3] for s in sub])
                        else:
                            mask_np = np.asarray([s[3] for s in sub], dtype=np.float32)
                        if klent_q_head is not None:
                            q_vals_np, q_mask_np = densify_completed_q([s[6] for s in sub], action_space)
                            if sym is not None:
                                feats_np, (policy_np, mask_np, q_vals_np, q_mask_np) = augmenter.transform(
                                    feats_np, [policy_np, mask_np, q_vals_np, q_mask_np], sym)
                        elif sym is not None:
                            feats_np, (policy_np, mask_np) = augmenter.transform(
                                feats_np, [policy_np, mask_np], sym)
                        feat_tensor = rows_to_tensor(feats_np, device)
                        policy_tensor = rows_to_tensor(policy_np, device)
                        mask_tensor = rows_to_tensor(mask_np, device)
                        value_tensor = rows_to_tensor(
                            np.asarray([s[2] for s in sub], dtype=np.float32), device)
                        score_tensor = None
                        if score_head is not None:
                            score_tensor = rows_to_tensor(
                                np.asarray([s[4] for s in sub], dtype=np.float32), device)
                        breakdown_tensor = None
                        if breakdown_head is not None:
                            breakdown_tensor = rows_to_tensor(
                                np.asarray([s[5] for s in sub], dtype=np.float32), device)
                        q_targets_tensor = rows_to_tensor(q_vals_np, device) if klent_q_head is not None else None
                        q_valid_mask_tensor = rows_to_tensor(q_mask_np, device) if klent_q_head is not None else None
                        loss, p_loss, v_loss, s_loss, bd_loss, q_loss = _forward_az_losses(
                            net,
                            feat_tensor,
                            policy_tensor,
                            value_tensor,
                            mask_tensor,
                            score_head=score_head,
                            score_targets=score_tensor,
                            score_loss_weight=score_loss_weight,
                            breakdown_head=breakdown_head,
                            breakdown_targets=breakdown_tensor,
                            breakdown_loss_weight=breakdown_loss_weight,
                            use_amp=az_use_amp,
                            q_head=klent_q_head,
                            q_targets=q_targets_tensor,
                            q_valid_mask=q_valid_mask_tensor,
                            q_loss_weight=q_sup_weight,
                        )
                        if multi_sub:
                            weight = len(sub) / batch_n
                            (loss * weight).backward()
                        else:
                            weight = 1.0
                            loss.backward()
                        with torch.no_grad():
                            acc_t[0] += loss.detach() * weight
                            acc_t[1] += p_loss.detach() * weight
                            acc_t[2] += v_loss.detach() * weight
                            if s_loss is not None:
                                acc_t[3] += s_loss.detach() * weight
                            if bd_loss is not None:
                                acc_t[4] += bd_loss.detach() * weight
                            if q_loss is not None:
                                acc_t[5] += q_loss.detach() * weight
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(az_all_params, grad_clip)
                    optimizer.step()
                    if ema_net is not None:
                        ema_update(ema_net, net, ema_decay)
                    if ema_klent_q_head is not None and klent_q_head is not None:
                        ema_update(ema_klent_q_head, klent_q_head, ema_decay)
                totals = acc_t.cpu().tolist()
                denom = max(1, train_batches)
                avg_loss = totals[0] / denom
                avg_policy_loss = totals[1] / denom
                avg_value_loss = totals[2] / denom
                avg_score_loss = totals[3] / denom
                avg_breakdown_loss = totals[4] / denom
                avg_q_loss = totals[5] / denom
            elif ppo_step:
                grad_clip = train_cfg.get("grad_clip_norm", 1.0)
                t_train_start = time.perf_counter()
                def _ema_ppo_step():
                    if ema_net is not None:
                        ema_update(ema_net, net, ema_decay)
                    if ema_cpo_heads is not None and cpo_heads is not None:
                        ema_update(ema_cpo_heads, cpo_heads, ema_decay)
                ppo_metrics = ppo_trainer.update(
                    net, optimizer, episodes, step, steps, grad_clip,
                    ema_update_fn=_ema_ppo_step if ema_net is not None else None,
                    cpo_heads=cpo_heads)
                n = step_samples = int(ppo_metrics["samples"])
                avg_policy_loss = ppo_metrics["policy_loss"]
                avg_value_loss = ppo_metrics["value_loss"]
                avg_score_loss = ppo_metrics["score_loss"] if score_head is not None else 0.0
                avg_breakdown_loss = 0.0
                avg_loss = avg_policy_loss + avg_value_loss
            else:
                grad_clip = train_cfg.get("grad_clip_norm", 1.0)
                t_train_start = time.perf_counter()
                def _ema_klent_step():
                    if ema_net is not None:
                        ema_update(ema_net, net, ema_decay)
                    if ema_klent_q_head is not None and klent_q_head is not None:
                        ema_update(ema_klent_q_head, klent_q_head, ema_decay)
                    if ema_cpo_heads is not None and cpo_heads is not None:
                        ema_update(ema_cpo_heads, cpo_heads, ema_decay)
                klent_metrics = klent_trainer.update(
                    net, klent_q_head, optimizer, episodes, step, grad_clip,
                    ema_update_fn=_ema_klent_step if ema_net is not None else None,
                    cpo_heads=cpo_heads,
                    total_steps=steps)
                n = step_samples = int(klent_metrics["samples"])
                avg_policy_loss = klent_metrics["policy_loss"]
                avg_value_loss = klent_metrics["value_loss"]
                avg_score_loss = klent_metrics["score_loss"] if score_head is not None else 0.0
                avg_breakdown_loss = 0.0
                avg_loss = avg_policy_loss + klent_metrics["q_loss"]
            latest_onnx = models_dir / "model_latest.onnx"
            # On KLENT steps, next step's selfplay consumes `model_klent_selfplay.onnx`
            # (+ CPO follower ONNXs) rather than `model_latest.onnx`; only export
            # `model_latest.onnx` when eval, save_every, final step, or stop needs it.
            need_latest_onnx = (
                not klent_step
                or step % save_every == 0
                or (eval_every > 0 and step % eval_every == 0)
                or step == steps
                or bool(stop_signal)
            )
            # Only relocate export modules to CPU if any active exporter fell back
            # to full TorchScript export; verified FastOnnxExporter reads weights
            # straight from state_dict without moving whole modules GPU<->CPU.
            _need_cpu_move = (
                (need_latest_onnx and not latest_exporter._verified)
                or (cpo_fused_exporter is not None and not cpo_fused_exporter._verified)
                or (klent_exporter is not None and not klent_exporter._verified)
                or any(not ex._verified for ex in cpo_exporters)
            )
            _export_mods: list[tuple[torch.nn.Module, torch.device]] = []
            if _need_cpu_move:
                _seen_mod_ids: set[int] = set()
                for _m in (export_net, export_klent_q_head, export_cpo_heads, cpo_fused_wrapper, klent_selfplay_wrapper):
                    if _m is not None and id(_m) not in _seen_mod_ids:
                        _seen_mod_ids.add(id(_m))
                        _p = next(_m.parameters(), None)
                        if _p is None:
                            _p = next(_m.buffers(), None)
                        if _p is not None and _p.device.type != "cpu":
                            _export_mods.append((_m, _p.device))
                            _m.to("cpu")
            try:
                if need_latest_onnx:
                    latest_exporter.export(
                        export_net, latest_onnx, feature_dim, _fp16_sidecar(latest_onnx))
                    current_model_path = str(latest_onnx)
                next_klent_alpha = (
                    _klent_alpha_for_step(min(steps, step + 1))
                    if klent_cfg is not None
                    else 0.0
                )
                if use_fused_klent_cpo:
                    _export_cpo_fused_onnx(alpha=next_klent_alpha, write_fp32=not make_fp16)
                if klent_exporter is not None and klent_selfplay_wrapper is not None:
                    klent_selfplay_wrapper.set_hyperparams(next_klent_alpha)
                    klent_exporter.export(
                        klent_selfplay_wrapper,
                        klent_selfplay_onnx,
                        feature_dim,
                        _fp16_sidecar(klent_selfplay_onnx),
                        write_fp32=not make_fp16,
                    )
                if cpo_cfg is not None and export_cpo_heads is not None:
                    cpo_follower_onnx_paths = _export_cpo_followers_onnx(
                        alpha=next_klent_alpha, write_fp32=not make_fp16
                    )
            finally:
                for _m, _orig_dev in _export_mods:
                    _m.to(_orig_dev)

            pub_items: list[tuple[str, str]] = []
            if need_latest_onnx:
                pub_items.append((current_model_path, "slot"))
            if use_fused_klent_cpo:
                pub_items.append((str(cpo_fused_selfplay_onnx), "cpo_fused_slot"))
            elif klent_cfg is not None and export_klent_q_head is not None:
                pub_items.append((str(klent_selfplay_onnx), "klent_slot"))
            if not use_fused_klent_cpo and cpo_cfg is not None and export_cpo_heads is not None:
                for fi, fp in enumerate(cpo_follower_onnx_paths):
                    pub_items.append((fp, f"cpo_f{fi}_slot"))
            pub_results = publish_infer_models_batch(pub_items)
            _pub_cursor = 0
            if need_latest_onnx:
                active_infer_model_path = pub_results[_pub_cursor]
                _pub_cursor += 1
            if use_fused_klent_cpo:
                active_cpo_fused_infer_path = pub_results[_pub_cursor]
                _pub_cursor += 1
            elif klent_cfg is not None and export_klent_q_head is not None:
                active_klent_infer_model_path = pub_results[_pub_cursor]
                _pub_cursor += 1
            if not use_fused_klent_cpo and cpo_cfg is not None and export_cpo_heads is not None:
                active_cpo_follower_infer_paths = pub_results[_pub_cursor:_pub_cursor + len(cpo_follower_onnx_paths)]

            if step % save_every == 0:
                # Atomic: a truncated model_step_*.onnx would be enrolled in
                # the opponent pool (and the ONNX resume fallback) on resume.
                # `need_latest_onnx` is always True here, so latest_onnx is fresh.
                with atomic_write(models_dir / f"model_step_{step:05d}.onnx") as tmp:
                    shutil.copy2(latest_onnx, tmp)

            # Belief training step — multiset categorical CE
            # (BELIEF_NETWORK.md §7). Per opp the network emits 20 logits split
            # into a 15-way two-card-multiset branch and a 5-way single-card
            # branch; alive_per_opp[i] selects the branch (alive=2 → 15-way,
            # alive=1 → 5-way, alive=0 → skip in loss). Target is one-hot at
            # the multiset id derived from hand_counts; remaining[R] is unused
            # by the trainer (only needed at sim entry for feasibility masking).
            belief_loss_val = None
            belief_step_batches = 0
            belief_reuse = 0.0
            if belief_enabled and belief_buffer:
                belief_buf_n = len(belief_buffer)
                belief_step_batches, belief_replay_debt = schedule_replay_batches(
                    belief_step_samples,
                    belief_buf_n,
                    belief_batch_size,
                    belief_target_replay_ratio,
                    belief_batches_per_step,
                    belief_replay_debt,
                )
                belief_drawn = belief_step_batches * min(belief_batch_size, belief_buf_n)
                belief_reuse = belief_drawn / belief_step_samples if belief_step_samples > 0 else 0.0
                belief_latest = models_dir / "belief_latest.onnx"
                if belief_step_batches > 0:
                    belief_lr = compute_lr(step, steps, belief_lr_init, belief_lr_schedule)
                    for pg in belief_optimizer.param_groups:
                        pg["lr"] = belief_lr
                    if belief_loss_kind == BELIEF_SEQUENCE_LOSS:
                        belief_loss_val, belief_uniform_val = _train_belief_step_sequence(
                            belief_net, belief_optimizer, belief_buffer,
                            layout=meta["belief_sequence_layout"],
                            batch_size=belief_batch_size,
                            batches_per_step=belief_step_batches,
                            grad_clip=train_cfg.get("grad_clip_norm", 1.0),
                        )
                    else:
                        belief_loss_val = _train_belief_step(
                            belief_net, belief_optimizer, belief_buffer,
                            num_players=num_players, K=belief_K,
                            batch_size=belief_batch_size,
                            batches_per_step=belief_step_batches,
                            grad_clip=train_cfg.get("grad_clip_norm", 1.0),
                            loss=belief_loss_kind,
                        )
                    if not math.isfinite(belief_loss_val):
                        raise RuntimeError(
                            f"belief loss diverged: {belief_loss_val} — abort to "
                            "prevent training-on-NaN drift (Plan §2.4)"
                        )
                    need_belief_export = (
                        not belief_latest.exists()
                        or step <= 2
                        or step % 5 == 0
                        or step % save_every == 0
                        or (eval_every > 0 and step % eval_every == 0)
                        or step == steps
                        or bool(stop_signal)
                    )
                    if need_belief_export:
                        assert belief_exporter is not None
                        _export_belief_with_sidecars(belief_latest)
                    current_belief_model_path = str(belief_latest)
                elif not belief_latest.exists():
                    need_belief_export = (
                        not belief_latest.exists()
                        or step <= 2
                        or step % 5 == 0
                        or step % save_every == 0
                        or (eval_every > 0 and step % eval_every == 0)
                        or step == steps
                        or bool(stop_signal)
                    )
                    if need_belief_export:
                        assert belief_exporter is not None
                        _export_belief_with_sidecars(belief_latest)
                    current_belief_model_path = str(belief_latest)
                if step % save_every == 0 and belief_latest.exists():
                    step_b_dst = models_dir / f"belief_step_{step:05d}.onnx"
                    with atomic_write(step_b_dst) as tmp:
                        shutil.copy2(belief_latest, tmp)
                    for sfx in (".enc.onnx", ".step.onnx"):
                        src_sfx = Path(str(belief_latest) + sfx)
                        if src_sfx.exists():
                            with atomic_write(Path(str(step_b_dst) + sfx)) as tmp_s:
                                shutil.copy2(src_sfx, tmp_s)

            elapsed = time.perf_counter() - t0
            train_elapsed = time.perf_counter() - t_train_start
            samples_col = f"episodes={len(episodes)}, samples={n}"
            if not on_policy_step:
                samples_col += (
                    f", step_samples={step_samples}, batches={train_batches}, "
                    f"reuse={pv_reuse:.2f}"
                )
                if seat_ingest.mode != "none" or spec_pv_samples > 0 or spec_vo_samples > 0:
                    samples_col += f", spec_pv_smp={spec_pv_samples}, spec_vo_smp={spec_vo_samples}"
            log_parts = [
                f"Step {step}/{steps}: p_loss={avg_policy_loss:.4f}, "
                f"v_loss={avg_value_loss:.4f}"
                + (f", s_loss={avg_score_loss:.4f}" if score_head is not None else "")
                + (f", sb_loss={avg_breakdown_loss:.4f}" if breakdown_head is not None else "")
                + (f", q_loss={avg_q_loss:.4f}" if (not on_policy_step and klent_q_head is not None) else ""),
                samples_col,
                # pX = (z+1)/N share accumulated over episodes; total over p
                # equals len(episodes). One decimal — share is fractional.
                ", ".join(f"p{p}={per_player_wins[p]:.1f}" for p in range(num_players)),
                f"plies={avg_plies:.1f} (cap_hits={max_plies_hit}/{len(episodes)})",
                f"sims={current_sims}",
            ]
            if lr_schedule:
                log_parts.append(f"lr={current_lr:.2e}")
            if heuristic_ratio > 0:
                log_parts.append(f"h_ratio={heuristic_ratio:.2f}")
            if filter_ratio > 0:
                log_parts.append(f"f_ratio={filter_ratio:.2f}")
            if ts_attempts > 0:
                log_parts.append(f"ts={ts_successes}/{ts_completed}/{ts_attempts}")
            # smp/s and mcts/s normalize against selfplay wall-clock only —
            # they're meant to express "how fast does selfplay generate
            # samples", and folding the train phase into the divisor would
            # silently make a faster network look like slower selfplay.
            # mcts/s counts the simulations every ply really ran: samples *
            # sims would miss the playout-cap fast plies (not samples, fewer
            # sims) and overcount forced / tail-solved ones. It is the total
            # search work of the step, including what the guiding heuristic
            # simulated on guided plies; that share is shown in brackets
            # because it runs another network at another cost per simulation.
            sps = step_samples / max(0.01, selfplay_elapsed)
            guided_sims = heuristic_simulations(episodes)
            mps = (executed_simulations(episodes) + guided_sims) / max(0.01, selfplay_elapsed)
            rates = f"{sps:.0f}smp/s, {mps:.0f}mcts/s"
            if guided_sims > 0:
                rates += f" (heuristic {guided_sims / max(0.01, selfplay_elapsed):.0f})"
            log_parts.append(rates)
            if diversity is not None:
                log_parts.append(
                    f"prior_ent={diversity['prior_ent']:.3f}, "
                    f"prior_top1={diversity['prior_top1']:.3f}, "
                    f"search_ent={diversity['search_ent']:.3f}, "
                    f"policy_kl={diversity['policy_kl']:.3f}")
            if ppo_metrics is not None:
                log_parts.append(
                    f"ppo: ent={ppo_metrics['entropy']:.3f}, kl={ppo_metrics['approx_kl']:.4f}, "
                    f"clip={ppo_metrics['clip_frac']:.3f}, magnet_kl={ppo_metrics['magnet_kl']:.3f} "
                    f"(coef={ppo_metrics['magnet_coef']:.4f}), ev={ppo_metrics['explained_var']:.3f}, "
                    f"mb={ppo_metrics['minibatches']:.0f}")
                if "cpo_ess" in ppo_metrics:
                    log_parts.append(
                        f"cpo: ess={ppo_metrics['cpo_ess']:.3f}, is_dev={ppo_metrics['cpo_is_dev']:.3f}, "
                        f"kl_fl={ppo_metrics['cpo_kl_fl']:.4f}, jsd={ppo_metrics['cpo_jsd']:.4f}, "
                        f"f_loss={ppo_metrics['cpo_f_loss']:.4f}, f_wr={ppo_metrics['cpo_f_winrate']:.3f}")
            if klent_metrics is not None:
                log_parts.append(
                    f"klent: q_loss={klent_metrics['q_loss']:.4f}, ent0={klent_metrics['ent0']:.3f}, "
                    f"ent1={klent_metrics['ent1']:.3f}, kl={klent_metrics['kl']:.4f}, "
                    f"q_ev={klent_metrics['q_ev']:.3f}, mb={klent_metrics['minibatches']:.0f}, "
                    f"alpha={klent_metrics['alpha']:.5f}")
                if "cpo_ess" in klent_metrics:
                    gamma_part = (
                        f", gamma={klent_metrics['cpo_gamma']:.4f}"
                        if "cpo_gamma" in klent_metrics
                        else ""
                    )
                    log_parts.append(
                        f"cpo: ess={klent_metrics['cpo_ess']:.3f}, is_dev={klent_metrics['cpo_is_dev']:.3f}, "
                        f"kl_fl={klent_metrics['cpo_kl_fl']:.4f}, jsd={klent_metrics['cpo_jsd']:.4f}, "
                        f"f_loss={klent_metrics['cpo_f_loss']:.4f}, f_wr={klent_metrics['cpo_f_winrate']:.3f}"
                        f"{gamma_part}")
            if opening_exploration is not None:
                # Episodes that opened with a random prefix, and its mean length.
                avg_prefix = sum(explored_plies) / max(1, len(explored_plies))
                log_parts.append(
                    f"expl_eps={len(explored_plies)}, expl_plies={avg_prefix:.1f}")
            if midgame_start is not None:
                avg_mid = sum(midgame_plies_list) / max(1, len(midgame_plies_list))
                log_parts.append(
                    f"mid_eps={len(midgame_plies_list)}, mid_plies={avg_mid:.1f}")
            if belief_enabled:
                buf_n = len(belief_buffer) if belief_buffer is not None else 0
                b_sched_col = (
                    f", b_batches={belief_step_batches}, b_reuse={belief_reuse:.2f}"
                    if belief_step_samples > 0
                    else ""
                )
                if belief_loss_val is not None:
                    log_parts.append(
                        f"b_loss={belief_loss_val:.4f}, b_buf={buf_n}, "
                        f"b_step={belief_step_samples}{b_sched_col}"
                    )
                    if belief_loss_kind == BELIEF_SEQUENCE_LOSS:
                        # Nats per hidden element the net gains over a uniform deal.
                        log_parts.append(f"b_gain={belief_uniform_val - belief_loss_val:.4f}")
                else:
                    log_parts.append(f"b_buf={buf_n}, b_step={belief_step_samples}{b_sched_col}")
            # Game-defined per-episode stats (averaged over the step's
            # episodes). Splendor's extractor returns {"turns": main_actions
            # / num_players}, which excludes return-token sub-actions and
            # noble-pick sub-actions so the count reflects real game rounds,
            # not raw plies.
            custom_keys: dict[str, list[float]] = {}
            for ep in episodes:
                cs = ep.get("custom_stats")
                if not cs:
                    continue
                for k, v in cs.items():
                    custom_keys.setdefault(k, []).append(float(v))
            for k, vs in sorted(custom_keys.items()):
                if k.startswith("_"):
                    continue
                avg = sum(vs) / len(vs)
                log_parts.append(f"{k}={avg:.3f}")
            log_parts.append(
                f"time={elapsed:.1f}s (selfplay={selfplay_elapsed:.1f}s, "
                f"train={train_elapsed:.1f}s"
                + (f", sp_wait={sp_wait_elapsed:.1f}s, async_lag=1" if was_async else "")
                + ")"
            )
            logger.info(", ".join(log_parts))

            if is_burgundy:
                from .burgundy_telemetry import log_burgundy_building_telemetry, should_log_burgundy_telemetry
                if should_log_burgundy_telemetry(step, steps, klent_step, prev_was_klent_step, burgundy_telem_every):
                    log_burgundy_building_telemetry(
                        step=step,
                        episodes=episodes,
                        output_dir=output_dir,
                        logger=logger,
                        token_dim=variable_token_dim,
                        net=export_net,
                        device=device,
                        is_ppo_step=ppo_step,
                        is_klent_step=klent_step,
                        klent_cfg=klent_cfg,
                        klent_alpha=(
                            float(klent_metrics["alpha"])
                            if klent_metrics is not None and "alpha" in klent_metrics
                            else (_klent_alpha_for_step(step) if klent_cfg is not None else None)
                        ),
                        klent_q_head=export_klent_q_head,
                        cpo_cfg=cpo_cfg,
                        cpo_heads=export_cpo_heads,
                        cpo_gamma=_active_cpo_gamma(),
                    )
            prev_was_klent_step = bool(klent_step)

            def _save_checkpoints_now() -> None:
                ckpt_obj = {
                    "step": step,
                    "model_state_dict": net.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "guidance_trigger_step": guidance_trigger_step,
                    "pv_replay_debt": pv_replay_debt,
                }
                if score_head is not None:
                    ckpt_obj["score_head_state_dict"] = score_head.state_dict()
                if breakdown_head is not None:
                    ckpt_obj["score_breakdown_head_state_dict"] = breakdown_head.state_dict()
                if ema_net is not None:
                    ckpt_obj["ema_state_dict"] = ema_net.state_dict()
                if ppo_trainer is not None:
                    ckpt_obj["ppo_state"] = ppo_trainer.state_dict()
                if klent_trainer is not None:
                    ckpt_obj["klent_state"] = klent_trainer.state_dict()
                if klent_q_head is not None:
                    ckpt_obj["klent_q_head_state_dict"] = klent_q_head.state_dict()
                if ema_klent_q_head is not None:
                    ckpt_obj["ema_klent_q_head_state_dict"] = ema_klent_q_head.state_dict()
                if cpo_heads is not None:
                    ckpt_obj["cpo_heads_state_dict"] = cpo_heads.state_dict()
                if ema_cpo_heads is not None:
                    ckpt_obj["ema_cpo_heads_state_dict"] = ema_cpo_heads.state_dict()
                with atomic_write(output_dir / "checkpoint.pt") as tmp:
                    torch.save(ckpt_obj, tmp)
                if belief_enabled:
                    b_ckpt_obj = {
                        "step": step,
                        "model_state_dict": belief_net.state_dict(),
                        "optimizer_state_dict": belief_optimizer.state_dict(),
                        "belief_replay_debt": belief_replay_debt,
                    }
                    with atomic_write(output_dir / "belief_checkpoint.pt") as tmp:
                        torch.save(b_ckpt_obj, tmp)

            if eval_every > 0 and step % eval_every == 0:
                _save_checkpoints_now()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                eval_model = current_model_path
                eval_infer = inference_model(eval_model, use_cache=True)
                h_temp = eval_constrained_temperature
                free_h_temp = eval_free_temperature
                benchmarks = eval_benchmarks or []
                eval_win_rates: dict[str, float] = {}

                for bench in benchmarks:
                    if bench == "heuristic_constrained":
                        r = run_eval_vs_heuristic(
                            eval_game_id, eval_infer, eval_games, eval_seed_base + step * 100000,
                            eval_profile.simulations, eval_profile.world_cap,
                            True, h_temp, max_workers,
                            opponent_selection=eval_profile.opponent_selection,
                            max_game_plies=game_max_plies,
                            c_puct=eval_profile.c_puct,
                            temperature=eval_profile.temperature,
                            tail_solve_enabled=eval_profile.tail_solve_enabled,
                            tail_solve_depth_limit=eval_profile.tail_solve_depth_limit,
                            tail_solve_node_budget=eval_profile.tail_solve_node_budget,
                            tail_solve_auxiliary_weight=eval_profile.tail_solve_auxiliary_weight,
                            belief_model_path=current_belief_model_path,
                            pool=worker_pool,
                            heuristic_selector=selector_eval,
                            concurrent_cfg=concurrent_eval_cfg,
                            safe_mode=safe_mode,
                            top_k=eval_profile.top_k,
                            fpu_reduction=eval_profile.fpu_reduction,
                            uct2_arrival_visits=eval_profile.uct2_arrival_visits,
                            **({"search": eval_profile.search} if eval_profile.search else {}))
                        eval_win_rates[bench] = r["win_rate"]
                        logger.info(
                            f"  eval vs heuristic (constrained): {format_match_result(r)}")
                    elif bench == "heuristic_free":
                        r = run_eval_vs_heuristic(
                            eval_game_id, eval_infer, eval_games, eval_seed_base + step * 100000 + 50000,
                            eval_profile.simulations, eval_profile.world_cap,
                            False, free_h_temp, max_workers,
                            opponent_selection=eval_profile.opponent_selection,
                            max_game_plies=game_max_plies,
                            c_puct=eval_profile.c_puct,
                            temperature=eval_profile.temperature,
                            tail_solve_enabled=eval_profile.tail_solve_enabled,
                            tail_solve_depth_limit=eval_profile.tail_solve_depth_limit,
                            tail_solve_node_budget=eval_profile.tail_solve_node_budget,
                            tail_solve_auxiliary_weight=eval_profile.tail_solve_auxiliary_weight,
                            belief_model_path=current_belief_model_path,
                            pool=worker_pool,
                            heuristic_selector=selector_eval,
                            concurrent_cfg=concurrent_eval_cfg,
                            safe_mode=safe_mode,
                            top_k=eval_profile.top_k,
                            fpu_reduction=eval_profile.fpu_reduction,
                            uct2_arrival_visits=eval_profile.uct2_arrival_visits,
                            **({"search": eval_profile.search} if eval_profile.search else {}))
                        eval_win_rates[bench] = r["win_rate"]
                        logger.info(
                            f"  eval vs heuristic (free): {format_match_result(r)}")
                    elif (arnak_spec := _parse_arnak_ai_benchmark(bench)) is not None:
                        import sys as _sys
                        _repo_root = str(Path(__file__).resolve().parents[1])
                        if _repo_root not in _sys.path:
                            _sys.path.insert(0, _repo_root)
                        from scripts.benchmark_arnak_ai import run_arnak_ai_benchmark

                        default_temple = (
                            "bird" if eval_game_id == "arnak_bird"
                            else ("snake" if eval_game_id == "arnak_snake" else "both")
                        )
                        r = run_arnak_ai_benchmark(
                            model_path=eval_infer,
                            belief_path=current_belief_model_path,
                            level=arnak_spec["level"],
                            games=int(arnak_spec.get("games") or eval_games),
                            simulations=int(arnak_spec.get("simulations") or eval_profile.simulations),
                            c_puct=float(
                                arnak_spec["c_puct"]
                                if arnak_spec.get("c_puct") is not None
                                else eval_profile.c_puct
                            ),
                            world_cap=int(
                                arnak_spec["world_cap"]
                                if arnak_spec.get("world_cap") is not None
                                else eval_profile.world_cap
                            ),
                            temple=str(arnak_spec.get("temple") or default_temple),
                            seed_base=eval_seed_base + step * 100000 + 70000,
                            workers=int(arnak_spec.get("workers") or 1),
                        )
                        bench_name = arnak_spec["name"]
                        eval_win_rates[bench_name] = r["win_rate"]
                        logger.info(
                            f"  [eval] vs {bench_name}: win_rate={r['win_rate']:.3f} "
                            f"({r['wins']}W/{r['draws']}D/{r['losses']}L) "
                            f"vp={r['dinoboard_mean_vp']:.1f} vs {r['arnak_ai_mean_vp']:.1f} "
                            f"(diff={r['vp_diff_mean']:+.2f}±{r['vp_diff_se']:.2f}, elo={r['elo_diff']:+.0f})"
                        )
                    else:
                        if isinstance(bench, dict):
                            bench_model = str(bench["model"])
                            bench_belief = str(bench.get("belief", ""))
                            bench_variant = str(bench.get("encoder_variant") or bench.get("variant") or "")
                            bench_label = str(bench.get("name") or Path(bench_model).stem)
                            bench_key = bench_label
                        else:
                            bench_model = str(bench)
                            bench_belief = ""
                            bench_variant = ""
                            bench_label = Path(bench_model).stem
                            bench_key = bench_model
                        bench_result = run_eval_batch(
                            eval_game_id, eval_infer, bench_model,
                            eval_games, eval_seed_base + step * 100000 + 90000,
                            eval_profile.simulations, eval_profile.simulations,
                            eval_profile.world_cap, eval_profile.world_cap,
                            max_workers,
                            max_plies=game_max_plies,
                            c_puct=eval_profile.c_puct,
                            temperature=eval_profile.temperature,
                            opponent_selection=eval_profile.opponent_selection,
                            tail_solve_enabled=eval_profile.tail_solve_enabled,
                            tail_solve_depth_limit=eval_profile.tail_solve_depth_limit,
                            tail_solve_node_budget=eval_profile.tail_solve_node_budget,
                            tail_solve_auxiliary_weight=eval_profile.tail_solve_auxiliary_weight,
                            belief_model_path=current_belief_model_path,
                            belief_model_path_opponent=bench_belief,
                            encoder_variant_opponent=bench_variant,
                            pool=worker_pool,
                            concurrent_cfg=concurrent_eval_cfg,
                            safe_mode=safe_mode,
                            top_k=eval_profile.top_k,
                            fpu_reduction=eval_profile.fpu_reduction,
                            uct2_arrival_visits=eval_profile.uct2_arrival_visits,
                            **({"search": eval_profile.search} if eval_profile.search else {}),
                        )
                        eval_win_rates[bench_key] = bench_result["win_rate"]
                        logger.info(
                            f"  eval vs {bench_label}: {format_match_result(bench_result)}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                if (guidance_until is not None and guidance_trigger_step is None
                        and step >= heuristic_guidance_hold_steps
                        and eval_win_rates[guidance_until["benchmark"]] >= guidance_until["threshold"]):
                    guidance_trigger_step = step
                    logger.info(
                        f"  guidance: {guidance_until['benchmark']} win_rate "
                        f"{eval_win_rates[guidance_until['benchmark']]:.1%} >= "
                        f"{guidance_until['threshold']:.0%} at step {step}; decaying over "
                        f"{guidance_until['decay_steps']} steps")

            need_checkpoint_save = (
                (step % ckpt_every == 0)
                or (step % save_every == 0)
                or (eval_every > 0 and step % eval_every == 0)
                or (step == steps)
                or bool(stop_signal)
            )
            if need_checkpoint_save:
                checkpoint = {
                    "step": step,
                    "model_state_dict": net.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "guidance_trigger_step": guidance_trigger_step,
                    "pv_replay_debt": pv_replay_debt,
                }
                if score_head is not None:
                    checkpoint["score_head_state_dict"] = score_head.state_dict()
                if breakdown_head is not None:
                    checkpoint["score_breakdown_head_state_dict"] = breakdown_head.state_dict()
                if ema_net is not None:
                    checkpoint["ema_state_dict"] = ema_net.state_dict()
                if ppo_trainer is not None:
                    checkpoint["ppo_state"] = ppo_trainer.state_dict()
                if klent_trainer is not None:
                    checkpoint["klent_state"] = klent_trainer.state_dict()
                if klent_q_head is not None:
                    checkpoint["klent_q_head_state_dict"] = klent_q_head.state_dict()
                if ema_klent_q_head is not None:
                    checkpoint["ema_klent_q_head_state_dict"] = ema_klent_q_head.state_dict()
                if cpo_heads is not None:
                    checkpoint["cpo_heads_state_dict"] = cpo_heads.state_dict()
                if ema_cpo_heads is not None:
                    checkpoint["ema_cpo_heads_state_dict"] = ema_cpo_heads.state_dict()
                # Atomic save required by --resume: never write in place.
                with atomic_write(output_dir / "checkpoint.pt") as tmp:
                    torch.save(checkpoint, tmp)
                if belief_enabled:
                    belief_checkpoint = {
                        "step": step,
                        "model_state_dict": belief_net.state_dict(),
                        "optimizer_state_dict": belief_optimizer.state_dict(),
                        "belief_replay_debt": belief_replay_debt,
                    }
                    with atomic_write(output_dir / "belief_checkpoint.pt") as tmp:
                        torch.save(belief_checkpoint, tmp)
            if stop_signal:
                if not need_latest_onnx:
                    latest_exporter.export(
                        export_net, latest_onnx, feature_dim, _fp16_sidecar(latest_onnx))
                    current_model_path = str(latest_onnx)
                if ppo_trainer is None and klent_trainer is None and replay_buffer:
                    save_replay_buffer(
                        resolve_buffer_save_path(output_dir, REPLAY_BUFFER_FILENAME, mkdir=True),
                        replay_buffer,
                        atomic_write=atomic_write,
                        step=step,
                        game_id=game_id,
                        feature_dim=feature_dim,
                        variable_token_dim=variable_token_dim,
                        action_space=action_space,
                        num_players=num_players,
                        compact_dtype=compact_dtype,
                        has_score_target=score_head is not None,
                        has_breakdown_target=breakdown_head is not None,
                        breakdown_categories=breakdown_categories,
                        has_q_target=(klent_q_head is not None),
                    )
                if belief_enabled and belief_buffer:
                    save_belief_buffer(
                        resolve_buffer_save_path(output_dir, BELIEF_BUFFER_FILENAME, mkdir=True),
                        belief_buffer,
                        atomic_write=atomic_write,
                        step=step,
                        game_id=game_id,
                        belief_in=belief_in,
                        belief_out=belief_out,
                        num_players=num_players,
                    )
                logger.info(f"Stop signal {stop_signal[0]} received: stopped after step {step} "
                            f"(checkpoint saved; --resume continues at step {step + 1})")
                break
    finally:
        if async_sp_pool is not None:
            async_sp_pool.shutdown(wait=True)
        if ppo_trainer is not None:
            ppo_trainer.close()
        if klent_trainer is not None:
            klent_trainer.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)
        worker_pool.close()
        _engine.clear_evaluator_cache()

    logger.info(f"Training complete. Latest model: {current_model_path}")
