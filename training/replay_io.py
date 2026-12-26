"""Atomic persistence of PV and belief replay buffers for graceful stop & resume.

Buffers are written ONLY on graceful shutdown (SIGTERM / SIGINT) — never on
normal steps — so steady-state training pays zero serialization overhead.
On `--resume`, saved buffers are reloaded by default (`--resume-buffer`) and
can be discarded explicitly via `--no-resume-buffer` (e.g. after fixing a rule
or search bug so stale samples are not reused).

Format: uncompressed `.npz` written atomically via a temp file + fsync + rename.
Using contiguous NumPy arrays (plus bit-packed legal masks and CSR-style ragged
storage for variable-length tokens / sparse policies) avoids Python pickle
bloat and writes/reads multi-GB buffers at near sequential-SSD throughput.
"""
from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)

REPLAY_BUFFER_FILENAME = "replay_buffer.npz"
BELIEF_BUFFER_FILENAME = "belief_buffer.npz"
_REPLAY_FORMAT = "dinoboard_replay_v1"
_BELIEF_FORMAT = "dinoboard_belief_replay_v1"


def _encode_meta(meta: dict) -> np.ndarray:
    return np.frombuffer(json.dumps(meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)


def _decode_meta(arr: np.ndarray) -> dict:
    return json.loads(arr.tobytes().decode("utf-8"))


def _save_npz_atomic(path: Path, arrays: dict[str, np.ndarray], atomic_write: Callable) -> int:
    """Write `arrays` as uncompressed .npz atomically; returns file size in bytes."""
    with atomic_write(path) as tmp:
        # Pass an open file object so numpy does not silently append ".npz" to "*.tmp".
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
    return path.stat().st_size


def save_replay_buffer(
    path: Path,
    replay_buffer: deque,
    *,
    atomic_write: Callable,
    step: int,
    game_id: str,
    feature_dim: int,
    variable_token_dim: int,
    action_space: int,
    num_players: int,
    compact_dtype: np.dtype | None,
    has_score_target: bool,
    has_breakdown_target: bool,
    breakdown_categories: int,
    has_q_target: bool = False,
) -> int:
    """Persist PV `replay_buffer` to `path` atomically. Returns sample count written."""
    rows = list(replay_buffer)
    n = len(rows)
    if n == 0:
        return 0

    t0 = time.perf_counter()
    feat_dtype = np.dtype(compact_dtype) if compact_dtype is not None else np.dtype(np.float32)
    meta = {
        "format": _REPLAY_FORMAT,
        "step": int(step),
        "game_id": str(game_id),
        "feature_dim": int(feature_dim),
        "variable_token_dim": int(variable_token_dim),
        "action_space": int(action_space),
        "num_players": int(num_players),
        "compact_dtype": None if compact_dtype is None else str(np.dtype(compact_dtype)),
        "has_score_target": bool(has_score_target),
        "has_breakdown_target": bool(has_breakdown_target),
        "breakdown_categories": int(breakdown_categories if has_breakdown_target else 0),
        "has_q_target": bool(has_q_target),
        "count": n,
    }
    arrays: dict[str, np.ndarray] = {"meta_json": _encode_meta(meta)}

    # Features: contiguous 2D array for fixed-dim, CSR-style flat + offsets for variable tokens.
    if variable_token_dim > 0:
        feat_arrays = [np.asarray(r[0], dtype=feat_dtype) for r in rows]
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum([a.size for a in feat_arrays], out=offsets[1:])
        arrays["feats_flat"] = np.concatenate(feat_arrays) if offsets[-1] > 0 else np.empty(0, dtype=feat_dtype)
        arrays["feats_offsets"] = offsets
    else:
        arrays["feats"] = np.stack([np.asarray(r[0], dtype=feat_dtype) for r in rows])

    # Policy: CSR-style sparse (ids, probs, offsets) when compact_replay is on; dense otherwise.
    if compact_dtype is not None:
        p_offsets = np.empty(n + 1, dtype=np.int64)
        p_offsets[0] = 0
        np.cumsum([len(r[1][0]) for r in rows], out=p_offsets[1:])
        total_nnz = int(p_offsets[-1])
        id_dtype = np.int32 if action_space < (1 << 31) else np.int64
        if total_nnz > 0:
            arrays["policy_ids"] = np.concatenate([np.asarray(r[1][0], dtype=id_dtype) for r in rows])
            arrays["policy_probs"] = np.concatenate([np.asarray(r[1][1], dtype=np.float32) for r in rows])
        else:
            arrays["policy_ids"] = np.empty(0, dtype=id_dtype)
            arrays["policy_probs"] = np.empty(0, dtype=np.float32)
        arrays["policy_offsets"] = p_offsets
    else:
        arrays["policy_dense"] = np.asarray([r[1] for r in rows], dtype=np.float32)

    arrays["z_values"] = np.asarray([r[2] for r in rows], dtype=np.float32)

    # Bit-pack legal masks (8x smaller on disk, lossless).
    mask_u8 = np.stack([np.asarray(r[3], dtype=np.uint8) != 0 for r in rows]).astype(np.uint8, copy=False)
    arrays["mask_bits"] = np.packbits(mask_u8, axis=1)

    if has_score_target:
        arrays["score_targets"] = np.asarray([r[4] for r in rows], dtype=np.float32)
    if has_breakdown_target:
        arrays["breakdown_targets"] = np.asarray([r[5] for r in rows], dtype=np.float32)
    if has_q_target:
        q_offsets = np.empty(n + 1, dtype=np.int64)
        q_offsets[0] = 0
        np.cumsum([len(r[6][0]) for r in rows], out=q_offsets[1:])
        total_q_nnz = int(q_offsets[-1])
        q_id_dtype = np.int32 if action_space < (1 << 31) else np.int64
        if total_q_nnz > 0:
            arrays["q_ids"] = np.concatenate([np.asarray(r[6][0], dtype=q_id_dtype) for r in rows])
            arrays["q_values"] = np.concatenate([np.asarray(r[6][1], dtype=np.float32) for r in rows])
        else:
            arrays["q_ids"] = np.empty(0, dtype=q_id_dtype)
            arrays["q_values"] = np.empty(0, dtype=np.float32)
        arrays["q_offsets"] = q_offsets

    size_bytes = _save_npz_atomic(path, arrays, atomic_write)
    dt = time.perf_counter() - t0
    logger.info(
        f"Graceful stop: saved replay buffer to {path} "
        f"({n} samples, {size_bytes / (1024 * 1024):.1f} MiB in {dt:.2f}s)"
    )
    return n


def load_replay_buffer(
    path: Path,
    *,
    maxlen: int,
    expected_step: int,
    game_id: str,
    feature_dim: int,
    variable_token_dim: int,
    action_space: int,
    num_players: int,
    compact_dtype: np.dtype | None,
    has_score_target: bool,
    has_breakdown_target: bool,
    breakdown_categories: int,
    has_q_target: bool = False,
) -> list[tuple]:
    """Load saved PV replay buffer if present, fresh, and schema-compatible.

    Returns up to the newest `maxlen` sample tuples, or `[]` when missing /
    stale / incompatible (with a clear log message).
    """
    if not path.exists():
        logger.info(f"Resume: no saved replay buffer at {path}; starting with empty replay buffer")
        return []

    t0 = time.perf_counter()
    try:
        with np.load(path, allow_pickle=False) as data:
            if "meta_json" not in data:
                logger.warning(f"Resume: {path} missing metadata; starting with empty replay buffer")
                return []
            meta = _decode_meta(data["meta_json"])
            if meta.get("format") != _REPLAY_FORMAT:
                logger.warning(
                    f"Resume: unsupported replay buffer format {meta.get('format')!r} in {path}; "
                    f"starting with empty replay buffer"
                )
                return []
            saved_step = int(meta.get("step", -1))
            if saved_step != int(expected_step):
                logger.warning(
                    f"Resume: ignoring stale replay buffer {path} "
                    f"(saved at step {saved_step}, checkpoint is at step {expected_step})"
                )
                return []

            expected_schema = {
                "game_id": str(game_id),
                "feature_dim": int(feature_dim),
                "variable_token_dim": int(variable_token_dim),
                "action_space": int(action_space),
                "num_players": int(num_players),
                "compact_dtype": None if compact_dtype is None else str(np.dtype(compact_dtype)),
                "has_score_target": bool(has_score_target),
                "has_breakdown_target": bool(has_breakdown_target),
                "breakdown_categories": int(breakdown_categories if has_breakdown_target else 0),
                "has_q_target": bool(has_q_target),
            }
            mismatches = [
                f"{k}: saved={meta.get(k)!r} != current={v!r}"
                for k, v in expected_schema.items()
                if (bool(meta.get(k, False)) if k == "has_q_target" else meta.get(k)) != v
            ]
            if mismatches:
                logger.warning(
                    f"Resume: ignoring incompatible replay buffer {path} "
                    f"({'; '.join(mismatches)})"
                )
                return []

            n = int(meta.get("count", 0))
            if n <= 0 or maxlen <= 0:
                return []

            # Keep only the newest `maxlen` rows if the configured buffer shrank.
            start = max(0, n - maxlen)
            kept = n - start

            if variable_token_dim > 0:
                f_flat = data["feats_flat"]
                f_off = data["feats_offsets"]
                if compact_dtype is not None:
                    feats_list = [f_flat[int(f_off[i]):int(f_off[i + 1])] for i in range(start, n)]
                else:
                    feats_list = [f_flat[int(f_off[i]):int(f_off[i + 1])].tolist() for i in range(start, n)]
            else:
                f_arr = data["feats"][start:n]
                if compact_dtype is not None:
                    feats_list = [f_arr[i] for i in range(kept)]
                else:
                    feats_list = f_arr.tolist()

            if compact_dtype is not None:
                p_ids = data["policy_ids"].astype(np.int64, copy=False)
                p_probs = data["policy_probs"]
                p_off = data["policy_offsets"]
                policy_list = [
                    (p_ids[int(p_off[i]):int(p_off[i + 1])], p_probs[int(p_off[i]):int(p_off[i + 1])])
                    for i in range(start, n)
                ]
            else:
                policy_list = data["policy_dense"][start:n].tolist()

            z_list = data["z_values"][start:n].tolist()

            mask_u8 = np.unpackbits(data["mask_bits"][start:n], axis=1)[:, :action_space]
            if compact_dtype is not None:
                mask_list = [mask_u8[i] for i in range(kept)]
            else:
                mask_list = mask_u8.astype(np.float32).tolist()

            if has_score_target:
                score_list = data["score_targets"][start:n].tolist()
            else:
                score_list = [None] * kept

            if has_breakdown_target:
                breakdown_list = data["breakdown_targets"][start:n].tolist()
            else:
                breakdown_list = [None] * kept

            if has_q_target:
                q_ids = data["q_ids"].astype(np.int64, copy=False)
                q_vals = data["q_values"].astype(np.float32, copy=False)
                q_off = data["q_offsets"]
                q_list = [
                    (q_ids[int(q_off[i]):int(q_off[i + 1])], q_vals[int(q_off[i]):int(q_off[i + 1])])
                    for i in range(start, n)
                ]
                rows = list(zip(
                    feats_list, policy_list, z_list, mask_list, score_list, breakdown_list, q_list
                ))
            else:
                rows = list(zip(feats_list, policy_list, z_list, mask_list, score_list, breakdown_list))
    except Exception as exc:
        logger.warning(f"Resume: failed to load replay buffer {path} ({exc}); starting with empty replay buffer")
        return []

    dt = time.perf_counter() - t0
    truncated_note = f" (trimmed from {n} to maxlen={maxlen})" if start > 0 else ""
    logger.info(
        f"Resume: restored {len(rows)} replay samples from {path}{truncated_note} in {dt:.2f}s"
    )
    return rows


def save_belief_buffer(
    path: Path,
    belief_buffer: deque,
    *,
    atomic_write: Callable,
    step: int,
    game_id: str,
    belief_in: int,
    belief_out: int,
    num_players: int,
) -> int:
    """Persist `belief_buffer` to `path` atomically. Returns sample count written."""
    rows = list(belief_buffer)
    n = len(rows)
    if n == 0:
        return 0

    t0 = time.perf_counter()
    meta = {
        "format": _BELIEF_FORMAT,
        "step": int(step),
        "game_id": str(game_id),
        "belief_in": int(belief_in),
        "belief_out": int(belief_out),
        "num_players": int(num_players),
        "count": n,
    }
    arrays = {
        "meta_json": _encode_meta(meta),
        "features": np.stack([np.asarray(r[0], dtype=np.float32) for r in rows]),
        "hand_counts": np.stack([np.asarray(r[1], dtype=np.int32) for r in rows]),
        "remaining": np.stack([np.asarray(r[2], dtype=np.int32) for r in rows]),
        "alive_per_opp": np.stack([np.asarray(r[3], dtype=np.int32) for r in rows]),
    }
    size_bytes = _save_npz_atomic(path, arrays, atomic_write)
    dt = time.perf_counter() - t0
    logger.info(
        f"Graceful stop: saved belief buffer to {path} "
        f"({n} samples, {size_bytes / (1024 * 1024):.1f} MiB in {dt:.2f}s)"
    )
    return n


def load_belief_buffer(
    path: Path,
    *,
    maxlen: int,
    expected_step: int,
    game_id: str,
    belief_in: int,
    belief_out: int,
    num_players: int,
) -> list[tuple]:
    """Load saved `belief_buffer` if present, fresh, and schema-compatible."""
    if not path.exists():
        logger.info(f"Resume: no saved belief buffer at {path}; starting with empty belief buffer")
        return []

    t0 = time.perf_counter()
    try:
        with np.load(path, allow_pickle=False) as data:
            if "meta_json" not in data:
                logger.warning(f"Resume: {path} missing metadata; starting with empty belief buffer")
                return []
            meta = _decode_meta(data["meta_json"])
            if meta.get("format") != _BELIEF_FORMAT:
                logger.warning(
                    f"Resume: unsupported belief buffer format {meta.get('format')!r} in {path}; "
                    f"starting with empty belief buffer"
                )
                return []
            saved_step = int(meta.get("step", -1))
            if saved_step != int(expected_step):
                logger.warning(
                    f"Resume: ignoring stale belief buffer {path} "
                    f"(saved at step {saved_step}, checkpoint is at step {expected_step})"
                )
                return []

            expected_schema = {
                "game_id": str(game_id),
                "belief_in": int(belief_in),
                "belief_out": int(belief_out),
                "num_players": int(num_players),
            }
            mismatches = [
                f"{k}: saved={meta.get(k)!r} != current={v!r}"
                for k, v in expected_schema.items()
                if meta.get(k) != v
            ]
            if mismatches:
                logger.warning(
                    f"Resume: ignoring incompatible belief buffer {path} "
                    f"({'; '.join(mismatches)})"
                )
                return []

            n = int(meta.get("count", 0))
            if n <= 0 or maxlen <= 0:
                return []

            start = max(0, n - maxlen)
            kept = n - start
            feats = data["features"][start:n]
            hand_counts = data["hand_counts"][start:n].tolist()
            remaining = data["remaining"][start:n].tolist()
            alive_per_opp = data["alive_per_opp"][start:n].tolist()
            rows = [
                (feats[i], hand_counts[i], remaining[i], alive_per_opp[i])
                for i in range(kept)
            ]
    except Exception as exc:
        logger.warning(f"Resume: failed to load belief buffer {path} ({exc}); starting with empty belief buffer")
        return []

    dt = time.perf_counter() - t0
    truncated_note = f" (trimmed from {n} to maxlen={maxlen})" if start > 0 else ""
    logger.info(
        f"Resume: restored {len(rows)} belief samples from {path}{truncated_note} in {dt:.2f}s"
    )
    return rows
