#!/usr/bin/env python3
"""Build an archetype specialist checkpoint + ONNX (+ FP16 sidecar) via Nullspace Prior Unlock.

Given an existing PV checkpoint, a training config (``train.json``), a calibration state
dataset (``.pt`` or ``.npz``), and a game-specific rule script defining::

    compute_delta_logits(features: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor

this tool freezes the backbone bottom layers and 100% of value/readout heads, unlocks only
the top ``--unlock-top-layers`` Transformer block(s) and policy heads, and optimizes target
logit shifts while anchoring non-target legal action ordering and value outputs.

Usage example::

    python scripts/build_nullspace_specialist.py \
        --train-config games/forestshuffle/config/train.json \
        --checkpoint runs/fs_stage2/checkpoint.pt \
        --calib-data calib_fs_20k.pt \
        --rule-script rules/bat_canopy_rule.py \
        --output-ckpt specialists/spec_bat_canopy.pt \
        --output-onnx specialists/spec_bat_canopy.onnx
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.model import convert_onnx_fp16, create_model_from_config, export_onnx

_FROZEN_HEAD_KEYWORDS = ("readout", "value_head", "score_head", "score_breakdown", "q_head")
_POLICY_HEAD_ATTRS = ("pointer_head", "global_policy", "policy_head")


def resolve_device(device_spec: str) -> torch.device:
    """Resolve ``'auto'`` or an explicit torch device string."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def load_train_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read ``network`` block and optional ``score_head`` / ``score_breakdown_head`` metadata."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"train config must be a JSON object: {path}")
    network_cfg = raw.get("network", raw)
    if not isinstance(network_cfg, dict):
        raise ValueError(f"train config 'network' must be a JSON object: {path}")
    training_cfg = raw.get("training", {}) if isinstance(raw.get("training"), dict) else {}
    aux_meta: dict[str, Any] = {}
    for key in ("score_head", "score_breakdown_head"):
        val = training_cfg.get(key, raw.get(key))
        if val is not None:
            aux_meta[key] = val
    return network_cfg, aux_meta


def _decode_npz_value(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            val = val.item()
        elif val.size == 1:
            val = val.reshape(()).item()
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8")
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith(("{", "[")):
            return json.loads(stripped)
    return val


def load_calib_data(path: Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Load calibration ``(features, legal_mask, embedded_metadata)`` from ``.pt`` or ``.npz``."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=True) as npz:
            if "features" not in npz or "legal_mask" not in npz:
                raise ValueError(f"calib .npz must contain 'features' and 'legal_mask': {path}")
            features = torch.from_numpy(np.array(npz["features"], dtype=np.float32, copy=True))
            legal_mask = torch.from_numpy(np.array(npz["legal_mask"])).bool()
            meta: dict[str, Any] = {}
            if "metadata" in npz:
                decoded = _decode_npz_value(npz["metadata"])
                if isinstance(decoded, dict):
                    meta.update(decoded)
            for k in ("feature_dim", "action_space", "num_players", "token_layout"):
                if k in npz and k not in meta:
                    meta[k] = _decode_npz_value(npz[k])
    else:
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(obj, dict) or "features" not in obj or "legal_mask" not in obj:
            raise ValueError(f"calib .pt must be a dict with 'features' and 'legal_mask': {path}")
        features = torch.as_tensor(obj["features"], dtype=torch.float32).clone()
        legal_mask = torch.as_tensor(obj["legal_mask"]).bool().clone()
        meta = {}
        if isinstance(obj.get("metadata"), dict):
            meta.update(obj["metadata"])
        for k in ("feature_dim", "action_space", "num_players", "token_layout"):
            if k in obj and obj[k] is not None and k not in meta:
                meta[k] = obj[k]

    if features.ndim != 2 or legal_mask.ndim != 2:
        raise ValueError(
            f"Expected 2D features [N, D] and legal_mask [N, A], got "
            f"{tuple(features.shape)} and {tuple(legal_mask.shape)}"
        )
    if features.shape[0] != legal_mask.shape[0] or features.shape[0] == 0:
        raise ValueError(
            f"Mismatched or empty batch dim: features={tuple(features.shape)}, "
            f"legal_mask={tuple(legal_mask.shape)}"
        )
    return features, legal_mask, meta


def resolve_metadata(
    *,
    calib_meta: dict[str, Any],
    meta_json: Path | None,
    game_id: str | None,
    network_cfg: dict[str, Any],
    features: torch.Tensor,
    legal_mask: torch.Tensor,
) -> dict[str, Any]:
    """Resolve ``feature_dim``, ``action_space``, ``num_players``, and ``token_layout``."""
    merged: dict[str, Any] = {}
    json_meta: dict[str, Any] = {}
    if meta_json is not None:
        raw_json = json.loads(Path(meta_json).read_text(encoding="utf-8"))
        if not isinstance(raw_json, dict):
            raise ValueError(f"--meta-json must be a JSON object: {meta_json}")
        json_meta = raw_json

    needs_layout = network_cfg.get("type", "mlp") == "token_transformer"
    probe = {**calib_meta, **json_meta}
    missing_from_files = (
        "num_players" not in probe
        or (needs_layout and probe.get("token_layout") is None)
    )
    if game_id and missing_from_files:
        import dinoboard_engine  # Lazy import so offline runs never require C++ extension.

        engine_meta = dinoboard_engine.game_metadata(game_id)
        if not isinstance(engine_meta, dict):
            raise ValueError(f"dinoboard_engine.game_metadata({game_id!r}) returned invalid metadata")
        merged.update(engine_meta)

    merged.update(calib_meta)
    merged.update(json_meta)

    token_layout = merged.get("token_layout")
    if needs_layout and not isinstance(token_layout, dict):
        raise ValueError(
            "token_transformer requires 'token_layout' metadata; provide it inside "
            "--calib-data, via --meta-json, or via --game <game_id>."
        )

    if "feature_dim" not in merged or merged["feature_dim"] is None:
        if isinstance(token_layout, dict) and token_layout.get("variable_tokens"):
            merged["feature_dim"] = 0
        else:
            merged["feature_dim"] = int(features.shape[1])
    if "action_space" not in merged or merged["action_space"] is None:
        merged["action_space"] = int(legal_mask.shape[1])
    if "num_players" not in merged or merged["num_players"] is None:
        raise ValueError(
            "Missing 'num_players' metadata; provide it inside --calib-data, "
            "via --meta-json, or via --game <game_id>."
        )

    merged["feature_dim"] = int(merged["feature_dim"])
    merged["action_space"] = int(merged["action_space"])
    merged["num_players"] = int(merged["num_players"])
    if merged["action_space"] != int(legal_mask.shape[1]):
        raise ValueError(
            f"legal_mask action dim {legal_mask.shape[1]} != metadata action_space {merged['action_space']}"
        )
    return merged


def load_rule_fn(rule_script: Path) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Import ``compute_delta_logits(features, legal_mask)`` from ``rule_script``."""
    rule_path = Path(rule_script).resolve()
    if not rule_path.is_file():
        raise FileNotFoundError(f"Rule script not found: {rule_path}")
    spec = importlib.util.spec_from_file_location("_nullspace_rule_module", str(rule_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load rule script spec: {rule_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "compute_delta_logits", None)
    if not callable(fn):
        raise AttributeError(
            f"Rule script {rule_path} must define callable "
            f"'compute_delta_logits(features, legal_mask) -> Tensor[B, A]'"
        )
    return fn


def extract_checkpoint_weights(
    ckpt_path: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load PV weights (preferring ``ema_state_dict`` over ``model_state_dict``) and metadata."""
    obj = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    extra: dict[str, Any] = {}
    if isinstance(obj, dict):
        if isinstance(obj.get("ema_state_dict"), dict) and obj["ema_state_dict"]:
            sd = obj["ema_state_dict"]
            source = "ema_state_dict"
        elif isinstance(obj.get("model_state_dict"), dict) and obj["model_state_dict"]:
            sd = obj["model_state_dict"]
            source = "model_state_dict"
        elif obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            sd = obj
            source = "raw_state_dict"
        else:
            raise ValueError(
                f"Checkpoint {ckpt_path} must contain 'ema_state_dict', 'model_state_dict', "
                f"or a raw tensor state_dict"
            )
        if "step" in obj:
            extra["step"] = obj["step"]
        for k in (
            "score_head_state_dict",
            "ema_score_head_state_dict",
            "score_breakdown_head_state_dict",
            "ema_score_breakdown_head_state_dict",
            "klent_q_head_state_dict",
            "ema_klent_q_head_state_dict",
        ):
            if k in obj and obj[k] is not None:
                extra[k] = obj[k]
        extra["_weight_source"] = source
        return {k: v.detach().cpu().clone() for k, v in sd.items()}, extra
    raise ValueError(f"Unsupported checkpoint object type {type(obj).__name__}: {ckpt_path}")


def configure_nullspace_trainable_params(net: nn.Module, unlock_top_layers: int) -> list[str]:
    """Freeze bottom trunk, embeddings, and all value/readout heads; unlock top layers + policy heads."""
    for p in net.parameters():
        p.requires_grad = False

    if hasattr(net, "blocks") and isinstance(net.blocks, nn.ModuleList):
        n_layers = len(net.blocks)
        k = max(0, min(int(unlock_top_layers), n_layers))
        if k > 0:
            for blk in net.blocks[n_layers - k:]:
                for p in blk.parameters():
                    p.requires_grad = True
    elif hasattr(net, "backbone") and isinstance(net.backbone, nn.Sequential) and unlock_top_layers > 0:
        param_mods = [m for m in net.backbone if any(True for _ in m.parameters())]
        for mod in param_mods[-int(unlock_top_layers):]:
            for p in mod.parameters():
                p.requires_grad = True

    for attr in _POLICY_HEAD_ATTRS:
        head = getattr(net, attr, None)
        if isinstance(head, nn.Module):
            for p in head.parameters():
                p.requires_grad = True

    # Safety guard: value/readout/score/q heads must remain 100% frozen.
    for name, p in net.named_parameters():
        if any(kw in name for kw in _FROZEN_HEAD_KEYWORDS):
            p.requires_grad = False

    trainable = [name for name, p in net.named_parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters selected after freezing; check network architecture.")
    return trainable


def compute_non_target_order_acc(
    orig_logits: torch.Tensor,
    new_logits: torch.Tensor,
    non_target_mask: torch.Tensor,
) -> float:
    """Compute pairwise ordering agreement across non-target legal action pairs."""
    counts = non_target_mask.sum(dim=1)
    valid_rows = (counts >= 2).nonzero(as_tuple=False).squeeze(-1)
    if valid_rows.numel() == 0:
        return 1.0

    k_max = int(counts[valid_rows].max().item())
    # Bound temporary [chunk, k_max, k_max] buffers to ~16 MiB.
    chunk_size = max(1, min(512, 4_000_000 // max(1, k_max * k_max)))
    agree = 0
    total = 0

    for start in range(0, valid_rows.numel(), chunk_size):
        rows = valid_rows[start:start + chunk_size]
        m = non_target_mask[rows]
        c_max = int(counts[rows].max().item())
        o_pad = torch.zeros((rows.numel(), c_max), dtype=orig_logits.dtype, device=orig_logits.device)
        n_pad = torch.zeros((rows.numel(), c_max), dtype=new_logits.dtype, device=new_logits.device)
        valid_pad = torch.zeros((rows.numel(), c_max), dtype=torch.bool, device=orig_logits.device)

        r_idx, a_idx = m.nonzero(as_tuple=True)
        pos_in_row = m.long().cumsum(dim=1)[r_idx, a_idx] - 1
        o_pad[r_idx, pos_in_row] = orig_logits[rows[r_idx], a_idx]
        n_pad[r_idx, pos_in_row] = new_logits[rows[r_idx], a_idx]
        valid_pad[r_idx, pos_in_row] = True

        pair_valid = valid_pad.unsqueeze(2) & valid_pad.unsqueeze(1)
        upper = torch.triu(
            torch.ones((c_max, c_max), dtype=torch.bool, device=orig_logits.device),
            diagonal=1,
        ).unsqueeze(0)
        o_diff = o_pad.unsqueeze(2) - o_pad.unsqueeze(1)
        n_diff = n_pad.unsqueeze(2) - n_pad.unsqueeze(1)
        eval_mask = pair_valid & upper & (o_diff != 0)
        n_pairs = int(eval_mask.sum().item())
        if n_pairs > 0:
            agree += int(((n_diff[eval_mask] > 0) == (o_diff[eval_mask] > 0)).sum().item())
            total += n_pairs

    return float(agree / total) if total > 0 else 1.0


@torch.no_grad()
def forward_batched(
    net: nn.Module,
    features: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``net(x)`` in chunks on ``device`` and return CPU ``(logits, value)``."""
    net.eval()
    logits_chunks: list[torch.Tensor] = []
    value_chunks: list[torch.Tensor] = []
    n = features.shape[0]
    for start in range(0, n, batch_size):
        bx = features[start:start + batch_size].to(device=device, dtype=torch.float32)
        logits, value = net(bx)
        logits_chunks.append(logits.detach().cpu())
        value_chunks.append(value.detach().cpu())
    return torch.cat(logits_chunks, dim=0), torch.cat(value_chunks, dim=0)


@torch.no_grad()
def evaluate_quality_gates(
    net: nn.Module,
    features: torch.Tensor,
    legal_mask: torch.Tensor,
    orig_logits: torch.Tensor,
    orig_value: torch.Tensor,
    delta: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate ``val_rms``, ``non_target_order_acc``, ``mean_pos_shift``, ``mean_neg_shift``."""
    new_logits, new_value = forward_batched(net, features, batch_size=batch_size, device=device)
    val_rms = float(torch.sqrt(torch.mean((new_value - orig_value) ** 2)).item())
    nt_mask = legal_mask & (delta.abs() <= 1e-6)
    order_acc = compute_non_target_order_acc(orig_logits, new_logits, nt_mask)

    pos_mask = legal_mask & (delta > 1e-6)
    neg_mask = legal_mask & (delta < -1e-6)
    mean_pos = float((new_logits[pos_mask] - orig_logits[pos_mask]).mean().item()) if pos_mask.any() else 0.0
    mean_neg = float((new_logits[neg_mask] - orig_logits[neg_mask]).mean().item()) if neg_mask.any() else 0.0

    return {
        "val_rms": val_rms,
        "non_target_order_acc": order_acc,
        "mean_pos_shift": mean_pos,
        "mean_neg_shift": mean_neg,
        "pos_count": int(pos_mask.sum().item()),
        "neg_count": int(neg_mask.sum().item()),
    }


def atomic_torch_save(obj: Any, path: Path) -> None:
    """Atomically save a PyTorch object to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, str(path))
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def build_nullspace_specialist(
    *,
    train_config_path: Path,
    checkpoint_path: Path,
    calib_data_path: Path,
    rule_script_path: Path,
    output_ckpt: Path | None = None,
    output_onnx: Path | None = None,
    export_fp16: bool = True,
    game_id: str | None = None,
    meta_json_path: Path | None = None,
    unlock_top_layers: int = 1,
    w_non_target: float = 160.0,
    steps: int = 400,
    batch_size: int = 256,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    blend_alpha: float = 1.0,
    max_val_rms: float = 0.005,
    min_order_acc: float = 0.975,
    device_spec: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Run Nullspace Prior Unlock, enforce quality gates, and save checkpoint/ONNX outputs."""
    if not 0.0 < blend_alpha <= 1.0:
        raise ValueError(f"--blend-alpha must be in (0, 1], got {blend_alpha}")
    if output_ckpt is None and output_onnx is None:
        raise ValueError("Provide at least one of --output-ckpt or --output-onnx")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(device_spec)

    network_cfg, aux_meta = load_train_config(train_config_path)
    features, legal_mask, calib_meta = load_calib_data(calib_data_path)
    meta = resolve_metadata(
        calib_meta=calib_meta,
        meta_json=meta_json_path,
        game_id=game_id,
        network_cfg=network_cfg,
        features=features,
        legal_mask=legal_mask,
    )
    rule_fn = load_rule_fn(rule_script_path)

    net = create_model_from_config(
        network_cfg,
        input_dim=meta["feature_dim"],
        policy_dim=meta["action_space"],
        num_players=meta["num_players"],
        token_layout=meta.get("token_layout"),
    )
    orig_sd, ckpt_extra = extract_checkpoint_weights(checkpoint_path)
    net.load_state_dict(orig_sd, strict=True)
    net.to(device)
    net.eval()

    print(
        f"[nullspace] loaded {checkpoint_path} ({ckpt_extra.get('_weight_source', 'unknown')}, "
        f"step={ckpt_extra.get('step', 'N/A')}) on device={device}, calib={features.shape[0]} states, "
        f"aux_heads={list(aux_meta.keys())}"
    )

    orig_logits, orig_value = forward_batched(net, features, batch_size=batch_size, device=device)

    raw_delta = rule_fn(features, legal_mask)
    if not isinstance(raw_delta, torch.Tensor):
        raw_delta = torch.as_tensor(raw_delta)
    if raw_delta.shape != legal_mask.shape:
        raise ValueError(
            f"compute_delta_logits returned shape {tuple(raw_delta.shape)}, "
            f"expected {tuple(legal_mask.shape)}"
        )
    delta = torch.where(legal_mask, raw_delta.to(dtype=torch.float32, device="cpu"), torch.zeros_like(orig_logits))

    trainable_names = configure_nullspace_trainable_params(net, unlock_top_layers)
    trainable_params = [p for p in net.parameters() if p.requires_grad]
    print(f"[nullspace] unlocked {len(trainable_names)} parameter tensors (unlock_top_layers={unlock_top_layers})")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    n_states = features.shape[0]
    features_dev = features.to(device=device, dtype=torch.float32) if n_states <= 4096 else features
    legal_dev = legal_mask.to(device=device) if n_states <= 4096 else legal_mask
    orig_logits_dev = orig_logits.to(device=device) if n_states <= 4096 else orig_logits
    orig_value_dev = orig_value.to(device=device) if n_states <= 4096 else orig_value
    delta_dev = delta.to(device=device) if n_states <= 4096 else delta

    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n_states, generator=gen)
    cursor = 0

    for _step_idx in range(1, steps + 1):
        if n_states <= batch_size:
            bx = features_dev.to(device=device, dtype=torch.float32)
            b_legal = legal_dev.to(device=device)
            b_orig_logits = orig_logits_dev.to(device=device)
            b_orig_value = orig_value_dev.to(device=device)
            b_delta = delta_dev.to(device=device)
        else:
            if cursor + batch_size > n_states:
                perm = torch.randperm(n_states, generator=gen)
                cursor = 0
            idx = perm[cursor:cursor + batch_size]
            cursor += batch_size
            idx_dev = idx.to(features_dev.device)
            bx = features_dev[idx_dev].to(device=device, dtype=torch.float32)
            b_legal = legal_dev[idx_dev].to(device=device)
            b_orig_logits = orig_logits_dev[idx_dev].to(device=device)
            b_orig_value = orig_value_dev[idx_dev].to(device=device)
            b_delta = delta_dev[idx_dev].to(device=device)

        logits_new, value_new = net(bx)
        t_mask = b_legal & (b_delta.abs() > 1e-6)
        nt_mask = b_legal & (b_delta.abs() <= 1e-6)

        loss = logits_new.new_zeros(())
        if t_mask.any():
            target_logits = b_orig_logits[t_mask] + b_delta[t_mask]
            loss_target = F.huber_loss(logits_new[t_mask], target_logits, delta=1.0)
            loss = loss + loss_target
        if nt_mask.any():
            loss_non = F.mse_loss(logits_new[nt_mask], b_orig_logits[nt_mask])
            loss = loss + float(w_non_target) * loss_non
        loss_val = F.mse_loss(value_new, b_orig_value)
        loss = loss + 200.0 * loss_val

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

    fitted_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    if blend_alpha < 1.0:
        final_sd = {
            k: (
                blend_alpha * v + (1.0 - blend_alpha) * orig_sd[k].to(dtype=v.dtype, device=v.device)
                if k in orig_sd and v.is_floating_point()
                else v.clone()
            )
            for k, v in fitted_sd.items()
        }
        net.load_state_dict(final_sd, strict=True)
        net.to(device)
    else:
        final_sd = fitted_sd

    metrics = evaluate_quality_gates(
        net,
        features,
        legal_mask,
        orig_logits,
        orig_value,
        delta,
        batch_size=batch_size,
        device=device,
    )
    print(
        f"[nullspace] gates (blend_alpha={blend_alpha:.3f}): "
        f"val_rms={metrics['val_rms']:.6f} (<= {max_val_rms}), "
        f"non_target_order_acc={metrics['non_target_order_acc']:.5f} (>= {min_order_acc}), "
        f"mean_pos_shift={metrics['mean_pos_shift']:+.4f} (n={metrics['pos_count']}), "
        f"mean_neg_shift={metrics['mean_neg_shift']:+.4f} (n={metrics['neg_count']})"
    )

    if math.isnan(metrics["val_rms"]) or metrics["val_rms"] > max_val_rms:
        raise RuntimeError(
            f"Quality gate failed: val_rms={metrics['val_rms']:.6f} > max_val_rms={max_val_rms}"
        )
    if math.isnan(metrics["non_target_order_acc"]) or metrics["non_target_order_acc"] < min_order_acc:
        raise RuntimeError(
            f"Quality gate failed: non_target_order_acc={metrics['non_target_order_acc']:.5f} "
            f"< min_order_acc={min_order_acc}"
        )

    result: dict[str, Any] = {
        "metrics": metrics,
        "trainable_params": trainable_names,
        "output_ckpt": None,
        "output_onnx": None,
        "output_fp16_onnx": None,
    }

    if output_ckpt is not None:
        out_ckpt_obj: dict[str, Any] = {
            "model_state_dict": final_sd,
            "ema_state_dict": {k: v.clone() for k, v in final_sd.items()},
        }
        if "step" in ckpt_extra:
            out_ckpt_obj["step"] = ckpt_extra["step"]
        for k in (
            "score_head_state_dict",
            "ema_score_head_state_dict",
            "score_breakdown_head_state_dict",
            "ema_score_breakdown_head_state_dict",
            "klent_q_head_state_dict",
            "ema_klent_q_head_state_dict",
        ):
            if k in ckpt_extra:
                out_ckpt_obj[k] = ckpt_extra[k]
        atomic_torch_save(out_ckpt_obj, output_ckpt)
        result["output_ckpt"] = str(output_ckpt)
        print(f"[nullspace] saved checkpoint: {output_ckpt}")

    if output_onnx is not None:
        onnx_str = export_onnx(net, output_onnx, meta["feature_dim"])
        result["output_onnx"] = onnx_str
        print(f"[nullspace] exported ONNX: {onnx_str}")
        if export_fp16:
            fp16_path = output_onnx.parent / "fp16" / output_onnx.name
            try:
                fp16_str = convert_onnx_fp16(output_onnx, fp16_path)
                result["output_fp16_onnx"] = fp16_str
                print(f"[nullspace] exported FP16 ONNX: {fp16_str}")
            except Exception as exc:
                print(f"[nullspace] warning: convert_onnx_fp16 failed ({exc}); keeping FP32 ONNX only.")

    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an archetype specialist checkpoint + ONNX via Nullspace Prior Unlock."
    )
    parser.add_argument("--train-config", type=Path, required=True, help="Path to train.json")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to source checkpoint.pt")
    parser.add_argument("--calib-data", type=Path, required=True, help="Path to calib.pt or calib.npz")
    parser.add_argument("--rule-script", type=Path, required=True, help="Python file defining compute_delta_logits")
    parser.add_argument("--output-ckpt", type=Path, default=None, help="Output specialist checkpoint.pt path")
    parser.add_argument("--output-onnx", type=Path, default=None, help="Output specialist ONNX path")
    parser.add_argument(
        "--export-fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also write <out_dir>/fp16/<out_name>.onnx via convert_onnx_fp16 (default: True)",
    )
    parser.add_argument("--game", type=str, default=None, help="Optional game_id for dinoboard_engine.game_metadata")
    parser.add_argument("--meta-json", type=Path, default=None, help="Optional JSON metadata overriding engine query")
    parser.add_argument("--unlock-top-layers", type=int, default=1, help="Number of top Transformer blocks to unlock")
    parser.add_argument("--w-non-target", type=float, default=160.0, help="Anchor weight for non-target legal logits")
    parser.add_argument("--steps", type=int, default=400, help="AdamW optimization steps")
    parser.add_argument("--batch-size", type=int, default=256, help="Calibration minibatch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--blend-alpha", type=float, default=1.0, help="Blend factor alpha*fitted + (1-alpha)*orig")
    parser.add_argument("--max-val-rms", type=float, default=0.005, help="Max allowed value RMS drift")
    parser.add_argument("--min-order-acc", type=float, default=0.975, help="Min non-target pairwise order agreement")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda', ...)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.output_ckpt is None and args.output_onnx is None:
        raise SystemExit("Error: specify at least one of --output-ckpt or --output-onnx")
    build_nullspace_specialist(
        train_config_path=args.train_config,
        checkpoint_path=args.checkpoint,
        calib_data_path=args.calib_data,
        rule_script_path=args.rule_script,
        output_ckpt=args.output_ckpt,
        output_onnx=args.output_onnx,
        export_fp16=args.export_fp16,
        game_id=args.game,
        meta_json_path=args.meta_json,
        unlock_top_layers=args.unlock_top_layers,
        w_non_target=args.w_non_target,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        blend_alpha=args.blend_alpha,
        max_val_rms=args.max_val_rms,
        min_order_acc=args.min_order_acc,
        device_spec=args.device,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
