"""Shared high-performance runtime for on-policy trainers (PPO and KLENT).

Provides:
- Device resolution (`resolve_devices`) and CUDA bf16 AMP selection (`resolve_amp_mode`)
- Variable-length token packing (`pack_variable_feats`) and bool mask stacking (`stack_bool_masks`)
- Length-sorted, O(B * S^2) LPT load-balanced microbatch planning (`plan_microbatches`)
- Single-process multi-GPU data-parallel replicas with flat-buffer NCCL/P2P gradient
  reduce and parameter broadcast (`MultiGpuReplicas`) for `net` plus arbitrary aux modules.
"""
from __future__ import annotations

import concurrent.futures
import copy
import logging
import math
from typing import Sequence

import numpy as np
import torch

from .model import padded_token_count

logger = logging.getLogger(__name__)

# Target cap per length-sorted microbatch for variable-token transformers:
# keeps per-microbatch sequence lengths tight (minimal padding waste) while
# keeping GPU TensorCores saturated and VRAM well under 6 GiB/card.
DEFAULT_VAR_TOKEN_MICROBATCH_CAP = 512


def resolve_devices(
    device: torch.device | str,
    devices: Sequence[torch.device | str] | None = None,
) -> list[torch.device]:
    if devices:
        seen: list[torch.device] = []
        for d in devices:
            td = torch.device(d)
            if td not in seen:
                seen.append(td)
        if seen:
            return seen
    return [torch.device(device)]


def resolve_amp_mode(
    device: torch.device,
    amp_mode: str = "auto",
    use_amp: bool | None = None,
    label: str = "on-policy",
) -> bool:
    if use_amp is not None:
        return bool(use_amp) and device.type == "cuda"
    mode = str(amp_mode).lower()
    if mode == "auto":
        return (
            device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
    if mode == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError(
                f"{label} amp_mode='bf16' requested, but this CUDA device does not support bf16"
            )
        return device.type == "cuda"
    if mode in ("fp32", "off", "none"):
        return False
    raise ValueError(
        f"Unsupported {label} amp_mode {amp_mode!r}; expected 'auto', 'bf16', or 'fp32'"
    )


def pack_variable_feats(raw_feats: list, indices: np.ndarray, token_dim: int) -> torch.Tensor:
    """Pad only the rows in `indices` to the padded_token_count of their longest
    row. Preserves float16 when compact samples are float16 to halve CPU copy
    and H2D bandwidth. Avoids transient `pin_memory()` allocations whose
    `cudaFreeHost` teardown synchronizes all CUDA streams globally."""
    rows = [raw_feats[int(i)] for i in indices]
    max_len = max(len(r) for r in rows)
    width = padded_token_count(max_len // token_dim) * token_dim
    first = rows[0]
    dtype = np.float16 if (isinstance(first, np.ndarray) and first.dtype == np.float16) else np.float32
    out = np.zeros((len(rows), width), dtype=dtype)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return torch.from_numpy(out)


# Upper bound on per-GPU resident step buffer bytes (features + targets) so
# multi-epoch on-policy training skips CPU packing & repeated H2D copies while
# staying safely within VRAM budgets on both 16 GiB and 24 GiB cards.
GPU_STEP_BUFFER_MAX_BYTES = 6 * 1024 ** 3


class GpuStepBuffer:
    """Per-GPU resident flat feature + tensor store for one on-policy step.

    Uploads compact flat tokens (CSR with zero sentinel row) or fixed features
    plus any per-sample auxiliary tensors once per step onto each training GPU.
    Subsequent epochs gather length-bucketed microbatches directly on device
    with zero CPU feature packing and zero H2D feature bandwidth.
    """

    def __init__(
        self,
        device: torch.device,
        token_dim: int,
        flat_tokens: torch.Tensor | None,
        sentinel: int,
        tok_starts: torch.Tensor | None,
        tok_lens: torch.Tensor | None,
        feats_fixed: torch.Tensor | None,
        tensors: dict[str, torch.Tensor | None],
        max_s_pad: int = 0,
    ):
        self.device = device
        self.token_dim = token_dim
        self.flat_tokens = flat_tokens
        self.sentinel = sentinel
        self.tok_starts = tok_starts
        self.tok_lens = tok_lens
        self.feats_fixed = feats_fixed
        self.tensors = tensors
        self._col_arange = (
            torch.arange(max_s_pad, device=device, dtype=torch.long).unsqueeze(0)
            if (flat_tokens is not None and max_s_pad > 0)
            else None
        )

    def gather_feats(self, c_t: torch.Tensor, s_pad: int) -> torch.Tensor:
        if self.flat_tokens is not None:
            assert self.tok_starts is not None and self.tok_lens is not None
            if self._col_arange is not None and s_pad <= self._col_arange.shape[1]:
                col = self._col_arange[:, :s_pad]
            else:
                col = torch.arange(s_pad, device=self.device, dtype=torch.long).unsqueeze(0)
            starts = self.tok_starts[c_t].unsqueeze(1)
            lens = self.tok_lens[c_t].unsqueeze(1)
            gather_idx = torch.where(col < lens, starts + col, self.sentinel)
            out = self.flat_tokens[gather_idx].reshape(c_t.shape[0], s_pad * self.token_dim)
            return out if out.dtype == torch.float32 else out.float()
        assert self.feats_fixed is not None
        out = self.feats_fixed[c_t]
        return out if out.dtype == torch.float32 else out.float()

    def attach(self, name: str, tensor: torch.Tensor | None) -> None:
        self.tensors[name] = tensor


def build_gpu_step_buffers(
    devices: list[torch.device],
    raw_feats: list | None,
    feats_fixed: torch.Tensor | None,
    lengths: np.ndarray | None,
    token_dim: int,
    extra_tensors: dict[str, torch.Tensor | None],
    pool: concurrent.futures.ThreadPoolExecutor | None = None,
    extra_reserved_bytes: int = 0,
) -> list[GpuStepBuffer] | None:
    """Upload one step's features and per-sample tensors once to each CUDA
    device in `devices`. Returns `None` on CPU or when estimated VRAM exceeds
    safe headroom (callers fall back to CPU microbatch packing)."""
    if not devices or devices[0].type != "cuda":
        return None

    extra_bytes = sum(t.numel() * t.element_size() for t in extra_tensors.values() if t is not None)
    max_s_pad = 0
    if raw_feats is not None:
        assert lengths is not None and token_dim > 0
        first = raw_feats[0]
        dtype = np.float16 if (isinstance(first, np.ndarray) and first.dtype == np.float16) else np.float32
        total_elems = int(lengths.sum())
        feat_bytes = (total_elems + token_dim) * np.dtype(dtype).itemsize
        est_bytes = feat_bytes + extra_bytes + int(extra_reserved_bytes)
        if est_bytes > GPU_STEP_BUFFER_MAX_BYTES:
            return None
        for d in devices:
            free_bytes, _ = torch.cuda.mem_get_info(d)
            if est_bytes > int(free_bytes * 0.45):
                return None
        total_tokens = total_elems // token_dim
        flat_np = np.empty((total_tokens + 1, token_dim), dtype=dtype)
        np.concatenate(raw_feats, out=flat_np[:total_tokens].reshape(-1), casting="unsafe")
        flat_np[total_tokens].fill(0)
        flat_cpu: torch.Tensor | None = torch.from_numpy(flat_np)
        tok_lens_np = (lengths // token_dim).astype(np.int64, copy=False)
        tok_starts_np = np.empty_like(tok_lens_np)
        tok_starts_np[0] = 0
        if len(tok_lens_np) > 1:
            np.cumsum(tok_lens_np[:-1], out=tok_starts_np[1:])
        tok_starts_cpu: torch.Tensor | None = torch.from_numpy(tok_starts_np)
        tok_lens_cpu: torch.Tensor | None = torch.from_numpy(tok_lens_np)
        sentinel = total_tokens
        fixed_cpu: torch.Tensor | None = None
        max_s_pad = padded_token_count(int(tok_lens_np.max())) if len(tok_lens_np) > 0 else 0
    else:
        assert feats_fixed is not None
        est_bytes = feats_fixed.numel() * feats_fixed.element_size() + extra_bytes + int(extra_reserved_bytes)
        if est_bytes > GPU_STEP_BUFFER_MAX_BYTES:
            return None
        for d in devices:
            free_bytes, _ = torch.cuda.mem_get_info(d)
            if est_bytes > int(free_bytes * 0.45):
                return None
        flat_cpu = None
        tok_starts_cpu = None
        tok_lens_cpu = None
        sentinel = 0
        fixed_cpu = feats_fixed

    def _upload(dev: torch.device) -> GpuStepBuffer:
        with torch.cuda.device(dev):
            dev_tensors: dict[str, torch.Tensor | None] = {}
            for k, t in extra_tensors.items():
                dev_tensors[k] = t.to(dev, non_blocking=True) if t is not None else None
            return GpuStepBuffer(
                device=dev,
                token_dim=token_dim,
                flat_tokens=flat_cpu.to(dev, non_blocking=True) if flat_cpu is not None else None,
                sentinel=sentinel,
                tok_starts=tok_starts_cpu.to(dev, non_blocking=True) if tok_starts_cpu is not None else None,
                tok_lens=tok_lens_cpu.to(dev, non_blocking=True) if tok_lens_cpu is not None else None,
                feats_fixed=fixed_cpu.to(dev, non_blocking=True) if fixed_cpu is not None else None,
                tensors=dev_tensors,
                max_s_pad=max_s_pad,
            )

    if len(devices) == 1:
        return [_upload(devices[0])]
    if pool is not None:
        futs = [pool.submit(_upload, d) for d in devices]
        stores = [f.result() for f in futs]
    else:
        stores = [_upload(d) for d in devices]
    for d in devices:
        torch.cuda.synchronize(d)
    return stores


def stack_bool_masks(masks: list) -> torch.Tensor:
    if not masks:
        return torch.empty((0, 0), dtype=torch.bool)
    first = masks[0]
    if isinstance(first, np.ndarray):
        stacked = np.stack(masks, axis=0)
        if stacked.dtype == np.bool_:
            return torch.from_numpy(stacked)
        return torch.from_numpy(stacked.astype(np.bool_, copy=False))
    return torch.as_tensor(np.asarray(masks, dtype=np.bool_), dtype=torch.bool)


def plan_microbatches(
    mb_idx_np: np.ndarray,
    lengths: np.ndarray | None,
    num_devices: int,
    microbatch_cap: int,
    variable_token_dim: int = 0,
) -> list[list[np.ndarray]]:
    """Partition one logical minibatch into per-GPU microbatch index arrays.

    For variable-token inputs (`lengths is not None`), sort the randomly drawn
    minibatch by sequence length, split into compact microbatches
    (<= `microbatch_cap`), and LPT-balance O(B * S^2) compute across GPUs so
    every GPU does nearly identical work with minimal zero-padding.
    """
    m = len(mb_idx_np)
    if m == 0:
        return [[] for _ in range(num_devices)]

    if lengths is None:
        active = min(num_devices, m)
        n_chunks = max(active, math.ceil(m / microbatch_cap))
        n_chunks = min(n_chunks, m)
        splits = [c for c in np.array_split(mb_idx_np, n_chunks) if len(c)]
        per_gpu: list[list[np.ndarray]] = [[] for _ in range(num_devices)]
        for i, s in enumerate(splits):
            per_gpu[i % active].append(s)
        return per_gpu

    order = np.argsort(lengths[mb_idx_np], kind="mergesort")
    sorted_idx = mb_idx_np[order]
    active = min(num_devices, m)
    n_chunks = max(active, math.ceil(m / microbatch_cap))
    n_chunks = min(n_chunks, m)

    if active == 1:
        chunks = [c for c in np.array_split(sorted_idx, n_chunks) if len(c)]
        per_gpu = [[] for _ in range(num_devices)]
        per_gpu[0] = chunks
        return per_gpu

    td = variable_token_dim
    if n_chunks == active:
        # 1 contiguous length-sorted microbatch per GPU: halves Python/CUDA
        # dispatch overhead vs 2*active microbatches while keeping tightest
        # padding and balancing O(B * S^2) compute across GPUs via cumulative
        # S^2 partitioning (clamped to <= microbatch_cap per chunk).
        sorted_toks = lengths[sorted_idx] // td
        costs = sorted_toks.astype(np.int64) * sorted_toks.astype(np.int64)
        cum = np.cumsum(costs)
        total_cost = int(cum[-1])
        per_gpu = [[] for _ in range(num_devices)]
        start = 0
        for g in range(active):
            rem_gpus = active - g - 1
            if rem_gpus == 0:
                end = m
            else:
                target = total_cost * (g + 1) / active
                cut = int(np.searchsorted(cum, target, side="right"))
                min_end = max(start + 1, m - rem_gpus * microbatch_cap)
                max_end = min(start + microbatch_cap, m - rem_gpus)
                end = max(min_end, min(max_end, cut))
            per_gpu[g].append(sorted_idx[start:end])
            start = end
        return per_gpu

    chunks = [c for c in np.array_split(sorted_idx, n_chunks) if len(c)]
    scored = []
    for c in chunks:
        max_tok = padded_token_count(int(lengths[c[-1]]) // td)
        scored.append((len(c) * (max_tok * max_tok), c))
    scored.sort(key=lambda item: item[0], reverse=True)

    per_gpu = [[] for _ in range(num_devices)]
    loads = [0] * active
    for cost, c in scored:
        g = min(range(active), key=loads.__getitem__)
        per_gpu[g].append(c)
        loads[g] += cost
    return per_gpu


class MultiGpuReplicas:
    """Single-process data-parallel replicas + flat-buffer NCCL/P2P gradient
    and parameter sync across multiple CUDA devices for `net` plus any list of
    optional auxiliary modules (e.g. `[score_head]` for PPO or
    `[q_head, score_head]` for KLENT)."""

    def __init__(
        self,
        devices: list[torch.device],
        net: torch.nn.Module,
        aux_modules: Sequence[torch.nn.Module | None] = (),
    ):
        self.devices = list(devices)
        self.master_net = net
        self.master_aux = list(aux_modules)
        self.nets: list[torch.nn.Module] = [net] + [copy.deepcopy(net).to(d) for d in self.devices[1:]]
        # aux_replicas[slot][dev_idx]
        self.aux_replicas: list[list[torch.nn.Module | None]] = [
            ([mod] + [copy.deepcopy(mod).to(d) for d in self.devices[1:]])
            if mod is not None else [None] * len(self.devices)
            for mod in self.master_aux
        ]
        # Convenience alias for PPO (slot 0 = score_head when constructed with [score_head]).
        self.scores = self.aux_replicas[0] if self.aux_replicas else [None] * len(self.devices)
        self.magnets: list[torch.nn.Module | None] = [None] * len(self.devices)
        self._magnet_src_id: int | None = None

        self.param_lists: list[list[torch.nn.Parameter]] = []
        for i in range(len(self.devices)):
            ps = [p for p in self.nets[i].parameters() if p.requires_grad]
            for slot in self.aux_replicas:
                if slot[i] is not None:
                    ps.extend(p for p in slot[i].parameters() if p.requires_grad)
            self.param_lists.append(ps)

        total_elems = sum(p.numel() for p in self.param_lists[0])
        self.flat_bufs = [torch.empty(total_elems, device=d, dtype=torch.float32) for d in self.devices]
        self.flat_views: list[list[torch.Tensor]] = []
        for i in range(len(self.devices)):
            views = []
            off = 0
            for p in self.param_lists[i]:
                sz = p.numel()
                views.append(self.flat_bufs[i][off:off + sz].view_as(p))
                off += sz
            self.flat_views.append(views)

        self._use_nccl = (
            hasattr(torch.cuda, "nccl")
            and torch.cuda.nccl.is_available(self.flat_bufs)
        )
        self._p2p_recv: list[torch.Tensor] = (
            [] if self._use_nccl else
            [torch.empty_like(self.flat_bufs[0]) for _ in self.devices[1:]]
        )
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(self.devices))

    @property
    def sync_backend(self) -> str:
        return "nccl" if self._use_nccl else "p2p"

    def _fallback_to_p2p(self, exc: Exception) -> None:
        logger.warning("Multi-GPU NCCL sync failed (%s); falling back to P2P copy", exc)
        self._use_nccl = False
        if not self._p2p_recv:
            with torch.cuda.device(self.devices[0]):
                self._p2p_recv = [torch.empty_like(self.flat_bufs[0]) for _ in self.devices[1:]]

    def sync_all_from_master(self) -> None:
        """Copy both parameters and buffers from master (rank 0) to replicas."""
        src_net = self.nets[0].state_dict()
        for i in range(1, len(self.devices)):
            d = self.devices[i]
            self.nets[i].load_state_dict({k: v.to(d, non_blocking=True) for k, v in src_net.items()})
        for slot in self.aux_replicas:
            if slot[0] is not None:
                src_aux = slot[0].state_dict()
                for i in range(1, len(self.devices)):
                    d = self.devices[i]
                    assert slot[i] is not None
                    slot[i].load_state_dict({k: v.to(d, non_blocking=True) for k, v in src_aux.items()})
        for d in self.devices:
            torch.cuda.synchronize(d)

    def ensure_magnets(self, magnet_net: torch.nn.Module) -> None:
        src_id = id(magnet_net)
        if self._magnet_src_id == src_id and self.magnets[0] is magnet_net:
            return
        self.magnets = [magnet_net] + [
            copy.deepcopy(magnet_net).to(d).requires_grad_(False) for d in self.devices[1:]
        ]
        for m in self.magnets:
            assert m is not None
            m.eval()
        self._magnet_src_id = src_id

    def set_train(self) -> None:
        for m in self.nets:
            m.train()
        for slot in self.aux_replicas:
            for mod in slot:
                if mod is not None:
                    mod.train()

    def set_eval(self) -> None:
        for m in self.nets:
            m.eval()
        for slot in self.aux_replicas:
            for mod in slot:
                if mod is not None:
                    mod.eval()

    def _pack_grads_on_device(self, idx: int) -> None:
        dev = self.devices[idx]
        with torch.cuda.device(dev):
            buf = self.flat_bufs[idx]
            ps = self.param_lists[idx]
            views = self.flat_views[idx]
            src_grads = []
            dst_views = []
            has_none = False
            for p, v in zip(ps, views):
                if p.grad is not None:
                    src_grads.append(p.grad)
                    dst_views.append(v)
                else:
                    has_none = True
            if has_none:
                buf.zero_()
            if src_grads:
                torch._foreach_copy_(dst_views, src_grads)

    def reduce_grads_to_master(self, active_count: int, grad_clip_norm: float = 0.0) -> None:
        """Sum flat gradients from active GPUs onto GPU 0, optionally clip total
        L2 norm in-place on the single flat buffer (no CPU sync), and write back
        to master parameter `.grad` tensors."""
        with torch.no_grad():
            for i in range(active_count, len(self.devices)):
                with torch.cuda.device(self.devices[i]):
                    self.flat_bufs[i].zero_()
            for i in range(active_count):
                self._pack_grads_on_device(i)

            if self._use_nccl:
                try:
                    streams = [torch.cuda.current_stream(d) for d in self.devices]
                    torch.cuda.nccl.reduce(self.flat_bufs, root=0, streams=streams)
                except RuntimeError as exc:
                    for d in self.devices:
                        torch.cuda.synchronize(d)
                    self._fallback_to_p2p(exc)
            if not self._use_nccl:
                for d in self.devices:
                    torch.cuda.synchronize(d)
                with torch.cuda.device(self.devices[0]):
                    for i in range(1, len(self.devices)):
                        self._p2p_recv[i - 1].copy_(self.flat_bufs[i], non_blocking=True)
                    for r in self._p2p_recv:
                        self.flat_bufs[0].add_(r)

            with torch.cuda.device(self.devices[0]):
                if grad_clip_norm > 0.0:
                    total_norm = torch.linalg.vector_norm(self.flat_bufs[0])
                    clip_coef = torch.clamp(grad_clip_norm / (total_norm + 1e-6), max=1.0)
                    self.flat_bufs[0].mul_(clip_coef)
                master_ps = self.param_lists[0]
                master_views = self.flat_views[0]
                dst_grads = []
                for p in master_ps:
                    if p.grad is None:
                        p.grad = torch.empty_like(p)
                    dst_grads.append(p.grad)
                torch._foreach_copy_(dst_grads, master_views)

    def broadcast_params_from_master(self) -> None:
        """Pack master parameters into flat_bufs[0], broadcast to GPU 1..D-1,
        and unpack into replica parameters."""
        with torch.no_grad():
            with torch.cuda.device(self.devices[0]):
                torch._foreach_copy_(self.flat_views[0], self.param_lists[0])

            if self._use_nccl:
                try:
                    streams = [torch.cuda.current_stream(d) for d in self.devices]
                    torch.cuda.nccl.broadcast(self.flat_bufs, root=0, streams=streams)
                except RuntimeError as exc:
                    torch.cuda.synchronize(self.devices[0])
                    self._fallback_to_p2p(exc)
            if not self._use_nccl:
                torch.cuda.synchronize(self.devices[0])
                for i in range(1, len(self.devices)):
                    with torch.cuda.device(self.devices[i]):
                        self.flat_bufs[i].copy_(self.flat_bufs[0], non_blocking=True)

            for i in range(1, len(self.devices)):
                with torch.cuda.device(self.devices[i]):
                    torch._foreach_copy_(self.param_lists[i], self.flat_views[i])
            if not self._use_nccl:
                for d in self.devices:
                    torch.cuda.synchronize(d)

    def all_reduce_sum(self, tensors: list[torch.Tensor]) -> bool:
        """In-place GPU-to-GPU NCCL all-reduce (SUM) across `self.devices`.
        Returns True on success, False if NCCL is unavailable."""
        if not self._use_nccl:
            return False
        try:
            streams = [torch.cuda.current_stream(d) for d in self.devices]
            torch.cuda.nccl.all_reduce(tensors, streams=streams)
            return True
        except RuntimeError as exc:
            self._fallback_to_p2p(exc)
            return False

    def close(self) -> None:
        self.pool.shutdown(wait=False)
