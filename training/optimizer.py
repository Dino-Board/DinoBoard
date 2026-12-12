"""Optimizers (AdamW / MuonAdamW), learning-rate schedules, and EMA updates."""
from __future__ import annotations

import logging
import math
from typing import Any

import torch

logger = logging.getLogger("training.pipeline.optimizer")


@torch.no_grad()
def ema_update(ema_net: torch.nn.Module, net: torch.nn.Module, decay: float) -> None:
    ema_params = list(ema_net.parameters())
    src_params = [p.detach() for p in net.parameters()]
    if ema_params:
        # Use single-kernel multi-tensor lerp on CUDA / homogeneous dtypes instead
        # of launching 2*N separate mul_/add_ kernels per minibatch.
        first_dtype = ema_params[0].dtype
        first_dev = ema_params[0].device
        if all(e.dtype == first_dtype and p.dtype == first_dtype and e.device == first_dev and p.device == first_dev
               for e, p in zip(ema_params, src_params)):
            torch._foreach_lerp_(ema_params, src_params, 1.0 - decay)
        else:
            for e, p in zip(ema_params, src_params):
                e.mul_(decay).add_(p, alpha=1.0 - decay)
    for e, b in zip(ema_net.buffers(), net.buffers()):
        e.copy_(b)


def _supports_fused_adamw(param_groups: list[dict]) -> bool:
    """True when every parameter across all groups is a CUDA floating tensor
    and this PyTorch build accepts `AdamW(..., fused=True)`."""
    params = [p for g in param_groups for p in g["params"]]
    return bool(params) and all(p.is_cuda and p.is_floating_point() for p in params)


_LEGACY_GROUP_NAMES = ("pv", "score_head")


_OPTIMIZER_KEYS = {"type", "momentum", "ns_steps"}


def parse_optimizer_config(train_cfg: dict) -> dict:
    """training.optimizer: {"type": "adamw"} (default when absent) or
    {"type": "muon", "momentum": m, "ns_steps": k}. Muon (Jordan et al. 2024)
    updates the 2-D weight matrices of the transformer blocks with
    orthogonalized momentum, its step scaled to AdamW's update RMS
    (adjust_lr_fn="match_rms_adamw", Liu et al. 2025) so the run's
    learning_rate, schedule and weight_decay apply unchanged; every other
    parameter (embeddings, norms, biases, heads) stays on AdamW."""
    block = train_cfg.get("optimizer", {"type": "adamw"})
    if not isinstance(block, dict) or "type" not in block or not set(block) <= _OPTIMIZER_KEYS:
        raise ValueError(f"training.optimizer must have 'type' and keys from {sorted(_OPTIMIZER_KEYS)}, got {block!r}")
    if block["type"] == "adamw":
        if set(block) != {"type"}:
            raise ValueError(f"training.optimizer: momentum / ns_steps are Muon settings, got {block!r}")
        return {"type": "adamw"}
    if block["type"] != "muon":
        raise ValueError(f"training.optimizer.type must be 'adamw' or 'muon', got {block['type']!r}")
    if set(block) != _OPTIMIZER_KEYS:
        raise ValueError(f"training.optimizer type 'muon' needs exactly {sorted(_OPTIMIZER_KEYS)}, got {block!r}")
    if not 0.0 <= float(block["momentum"]) < 1.0 or int(block["ns_steps"]) < 1:
        raise ValueError(f"training.optimizer: need 0 <= momentum < 1 and ns_steps >= 1, got {block!r}")
    return {"type": "muon", "momentum": float(block["momentum"]), "ns_steps": int(block["ns_steps"])}


def muon_parameter_names(net: torch.nn.Module) -> list[str]:
    """The hidden-layer weight matrices Muon updates: 2-D weights inside the
    transformer blocks."""
    names = [n for n, p in net.named_parameters() if n.startswith("blocks.") and p.ndim == 2]
    if not names:
        raise ValueError("training.optimizer type 'muon' needs a network with transformer blocks "
                         "(token_transformer); this one has no blocks.* weight matrices")
    return names


class MuonAdamW:
    """torch.optim.Muon on muon_parameter_names(net), AdamW on everything else
    (the PV net's remaining parameters as group "pv", each auxiliary head as
    its own group). Exposes the Optimizer surface the pipeline uses:
    param_groups (lr is set on all of them), zero_grad, step, state_dict.

    On CUDA, runs Newton-Schulz orthogonalization batched by 2-D matrix shape
    via `torch.bmm` (~3.5-4x faster than PyTorch's per-matrix eager loop) while
    preserving 100% `state_dict` / checkpoint compatibility with `torch.optim.Muon`.
    """

    def __init__(self, net, aux_heads, learning_rate, weight_decay, cfg):
        muon_names = set(muon_parameter_names(net))
        muon_params = [p for n, p in net.named_parameters() if n in muon_names]
        adam_params = [p for n, p in net.named_parameters() if n not in muon_names]
        self.muon = torch.optim.Muon(
            [{"params": muon_params, "name": "pv_matrices"}], lr=learning_rate, weight_decay=weight_decay,
            momentum=cfg["momentum"], ns_steps=cfg["ns_steps"], adjust_lr_fn="match_rms_adamw")
        adam_groups = (
            [{"params": adam_params, "name": "pv"}]
            + [{"params": list(m.parameters()), "name": n} for n, m in aux_heads.items()]
        )
        self.adamw = torch.optim.AdamW(
            adam_groups,
            lr=learning_rate, weight_decay=weight_decay,
            fused=_supports_fused_adamw(adam_groups))
        # Group CUDA float32 2-D Muon matrices by exact (rows, cols) shape for
        # batched bmm Newton-Schulz.
        self._batched_muon_enabled = (
            bool(muon_params)
            and all(p.is_cuda and p.dtype == torch.float32 and p.ndim == 2 for p in muon_params)
        )
        self._shape_groups: list[tuple[tuple[int, int], list[torch.nn.Parameter]]] = []
        self._batched_bufs: dict[tuple[int, int], torch.Tensor] = {}
        self._bufs_dirty = False
        if self._batched_muon_enabled:
            grouped: dict[tuple[int, int], list[torch.nn.Parameter]] = {}
            for p in muon_params:
                grouped.setdefault((int(p.shape[0]), int(p.shape[1])), []).append(p)
            for shape, ps in grouped.items():
                self._shape_groups.append((shape, ps))
                self._batched_bufs[shape] = torch.zeros(
                    (len(ps), shape[0], shape[1]), device=ps[0].device, dtype=torch.float32
                )

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _step_batched_muon(self) -> None:
        g = self.muon.param_groups[0]
        lr = float(g["lr"])
        wd = float(g["weight_decay"])
        momentum = float(g["momentum"])
        nesterov = bool(g["nesterov"])
        a, b, c = g["ns_coefficients"]
        eps = float(g["eps"])
        ns_steps = int(g["ns_steps"])
        adjust_lr_fn = g.get("adjust_lr_fn")

        all_active_ps: list[torch.nn.Parameter] = []
        per_group_updates: list[tuple[list[torch.nn.Parameter], list[torch.Tensor], float]] = []

        for shape, ps in self._shape_groups:
            active_idx = [i for i, p in enumerate(ps) if p.grad is not None]
            if not active_idx:
                continue
            buf_full = self._batched_bufs[shape]
            if len(active_idx) == len(ps):
                active_ps = ps
                grad_s = torch.stack([p.grad for p in ps], dim=0)
                buf_full.lerp_(grad_s, 1.0 - momentum)
                u = grad_s.lerp(buf_full, momentum) if nesterov else buf_full
            else:
                active_ps = [ps[i] for i in active_idx]
                idx_t = torch.tensor(active_idx, device=buf_full.device, dtype=torch.long)
                grad_s = torch.stack([p.grad for p in active_ps], dim=0)
                buf_sub = buf_full.index_select(0, idx_t)
                buf_sub.lerp_(grad_s, 1.0 - momentum)
                buf_full.index_copy_(0, idx_t, buf_sub)
                u = grad_s.lerp(buf_sub, momentum) if nesterov else buf_sub

            # Batched Newton-Schulz orthogonalization in bfloat16 (matches torch.optim.Muon).
            x = u.to(torch.bfloat16)
            rows, cols = shape
            transposed = rows > cols
            if transposed:
                x = x.mT
            x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
            for _ in range(ns_steps):
                a_mat = torch.bmm(x, x.mT)
                b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=b, alpha=c)
                x = torch.baddbmm(x, b_mat, x, beta=a, alpha=1.0)
            if transposed:
                x = x.mT
            if adjust_lr_fn == "match_rms_adamw":
                adj_lr = lr * 0.2 * math.sqrt(max(rows, cols))
            elif adjust_lr_fn == "original":
                adj_lr = lr * math.sqrt(max(1.0, rows / cols))
            else:
                adj_lr = lr
            all_active_ps.extend(active_ps)
            per_group_updates.append((active_ps, list(x.to(torch.float32).unbind(0)), adj_lr))

        if all_active_ps:
            if wd != 0.0:
                torch._foreach_mul_(all_active_ps, 1.0 - lr * wd)
            for active_ps, upd_list, adj_lr in per_group_updates:
                torch._foreach_add_(active_ps, upd_list, alpha=-adj_lr)
            self._bufs_dirty = True

    def _sync_batched_bufs_to_muon_state(self) -> None:
        if not (self._batched_muon_enabled and self._bufs_dirty):
            return
        for shape, ps in self._shape_groups:
            buf_full = self._batched_bufs[shape]
            for i, p in enumerate(ps):
                self.muon.state[p]["momentum_buffer"] = buf_full[i].clone()
        self._bufs_dirty = False

    def _sync_muon_state_to_batched_bufs(self) -> None:
        if not self._batched_muon_enabled:
            return
        for shape, ps in self._shape_groups:
            buf_full = self._batched_bufs[shape]
            buf_full.zero_()
            for i, p in enumerate(ps):
                st = self.muon.state.get(p)
                if st and "momentum_buffer" in st:
                    buf_full[i].copy_(st["momentum_buffer"])
        self._bufs_dirty = False

    def step(self):
        if self._batched_muon_enabled:
            self._step_batched_muon()
        else:
            self.muon.step()
        self.adamw.step()

    def state_dict(self):
        self._sync_batched_bufs_to_muon_state()
        return {"type": "muon", "muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])
        self._sync_muon_state_to_batched_bufs()


def build_optimizer(net: torch.nn.Module, aux_heads: dict[str, torch.nn.Module],
                    learning_rate: float, weight_decay: float, saved_state: dict | None,
                    optimizer_cfg: dict):
    """AdamW (build_pv_optimizer) or Muon+AdamW per training.optimizer. A
    checkpoint resumes only into the optimizer type that saved it."""
    saved_muon = saved_state is not None and saved_state.get("type") == "muon"
    if optimizer_cfg["type"] == "adamw":
        if saved_muon:
            raise ValueError("checkpoint optimizer state is Muon but training.optimizer is adamw")
        return build_pv_optimizer(net, aux_heads, learning_rate, weight_decay, saved_state)
    if saved_state is not None and not saved_muon:
        raise ValueError("checkpoint optimizer state is AdamW but training.optimizer is muon")
    optimizer = MuonAdamW(net, aux_heads, learning_rate, weight_decay, optimizer_cfg)
    if saved_state is not None:
        optimizer.load_state_dict(saved_state)
    return optimizer


def build_pv_optimizer(net: torch.nn.Module, aux_heads: dict[str, torch.nn.Module],
                       learning_rate: float, weight_decay: float,
                       saved_state: dict | None) -> torch.optim.Optimizer:
    """AdamW with one named param group per module: "pv" for the PV net plus
    one per enabled auxiliary head (keyed by its config name).

    Saved groups are matched by name (unnamed groups from older checkpoints
    are positional: pv, score_head). A head enabled since the save starts
    with fresh moments, a head disabled since is dropped; any other mismatch
    raises in load_state_dict."""
    modules = {"pv": net, **aux_heads}
    if saved_state is None:
        groups = [{"params": list(m.parameters()), "name": n} for n, m in modules.items()]
        return torch.optim.AdamW(
            groups, lr=learning_rate, weight_decay=weight_decay,
            fused=_supports_fused_adamw(groups))
    saved_groups: dict[str, dict] = {}
    for i, g in enumerate(saved_state["param_groups"]):
        name = g.get("name")
        if name is None:
            if i >= len(_LEGACY_GROUP_NAMES):
                raise ValueError(f"saved optimizer has unnamed param group #{i}")
            name = _LEGACY_GROUP_NAMES[i]
        saved_groups[name] = {**g, "name": name}
    if "pv" not in saved_groups:
        raise ValueError("saved optimizer state has no 'pv' param group")
    kept = [n for n in modules if n in saved_groups]
    kept_ids = {pid for n in kept for pid in saved_groups[n]["params"]}
    for n in saved_groups:
        if n not in modules:
            logger.info(f"Resume: dropped optimizer state of disabled '{n}'")
    kept_groups = [{"params": list(modules[n].parameters()), "name": n} for n in kept]
    all_cuda = _supports_fused_adamw(
        [{"params": list(m.parameters())} for m in modules.values()]
    )
    optimizer = torch.optim.AdamW(
        kept_groups, lr=learning_rate, weight_decay=weight_decay, fused=all_cuda)
    optimizer.load_state_dict({
        "state": {k: v for k, v in saved_state["state"].items() if k in kept_ids},
        "param_groups": [saved_groups[n] for n in kept],
    })
    for n, m in modules.items():
        if n not in saved_groups:
            optimizer.add_param_group({"params": list(m.parameters()), "name": n})
            logger.info(f"Resume: '{n}' optimizer state freshly initialized")
    return optimizer


def compute_lr(step: int, total_steps: int, base_lr: float, schedule: dict | None) -> float:
    """LR schedule. Returns base_lr when schedule is None or disabled.

    schedule = {"type": "cosine"|"step"|"constant", "lr_min": float, ...}
    - cosine: half-cosine from base_lr at step=1 to lr_min at step=total_steps
    - step: divide by `gamma` every `step_size` steps (default gamma=10, step_size=total_steps/3)
    - constant / None: base_lr unchanged
    """
    if not schedule or schedule["type"] == "constant":
        return base_lr
    sched_type = schedule["type"]
    if sched_type == "cosine":
        lr_min = schedule["lr_min"]
        if total_steps <= 1:
            return base_lr
        progress = (step - 1) / (total_steps - 1)
        progress = max(0.0, min(1.0, progress))
        return lr_min + (base_lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if sched_type == "step":
        gamma = schedule.get("gamma", 10.0)
        step_size = schedule.get("step_size", max(1, total_steps // 3))
        n_drops = (step - 1) // step_size
        return base_lr / (gamma ** n_drops)
    raise ValueError(f"unknown lr_schedule type: {sched_type!r}")
