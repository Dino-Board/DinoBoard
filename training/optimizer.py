"""Optimizers (AdamW / MuonAdamW), learning-rate schedules, and EMA updates."""
from __future__ import annotations

from collections import defaultdict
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

_NO_WD_SUBSTRINGS = (
    "embed",
    "rel_bias",
    "relation_bias",
    "type_bias",
    "film_scale",
    "film_shift",
)


def is_no_weight_decay_param(
    name: str,
    param: torch.Tensor,
    embedding_param_ids: set[int] | None = None,
) -> bool:
    """True for parameters excluded from decoupled weight decay:
    1D/scalar tensors, nn.Embedding weights / *embed*, bias tables
    (*rel_bias*, *relation_bias*, *type_bias*), and CPO FiLM (*film_scale*, *film_shift*)."""
    if param.ndim < 2:
        return True
    if embedding_param_ids is not None and id(param) in embedding_param_ids:
        return True
    low = name.lower()
    return any(tok in low for tok in _NO_WD_SUBSTRINGS)


def collect_no_weight_decay_param_ids(modules: dict[str, torch.nn.Module]) -> set[int]:
    """Return `id(p)` for every parameter across `modules` that must use zero weight decay."""
    embedding_param_ids = {
        id(p)
        for mod in modules.values()
        for sub in mod.modules()
        if isinstance(sub, torch.nn.Embedding)
        for p in sub.parameters(recurse=False)
    }
    no_decay_ids: set[int] = set()
    for mod in modules.values():
        for name, p in mod.named_parameters():
            if is_no_weight_decay_param(name, p, embedding_param_ids):
                no_decay_ids.add(id(p))
    return no_decay_ids


def is_fused_qkv_parameter(name: str, param: torch.Tensor) -> bool:
    """True for 2-D transformer fused QKV weights (`*.qkv.weight` with shape `[3*D, D]`)."""
    return (
        param.ndim == 2
        and name.endswith("qkv.weight")
        and param.shape[1] > 0
        and param.shape[0] == 3 * param.shape[1]
    )


class SelectiveAdamW(torch.optim.AdamW):
    """AdamW that skips decoupled weight decay on `no_decay_ids` while preserving
    a single named param_group per module (100% compatible with existing state_dicts,
    checkpoint resume, and fused CUDA AdamW kernels)."""

    def __init__(self, params, *, no_decay_ids: set[int] | None = None, **kwargs):
        super().__init__(params, **kwargs)
        self._no_decay_ids: set[int] = set(no_decay_ids) if no_decay_ids is not None else set()

    @torch.no_grad()
    def step(self, closure=None):
        saved_wds: list[float] = []
        for group in self.param_groups:
            wd = float(group["weight_decay"])
            saved_wds.append(wd)
            if wd != 0.0:
                lr = float(group["lr"])
                decay_ps = [
                    p for p in group["params"]
                    if p.grad is not None and not p.grad.is_sparse and id(p) not in self._no_decay_ids
                ]
                if decay_ps:
                    first_dev = decay_ps[0].device
                    if all(p.device == first_dev for p in decay_ps):
                        torch._foreach_mul_(decay_ps, 1.0 - lr * wd)
                    else:
                        factor = 1.0 - lr * wd
                        for p in decay_ps:
                            p.mul_(factor)
                group["weight_decay"] = 0.0
        try:
            return super().step(closure)
        finally:
            for group, wd in zip(self.param_groups, saved_wds):
                group["weight_decay"] = wd

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_groups = state_dict.get("param_groups", [])
        cur_sizes = [len(g["params"]) for g in self.param_groups]
        saved_sizes = [len(g["params"]) for g in saved_groups]
        if saved_sizes != cur_sizes:
            flat_pids = [pid for g in saved_groups for pid in g["params"]]
            if len(flat_pids) == sum(cur_sizes) and saved_groups:
                template = saved_groups[0]
                repacked_groups = []
                offset = 0
                for cur_g, sz in zip(self.param_groups, cur_sizes):
                    merged = {k: v for k, v in template.items() if k != "params"}
                    if "name" in cur_g:
                        merged["name"] = cur_g["name"]
                    merged["weight_decay"] = cur_g["weight_decay"]
                    merged["lr"] = cur_g["lr"]
                    merged["params"] = flat_pids[offset : offset + sz]
                    repacked_groups.append(merged)
                    offset += sz
                state_dict = {"state": state_dict["state"], "param_groups": repacked_groups}
        super().load_state_dict(state_dict)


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


_MuonGroupKey = tuple[torch.device, torch.dtype, int, int, bool]


class _CompatMuon(torch.optim.Optimizer):
    """PyTorch < 2.9 drop-in compatibility class matching `torch.optim.Muon`
    (identical defaults, param_groups, state_dict, and Newton-Schulz step)."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = None,
    ) -> None:
        if not 0.0 <= float(lr):
            raise ValueError(f"Learning rate should be >= 0 but is: {lr}")
        if not 0.0 <= float(momentum):
            raise ValueError(f"momentum should be >= 0 but is: {momentum}")
        if not 0.0 <= float(weight_decay):
            raise ValueError(f"weight decay should be >= 0 but is: {weight_decay}")
        if adjust_lr_fn is not None and adjust_lr_fn not in (
            "original",
            "match_rms_adamw",
            "spectral_unclamped",
        ):
            raise ValueError(f"Adjust learning rate function {adjust_lr_fn} is not supported")
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_coefficients": ns_coefficients,
            "eps": eps,
            "ns_steps": ns_steps,
            "adjust_lr_fn": adjust_lr_fn,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2:
                    raise ValueError(
                        f"Muon only supports 2D parameters whereas we found a parameter with size: {p.size()}"
                    )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            a, b, c = group["ns_coefficients"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adjust_lr_fn = group["adjust_lr_fn"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                buf = st["momentum_buffer"]
                buf.lerp_(grad, 1.0 - momentum)
                u = grad.lerp(buf, momentum) if nesterov else buf
                ortho = u.to(dtype=torch.bfloat16, copy=True)
                if grad.size(0) > grad.size(1):
                    ortho = ortho.T
                ortho.div_(ortho.norm().clamp(min=eps))
                for _ in range(ns_steps):
                    gram = ortho @ ortho.T
                    gram_u = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                    ortho = torch.addmm(ortho, gram_u, ortho, beta=a)
                if grad.size(0) > grad.size(1):
                    ortho = ortho.T
                rows, cols = p.shape[:2]
                if adjust_lr_fn is None or adjust_lr_fn == "original":
                    adj_lr = lr * math.sqrt(max(1.0, rows / cols))
                elif adjust_lr_fn == "match_rms_adamw":
                    adj_lr = lr * 0.2 * math.sqrt(max(rows, cols))
                elif adjust_lr_fn == "spectral_unclamped":
                    adj_lr = lr * math.sqrt(rows / cols)
                else:
                    adj_lr = lr
                p.mul_(1.0 - lr * wd)
                p.add_(ortho.to(p.dtype), alpha=-adj_lr)
        return loss


if not hasattr(torch.optim, "Muon"):
    torch.optim.Muon = _CompatMuon  # type: ignore[attr-defined]


class MuonAdamW:
    """torch.optim.Muon on muon_parameter_names(net), SelectiveAdamW on everything
    else (the PV net's remaining parameters as group "pv", each auxiliary head as
    its own group). Exposes the Optimizer surface the pipeline uses:
    param_groups (lr is set on all of them), state, zero_grad, step, state_dict.

    Runs Newton-Schulz orthogonalization batched by 2-D matrix shape via `torch.bmm`.
    Fused QKV matrices (`blocks.*.qkv.weight` with shape `[3*D, D]`) keep their
    `[3*D, D]` momentum_buffer in `state_dict` for 100% checkpoint compatibility,
    while splitting into 3 independent `[D, D]` heads for Newton-Schulz
    orthogonalization and RMS/aspect LR scaling.
    """

    def __init__(self, net, aux_heads, learning_rate, weight_decay, cfg):
        modules = {"pv": net, **aux_heads}
        self._no_decay_ids = collect_no_weight_decay_param_ids(modules)

        muon_names = set(muon_parameter_names(net))
        muon_named_params = [(n, p) for n, p in net.named_parameters() if n in muon_names]
        muon_params = [p for _, p in muon_named_params]
        adam_params = [p for n, p in net.named_parameters() if n not in muon_names]

        self.muon = torch.optim.Muon(
            [{"params": muon_params, "name": "pv_matrices"}], lr=learning_rate, weight_decay=weight_decay,
            momentum=cfg["momentum"], ns_steps=cfg["ns_steps"], adjust_lr_fn="match_rms_adamw")
        self._adam_named_params: dict[str, list[torch.nn.Parameter]] = {
            "pv": adam_params,
            **{n: list(m.parameters()) for n, m in aux_heads.items()},
        }
        self._init_lr = learning_rate
        self._init_wd = weight_decay
        adam_groups = [
            {"params": ps, "name": n} for n, ps in self._adam_named_params.items()
        ]
        self.adamw = SelectiveAdamW(
            adam_groups,
            no_decay_ids=self._no_decay_ids,
            lr=learning_rate, weight_decay=weight_decay,
            fused=_supports_fused_adamw(adam_groups))

        # Group floating-point 2-D Muon matrices by (device, dtype, rows, cols, is_fused_qkv)
        # for batched bmm Newton-Schulz (with [3D, D] -> 3x[D, D] split for fused QKV).
        self._batched_muon_enabled = (
            bool(muon_params)
            and all(p.is_floating_point() and p.ndim == 2 for p in muon_params)
        )
        self._shape_groups: list[tuple[_MuonGroupKey, list[torch.nn.Parameter]]] = []
        self._batched_bufs: dict[_MuonGroupKey, torch.Tensor] = {}
        if self._batched_muon_enabled:
            grouped: dict[_MuonGroupKey, list[torch.nn.Parameter]] = {}
            for name, p in muon_named_params:
                key: _MuonGroupKey = (
                    p.device,
                    p.dtype,
                    int(p.shape[0]),
                    int(p.shape[1]),
                    is_fused_qkv_parameter(name, p),
                )
                grouped.setdefault(key, []).append(p)
            for key, ps in grouped.items():
                dev, dt, rows, cols, _ = key
                self._shape_groups.append((key, ps))
                self._batched_bufs[key] = torch.zeros(
                    (len(ps), rows, cols), device=dev, dtype=dt
                )

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    @property
    def state(self):
        out = defaultdict(dict)
        out.update(self.muon.state)
        out.update(self.adamw.state)
        return out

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

        for key, ps in self._shape_groups:
            _, dt, rows, cols, is_qkv = key
            active_idx = [i for i, p in enumerate(ps) if p.grad is not None]
            if not active_idx:
                continue
            buf_full = self._batched_bufs[key]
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

            for i in active_idx:
                st = self.muon.state[ps[i]]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = buf_full[i]

            # Batched Newton-Schulz orthogonalization in bfloat16 (matches torch.optim.Muon).
            # For fused QKV [3*D, D], split into 3 independent [D, D] heads for NS + LR scaling
            # while keeping momentum_buffer stored as [3*D, D].
            m_active = len(active_ps)
            x = u.to(torch.bfloat16)
            if is_qkv:
                x = x.reshape(m_active * 3, cols, cols)
                eff_rows, eff_cols = cols, cols
            else:
                eff_rows, eff_cols = rows, cols

            transposed = eff_rows > eff_cols
            if transposed:
                x = x.mT
            x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
            for _ in range(ns_steps):
                a_mat = torch.bmm(x, x.mT)
                b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=b, alpha=c)
                x = torch.baddbmm(x, b_mat, x, beta=a, alpha=1.0)
            if transposed:
                x = x.mT

            x_out = x.to(dt)
            if is_qkv:
                x_out = x_out.reshape(m_active, rows, cols)

            if adjust_lr_fn == "match_rms_adamw":
                adj_lr = lr * 0.2 * math.sqrt(max(eff_rows, eff_cols))
            elif adjust_lr_fn is None or adjust_lr_fn == "original":
                adj_lr = lr * math.sqrt(max(1.0, eff_rows / eff_cols))
            elif adjust_lr_fn == "spectral_unclamped":
                adj_lr = lr * math.sqrt(eff_rows / eff_cols)
            else:
                adj_lr = lr
            all_active_ps.extend(active_ps)
            per_group_updates.append((active_ps, list(x_out.unbind(0)), adj_lr))

        if all_active_ps:
            if wd != 0.0:
                decay_ps = [p for p in all_active_ps if id(p) not in self._no_decay_ids]
                if decay_ps:
                    first_dev = decay_ps[0].device
                    if all(p.device == first_dev for p in decay_ps):
                        torch._foreach_mul_(decay_ps, 1.0 - lr * wd)
                    else:
                        factor = 1.0 - lr * wd
                        for p in decay_ps:
                            p.mul_(factor)
            for active_ps, upd_list, adj_lr in per_group_updates:
                torch._foreach_add_(active_ps, upd_list, alpha=-adj_lr)

    def _sync_batched_bufs_to_muon_state(self) -> None:
        if not self._batched_muon_enabled:
            return
        for key, ps in self._shape_groups:
            buf_full = self._batched_bufs[key]
            for i, p in enumerate(ps):
                st = self.muon.state.get(p)
                if st and "momentum_buffer" in st and st["momentum_buffer"].data_ptr() != buf_full[i].data_ptr():
                    st["momentum_buffer"] = buf_full[i].clone()

    def _sync_muon_state_to_batched_bufs(self) -> None:
        if not self._batched_muon_enabled:
            return
        for key, ps in self._shape_groups:
            buf_full = self._batched_bufs[key]
            buf_full.zero_()
            for i, p in enumerate(ps):
                st = self.muon.state.get(p)
                if st and "momentum_buffer" in st:
                    buf_full[i].copy_(st["momentum_buffer"])
                    st["momentum_buffer"] = buf_full[i]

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
        adam_state = state["adamw"]
        cur_names = list(self._adam_named_params.keys())
        saved_raw_groups = adam_state["param_groups"]
        saved_names = [g.get("name") for g in saved_raw_groups]
        total_saved = sum(len(g["params"]) for g in saved_raw_groups)
        total_cur = sum(len(ps) for ps in self._adam_named_params.values())
        if saved_names == cur_names or (all(n is None for n in saved_names) and total_saved == total_cur):
            self.adamw.load_state_dict(adam_state)
        else:
            saved_groups: dict[str, dict] = {}
            for i, g in enumerate(saved_raw_groups):
                name = g.get("name")
                if name is None:
                    if i >= len(_LEGACY_GROUP_NAMES):
                        raise ValueError(f"saved MuonAdamW has unnamed param group #{i}")
                    name = _LEGACY_GROUP_NAMES[i]
                saved_groups[name] = {**g, "name": name}
            if "pv" not in saved_groups:
                raise ValueError("saved MuonAdamW state has no 'pv' param group")
            kept = [n for n in cur_names if n in saved_groups]
            kept_ids = {pid for n in kept for pid in saved_groups[n]["params"]}
            for n in saved_groups:
                if n not in self._adam_named_params:
                    logger.info(f"Resume: dropped optimizer state of disabled '{n}'")
            kept_groups = [{"params": self._adam_named_params[n], "name": n} for n in kept]
            all_cuda = _supports_fused_adamw(
                [{"params": ps} for ps in self._adam_named_params.values()]
            )
            new_adamw = SelectiveAdamW(
                kept_groups,
                no_decay_ids=self._no_decay_ids,
                lr=self._init_lr,
                weight_decay=self._init_wd,
                fused=all_cuda,
            )
            new_adamw.load_state_dict({
                "state": {k: v for k, v in adam_state["state"].items() if k in kept_ids},
                "param_groups": [saved_groups[n] for n in kept],
            })
            for n in cur_names:
                if n not in saved_groups:
                    new_adamw.add_param_group({"params": self._adam_named_params[n], "name": n})
                    logger.info(f"Resume: '{n}' optimizer state freshly initialized")
            self.adamw = new_adamw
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
    """SelectiveAdamW with one named param group per module: "pv" for the PV net
    plus one per enabled auxiliary head (keyed by its config name).

    Saved groups are matched by name (unnamed groups from older checkpoints
    are positional: pv, score_head). A head enabled since the save starts
    with fresh moments, a head disabled since is dropped; any other mismatch
    raises in load_state_dict."""
    modules = {"pv": net, **aux_heads}
    no_decay_ids = collect_no_weight_decay_param_ids(modules)
    if saved_state is None:
        groups = [{"params": list(m.parameters()), "name": n} for n, m in modules.items()]
        return SelectiveAdamW(
            groups, no_decay_ids=no_decay_ids,
            lr=learning_rate, weight_decay=weight_decay,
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
    optimizer = SelectiveAdamW(
        kept_groups, no_decay_ids=no_decay_ids,
        lr=learning_rate, weight_decay=weight_decay, fused=all_cuda)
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
        s0 = int(schedule.get("start_step", 1))
        s1 = int(schedule.get("end_step", total_steps)) or total_steps
        if s1 <= s0:
            return base_lr if step <= s0 else lr_min
        progress = (step - s0) / (s1 - s0)
        progress = max(0.0, min(1.0, progress))
        return lr_min + (base_lr - lr_min) * 0.5 * (1.0 + math.cos(math.pi * progress))
    if sched_type == "step":
        gamma = schedule.get("gamma", 10.0)
        step_size = schedule.get("step_size", max(1, total_steps // 3))
        n_drops = (step - 1) // step_size
        return base_lr / (gamma ** n_drops)
    raise ValueError(f"unknown lr_schedule type: {sched_type!r}")
