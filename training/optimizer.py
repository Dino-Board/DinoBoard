"""Optimizers (AdamW / MuonAdamW), learning-rate schedules, and EMA updates."""
from __future__ import annotations

import logging
import math
from typing import Any

import torch

logger = logging.getLogger("training.pipeline.optimizer")


@torch.no_grad()
def ema_update(ema_net: torch.nn.Module, net: torch.nn.Module, decay: float) -> None:
    for e, p in zip(ema_net.parameters(), net.parameters()):
        e.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
    for e, b in zip(ema_net.buffers(), net.buffers()):
        e.copy_(b)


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
    param_groups (lr is set on all of them), zero_grad, step, state_dict."""

    def __init__(self, net, aux_heads, learning_rate, weight_decay, cfg):
        muon_names = set(muon_parameter_names(net))
        muon_params = [p for n, p in net.named_parameters() if n in muon_names]
        adam_params = [p for n, p in net.named_parameters() if n not in muon_names]
        self.muon = torch.optim.Muon(
            [{"params": muon_params, "name": "pv_matrices"}], lr=learning_rate, weight_decay=weight_decay,
            momentum=cfg["momentum"], ns_steps=cfg["ns_steps"], adjust_lr_fn="match_rms_adamw")
        self.adamw = torch.optim.AdamW(
            [{"params": adam_params, "name": "pv"}]
            + [{"params": list(m.parameters()), "name": n} for n, m in aux_heads.items()],
            lr=learning_rate, weight_decay=weight_decay)

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self):
        self.muon.step()
        self.adamw.step()

    def state_dict(self):
        return {"type": "muon", "muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])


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
        return torch.optim.AdamW(
            [{"params": list(m.parameters()), "name": n} for n, m in modules.items()],
            lr=learning_rate, weight_decay=weight_decay)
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
    optimizer = torch.optim.AdamW(
        [{"params": list(modules[n].parameters()), "name": n} for n in kept],
        lr=learning_rate, weight_decay=weight_decay)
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
