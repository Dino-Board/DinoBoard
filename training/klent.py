"""On-policy KLENT for the selfplay pipeline (`training.algorithm = "klent"`).

Implements KLENT from Ota et al. (ICML 2026), "Revisiting Regularized Policy
Optimization for Stable and Efficient Reinforcement Learning in Two-Player
Games" (arXiv:2602.10894, https://github.com/KazukiOhta/klent):

- Network: shared trunk with separate policy head pi_theta(a|s) and action-value
  head Q_theta(s, a) in [-1, 1] (tanh, zero-initialized by default). For
  TokenTransformerPVNet the Q-head mirrors the pointer + global routing so card
  and board-cell actions stay permutation-equivariant.
- Analytical regularized policy update (reverse-KL beta + entropy alpha):
      pi'(a|s) = softmax_{legal}( (beta * logits_theta(s, a) + Q_theta(s, a)) / (alpha + beta) )
- Selfplay: exports `model_klent_selfplay.onnx` emitting (improved_logits, value)
  so the C++ batched `policy_sampling` runner samples directly from pi'(a|s) at
  full throughput with zero C++ changes.
- Targets: pure Monte Carlo terminal outcome z_t = terminal_z[player_t] (no
  lambda / TD bootstrapping, preventing bootstrap value collapse on long games).
- Losses:
  * policy: cross-entropy to pi'(a|s) over legal actions;
  * Q-head: MSE(Q_theta(s_t, a_t), z_t) on the taken action;
  * state-value head: MSE(V_theta(s_t), seat_rotated(z_t)) so canonical
    `model_latest.onnx` works directly with PUCT / Gumbel / Rollout at test time;
  * optional score_head auxiliary MSE loss when configured.

Performance architecture (shared `on_policy_runtime`):
- Single-process multi-GPU data parallelism replicating `(net, q_head, score_head)`
  with flat-buffer NCCL/P2P gradient reduction and weight broadcast.
- Length-sorted, O(B * S^2) LPT load-balanced microbatching for variable-length
  token encoders (`variable_token_dim > 0`) in both target inference (Step 1)
  and supervised fitting (Step 3), while preserving exact logical-minibatch gradients.
- CUDA bf16 autocast on the trunk with fp32 log-softmax / KL / MSE losses.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import parse_algorithm
from .cpo import (
    CpoConfig,
    CpoFollowerHeads,
    KlentCpoFollowerSelfplayWrapper,
    compute_discrete_jsd,
    compute_ess_and_is_dev,
    parse_cpo_config,
)
from .model import TokenTransformerPVNet
from .on_policy_runtime import (
    DEFAULT_VAR_TOKEN_MICROBATCH_CAP,
    MultiGpuReplicas,
    pack_variable_feats,
    plan_microbatches,
    resolve_amp_mode,
    resolve_devices,
    stack_bool_masks,
)

_KLENT_KEYS = {
    "alpha", "beta", "epochs", "minibatch_size",
    "q_loss_weight", "value_loss_weight", "zero_init_q",
}
_KLENT_OPTIONAL_KEYS = {"cpo"}


@dataclass(frozen=True)
class KlentConfig:
    alpha: float
    beta: float
    epochs: int
    minibatch_size: int
    q_loss_weight: float
    value_loss_weight: float
    zero_init_q: bool
    cpo: CpoConfig | None = None


def parse_klent_config(train_cfg: dict) -> KlentConfig | None:
    """`training.algorithm` = "klent" requires `training.klent` with _KLENT_KEYS
    (plus optional `cpo` block for Leader-Follower Coupled Policy Optimization)."""
    algorithm = parse_algorithm(train_cfg)
    if algorithm != "klent":
        if "klent" in train_cfg:
            raise ValueError("training.klent is set but training.algorithm is not 'klent'")
        return None
    block = train_cfg.get("klent")
    if isinstance(block, dict) and "tau" in block:
        raise ValueError(
            "training.klent.tau has been removed: KLENT supervises pure terminal z "
            "without lambda bootstrapping. Remove 'tau' from training.klent."
        )
    if not isinstance(block, dict):
        raise ValueError(f"training.klent must be an object, got {block!r}")
    keys = set(block)
    missing = _KLENT_KEYS - keys
    extra = keys - (_KLENT_KEYS | _KLENT_OPTIONAL_KEYS)
    if missing or extra:
        raise ValueError(
            f"training.klent requires {sorted(_KLENT_KEYS)} (optional {sorted(_KLENT_OPTIONAL_KEYS)}), "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if not isinstance(block["zero_init_q"], bool):
        raise ValueError(f"training.klent.zero_init_q must be bool, got {block['zero_init_q']!r}")
    cpo_cfg = parse_cpo_config(block.get("cpo"), parent_path="training.klent")
    cfg = KlentConfig(
        alpha=float(block["alpha"]),
        beta=float(block["beta"]),
        epochs=int(block["epochs"]),
        minibatch_size=int(block["minibatch_size"]),
        q_loss_weight=float(block["q_loss_weight"]),
        value_loss_weight=float(block["value_loss_weight"]),
        zero_init_q=block["zero_init_q"],
        cpo=cpo_cfg,
    )
    for name in ("alpha", "beta", "value_loss_weight"):
        v = getattr(cfg, name)
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"training.klent.{name} must be finite >= 0, got {v}")
    if cfg.alpha + cfg.beta <= 0.0:
        raise ValueError("training.klent needs alpha + beta > 0")
    if cfg.epochs < 1 or cfg.minibatch_size < 1:
        raise ValueError("training.klent.epochs and minibatch_size must be >= 1")
    if not (math.isfinite(cfg.q_loss_weight) and cfg.q_loss_weight > 0.0):
        raise ValueError(f"training.klent.q_loss_weight must be finite > 0, got {cfg.q_loss_weight}")
    return cfg


class KlentQHead(nn.Module):
    """Separate action-value head Q(s, a) in [-1, 1] matching `net`'s action layout."""

    def __init__(self, net: nn.Module, action_space: int, zero_init: bool = True):
        super().__init__()
        self.is_token_transformer = isinstance(net, TokenTransformerPVNet)
        if self.is_token_transformer:
            d_model = net.embedding_dim
            num_ptr_heads = net.pointer_head.out_features
            self.pointer_head = nn.Linear(d_model, num_ptr_heads)
            self.global_head = nn.Linear(d_model, action_space)
            if zero_init:
                nn.init.zeros_(self.pointer_head.weight)
                nn.init.zeros_(self.pointer_head.bias)
                nn.init.zeros_(self.global_head.weight)
                nn.init.zeros_(self.global_head.bias)
        else:
            self.head = nn.Linear(net.embedding_dim, action_space)
            if zero_init:
                nn.init.zeros_(self.head.weight)
                nn.init.zeros_(self.head.bias)

    def forward_all(self, net: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (policy_logits, value_pred, embedding, q_values) from one trunk pass."""
        if self.is_token_transformer:
            h, g, n, anchor = net.forward_tokens(x)
            policy = net.project_action_head(h, g, n, anchor, net.pointer_head, net.global_policy)
            q_raw = net.project_action_head(h, g, n, anchor, self.pointer_head, self.global_head)
            return policy, net.value_head(g), g, torch.tanh(q_raw)
        policy, value, emb = net.forward_with_embedding(x)
        return policy, value, emb, torch.tanh(self.head(emb))


class KlentSelfplayWrapper(nn.Module):
    """Wraps (net, q_head) for ONNX selfplay export emitting (improved_logits, value)."""

    def __init__(self, net: nn.Module, q_head: KlentQHead, alpha: float, beta: float):
        super().__init__()
        self.net = net
        self.q_head = q_head
        self.alpha = float(alpha)
        self.beta = float(beta)

    @property
    def variable_tokens(self) -> bool:
        return bool(getattr(self.net, "variable_tokens", False))

    @property
    def token_dim(self) -> int:
        return int(getattr(self.net, "token_dim", 0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value, _, q_values = self.q_head.forward_all(self.net, x)
        denom = self.alpha + self.beta + 1e-12
        improved_logits = (self.beta * logits + q_values) / denom
        return improved_logits, value


def klent_terminal_targets(
    players: list[int],
    terminal_z: list[float],
) -> list[float]:
    """Pure Monte Carlo terminal outcome z for each ply (no lambda bootstrapping)."""
    return [float(terminal_z[p]) for p in players]


class KlentTrainer:
    """Runs one on-policy KLENT update per pipeline step."""

    def __init__(
        self,
        cfg: KlentConfig,
        *,
        num_players: int,
        action_space: int,
        device,
        features_to_tensor: Callable[[list], torch.Tensor],
        score_head: nn.Module | None,
        score_loss_weight: float,
        score_targets: Callable[[dict, int], list[float]] | None,
        devices: Sequence[torch.device | str] | None = None,
        variable_token_dim: int = 0,
        use_amp: bool | None = None,
        amp_mode: str = "auto",
        microbatch_cap: int = DEFAULT_VAR_TOKEN_MICROBATCH_CAP,
    ):
        self.cfg = cfg
        self.num_players = num_players
        self.action_space = action_space
        self.devices = resolve_devices(device, devices)
        self.device = self.devices[0]
        self.features_to_tensor = features_to_tensor
        self.score_head = score_head
        self.score_loss_weight = score_loss_weight
        self.score_targets = score_targets
        self.variable_token_dim = int(variable_token_dim)
        self.microbatch_cap = int(microbatch_cap)
        if self.microbatch_cap < 1:
            raise ValueError(f"KLENT microbatch_cap must be >= 1, got {self.microbatch_cap}")
        self.use_amp = resolve_amp_mode(
            self.device, amp_mode=amp_mode, use_amp=use_amp, label="KLENT"
        )
        self._mgpu: MultiGpuReplicas | None = None
        self._mgpu_ids: tuple[int, int, int] | None = None

    def close(self) -> None:
        if self._mgpu is not None:
            self._mgpu.close()
            self._mgpu = None
            self._mgpu_ids = None

    def _ensure_mgpu(
        self, net: nn.Module, q_head: KlentQHead, cpo_heads: CpoFollowerHeads | None = None
    ) -> MultiGpuReplicas | None:
        if len(self.devices) <= 1 or self.device.type != "cuda":
            return None
        key = (id(net), id(q_head), id(cpo_heads) if cpo_heads is not None else 0)
        if self._mgpu is None or self._mgpu_ids != key:
            if self._mgpu is not None:
                self._mgpu.close()
            self._mgpu = MultiGpuReplicas(self.devices, net, [q_head, self.score_head, cpo_heads])
            self._mgpu_ids = key
        return self._mgpu

    def _collect_episodes(self, episodes: list[dict[str, Any]]) -> tuple[list[dict], list[tuple[int, int, dict]]]:
        """Flatten kept samples while tracking episode slices for lambda-returns."""
        flat_samples: list[dict] = []
        ep_slices: list[tuple[int, int, dict]] = []
        for ep in episodes:
            z = ep["terminal_z_values"]
            if len(z) != self.num_players:
                raise ValueError(
                    f"episode terminal_z_values has {len(z)} entries, expected {self.num_players}")
            start = len(flat_samples)
            for s in ep["samples"]:
                if s.get("opening_exploration", False) or s.get("midgame_start", False):
                    continue
                if not s.get("policy_sampled", False):
                    raise ValueError(
                        "KLENT step got a sample that was not policy_sampled "
                        "(heuristic-guided or searched); KLENT steps need guidance ratio 0")
                flat_samples.append(s)
            end = len(flat_samples)
            if end > start:
                ep_slices.append((start, end, ep))
        return flat_samples, ep_slices

    def _eval_targets_on_device(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        chunks: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]],
    ) -> tuple[list[tuple[np.ndarray, torch.Tensor, np.ndarray]], dict[str, float]]:
        cfg = self.cfg
        denom = cfg.alpha + cfg.beta + 1e-12
        non_blocking = dev.type == "cuda"
        outputs: list[tuple[np.ndarray, torch.Tensor, np.ndarray]] = []
        stats = {"ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0}

        def _run() -> None:
            with torch.no_grad():
                for idx_np, feats_cpu, mask_cpu in chunks:
                    feats = feats_cpu.to(dev, non_blocking=non_blocking)
                    if feats.dtype != torch.float32:
                        feats = feats.float()
                    mask = mask_cpu.to(dev, non_blocking=non_blocking)
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=self.use_amp and dev.type == "cuda",
                    ):
                        logits, _, _, q_vals = q_head.forward_all(net, feats)
                    logits = logits.float()
                    q_vals = q_vals.float()
                    masked_logits = logits.masked_fill(~mask, -1e9)
                    log_pi = F.log_softmax(masked_logits, dim=-1)
                    pi = log_pi.exp()
                    imp_logits = ((cfg.beta * logits + q_vals) / denom).masked_fill(~mask, -1e9)
                    log_pi_imp = F.log_softmax(imp_logits, dim=-1)
                    pi_imp = log_pi_imp.exp()

                    v_exp = (pi_imp * q_vals).sum(dim=-1)
                    outputs.append((idx_np, pi_imp.cpu(), v_exp.cpu().numpy()))

                    zero = torch.zeros_like(pi)
                    stats["ent0"] += (-torch.where(mask, pi * log_pi, zero).sum(dim=-1)).sum().item()
                    stats["ent1"] += (-torch.where(mask, pi_imp * log_pi_imp, zero).sum(dim=-1)).sum().item()
                    stats["kl"] += (torch.where(mask, pi_imp * (log_pi_imp - log_pi), zero).sum(dim=-1)).sum().item()
                    stats["ret0"] += (pi * q_vals).sum(dim=-1).sum().item()
                    stats["ret1"] += v_exp.sum().item()

        if dev.type == "cuda":
            with torch.cuda.device(dev):
                _run()
        else:
            _run()
        return outputs, stats

    def _run_train_microbatches(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        score_head: nn.Module | None,
        microbatches: list[tuple],
        logical_m: int,
    ) -> dict[str, float]:
        cfg = self.cfg
        non_blocking = dev.type == "cuda"
        totals = {"policy_loss": 0.0, "q_loss": 0.0, "value_loss": 0.0, "score_loss": 0.0}

        def _run() -> None:
            for (m_size, feats_cpu, mask_cpu, target_p_cpu,
                 actions_cpu, g_cpu, vt_cpu, score_cpu) in microbatches:
                feats = feats_cpu.to(dev, non_blocking=non_blocking)
                if feats.dtype != torch.float32:
                    feats = feats.float()
                mask = mask_cpu.to(dev, non_blocking=non_blocking)
                target_p = target_p_cpu.to(dev, non_blocking=non_blocking)
                actions = actions_cpu.to(dev, non_blocking=non_blocking)
                g_t = g_cpu.to(dev, non_blocking=non_blocking)
                vt = vt_cpu.to(dev, non_blocking=non_blocking)
                score_t = score_cpu.to(dev, non_blocking=non_blocking) if score_cpu is not None else None

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=self.use_amp and dev.type == "cuda",
                ):
                    logits, value_pred, embedding, q_pred = q_head.forward_all(net, feats)
                    score_pred = score_head(embedding) if score_head is not None else None

                logits = logits.float()
                value_pred = value_pred.float()
                q_pred = q_pred.float()

                masked_logits = logits.masked_fill(~mask, -1e9)
                log_probs = F.log_softmax(masked_logits, dim=-1)
                policy_loss = -(torch.where(mask, target_p * log_probs, torch.zeros_like(log_probs))).sum(dim=-1).mean()

                q_taken = q_pred.gather(1, actions.unsqueeze(1)).squeeze(1)
                q_loss = F.mse_loss(q_taken, g_t)
                value_loss = F.mse_loss(value_pred, vt)
                loss = policy_loss + cfg.q_loss_weight * q_loss + cfg.value_loss_weight * value_loss

                if score_pred is not None and score_t is not None:
                    score_loss = F.mse_loss(score_pred.float(), score_t)
                    loss = loss + self.score_loss_weight * score_loss
                    totals["score_loss"] += score_loss.item() * m_size

                weight = m_size / logical_m
                (loss * weight).backward()

                totals["policy_loss"] += policy_loss.item() * m_size
                totals["q_loss"] += q_loss.item() * m_size
                totals["value_loss"] += value_loss.item() * m_size

        if dev.type == "cuda":
            with torch.cuda.device(dev):
                _run()
        else:
            _run()
        return totals

    def update(
        self,
        net: nn.Module,
        q_head: KlentQHead,
        optimizer: torch.optim.Optimizer,
        episodes: list[dict[str, Any]],
        step: int,
        grad_clip_norm: float,
        ema_update_fn: Callable[[], None] | None = None,
        cpo_heads: CpoFollowerHeads | None = None,
    ) -> dict[str, float]:
        if self.cfg.cpo is not None:
            if cpo_heads is None:
                raise ValueError("KLENT+CPO requires cpo_heads to be passed to KlentTrainer.update")
            return self._update_cpo(
                net, q_head, cpo_heads, optimizer, episodes, step, grad_clip_norm,
                ema_update_fn=ema_update_fn,
            )
        cfg = self.cfg
        flat_samples, ep_slices = self._collect_episodes(episodes)
        if not flat_samples:
            raise ValueError(f"KLENT step {step}: no decisions to train on")

        total_n = len(flat_samples)
        use_var_bucket = self.variable_token_dim > 0
        raw_feats_all: list | None = None
        feats_fixed_all: torch.Tensor | None = None
        lengths_all: np.ndarray | None = None
        if use_var_bucket:
            raw_feats_all = [s["features"] for s in flat_samples]
            lengths_all = np.fromiter((len(f) for f in raw_feats_all), dtype=np.int32, count=total_n)
        else:
            feats_fixed_all = self.features_to_tensor([s["features"] for s in flat_samples])
        mask_all_cpu = stack_bool_masks([s["legal_mask"] for s in flat_samples])

        mgpu = self._ensure_mgpu(net, q_head)
        num_devices = len(self.devices) if mgpu is not None else 1
        if mgpu is not None:
            mgpu.sync_all_from_master()
            mgpu.set_eval()
        else:
            net.eval()
            q_head.eval()

        # Step 1: evaluate current (net, q_head) over all collected states to compute
        # exact analytical targets pi'(a|s) and expected values V(s) = sum_a pi'(a|s) Q(s, a).
        # Uses length-bucketed microbatches and multi-GPU parallelism when available.
        all_idx_np = np.arange(total_n, dtype=np.int64)
        infer_cap = max(cfg.minibatch_size, self.microbatch_cap) if not use_var_bucket else self.microbatch_cap
        per_gpu_eval_idx = plan_microbatches(
            all_idx_np, lengths_all, num_devices, infer_cap, self.variable_token_dim
        )
        per_gpu_eval_chunks: list[list[tuple[np.ndarray, torch.Tensor, torch.Tensor]]] = [
            [] for _ in range(num_devices)
        ]
        for dev_i, idx_list in enumerate(per_gpu_eval_idx):
            for c_idx in idx_list:
                c_t = torch.from_numpy(c_idx)
                if raw_feats_all is not None:
                    f_cpu = pack_variable_feats(raw_feats_all, c_idx, self.variable_token_dim)
                else:
                    assert feats_fixed_all is not None
                    f_cpu = feats_fixed_all[c_t]
                per_gpu_eval_chunks[dev_i].append((c_idx, f_cpu, mask_all_cpu[c_t]))

        target_p_cpu = torch.empty((total_n, self.action_space), dtype=torch.float32)
        v_exp_list = np.empty(total_n, dtype=np.float64)
        stat_totals = {"ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0}

        if mgpu is None:
            outs, st = self._eval_targets_on_device(self.device, net, q_head, per_gpu_eval_chunks[0])
            eval_results = [(outs, st)]
        else:
            futs = [
                mgpu.pool.submit(
                    self._eval_targets_on_device,
                    mgpu.devices[i],
                    mgpu.nets[i],
                    mgpu.aux_replicas[0][i],
                    per_gpu_eval_chunks[i],
                )
                for i in range(num_devices)
                if per_gpu_eval_chunks[i]
            ]
            eval_results = [f.result() for f in futs]

        for outs, st in eval_results:
            for k, v in st.items():
                stat_totals[k] += v
            for c_idx, pi_imp_cpu, v_exp_np in outs:
                target_p_cpu[torch.from_numpy(c_idx)] = pi_imp_cpu
                v_exp_list[c_idx] = v_exp_np

        # Step 2: assign pure terminal outcome z and keep learner-seat rows.
        keep_indices: list[int] = []
        keep_actions: list[int] = []
        keep_g: list[float] = []
        keep_vt: list[list[float]] = []
        keep_scores: list[list[float]] = []

        for start, end, ep in ep_slices:
            latest_seat = ep["latest_seat"]
            players = [int(flat_samples[i]["player"]) for i in range(start, end)]
            g_vals = klent_terminal_targets(players, ep["terminal_z_values"])
            score_cache: dict[int, list[float]] = {}
            for offset, g in enumerate(g_vals):
                idx = start + offset
                p = players[offset]
                if latest_seat is not None and p != latest_seat:
                    continue
                keep_indices.append(idx)
                keep_actions.append(int(flat_samples[idx]["action_id"]))
                keep_g.append(g)
                other = -g / max(1, self.num_players - 1)
                keep_vt.append([g] + [other] * (self.num_players - 1))
                if self.score_head is not None and self.score_targets is not None:
                    if p not in score_cache:
                        score_cache[p] = self.score_targets(ep, p)
                    keep_scores.append(score_cache[p])

        n = len(keep_indices)
        if n == 0:
            raise ValueError(f"KLENT step {step}: no learner-seat decisions to train on")

        keep_idx_t = torch.as_tensor(keep_indices, dtype=torch.long)
        raw_feats_keep: list | None = None
        feats_fixed_keep: torch.Tensor | None = None
        lengths_keep: np.ndarray | None = None
        if raw_feats_all is not None:
            raw_feats_keep = [raw_feats_all[i] for i in keep_indices]
            assert lengths_all is not None
            lengths_keep = lengths_all[keep_indices]
        else:
            assert feats_fixed_all is not None
            feats_fixed_keep = feats_fixed_all.index_select(0, keep_idx_t)

        mask_keep = mask_all_cpu.index_select(0, keep_idx_t)
        target_p_keep = target_p_cpu.index_select(0, keep_idx_t)
        actions_keep = torch.as_tensor(keep_actions, dtype=torch.long)
        g_keep = torch.as_tensor(keep_g, dtype=torch.float32)
        vt_keep = torch.as_tensor(keep_vt, dtype=torch.float32)
        score_keep = (
            torch.as_tensor(keep_scores, dtype=torch.float32)
            if self.score_head is not None else None
        )

        # Explained variance of pre-update expected V against G^lambda.
        v_kept = torch.as_tensor(v_exp_list[keep_indices], dtype=torch.float32)
        var_g = g_keep.var(unbiased=False).item()
        q_ev = 1.0 - (g_keep - v_kept).var(unbiased=False).item() / var_g if var_g > 0 else 0.0

        # Step 3: supervised fitting of policy head, Q-head, state-value head, and optional score head.
        if mgpu is not None:
            mgpu.set_train()
        else:
            net.train()
            q_head.train()
            if self.score_head is not None:
                self.score_head.train()

        params = (list(net.parameters()) + list(q_head.parameters())
                  + (list(self.score_head.parameters()) if self.score_head is not None else []))

        totals: dict[str, float] = defaultdict(float)
        batches = 0
        for _epoch in range(cfg.epochs):
            perm = torch.randperm(n).numpy()
            for b0 in range(0, n, cfg.minibatch_size):
                mb_idx_np = perm[b0:b0 + cfg.minibatch_size]
                logical_m = len(mb_idx_np)
                per_gpu_indices = plan_microbatches(
                    mb_idx_np,
                    lengths_keep,
                    num_devices,
                    self.microbatch_cap,
                    self.variable_token_dim,
                )
                per_gpu_batches: list[list[tuple]] = [[] for _ in range(num_devices)]
                for dev_i, idx_list in enumerate(per_gpu_indices):
                    for c_idx in idx_list:
                        c_t = torch.from_numpy(c_idx)
                        if raw_feats_keep is not None:
                            f_cpu = pack_variable_feats(raw_feats_keep, c_idx, self.variable_token_dim)
                        else:
                            assert feats_fixed_keep is not None
                            f_cpu = feats_fixed_keep[c_t]
                        per_gpu_batches[dev_i].append((
                            len(c_idx),
                            f_cpu,
                            mask_keep[c_t],
                            target_p_keep[c_t],
                            actions_keep[c_t],
                            g_keep[c_t],
                            vt_keep[c_t],
                            score_keep[c_t] if score_keep is not None else None,
                        ))

                if mgpu is None:
                    optimizer.zero_grad(set_to_none=True)
                    mb_stats = self._run_train_microbatches(
                        self.device, net, q_head, self.score_head,
                        per_gpu_batches[0], logical_m,
                    )
                else:
                    active_gpus = [i for i in range(num_devices) if per_gpu_batches[i]]
                    for i in active_gpus:
                        with torch.cuda.device(mgpu.devices[i]):
                            for p in mgpu.param_lists[i]:
                                p.grad = None
                    futs = [
                        mgpu.pool.submit(
                            self._run_train_microbatches,
                            mgpu.devices[i],
                            mgpu.nets[i],
                            mgpu.aux_replicas[0][i],
                            mgpu.aux_replicas[1][i],
                            per_gpu_batches[i],
                            logical_m,
                        )
                        for i in active_gpus
                    ]
                    mb_stats = {"policy_loss": 0.0, "q_loss": 0.0, "value_loss": 0.0, "score_loss": 0.0}
                    for f in futs:
                        st = f.result()
                        for k, v in st.items():
                            mb_stats[k] += v
                    mgpu.reduce_grads_to_master(len(active_gpus))

                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
                optimizer.step()
                if ema_update_fn is not None:
                    ema_update_fn()
                if mgpu is not None:
                    mgpu.broadcast_params_from_master()

                totals["policy_loss"] += mb_stats["policy_loss"] / logical_m
                totals["q_loss"] += mb_stats["q_loss"] / logical_m
                totals["value_loss"] += mb_stats["value_loss"] / logical_m
                if self.score_head is not None:
                    totals["score_loss"] += mb_stats["score_loss"] / logical_m
                batches += 1

        out = {k: v / max(1, batches) for k, v in totals.items()}
        out.update({
            "samples": float(n),
            "ent0": stat_totals["ent0"] / total_n,
            "ent1": stat_totals["ent1"] / total_n,
            "kl": stat_totals["kl"] / total_n,
            "ret0": stat_totals["ret0"] / total_n,
            "ret1": stat_totals["ret1"] / total_n,
            "q_ev": q_ev,
            "minibatches": float(batches),
        })
        return out

    def _eval_targets_cpo_on_device(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        cpo_heads: CpoFollowerHeads,
        chunks: list[tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[list[tuple[np.ndarray, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]], dict[str, float]]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        denom_l = cfg.alpha + cfg.beta + 1e-12
        k_followers = cpo.num_followers
        alphas_f = torch.tensor(
            [cfg.alpha * s for s in cpo.follower_scales()],
            device=dev, dtype=torch.float32,
        )
        denoms_f = (alphas_f + cfg.beta + cpo.kl_to_leader + 1e-12).view(1, k_followers, 1)
        non_blocking = dev.type == "cuda"
        outputs: list[tuple[np.ndarray, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]] = []
        stats = {
            "ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0,
            "cpo_kl_fl_sum": 0.0, "cpo_kl_fl_cnt": 0.0, "cpo_jsd_sum": 0.0,
        }

        def _run() -> None:
            # Accumulate scalar diagnostics on device to avoid per-chunk GPU->CPU syncs.
            acc = torch.zeros(7, device=dev, dtype=torch.float64)
            cpo_kl_fl_cnt = 0.0
            with torch.no_grad():
                for idx_np, feats_cpu, mask_cpu, actions_cpu, beh_cpu in chunks:
                    feats = feats_cpu.to(dev, non_blocking=non_blocking)
                    if feats.dtype != torch.float32:
                        feats = feats.float()
                    mask = mask_cpu.to(dev, non_blocking=non_blocking)
                    actions = actions_cpu.to(dev, non_blocking=non_blocking)
                    beh = beh_cpu.to(dev, non_blocking=non_blocking)

                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=self.use_amp and dev.type == "cuda",
                    ):
                        l_logits, _, _, l_q, f_logits, f_q, _ = cpo_heads.forward_all_klent(net, q_head, feats)

                    l_logits = l_logits.float()
                    l_q = l_q.float()
                    f_logits = f_logits.float()
                    f_q = f_q.float()

                    masked_l = l_logits.masked_fill(~mask, -1e9)
                    log_pi_l = F.log_softmax(masked_l, dim=-1)
                    pi_l = log_pi_l.exp()
                    imp_l = ((cfg.beta * l_logits + l_q) / denom_l).masked_fill(~mask, -1e9)
                    log_pi_l_imp = F.log_softmax(imp_l, dim=-1)
                    pi_l_imp = log_pi_l_imp.exp()

                    mask_f = mask.unsqueeze(1)  # [B, 1, A]
                    imp_f = (
                        (cfg.beta * f_logits + cpo.kl_to_leader * l_logits.unsqueeze(1) + f_q) / denoms_f
                    ).masked_fill(~mask_f, -1e9)
                    log_pi_f_imp = F.log_softmax(imp_f, dim=-1)
                    pi_f_imp = log_pi_f_imp.exp()

                    # IS ratio r_{L,off}(s, a) = pi'_L(a|s) / pi'_{F_i}(a|s) for follower samples.
                    b_size = feats.shape[0]
                    ar = torch.arange(b_size, device=dev)
                    p_l_taken = pi_l_imp[ar, actions]
                    is_ratios = torch.ones(b_size, device=dev, dtype=torch.float32)
                    f_mask_rows = beh >= 0
                    if f_mask_rows.any():
                        f_rows = ar[f_mask_rows]
                        f_ids = beh[f_mask_rows]
                        f_acts = actions[f_mask_rows]
                        p_f_taken = pi_f_imp[f_rows, f_ids, f_acts].clamp_min(1e-8)
                        is_ratios[f_mask_rows] = p_l_taken[f_mask_rows] / p_f_taken

                        # Exact D_KL(pi'_{F_i} || pi'_L) on follower samples.
                        m_sub = mask[f_rows]
                        pf_sub = pi_f_imp[f_rows, f_ids]
                        lpf_sub = log_pi_f_imp[f_rows, f_ids]
                        lpl_sub = log_pi_l_imp[f_rows]
                        kl_fl = torch.where(m_sub, pf_sub * (lpf_sub - lpl_sub), torch.zeros_like(pf_sub)).sum(dim=-1)
                        acc[5] += kl_fl.sum().to(torch.float64)
                        cpo_kl_fl_cnt += float(f_rows.numel())

                    v_exp = (pi_l_imp * l_q).sum(dim=-1)
                    outputs.append((
                        idx_np,
                        pi_l_imp.cpu(),
                        pi_f_imp.cpu(),
                        v_exp.cpu().numpy(),
                        is_ratios.cpu().numpy(),
                    ))

                    zero = torch.zeros_like(pi_l)
                    acc[0] += (-torch.where(mask, pi_l * log_pi_l, zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[1] += (-torch.where(mask, pi_l_imp * log_pi_l_imp, zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[2] += (torch.where(mask, pi_l_imp * (log_pi_l_imp - log_pi_l), zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[3] += (pi_l * l_q).sum(dim=-1).sum().to(torch.float64)
                    acc[4] += v_exp.sum().to(torch.float64)
                    acc[6] += compute_discrete_jsd(f_logits, mask).sum().to(torch.float64)
            vals = acc.cpu().tolist()
            stats["ent0"] = vals[0]
            stats["ent1"] = vals[1]
            stats["kl"] = vals[2]
            stats["ret0"] = vals[3]
            stats["ret1"] = vals[4]
            stats["cpo_kl_fl_sum"] = vals[5]
            stats["cpo_kl_fl_cnt"] = cpo_kl_fl_cnt
            stats["cpo_jsd_sum"] = vals[6]

        if dev.type == "cuda":
            with torch.cuda.device(dev):
                _run()
        else:
            _run()
        return outputs, stats

    def _run_train_microbatches_cpo(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        score_head: nn.Module | None,
        cpo_heads: CpoFollowerHeads,
        microbatches: list[tuple],
        logical_m: int,
        leader_pi_w_sum: float,
        leader_w_sum: float,
        f_pi_w_sums: list[float],
        f_q_w_sums: list[float],
    ) -> dict[str, float]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        k_followers = cpo.num_followers
        non_blocking = dev.type == "cuda"
        totals = {
            "policy_loss": 0.0, "q_loss": 0.0, "value_loss": 0.0,
            "score_loss": 0.0, "cpo_f_loss": 0.0,
        }
        active_f_pi = max(1, sum(1 for w in f_pi_w_sums if w > 0.0))
        active_f_q = max(1, sum(1 for w in f_q_w_sums if w > 0.0))
        f_pi_den = torch.tensor(
            [w if w > 0.0 else 1.0 for w in f_pi_w_sums], device=dev, dtype=torch.float32
        )
        f_q_den = torch.tensor(
            [w if w > 0.0 else 1.0 for w in f_q_w_sums], device=dev, dtype=torch.float32
        )

        def _run() -> None:
            # Accumulate scalar losses on GPU to avoid 5 blocking .item() syncs per microbatch.
            loss_acc = torch.zeros(5, device=dev, dtype=torch.float64)
            for (m_size, feats_cpu, mask_cpu, target_l_cpu, target_f_cpu,
                 actions_cpu, g_cpu, vt_cpu, score_cpu, beh_cpu, w_l_pi_cpu, w_l_cpu) in microbatches:
                feats = feats_cpu.to(dev, non_blocking=non_blocking)
                if feats.dtype != torch.float32:
                    feats = feats.float()
                mask = mask_cpu.to(dev, non_blocking=non_blocking)
                target_l = target_l_cpu.to(dev, non_blocking=non_blocking)
                target_f = target_f_cpu.to(dev, non_blocking=non_blocking)
                actions = actions_cpu.to(dev, non_blocking=non_blocking)
                g_t = g_cpu.to(dev, non_blocking=non_blocking)
                vt = vt_cpu.to(dev, non_blocking=non_blocking)
                score_t = score_cpu.to(dev, non_blocking=non_blocking) if score_cpu is not None else None
                beh = beh_cpu.to(dev, non_blocking=non_blocking)
                w_l_pi = w_l_pi_cpu.to(dev, non_blocking=non_blocking)
                w_l = w_l_cpu.to(dev, non_blocking=non_blocking)

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16,
                    enabled=self.use_amp and dev.type == "cuda",
                ):
                    l_logits, l_value, emb, l_q, f_logits, f_q, trunk_cache = (
                        cpo_heads.forward_all_klent(net, q_head, feats)
                    )
                    score_pred = score_head(emb) if score_head is not None else None

                l_logits = l_logits.float()
                l_value = l_value.float()
                l_q = l_q.float()
                f_logits = f_logits.float()
                f_q = f_q.float()

                # --- Leader loss ---
                # Leader policy distillation CE sums over ALL legal actions at s_t and does
                # not depend on the sampled action a_t, so multiplying by single-action IS
                # ratio rho_t adds pure variance without de-biasing. Use state-level w_l_pi
                # for policy CE, and keep IS-weighted w_l for action/outcome-dependent heads.
                log_p_l = F.log_softmax(l_logits.masked_fill(~mask, -1e9), dim=-1)
                ce_l_row = -torch.where(mask, target_l * log_p_l, torch.zeros_like(log_p_l)).sum(dim=-1)
                q_l_taken = l_q.gather(1, actions.unsqueeze(1)).squeeze(1)
                q_l_row = (q_l_taken - g_t) ** 2
                v_l_row = ((l_value - vt) ** 2).mean(dim=-1)

                policy_loss_l = (w_l_pi * ce_l_row).sum() / leader_pi_w_sum
                q_loss_l = (w_l * q_l_row).sum() / leader_w_sum
                value_loss_l = (w_l * v_l_row).sum() / leader_w_sum
                loss = policy_loss_l + cfg.q_loss_weight * q_loss_l + cfg.value_loss_weight * value_loss_l

                if score_pred is not None and score_t is not None:
                    sc_row = ((score_pred.float() - score_t) ** 2).mean(dim=-1)
                    score_loss = (w_l * sc_row).sum() / leader_w_sum
                    loss = loss + self.score_loss_weight * score_loss
                    loss_acc[3] += score_loss.detach().to(torch.float64)

                # --- Follower losses (vectorized across all K followers) ---
                mask_f = mask.unsqueeze(1)  # [B, 1, A]
                log_p_f = F.log_softmax(f_logits.masked_fill(~mask_f, -1e9), dim=-1)
                ce_f = -torch.where(mask_f, target_f * log_p_f, torch.zeros_like(log_p_f)).sum(dim=-1)  # [B, K]
                act_exp = actions.view(-1, 1, 1).expand(-1, k_followers, 1)
                q_f_taken = f_q.gather(2, act_exp).squeeze(2)  # [B, K]
                q_f_err = (q_f_taken - g_t.unsqueeze(1)) ** 2  # [B, K]

                k_ids = torch.arange(k_followers, device=dev).unsqueeze(0)  # [1, K]
                own_mask = (beh.unsqueeze(1) == k_ids).float()  # [B, K]
                on_leader_mask = (beh == -1).float().unsqueeze(1)  # [B, 1]
                f_pi_weights = own_mask + cpo.follower_on_leader_weight * on_leader_mask  # [B, K]

                f_pi_loss = ((f_pi_weights * ce_f).sum(dim=0) / f_pi_den).sum() / active_f_pi
                f_q_loss = ((own_mask * q_f_err).sum(dim=0) / f_q_den).sum() / active_f_q
                f_total_loss = f_pi_loss + cfg.q_loss_weight * f_q_loss
                loss = loss + cpo.follower_loss_weight * f_total_loss

                # Optional exact discrete JSD diversity bonus (trunk-detached).
                if cpo.diversity_coef > 0.0 and k_followers >= 2:
                    f_logits_det = cpo_heads.forward_follower_logits_detached_trunk(net, trunk_cache).float()
                    jsd_bonus = compute_discrete_jsd(f_logits_det, mask).sum() / logical_m
                    loss = loss - cpo.diversity_coef * jsd_bonus

                loss.backward()

                loss_acc[0] += policy_loss_l.detach().to(torch.float64)
                loss_acc[1] += q_loss_l.detach().to(torch.float64)
                loss_acc[2] += value_loss_l.detach().to(torch.float64)
                loss_acc[4] += f_total_loss.detach().to(torch.float64)

            vals = loss_acc.cpu().tolist()
            totals["policy_loss"] = vals[0]
            totals["q_loss"] = vals[1]
            totals["value_loss"] = vals[2]
            totals["score_loss"] = vals[3]
            totals["cpo_f_loss"] = vals[4]

        if dev.type == "cuda":
            with torch.cuda.device(dev):
                _run()
        else:
            _run()
        return totals

    def _update_cpo(
        self,
        net: nn.Module,
        q_head: KlentQHead,
        cpo_heads: CpoFollowerHeads,
        optimizer: torch.optim.Optimizer,
        episodes: list[dict[str, Any]],
        step: int,
        grad_clip_norm: float,
        ema_update_fn: Callable[[], None] | None = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        k_followers = cpo.num_followers
        flat_samples, ep_slices = self._collect_episodes(episodes)
        if not flat_samples:
            raise ValueError(f"KLENT+CPO step {step}: no decisions to train on")

        # Keep valid samples & attach behavior agent id (-1=Leader, 0..K-1=Follower).
        keep_indices: list[int] = []
        keep_actions: list[int] = []
        keep_g: list[float] = []
        keep_scores: list[list[float]] = []
        keep_beh: list[int] = []
        f_vs_l_wins = 0.0
        f_vs_l_games = 0

        for start, end, ep in ep_slices:
            cpo_aid = int(ep.get("cpo_agent_id", -1))
            if cpo_aid >= k_followers or cpo_aid < -1:
                raise ValueError(f"Invalid ep['cpo_agent_id']={cpo_aid} for num_followers={k_followers}")
            opp_is_leader = bool(ep.get("cpo_opp_is_leader", False))
            latest_seat = ep["latest_seat"]
            players = [int(flat_samples[i]["player"]) for i in range(start, end)]
            g_vals = klent_terminal_targets(players, ep["terminal_z_values"])

            if cpo_aid >= 0 and opp_is_leader and latest_seat is not None:
                z_f = float(ep["terminal_z_values"][int(latest_seat)])
                f_vs_l_wins += 0.5 * (z_f + 1.0)
                f_vs_l_games += 1

            score_cache: dict[int, list[float]] = {}
            for offset, g in enumerate(g_vals):
                idx = start + offset
                p = players[offset]
                if cpo_aid == -1:
                    if latest_seat is not None and p != latest_seat:
                        continue
                    beh_id = -1
                else:
                    if latest_seat is None or p == latest_seat:
                        beh_id = cpo_aid
                    elif opp_is_leader:
                        beh_id = -1
                    else:
                        continue
                keep_indices.append(idx)
                keep_actions.append(int(flat_samples[idx]["action_id"]))
                keep_g.append(g)
                keep_beh.append(beh_id)
                if self.score_head is not None and self.score_targets is not None:
                    if p not in score_cache:
                        score_cache[p] = self.score_targets(ep, p)
                    keep_scores.append(score_cache[p])

        n = len(keep_indices)
        if n == 0:
            raise ValueError(f"KLENT+CPO step {step}: no decisions to train on after filtering")

        use_var_bucket = self.variable_token_dim > 0
        raw_feats_keep: list | None = None
        feats_fixed_keep: torch.Tensor | None = None
        lengths_keep: np.ndarray | None = None
        if use_var_bucket:
            raw_feats_keep = [flat_samples[i]["features"] for i in keep_indices]
            lengths_keep = np.fromiter((len(f) for f in raw_feats_keep), dtype=np.int32, count=n)
        else:
            feats_fixed_keep = self.features_to_tensor([flat_samples[i]["features"] for i in keep_indices])
        mask_keep = stack_bool_masks([flat_samples[i]["legal_mask"] for i in keep_indices])
        actions_keep = torch.as_tensor(keep_actions, dtype=torch.long)
        g_keep = torch.as_tensor(keep_g, dtype=torch.float32)
        if self.num_players == 2:
            vt_keep = torch.stack((g_keep, -g_keep), dim=1)
        else:
            other_col = (-g_keep / max(1, self.num_players - 1)).unsqueeze(1).expand(-1, self.num_players - 1)
            vt_keep = torch.cat((g_keep.unsqueeze(1), other_col), dim=1)
        beh_keep = torch.as_tensor(keep_beh, dtype=torch.long)
        score_keep = (
            torch.as_tensor(keep_scores, dtype=torch.float32)
            if self.score_head is not None else None
        )

        mgpu = self._ensure_mgpu(net, q_head, cpo_heads)
        num_devices = len(self.devices) if mgpu is not None else 1
        if mgpu is not None:
            mgpu.sync_all_from_master()
            mgpu.set_eval()
        else:
            net.eval()
            q_head.eval()
            cpo_heads.eval()

        # Step 1: evaluate Leader + all K Followers over kept states.
        all_idx_np = np.arange(n, dtype=np.int64)
        infer_cap = max(cfg.minibatch_size, self.microbatch_cap) if not use_var_bucket else self.microbatch_cap
        per_gpu_eval_idx = plan_microbatches(
            all_idx_np, lengths_keep, num_devices, infer_cap, self.variable_token_dim
        )
        per_gpu_eval_chunks: list[list[tuple]] = [[] for _ in range(num_devices)]
        for dev_i, idx_list in enumerate(per_gpu_eval_idx):
            for c_idx in idx_list:
                is_contig = (
                    raw_feats_keep is None
                    and len(c_idx) > 0
                    and int(c_idx[-1]) - int(c_idx[0]) == len(c_idx) - 1
                )
                if is_contig:
                    s0, s1 = int(c_idx[0]), int(c_idx[-1]) + 1
                    assert feats_fixed_keep is not None
                    per_gpu_eval_chunks[dev_i].append((
                        c_idx,
                        feats_fixed_keep[s0:s1],
                        mask_keep[s0:s1],
                        actions_keep[s0:s1],
                        beh_keep[s0:s1],
                    ))
                else:
                    c_t = torch.from_numpy(c_idx)
                    if raw_feats_keep is not None:
                        f_cpu = pack_variable_feats(raw_feats_keep, c_idx, self.variable_token_dim)
                    else:
                        assert feats_fixed_keep is not None
                        f_cpu = feats_fixed_keep[c_t]
                    per_gpu_eval_chunks[dev_i].append(
                        (c_idx, f_cpu, mask_keep[c_t], actions_keep[c_t], beh_keep[c_t])
                    )

        target_l_keep = torch.empty((n, self.action_space), dtype=torch.float32)
        target_f_keep = torch.empty((n, k_followers, self.action_space), dtype=torch.float32)
        v_exp_np = np.empty(n, dtype=np.float64)
        is_ratio_np = np.ones(n, dtype=np.float64)
        stat_totals = {
            "ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0,
            "cpo_kl_fl_sum": 0.0, "cpo_kl_fl_cnt": 0.0, "cpo_jsd_sum": 0.0,
        }

        if mgpu is None:
            outs, st = self._eval_targets_cpo_on_device(
                self.device, net, q_head, cpo_heads, per_gpu_eval_chunks[0]
            )
            eval_results = [(outs, st)]
        else:
            futs = [
                mgpu.pool.submit(
                    self._eval_targets_cpo_on_device,
                    mgpu.devices[i],
                    mgpu.nets[i],
                    mgpu.aux_replicas[0][i],
                    mgpu.aux_replicas[2][i],
                    per_gpu_eval_chunks[i],
                )
                for i in range(num_devices)
                if per_gpu_eval_chunks[i]
            ]
            eval_results = [f.result() for f in futs]

        for outs, st in eval_results:
            for k, v in st.items():
                stat_totals[k] += v
            for c_idx, pl_cpu, pf_cpu, ve, isr in outs:
                if (
                    raw_feats_keep is None
                    and len(c_idx) > 0
                    and int(c_idx[-1]) - int(c_idx[0]) == len(c_idx) - 1
                ):
                    s0, s1 = int(c_idx[0]), int(c_idx[-1]) + 1
                    target_l_keep[s0:s1] = pl_cpu
                    target_f_keep[s0:s1] = pf_cpu
                    v_exp_np[s0:s1] = ve
                    is_ratio_np[s0:s1] = isr
                else:
                    c_t = torch.from_numpy(c_idx)
                    target_l_keep[c_t] = pl_cpu
                    target_f_keep[c_t] = pf_cpu
                    v_exp_np[c_idx] = ve
                    is_ratio_np[c_idx] = isr

        is_ratio_t = torch.as_tensor(is_ratio_np, dtype=torch.float32)
        follower_rows = beh_keep >= 0
        cpo_ess, cpo_is_dev = compute_ess_and_is_dev(is_ratio_t[follower_rows])
        w_l_pi_keep = torch.where(
            follower_rows,
            torch.full_like(is_ratio_t, cpo.off_policy_weight),
            torch.ones_like(is_ratio_t),
        )
        w_l_keep = torch.where(
            follower_rows,
            cpo.off_policy_weight * is_ratio_t.clamp(0.0, cpo.is_clip),
            torch.ones_like(is_ratio_t),
        )

        v_kept = torch.as_tensor(v_exp_np, dtype=torch.float32)
        var_g = g_keep.var(unbiased=False).item()
        q_ev = 1.0 - (g_keep - v_kept).var(unbiased=False).item() / var_g if var_g > 0 else 0.0

        # Step 3: supervised fitting of Leader + K Followers.
        if mgpu is not None:
            mgpu.set_train()
        else:
            net.train()
            q_head.train()
            cpo_heads.train()
            if self.score_head is not None:
                self.score_head.train()

        params = (
            list(net.parameters()) + list(q_head.parameters()) + list(cpo_heads.parameters())
            + (list(self.score_head.parameters()) if self.score_head is not None else [])
        )

        totals: dict[str, float] = defaultdict(float)
        batches = 0
        for _epoch in range(cfg.epochs):
            perm = torch.randperm(n).numpy()
            for b0 in range(0, n, cfg.minibatch_size):
                mb_idx_np = perm[b0:b0 + cfg.minibatch_size]
                logical_m = len(mb_idx_np)
                mb_idx_t = torch.from_numpy(mb_idx_np)
                leader_pi_w_sum = max(float(w_l_pi_keep[mb_idx_t].sum().item()), 1e-8)
                leader_w_sum = max(float(w_l_keep[mb_idx_t].sum().item()), 1e-8)
                beh_mb = beh_keep[mb_idx_t]
                n_lead_mb = float((beh_mb == -1).sum().item())
                f_q_w_sums = [float((beh_mb == i).sum().item()) for i in range(k_followers)]
                f_pi_w_sums = [
                    f_q_w_sums[i] + cpo.follower_on_leader_weight * n_lead_mb
                    for i in range(k_followers)
                ]

                per_gpu_indices = plan_microbatches(
                    mb_idx_np, lengths_keep, num_devices, self.microbatch_cap, self.variable_token_dim
                )
                per_gpu_batches: list[list[tuple]] = [[] for _ in range(num_devices)]
                for dev_i, idx_list in enumerate(per_gpu_indices):
                    for c_idx in idx_list:
                        c_t = torch.from_numpy(c_idx)
                        if raw_feats_keep is not None:
                            f_cpu = pack_variable_feats(raw_feats_keep, c_idx, self.variable_token_dim)
                        else:
                            assert feats_fixed_keep is not None
                            f_cpu = feats_fixed_keep[c_t]
                        per_gpu_batches[dev_i].append((
                            len(c_idx),
                            f_cpu,
                            mask_keep[c_t],
                            target_l_keep[c_t],
                            target_f_keep[c_t],
                            actions_keep[c_t],
                            g_keep[c_t],
                            vt_keep[c_t],
                            score_keep[c_t] if score_keep is not None else None,
                            beh_keep[c_t],
                            w_l_pi_keep[c_t],
                            w_l_keep[c_t],
                        ))

                if mgpu is None:
                    optimizer.zero_grad(set_to_none=True)
                    mb_stats = self._run_train_microbatches_cpo(
                        self.device, net, q_head, self.score_head, cpo_heads,
                        per_gpu_batches[0], logical_m, leader_pi_w_sum, leader_w_sum,
                        f_pi_w_sums, f_q_w_sums,
                    )
                else:
                    active_gpus = [i for i in range(num_devices) if per_gpu_batches[i]]
                    for i in active_gpus:
                        with torch.cuda.device(mgpu.devices[i]):
                            for p in mgpu.param_lists[i]:
                                p.grad = None
                    futs = [
                        mgpu.pool.submit(
                            self._run_train_microbatches_cpo,
                            mgpu.devices[i],
                            mgpu.nets[i],
                            mgpu.aux_replicas[0][i],
                            mgpu.aux_replicas[1][i],
                            mgpu.aux_replicas[2][i],
                            per_gpu_batches[i],
                            logical_m,
                            leader_pi_w_sum,
                            leader_w_sum,
                            f_pi_w_sums,
                            f_q_w_sums,
                        )
                        for i in active_gpus
                    ]
                    mb_stats = {
                        "policy_loss": 0.0, "q_loss": 0.0, "value_loss": 0.0,
                        "score_loss": 0.0, "cpo_f_loss": 0.0,
                    }
                    for f in futs:
                        st = f.result()
                        for k, v in st.items():
                            mb_stats[k] += v
                    mgpu.reduce_grads_to_master(len(active_gpus))

                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
                optimizer.step()
                if ema_update_fn is not None:
                    ema_update_fn()
                if mgpu is not None:
                    mgpu.broadcast_params_from_master()

                for k, v in mb_stats.items():
                    if k == "score_loss" and self.score_head is None:
                        continue
                    totals[k] += v
                batches += 1

        out = {k: v / max(1, batches) for k, v in totals.items()}
        kl_fl_cnt = stat_totals["cpo_kl_fl_cnt"]
        out.update({
            "samples": float(n),
            "ent0": stat_totals["ent0"] / n,
            "ent1": stat_totals["ent1"] / n,
            "kl": stat_totals["kl"] / n,
            "ret0": stat_totals["ret0"] / n,
            "ret1": stat_totals["ret1"] / n,
            "q_ev": q_ev,
            "minibatches": float(batches),
            "cpo_ess": cpo_ess,
            "cpo_is_dev": cpo_is_dev,
            "cpo_kl_fl": stat_totals["cpo_kl_fl_sum"] / kl_fl_cnt if kl_fl_cnt > 0 else 0.0,
            "cpo_jsd": stat_totals["cpo_jsd_sum"] / n,
            "cpo_f_winrate": f_vs_l_wins / f_vs_l_games if f_vs_l_games > 0 else 0.5,
        })
        return out
