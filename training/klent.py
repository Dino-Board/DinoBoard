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
- Targets: exact lambda-return G^lambda (lambda = exp(-1 / tau)) using expected
  state values V_t = sum_{a in legal} pi'(a|s_t) * Q_theta(s_t, a). For 2-player
  zero-sum games uses alternating-turn gamma = -1 (matching KazukiOhta/klent);
  for >2 players uses per-seat recursion.
- Losses:
  * policy: cross-entropy to pi'(a|s) over legal actions;
  * Q-head: MSE(Q_theta(s_t, a_t), G_t^lambda) on the taken action;
  * state-value head: MSE(V_theta(s_t), seat_rotated(G_t^lambda)) so canonical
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
    "alpha", "beta", "tau", "epochs", "minibatch_size",
    "q_loss_weight", "value_loss_weight", "zero_init_q",
}


@dataclass(frozen=True)
class KlentConfig:
    alpha: float
    beta: float
    tau: float
    epochs: int
    minibatch_size: int
    q_loss_weight: float
    value_loss_weight: float
    zero_init_q: bool


def parse_klent_config(train_cfg: dict) -> KlentConfig | None:
    """`training.algorithm` = "klent" requires `training.klent` with _KLENT_KEYS."""
    algorithm = parse_algorithm(train_cfg)
    if algorithm != "klent":
        if "klent" in train_cfg:
            raise ValueError("training.klent is set but training.algorithm is not 'klent'")
        return None
    block = train_cfg.get("klent")
    if not isinstance(block, dict) or set(block) != _KLENT_KEYS:
        raise ValueError(f"training.klent must have exactly {sorted(_KLENT_KEYS)}, got {block!r}")
    if not isinstance(block["zero_init_q"], bool):
        raise ValueError(f"training.klent.zero_init_q must be bool, got {block['zero_init_q']!r}")
    cfg = KlentConfig(
        alpha=float(block["alpha"]),
        beta=float(block["beta"]),
        tau=float(block["tau"]),
        epochs=int(block["epochs"]),
        minibatch_size=int(block["minibatch_size"]),
        q_loss_weight=float(block["q_loss_weight"]),
        value_loss_weight=float(block["value_loss_weight"]),
        zero_init_q=block["zero_init_q"],
    )
    for name in ("alpha", "beta", "value_loss_weight"):
        v = getattr(cfg, name)
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"training.klent.{name} must be finite >= 0, got {v}")
    if cfg.alpha + cfg.beta <= 0.0:
        raise ValueError("training.klent needs alpha + beta > 0")
    if not (math.isfinite(cfg.tau) and cfg.tau > 0.0):
        raise ValueError(f"training.klent.tau must be finite > 0, got {cfg.tau}")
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


def klent_lambda_targets(
    players: list[int],
    values: list[float],
    terminal_z: list[float],
    tau: float,
    num_players: int,
) -> list[float]:
    """Compute KLENT lambda-returns G^lambda with lambda = exp(-1 / tau).

    For 2-player zero-sum games (num_players == 2), follows KazukiOhta/klent's
    ply-by-ply recursion with sign = +1 if player[t+1] == player[t] else -1
    (standard alternating turns have sign = -1). For >2 players, runs the same
    lambda-return recursion independently over each seat's own turn sequence.
    """
    n = len(players)
    if n == 0:
        return []
    lam = math.exp(-1.0 / max(tau, 1e-12))
    targets = [0.0] * n
    if num_players == 2:
        targets[n - 1] = float(terminal_z[players[n - 1]])
        for t in range(n - 2, -1, -1):
            sign = 1.0 if players[t + 1] == players[t] else -1.0
            targets[t] = sign * ((1.0 - lam) * values[t + 1] + lam * targets[t + 1])
        return targets

    by_seat: dict[int, list[int]] = defaultdict(list)
    for idx, p in enumerate(players):
        by_seat[p].append(idx)
    for seat, idxs in by_seat.items():
        m = len(idxs)
        g = float(terminal_z[seat])
        targets[idxs[m - 1]] = g
        for k in range(m - 2, -1, -1):
            next_v = values[idxs[k + 1]]
            g = (1.0 - lam) * next_v + lam * g
            targets[idxs[k]] = g
    return targets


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
        self._mgpu_ids: tuple[int, int] | None = None

    def close(self) -> None:
        if self._mgpu is not None:
            self._mgpu.close()
            self._mgpu = None
            self._mgpu_ids = None

    def _ensure_mgpu(self, net: nn.Module, q_head: KlentQHead) -> MultiGpuReplicas | None:
        if len(self.devices) <= 1 or self.device.type != "cuda":
            return None
        key = (id(net), id(q_head))
        if self._mgpu is None or self._mgpu_ids != key:
            if self._mgpu is not None:
                self._mgpu.close()
            self._mgpu = MultiGpuReplicas(self.devices, net, [q_head, self.score_head])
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
    ) -> dict[str, float]:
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

        # Step 2: compute episode lambda-returns G^lambda and keep learner-seat rows.
        keep_indices: list[int] = []
        keep_actions: list[int] = []
        keep_g: list[float] = []
        keep_vt: list[list[float]] = []
        keep_scores: list[list[float]] = []

        for start, end, ep in ep_slices:
            latest_seat = ep["latest_seat"]
            players = [int(flat_samples[i]["player"]) for i in range(start, end)]
            vals = [float(v_exp_list[i]) for i in range(start, end)]
            g_vals = klent_lambda_targets(
                players, vals, ep["terminal_z_values"], cfg.tau, self.num_players)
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
