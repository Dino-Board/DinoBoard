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

import logging
import math
import os
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

from .config import parse_algorithm
from .cpo import (
    CpoConfig,
    CpoFollowerHeads,
    KlentCpoFollowerSelfplayWrapper,
    compute_discrete_jsd,
    compute_ess_and_is_dev,
    parse_cpo_config,
    resolve_cpo_sample_behavior_id,
)
from .game_ids import is_team_2v2_game
from .model import TokenTransformerPVNet, padded_token_count
from .on_policy_runtime import (
    DEFAULT_VAR_TOKEN_MICROBATCH_CAP,
    GpuStepBuffer,
    MultiGpuReplicas,
    build_gpu_step_buffers,
    pack_variable_feats,
    plan_microbatches,
    resolve_amp_mode,
    resolve_devices,
    stack_bool_masks,
)
from .selfplay_eval import rotate_z_values

_KLENT_KEYS = {
    "alpha", "beta", "epochs", "minibatch_size",
    "q_loss_weight", "value_loss_weight", "zero_init_q",
}
_KLENT_OPTIONAL_KEYS = {"cpo", "alpha_schedule"}
_ALPHA_SCHEDULE_TYPES = ("cosine", "linear", "constant")


@dataclass(frozen=True)
class AlphaSchedule:
    type: str
    alpha_min: float
    start_step: int = 1
    end_step: int = 0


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
    alpha_schedule: AlphaSchedule | None = None


def _parse_alpha_schedule(raw: Any, base_alpha: float, beta: float) -> AlphaSchedule | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"training.klent.alpha_schedule must be an object, got {raw!r}")
    allowed = {"type", "alpha_min", "start_step", "hold_steps", "end_step"}
    extra = set(raw) - allowed
    if extra:
        raise ValueError(f"training.klent.alpha_schedule has unknown keys {sorted(extra)}")
    if "start_step" in raw and "hold_steps" in raw:
        raise ValueError("training.klent.alpha_schedule cannot set both 'start_step' and 'hold_steps'")
    sched_type = raw.get("type", "cosine")
    if sched_type not in _ALPHA_SCHEDULE_TYPES:
        raise ValueError(
            f"training.klent.alpha_schedule.type must be one of {_ALPHA_SCHEDULE_TYPES}, got {sched_type!r}"
        )
    if sched_type == "constant":
        alpha_min = float(raw.get("alpha_min", base_alpha))
    else:
        if "alpha_min" not in raw:
            raise ValueError(f"training.klent.alpha_schedule (type={sched_type!r}) requires 'alpha_min'")
        if isinstance(raw["alpha_min"], bool) or not isinstance(raw["alpha_min"], (int, float)):
            raise ValueError(f"training.klent.alpha_schedule.alpha_min must be a number, got {raw['alpha_min']!r}")
        alpha_min = float(raw["alpha_min"])
    if not (math.isfinite(alpha_min) and 0.0 <= alpha_min <= base_alpha):
        raise ValueError(
            f"training.klent.alpha_schedule.alpha_min must satisfy 0 <= alpha_min <= alpha ({base_alpha}), "
            f"got {alpha_min}"
        )
    if alpha_min + beta <= 0.0:
        raise ValueError("training.klent.alpha_schedule needs alpha_min + beta > 0")

    if "hold_steps" in raw:
        hs = raw["hold_steps"]
        if isinstance(hs, bool) or not isinstance(hs, int) or hs < 0:
            raise ValueError(f"training.klent.alpha_schedule.hold_steps must be int >= 0, got {hs!r}")
        start_step = max(1, hs)
    else:
        ss = raw.get("start_step", 1)
        if isinstance(ss, bool) or not isinstance(ss, int) or ss < 1:
            raise ValueError(f"training.klent.alpha_schedule.start_step must be int >= 1, got {ss!r}")
        start_step = ss

    es = raw.get("end_step", 0)
    if isinstance(es, bool) or not isinstance(es, int) or es < 0:
        raise ValueError(f"training.klent.alpha_schedule.end_step must be int >= 0, got {es!r}")
    if es > 0 and es < start_step:
        raise ValueError(
            f"training.klent.alpha_schedule.end_step ({es}) must be 0 or >= start_step ({start_step})"
        )
    return AlphaSchedule(type=str(sched_type), alpha_min=alpha_min, start_step=start_step, end_step=es)


def compute_klent_alpha(cfg: KlentConfig, step: int, total_steps: int) -> float:
    """Evaluate active Leader `alpha` at 1-indexed `step` out of `total_steps`."""
    sched = cfg.alpha_schedule
    if sched is None or sched.type == "constant":
        return float(cfg.alpha)
    eff_start = sched.start_step
    eff_end = sched.end_step if sched.end_step > 0 else int(total_steps)
    if step <= eff_start or eff_end <= eff_start:
        return float(cfg.alpha)
    if step >= eff_end:
        return float(sched.alpha_min)
    progress = max(0.0, min(1.0, (step - eff_start) / (eff_end - eff_start)))
    if sched.type == "cosine":
        return float(sched.alpha_min + (cfg.alpha - sched.alpha_min) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    if sched.type == "linear":
        return float(cfg.alpha + (sched.alpha_min - cfg.alpha) * progress)
    raise ValueError(f"unknown alpha_schedule type: {sched.type!r}")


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
    alpha_val = float(block["alpha"])
    beta_val = float(block["beta"])
    for name, v in (("alpha", alpha_val), ("beta", beta_val), ("value_loss_weight", float(block["value_loss_weight"]))):
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"training.klent.{name} must be finite >= 0, got {v}")
    if alpha_val + beta_val <= 0.0:
        raise ValueError("training.klent needs alpha + beta > 0")
    alpha_sched = _parse_alpha_schedule(block.get("alpha_schedule"), alpha_val, beta_val)
    cfg = KlentConfig(
        alpha=alpha_val,
        beta=beta_val,
        epochs=int(block["epochs"]),
        minibatch_size=int(block["minibatch_size"]),
        q_loss_weight=float(block["q_loss_weight"]),
        value_loss_weight=float(block["value_loss_weight"]),
        zero_init_q=block["zero_init_q"],
        cpo=cpo_cfg,
        alpha_schedule=alpha_sched,
    )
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
    """Wraps (net, q_head) for ONNX selfplay export emitting (improved_logits, value).

    Stores scaling coefficients in registered buffers so `FastOnnxExporter`
    updates annealed `alpha` in-place via `state_dict` without re-tracing.
    """

    def __init__(self, net: nn.Module, q_head: KlentQHead, alpha: float, beta: float):
        super().__init__()
        self.net = net
        self.q_head = q_head
        self.alpha = float(alpha)
        self.beta = float(beta)
        p = next(net.parameters(), None)
        dev = p.device if p is not None else torch.device("cpu")
        self.register_buffer("coef_logits", torch.empty(1, dtype=torch.float32, device=dev))
        self.register_buffer("coef_q", torch.empty(1, dtype=torch.float32, device=dev))
        self.set_hyperparams(alpha)

    def set_hyperparams(self, alpha: float) -> None:
        self.alpha = float(alpha)
        denom = self.alpha + self.beta + 1e-12
        with torch.no_grad():
            self.coef_logits.fill_(self.beta / denom)
            self.coef_q.fill_(1.0 / denom)

    @property
    def variable_tokens(self) -> bool:
        return bool(getattr(self.net, "variable_tokens", False))

    @property
    def token_dim(self) -> int:
        return int(getattr(self.net, "token_dim", 0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value, _, q_values = self.q_head.forward_all(self.net, x)
        improved_logits = self.coef_logits * logits + self.coef_q * q_values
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
        augmenter: Any = None,
        augment_rng: np.random.Generator | None = None,
        game_id: str = "",
        team_2v2: bool = False,
    ):
        self.cfg = cfg
        self.current_alpha = float(cfg.alpha)
        self.current_kl_to_leader = float(cfg.cpo.kl_to_leader) if cfg.cpo is not None else 0.0
        self.num_players = num_players
        self.team_2v2 = bool(team_2v2 or is_team_2v2_game(game_id)) and self.num_players == 4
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
        self.augmenter = augmenter
        self.augment_rng = augment_rng if augment_rng is not None else np.random.default_rng(0)
        self.use_amp = resolve_amp_mode(
            self.device, amp_mode=amp_mode, use_amp=use_amp, label="KLENT"
        )
        self._mgpu: MultiGpuReplicas | None = None
        self._mgpu_ids: tuple[int, int, int] | None = None
        # Opt-in torch.compile (DINO_ENABLE_COMPILE=1): on multi-GPU or variable-length
        # token models, TorchDynamo caches per code object with device-index and size
        # threshold guards, triggering multi-minute recompilation stalls.
        self._compile_enabled = (
            self.device.type == "cuda"
            and hasattr(torch, "compile")
            and os.environ.get("DINO_ENABLE_COMPILE", "0") == "1"
            and os.environ.get("DINO_DISABLE_COMPILE", "0") != "1"
        )
        self._compile_lock = threading.Lock()
        self._compiled_klent: dict[tuple[int, int, int], list[Any]] = {}
        self._compiled_cpo: dict[tuple[int, int, int, int], list[Any]] = {}

    def state_dict(self) -> dict[str, Any]:
        return {
            "current_kl_to_leader": float(self.current_kl_to_leader),
            "current_alpha": float(self.current_alpha),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if isinstance(state, dict) and "current_kl_to_leader" in state and self.cfg.cpo is not None:
            cpo = self.cfg.cpo
            val = float(state["current_kl_to_leader"])
            if cpo.ess_target is not None:
                val = min(cpo.kl_to_leader_max, max(cpo.kl_to_leader_min, val))
            self.current_kl_to_leader = val

    def close(self) -> None:
        if self._mgpu is not None:
            self._mgpu.close()
            self._mgpu = None
            self._mgpu_ids = None
        self._compiled_klent.clear()
        self._compiled_cpo.clear()

    def _ensure_mgpu(
        self, net: nn.Module, q_head: KlentQHead, cpo_heads: CpoFollowerHeads | None = None
    ) -> MultiGpuReplicas | None:
        if len(self.devices) <= 1 or self.device.type != "cuda":
            return None
        key = (id(net), id(q_head), id(cpo_heads) if cpo_heads is not None else 0)
        if self._mgpu is None or self._mgpu_ids != key:
            if self._mgpu is not None:
                self._mgpu.close()
            self._compiled_klent.clear()
            self._compiled_cpo.clear()
            self._mgpu = MultiGpuReplicas(self.devices, net, [q_head, self.score_head, cpo_heads])
            self._mgpu_ids = key
        return self._mgpu

    def _get_compiled_klent_fn(
        self, net: nn.Module, q_head: KlentQHead, score_head: nn.Module | None
    ) -> list[Any] | None:
        if not self._compile_enabled:
            return None
        key = (id(net), id(q_head), id(score_head) if score_head is not None else 0)
        entry = self._compiled_klent.get(key)
        if entry is not None:
            return entry
        with self._compile_lock:
            entry = self._compiled_klent.get(key)
            if entry is not None:
                return entry
            use_amp = self.use_amp
            q_w = float(self.cfg.q_loss_weight)
            v_w = float(self.cfg.value_loss_weight)
            s_w = float(self.score_loss_weight)

            def _fwd_loss(feats, mask, target_p, actions, g_t, vt, score_t):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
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
                loss = policy_loss + q_w * q_loss + v_w * value_loss
                if score_pred is not None and score_t is not None:
                    score_loss = F.mse_loss(score_pred.float(), score_t)
                    loss = loss + s_w * score_loss
                else:
                    score_loss = loss.new_zeros(())
                return loss, policy_loss, q_loss, value_loss, score_loss

            try:
                compiled = torch.compile(_fwd_loss, dynamic=True)
            except Exception as exc:
                logger.warning("KLENT torch.compile disabled (falling back to eager): %s", exc)
                self._compile_enabled = False
                return None
            entry = [compiled, False]
            self._compiled_klent[key] = entry
            return entry

    def _get_compiled_cpo_fn(
        self,
        net: nn.Module,
        q_head: KlentQHead,
        score_head: nn.Module | None,
        cpo_heads: CpoFollowerHeads,
    ) -> list[Any] | None:
        if not self._compile_enabled:
            return None
        key = (id(net), id(q_head), id(score_head) if score_head is not None else 0, id(cpo_heads))
        entry = self._compiled_cpo.get(key)
        if entry is not None:
            return entry
        with self._compile_lock:
            entry = self._compiled_cpo.get(key)
            if entry is not None:
                return entry
            use_amp = self.use_amp
            cfg = self.cfg
            cpo = cfg.cpo
            assert cpo is not None
            k_followers = cpo.num_followers
            q_w = float(cfg.q_loss_weight)
            v_w = float(cfg.value_loss_weight)
            s_w = float(self.score_loss_weight)
            f_on_l_w = float(cpo.follower_on_leader_weight)
            f_loss_w = float(cpo.follower_loss_weight)
            div_coef = float(cpo.diversity_coef)
            beta_val = float(cfg.beta)
            use_jsd = div_coef > 0.0 and k_followers >= 2

            def _fwd_loss_cpo(
                feats, mask, target_l, target_f, actions, g_t, q_target_l, vt, score_t,
                beh, w_l_pi, denoms_f, f_pi_den, f_q_den, k_ids, scalars_t,
            ):
                # scalars_t = [leader_pi_w_sum, gamma, logical_m, active_f_pi, active_f_q]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    l_logits, l_value, emb, l_q, f_logits, f_q, trunk_cache = (
                        cpo_heads.forward_all_klent(net, q_head, feats)
                    )
                    score_pred = score_head(emb) if score_head is not None else None
                    f_logits_det = (
                        cpo_heads.forward_follower_logits_detached_trunk(net, trunk_cache)
                        if use_jsd else None
                    )

                l_logits = l_logits.float()
                l_value = l_value.float()
                l_q = l_q.float()
                f_logits = f_logits.float()
                f_q = f_q.float()

                log_p_l = F.log_softmax(l_logits.masked_fill(~mask, -1e9), dim=-1)
                ce_l_row = -torch.where(mask, target_l * log_p_l, torch.zeros_like(log_p_l)).sum(dim=-1)
                q_l_taken = l_q.gather(1, actions.unsqueeze(1)).squeeze(1)
                q_l_row = (q_l_taken - q_target_l) ** 2
                v_l_row = ((l_value - vt) ** 2).mean(dim=-1)

                policy_loss_l = (w_l_pi * ce_l_row).sum() / scalars_t[0]
                q_loss_l = (w_l_pi * q_l_row).sum() / scalars_t[0]
                value_loss_l = (w_l_pi * v_l_row).sum() / scalars_t[0]
                loss = policy_loss_l + q_w * q_loss_l + v_w * value_loss_l

                if score_pred is not None and score_t is not None:
                    sc_row = ((score_pred.float() - score_t) ** 2).mean(dim=-1)
                    score_loss = (w_l_pi * sc_row).sum() / scalars_t[0]
                    loss = loss + s_w * score_loss
                else:
                    score_loss = loss.new_zeros(())

                mask_f = mask.unsqueeze(1)
                log_p_f = F.log_softmax(f_logits.masked_fill(~mask_f, -1e9), dim=-1)
                ce_f = -torch.where(mask_f, target_f * log_p_f, torch.zeros_like(log_p_f)).sum(dim=-1)
                act_exp = actions.view(-1, 1, 1).expand(-1, k_followers, 1)
                q_f_taken = f_q.gather(2, act_exp).squeeze(2)
                q_f_err = (q_f_taken - g_t.unsqueeze(1)) ** 2

                own_mask = (beh.unsqueeze(1) == k_ids).float()
                on_leader_mask = (beh == -1).float().unsqueeze(1)
                f_pi_weights = own_mask + f_on_l_w * on_leader_mask

                f_pi_loss = ((f_pi_weights * ce_f).sum(dim=0) / f_pi_den).sum() / scalars_t[3]
                f_q_loss = ((own_mask * q_f_err).sum(dim=0) / f_q_den).sum() / scalars_t[4]
                f_total_loss = f_pi_loss + q_w * f_q_loss
                loss = loss + f_loss_w * f_total_loss

                if f_logits_det is not None:
                    coupled_f_det = (
                        beta_val * f_logits_det.float()
                        + scalars_t[1] * l_logits.detach().unsqueeze(1)
                        + f_q.detach()
                    ) / denoms_f
                    jsd_bonus = compute_discrete_jsd(coupled_f_det, mask).sum() / scalars_t[2]
                    loss = loss - div_coef * jsd_bonus

                return loss, policy_loss_l, q_loss_l, value_loss_l, score_loss, f_total_loss

            try:
                compiled = torch.compile(_fwd_loss_cpo, dynamic=True)
            except Exception as exc:
                logger.warning("KLENT+CPO torch.compile disabled (falling back to eager): %s", exc)
                self._compile_enabled = False
                return None
            entry = [compiled, False]
            self._compiled_cpo[key] = entry
            return entry

    def _apply_symmetry(
        self,
        raw_feats_keep: list | None,
        feats_fixed_keep: torch.Tensor | None,
        mask_keep: torch.Tensor,
        actions_keep: torch.Tensor,
    ) -> tuple[list | None, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        if self.augmenter is None:
            return raw_feats_keep, feats_fixed_keep, mask_keep, actions_keep
        n = int(actions_keep.shape[0])
        sym = self.augmenter.sample(self.augment_rng, n)
        mask_np = mask_keep.numpy()
        actions_np = actions_keep.numpy()
        if raw_feats_keep is not None:
            new_raw, new_mask_np, new_actions_np = self.augmenter.transform_on_policy(
                raw_feats_keep, mask_np, actions_np, sym
            )
            return (
                new_raw,
                None,
                torch.from_numpy(new_mask_np),
                torch.from_numpy(new_actions_np.astype(np.int64, copy=False)),
            )
        assert feats_fixed_keep is not None
        new_feats_np, new_mask_np, new_actions_np = self.augmenter.transform_on_policy(
            feats_fixed_keep.numpy(), mask_np, actions_np, sym
        )
        return (
            None,
            torch.from_numpy(new_feats_np),
            torch.from_numpy(new_mask_np),
            torch.from_numpy(new_actions_np.astype(np.int64, copy=False)),
        )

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
        denom = self.current_alpha + cfg.beta + 1e-12
        non_blocking = dev.type == "cuda"
        outputs: list[tuple[np.ndarray, torch.Tensor, np.ndarray]] = []
        stats = {"ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0}

        def _run() -> None:
            acc = torch.zeros(5, device=dev, dtype=torch.float64)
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
                    acc[0] += (-torch.where(mask, pi * log_pi, zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[1] += (-torch.where(mask, pi_imp * log_pi_imp, zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[2] += (torch.where(mask, pi_imp * (log_pi_imp - log_pi), zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[3] += (pi * q_vals).sum(dim=-1).sum().to(torch.float64)
                    acc[4] += v_exp.sum().to(torch.float64)
            vals = acc.cpu().tolist()
            stats["ent0"], stats["ent1"], stats["kl"], stats["ret0"], stats["ret1"] = vals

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
            loss_acc = torch.zeros(4, device=dev, dtype=torch.float64)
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
                    loss_acc[3] += score_loss.detach().to(torch.float64) * m_size

                weight = m_size / logical_m
                (loss * weight).backward()

                loss_acc[0] += policy_loss.detach().to(torch.float64) * m_size
                loss_acc[1] += q_loss.detach().to(torch.float64) * m_size
                loss_acc[2] += value_loss.detach().to(torch.float64) * m_size

            vals = loss_acc.cpu().tolist()
            totals["policy_loss"], totals["q_loss"], totals["value_loss"], totals["score_loss"] = vals

        if dev.type == "cuda":
            with torch.cuda.device(dev):
                _run()
        else:
            _run()
        return totals

    def _eval_targets_resident(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        store: GpuStepBuffer,
        chunks: list[tuple[np.ndarray, int]],
        target_p_gpu: torch.Tensor | None = None,
    ) -> tuple[list[tuple[np.ndarray, torch.Tensor | None, np.ndarray]], dict[str, float]]:
        cfg = self.cfg
        denom = self.current_alpha + cfg.beta + 1e-12
        outputs: list[tuple[np.ndarray, torch.Tensor | None, np.ndarray]] = []
        stats = {"ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0}
        mask_all = store.tensors["mask"]
        assert mask_all is not None

        with torch.cuda.device(dev):
            acc = torch.zeros(5, device=dev, dtype=torch.float64)
            with torch.no_grad():
                for idx_np, s_pad in chunks:
                    c_t = torch.from_numpy(idx_np).to(dev, dtype=torch.long, non_blocking=True)
                    feats = store.gather_feats(c_t, s_pad)
                    mask = mask_all[c_t]
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=self.use_amp,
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
                    if target_p_gpu is not None:
                        target_p_gpu[c_t] = pi_imp.to(target_p_gpu.dtype)
                        outputs.append((idx_np, None, v_exp))
                    else:
                        outputs.append((idx_np, pi_imp.cpu(), v_exp.cpu().numpy()))

                    zero = torch.zeros_like(pi)
                    acc[0] += (-torch.where(mask, pi * log_pi, zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[1] += (-torch.where(mask, pi_imp * log_pi_imp, zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[2] += (torch.where(mask, pi_imp * (log_pi_imp - log_pi), zero).sum(dim=-1)).sum().to(torch.float64)
                    acc[3] += (pi * q_vals).sum(dim=-1).sum().to(torch.float64)
                    acc[4] += v_exp.sum().to(torch.float64)
            if target_p_gpu is not None and outputs:
                cat_v = torch.cat([o[2] for o in outputs], dim=0).cpu().numpy()
                off = 0
                new_out = []
                for idx_np, _, v_t in outputs:
                    sz = len(idx_np)
                    new_out.append((idx_np, None, cat_v[off:off + sz]))
                    off += sz
                outputs = new_out
            vals = acc.cpu().tolist()
            stats["ent0"], stats["ent1"], stats["kl"], stats["ret0"], stats["ret1"] = vals
        return outputs, stats

    def _run_train_microbatches_resident(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        score_head: nn.Module | None,
        store: GpuStepBuffer,
        chunks: list[tuple[np.ndarray, int]],
        logical_m: int,
        step_loss_acc: torch.Tensor | None = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        totals = {"policy_loss": 0.0, "q_loss": 0.0, "value_loss": 0.0, "score_loss": 0.0}
        if not chunks:
            return totals
        mask_all = store.tensors["mask"]
        target_p_all = store.tensors["target_p"]
        actions_all = store.tensors["actions"]
        g_all = store.tensors["g"]
        vt_all = store.tensors["vt"]
        score_all = store.tensors["score"]
        assert mask_all is not None and target_p_all is not None
        assert actions_all is not None and g_all is not None and vt_all is not None

        with torch.cuda.device(dev):
            loss_acc = step_loss_acc if step_loss_acc is not None else torch.zeros(4, device=dev, dtype=torch.float64)
            compiled_entry = self._get_compiled_klent_fn(net, q_head, score_head)
            for c_idx_np, s_pad in chunks:
                m_size = len(c_idx_np)
                c_t = torch.from_numpy(c_idx_np).to(dev, dtype=torch.long, non_blocking=True)
                feats = store.gather_feats(c_t, s_pad)
                mask = mask_all[c_t]
                target_p = target_p_all[c_t]
                if target_p.dtype != torch.float32:
                    target_p = target_p.float()
                actions = actions_all[c_t]
                g_t = g_all[c_t]
                vt = vt_all[c_t]
                score_t = score_all[c_t] if score_all is not None else None
                weight = m_size / logical_m
                scale = weight if step_loss_acc is not None else float(m_size)

                ran_compiled = False
                if compiled_entry is not None and self._compile_enabled:
                    try:
                        if not compiled_entry[1]:
                            with self._compile_lock:
                                loss, policy_loss, q_loss, value_loss, score_loss = compiled_entry[0](
                                    feats, mask, target_p, actions, g_t, vt, score_t
                                )
                                (loss * weight).backward()
                                compiled_entry[1] = True
                        else:
                            loss, policy_loss, q_loss, value_loss, score_loss = compiled_entry[0](
                                feats, mask, target_p, actions, g_t, vt, score_t
                            )
                            (loss * weight).backward()
                        if score_head is not None and score_t is not None:
                            loss_acc[3] += score_loss.detach().to(torch.float64) * scale
                        ran_compiled = True
                    except Exception as exc:
                        logger.warning("KLENT torch.compile runtime fallback to eager: %s", exc)
                        self._compile_enabled = False
                        compiled_entry = None

                if not ran_compiled:
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=self.use_amp,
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
                        loss_acc[3] += score_loss.detach().to(torch.float64) * scale

                    (loss * weight).backward()

                loss_acc[0] += policy_loss.detach().to(torch.float64) * scale
                loss_acc[1] += q_loss.detach().to(torch.float64) * scale
                loss_acc[2] += value_loss.detach().to(torch.float64) * scale

            if step_loss_acc is None:
                vals = loss_acc.cpu().tolist()
                totals["policy_loss"], totals["q_loss"], totals["value_loss"], totals["score_loss"] = vals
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
        *,
        total_steps: int | None = None,
    ) -> dict[str, float]:
        self.current_alpha = compute_klent_alpha(
            self.cfg, step, int(total_steps) if total_steps is not None else step
        )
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

        # Filter to learner-seat rows BEFORE Step 1 target inference so opponent
        # seats in pool games pay zero forward-pass or tensor-copy cost.
        keep_indices: list[int] = []
        keep_actions: list[int] = []
        keep_g: list[float] = []
        keep_vt: list[list[float]] = []
        keep_scores: list[list[float]] = []

        for start, end, ep in ep_slices:
            latest_seat = ep["latest_seat"]
            z_ep = ep["terminal_z_values"]
            players = [int(flat_samples[i]["player"]) for i in range(start, end)]
            g_vals = klent_terminal_targets(players, z_ep)
            score_cache: dict[int, list[float]] = {}
            for offset, g in enumerate(g_vals):
                idx = start + offset
                p = players[offset]
                if latest_seat is not None and p != latest_seat:
                    continue
                keep_indices.append(idx)
                keep_actions.append(int(flat_samples[idx]["action_id"]))
                keep_g.append(g)
                keep_vt.append(rotate_z_values(z_ep, p, self.num_players))
                if self.score_head is not None and self.score_targets is not None:
                    if p not in score_cache:
                        score_cache[p] = self.score_targets(ep, p)
                    keep_scores.append(score_cache[p])

        n = len(keep_indices)
        if n == 0:
            raise ValueError(f"KLENT step {step}: no learner-seat decisions to train on")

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
        raw_feats_keep, feats_fixed_keep, mask_keep, actions_keep = self._apply_symmetry(
            raw_feats_keep, feats_fixed_keep, mask_keep, actions_keep
        )
        g_keep = torch.as_tensor(keep_g, dtype=torch.float32)
        vt_keep = torch.as_tensor(keep_vt, dtype=torch.float32)
        score_keep = (
            torch.as_tensor(keep_scores, dtype=torch.float32)
            if self.score_head is not None else None
        )

        mgpu = self._ensure_mgpu(net, q_head)
        num_devices = len(self.devices) if mgpu is not None else 1
        active_devs = mgpu.devices if mgpu is not None else [self.device]
        if mgpu is not None:
            mgpu.sync_all_from_master()
            mgpu.set_eval()
        else:
            net.eval()
            q_head.eval()

        # Upload step features + static targets once onto each training GPU when
        # VRAM headroom allows (eliminates CPU packing & H2D traffic across epochs).
        td = self.variable_token_dim
        target_dtype = torch.float16 if self.use_amp else torch.float32
        target_elem_bytes = 2 if target_dtype == torch.float16 else 4
        gpu_stores = build_gpu_step_buffers(
            active_devs,
            raw_feats_keep,
            feats_fixed_keep,
            lengths_keep,
            td,
            {
                "mask": mask_keep,
                "actions": actions_keep,
                "g": g_keep,
                "vt": vt_keep,
                "score": score_keep,
            },
            pool=mgpu.pool if mgpu is not None else None,
            extra_reserved_bytes=n * self.action_space * target_elem_bytes,
        )

        # Step 1: evaluate current (net, q_head) over kept states to compute
        # exact analytical targets pi'(a|s) and expected values V(s) = sum_a pi'(a|s) Q(s, a).
        all_idx_np = np.arange(n, dtype=np.int64)
        infer_cap = self.microbatch_cap
        per_gpu_eval_idx = plan_microbatches(
            all_idx_np, lengths_keep, num_devices, infer_cap, td
        )
        v_exp_list = np.empty(n, dtype=np.float64)
        stat_totals = {"ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0}
        target_p_keep: torch.Tensor | None = None

        if gpu_stores is not None:
            per_gpu_eval_res: list[list[tuple[np.ndarray, int]]] = [
                [
                    (c, padded_token_count(int(lengths_keep[c[-1]]) // td) if lengths_keep is not None else 0)
                    for c in idx_list
                ]
                for idx_list in per_gpu_eval_idx
            ]
            if mgpu is None:
                with torch.cuda.device(self.device):
                    target_p_gpu = torch.empty((n, self.action_space), device=self.device, dtype=target_dtype)
                outs, st = self._eval_targets_resident(
                    self.device, net, q_head, gpu_stores[0], per_gpu_eval_res[0],
                    target_p_gpu=target_p_gpu,
                )
                gpu_stores[0].attach("target_p", target_p_gpu)
                eval_results = [(outs, st)]
            elif mgpu._use_nccl:
                target_p_devs = [
                    torch.zeros((n, self.action_space), device=d, dtype=target_dtype)
                    for d in mgpu.devices
                ]
                futs = [
                    mgpu.pool.submit(
                        self._eval_targets_resident,
                        mgpu.devices[i],
                        mgpu.nets[i],
                        mgpu.aux_replicas[0][i],
                        gpu_stores[i],
                        per_gpu_eval_res[i],
                        target_p_devs[i],
                    )
                    for i in range(num_devices)
                    if per_gpu_eval_res[i]
                ]
                eval_results = [f.result() for f in futs]
                if not mgpu.all_reduce_sum(target_p_devs):
                    for d in mgpu.devices:
                        torch.cuda.synchronize(d)
                    acc_tp = target_p_devs[0]
                    for i in range(1, num_devices):
                        acc_tp.add_(target_p_devs[i].to(mgpu.devices[0]))
                    for i in range(1, num_devices):
                        target_p_devs[i].copy_(acc_tp, non_blocking=True)
                for i in range(num_devices):
                    gpu_stores[i].attach("target_p", target_p_devs[i])
            else:
                futs = [
                    mgpu.pool.submit(
                        self._eval_targets_resident,
                        mgpu.devices[i],
                        mgpu.nets[i],
                        mgpu.aux_replicas[0][i],
                        gpu_stores[i],
                        per_gpu_eval_res[i],
                    )
                    for i in range(num_devices)
                    if per_gpu_eval_res[i]
                ]
                eval_results = [f.result() for f in futs]
                target_p_keep = torch.empty((n, self.action_space), dtype=target_dtype)
            for outs, st in eval_results:
                for k, v in st.items():
                    stat_totals[k] += v
                for c_idx, pi_imp_cpu, v_exp_np in outs:
                    if target_p_keep is not None and pi_imp_cpu is not None:
                        target_p_keep[torch.from_numpy(c_idx)] = pi_imp_cpu.to(target_dtype)
                    v_exp_list[c_idx] = v_exp_np
            if mgpu is not None and target_p_keep is not None:
                def _upload_tp(dev_i: int) -> None:
                    with torch.cuda.device(mgpu.devices[dev_i]):
                        gpu_stores[dev_i].attach(
                            "target_p", target_p_keep.to(mgpu.devices[dev_i], non_blocking=True)
                        )
                futs_u = [mgpu.pool.submit(_upload_tp, i) for i in range(num_devices)]
                for f in futs_u:
                    f.result()
                for d in mgpu.devices:
                    torch.cuda.synchronize(d)
        else:
            per_gpu_eval_chunks: list[list[tuple[np.ndarray, torch.Tensor, torch.Tensor]]] = [
                [] for _ in range(num_devices)
            ]
            for dev_i, idx_list in enumerate(per_gpu_eval_idx):
                for c_idx in idx_list:
                    c_t = torch.from_numpy(c_idx)
                    if raw_feats_keep is not None:
                        f_cpu = pack_variable_feats(raw_feats_keep, c_idx, td)
                    else:
                        assert feats_fixed_keep is not None
                        f_cpu = feats_fixed_keep[c_t]
                    per_gpu_eval_chunks[dev_i].append((c_idx, f_cpu, mask_keep[c_t]))

            target_p_keep = torch.empty((n, self.action_space), dtype=torch.float32)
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
                    target_p_keep[torch.from_numpy(c_idx)] = pi_imp_cpu
                    v_exp_list[c_idx] = v_exp_np

        # Explained variance of pre-update expected V against pure terminal z.
        v_kept = torch.as_tensor(v_exp_list, dtype=torch.float32)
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
        step_loss_accs = (
            [torch.zeros(4, device=d, dtype=torch.float64) for d in active_devs]
            if gpu_stores is not None else None
        )
        batches = 0
        total_mb_planned = cfg.epochs * ((n + cfg.minibatch_size - 1) // cfg.minibatch_size)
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
                    td,
                )

                mb_stats: dict[str, float] | None = None
                if gpu_stores is not None:
                    assert step_loss_accs is not None
                    per_gpu_chunks: list[list[tuple[np.ndarray, int]]] = [
                        [
                            (c, padded_token_count(int(lengths_keep[c[-1]]) // td) if lengths_keep is not None else 0)
                            for c in idx_list
                        ]
                        for idx_list in per_gpu_indices
                    ]
                    if mgpu is None:
                        optimizer.zero_grad(set_to_none=True)
                        self._run_train_microbatches_resident(
                            self.device, net, q_head, self.score_head,
                            gpu_stores[0], per_gpu_chunks[0], logical_m,
                            step_loss_acc=step_loss_accs[0],
                        )
                    else:
                        active_gpus = [i for i in range(num_devices) if per_gpu_chunks[i]]
                        for i in active_gpus:
                            with torch.cuda.device(mgpu.devices[i]):
                                for p in mgpu.param_lists[i]:
                                    p.grad = None
                        futs = [
                            mgpu.pool.submit(
                                self._run_train_microbatches_resident,
                                mgpu.devices[i],
                                mgpu.nets[i],
                                mgpu.aux_replicas[0][i],
                                mgpu.aux_replicas[1][i],
                                gpu_stores[i],
                                per_gpu_chunks[i],
                                logical_m,
                                step_loss_accs[i],
                            )
                            for i in active_gpus
                        ]
                        for f in futs:
                            f.result()
                        mgpu.reduce_grads_to_master(len(active_gpus), grad_clip_norm=grad_clip_norm)
                else:
                    assert target_p_keep is not None
                    per_gpu_batches: list[list[tuple]] = [[] for _ in range(num_devices)]
                    for dev_i, idx_list in enumerate(per_gpu_indices):
                        for c_idx in idx_list:
                            c_t = torch.from_numpy(c_idx)
                            if raw_feats_keep is not None:
                                f_cpu = pack_variable_feats(raw_feats_keep, c_idx, td)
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
                        mgpu.reduce_grads_to_master(len(active_gpus), grad_clip_norm=grad_clip_norm)

                if mgpu is None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
                optimizer.step()
                if ema_update_fn is not None:
                    ema_update_fn()
                batches += 1
                if mgpu is not None and batches < total_mb_planned:
                    mgpu.broadcast_params_from_master()

                if mb_stats is not None:
                    totals["policy_loss"] += mb_stats["policy_loss"] / logical_m
                    totals["q_loss"] += mb_stats["q_loss"] / logical_m
                    totals["value_loss"] += mb_stats["value_loss"] / logical_m
                    if self.score_head is not None:
                        totals["score_loss"] += mb_stats["score_loss"] / logical_m

        if step_loss_accs is not None:
            summed = [0.0, 0.0, 0.0, 0.0]
            for acc_d in step_loss_accs:
                vals = acc_d.cpu().tolist()
                for j in range(4):
                    summed[j] += vals[j]
            totals["policy_loss"] = summed[0]
            totals["q_loss"] = summed[1]
            totals["value_loss"] = summed[2]
            if self.score_head is not None:
                totals["score_loss"] = summed[3]

        out = {k: v / max(1, batches) for k, v in totals.items()}
        out.update({
            "alpha": float(self.current_alpha),
            "samples": float(n),
            "ent0": stat_totals["ent0"] / n,
            "ent1": stat_totals["ent1"] / n,
            "kl": stat_totals["kl"] / n,
            "ret0": stat_totals["ret0"] / n,
            "ret1": stat_totals["ret1"] / n,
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
        chunks: list[tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[list[tuple[np.ndarray, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]], dict[str, float]]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        gamma = self.current_kl_to_leader
        alpha = self.current_alpha
        denom_l = alpha + cfg.beta + 1e-12
        k_followers = cpo.num_followers
        alphas_f = torch.tensor(
            [alpha * s for s in cpo.follower_scales()],
            device=dev, dtype=torch.float32,
        )
        denoms_f = (alphas_f + cfg.beta + gamma + 1e-12).view(1, k_followers, 1)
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
                for idx_np, feats_cpu, mask_cpu, actions_cpu, beh_cpu, beh_logp_cpu in chunks:
                    feats = feats_cpu.to(dev, non_blocking=non_blocking)
                    if feats.dtype != torch.float32:
                        feats = feats.float()
                    mask = mask_cpu.to(dev, non_blocking=non_blocking)
                    actions = actions_cpu.to(dev, non_blocking=non_blocking)
                    beh = beh_cpu.to(dev, non_blocking=non_blocking)
                    beh_logp = beh_logp_cpu.to(dev, non_blocking=non_blocking)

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
                    imp_f_raw = (cfg.beta * f_logits + gamma * l_logits.unsqueeze(1) + f_q) / denoms_f
                    imp_f = imp_f_raw.masked_fill(~mask_f, -1e9)
                    log_pi_f_imp = F.log_softmax(imp_f, dim=-1)
                    pi_f_imp = log_pi_f_imp.exp()

                    # Exact IS ratio r_{L,off}(s, a) = exp(log pi'_L(a|s) - behavior_logp) on follower rows
                    # (falling back to current model pi'_L / pi'_{F_i} only when behavior_logp is NaN).
                    b_size = feats.shape[0]
                    ar = torch.arange(b_size, device=dev)
                    log_p_l_taken = log_pi_l_imp[ar, actions]
                    p_l_taken = pi_l_imp[ar, actions]
                    is_ratios = torch.ones(b_size, device=dev, dtype=torch.float32)
                    f_mask_rows = beh >= 0
                    if f_mask_rows.any():
                        f_rows = ar[f_mask_rows]
                        f_ids = beh[f_mask_rows]
                        f_acts = actions[f_mask_rows]
                        p_f_taken = pi_f_imp[f_rows, f_ids, f_acts].clamp_min(1e-8)
                        fallback_is = p_l_taken[f_mask_rows] / p_f_taken
                        blp_sub = beh_logp[f_mask_rows]
                        blp_fin = torch.isfinite(blp_sub)
                        safe_blp = torch.where(blp_fin, blp_sub, torch.zeros_like(blp_sub))
                        exact_is = torch.exp((log_p_l_taken[f_mask_rows] - safe_blp).clamp(-20.0, 20.0))
                        is_ratios[f_mask_rows] = torch.where(blp_fin, exact_is, fallback_is)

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
                    acc[6] += compute_discrete_jsd(imp_f_raw, mask).sum().to(torch.float64)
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
        f_pi_w_sums: list[float],
        f_q_w_sums: list[float],
    ) -> dict[str, float]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        gamma = self.current_kl_to_leader
        alpha = self.current_alpha
        k_followers = cpo.num_followers
        alphas_f = torch.tensor(
            [alpha * s for s in cpo.follower_scales()],
            device=dev, dtype=torch.float32,
        )
        denoms_f = (alphas_f + cfg.beta + gamma + 1e-12).view(1, k_followers, 1)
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
                 actions_cpu, g_cpu, q_target_l_cpu, vt_cpu, score_cpu, beh_cpu, w_l_pi_cpu) in microbatches:
                feats = feats_cpu.to(dev, non_blocking=non_blocking)
                if feats.dtype != torch.float32:
                    feats = feats.float()
                mask = mask_cpu.to(dev, non_blocking=non_blocking)
                target_l = target_l_cpu.to(dev, non_blocking=non_blocking)
                target_f = target_f_cpu.to(dev, non_blocking=non_blocking)
                actions = actions_cpu.to(dev, non_blocking=non_blocking)
                g_t = g_cpu.to(dev, non_blocking=non_blocking)
                q_target_l = q_target_l_cpu.to(dev, non_blocking=non_blocking)
                vt = vt_cpu.to(dev, non_blocking=non_blocking)
                score_t = score_cpu.to(dev, non_blocking=non_blocking) if score_cpu is not None else None
                beh = beh_cpu.to(dev, non_blocking=non_blocking)
                w_l_pi = w_l_pi_cpu.to(dev, non_blocking=non_blocking)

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
                # V-trace q_target_l / vt already de-bias future Follower steps (t > k),
                # so all Leader heads use unsuppressed w_l_pi (no single-action rho_t factor).
                log_p_l = F.log_softmax(l_logits.masked_fill(~mask, -1e9), dim=-1)
                ce_l_row = -torch.where(mask, target_l * log_p_l, torch.zeros_like(log_p_l)).sum(dim=-1)
                q_l_taken = l_q.gather(1, actions.unsqueeze(1)).squeeze(1)
                q_l_row = (q_l_taken - q_target_l) ** 2
                v_l_row = ((l_value - vt) ** 2).mean(dim=-1)

                policy_loss_l = (w_l_pi * ce_l_row).sum() / leader_pi_w_sum
                q_loss_l = (w_l_pi * q_l_row).sum() / leader_pi_w_sum
                value_loss_l = (w_l_pi * v_l_row).sum() / leader_pi_w_sum
                loss = policy_loss_l + cfg.q_loss_weight * q_loss_l + cfg.value_loss_weight * value_loss_l

                if score_pred is not None and score_t is not None:
                    sc_row = ((score_pred.float() - score_t) ** 2).mean(dim=-1)
                    score_loss = (w_l_pi * sc_row).sum() / leader_pi_w_sum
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

                # Optional exact discrete JSD diversity bonus on coupled Follower policies (trunk+FiLM detached).
                if cpo.diversity_coef > 0.0 and k_followers >= 2:
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=self.use_amp and dev.type == "cuda",
                    ):
                        f_logits_det = cpo_heads.forward_follower_logits_detached_trunk(net, trunk_cache)
                    coupled_f_det = (
                        cfg.beta * f_logits_det.float() + gamma * l_logits.detach().unsqueeze(1) + f_q.detach()
                    ) / denoms_f
                    jsd_bonus = compute_discrete_jsd(coupled_f_det, mask).sum() / logical_m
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

    def _eval_targets_cpo_resident(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        cpo_heads: CpoFollowerHeads,
        store: GpuStepBuffer,
        chunks: list[tuple[np.ndarray, int]],
        target_l_gpu: torch.Tensor | None = None,
        target_f_gpu: torch.Tensor | None = None,
    ) -> tuple[list[tuple[np.ndarray, torch.Tensor | None, torch.Tensor | None, np.ndarray, np.ndarray]], dict[str, float]]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        gamma = self.current_kl_to_leader
        alpha = self.current_alpha
        denom_l = alpha + cfg.beta + 1e-12
        k_followers = cpo.num_followers
        mask_all = store.tensors["mask"]
        actions_all = store.tensors["actions"]
        beh_all = store.tensors["beh"]
        beh_logp_all = store.tensors["beh_logp"]
        assert mask_all is not None and actions_all is not None and beh_all is not None and beh_logp_all is not None
        outputs: list[tuple[np.ndarray, torch.Tensor | None, torch.Tensor | None, np.ndarray, np.ndarray]] = []
        stats = {
            "ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0,
            "cpo_kl_fl_sum": 0.0, "cpo_kl_fl_cnt": 0.0, "cpo_jsd_sum": 0.0,
        }

        with torch.cuda.device(dev):
            alphas_f = torch.tensor(
                [alpha * s for s in cpo.follower_scales()],
                device=dev, dtype=torch.float32,
            )
            denoms_f = (alphas_f + cfg.beta + gamma + 1e-12).view(1, k_followers, 1)
            acc = torch.zeros(7, device=dev, dtype=torch.float64)
            cpo_kl_fl_cnt = 0.0
            with torch.no_grad():
                for idx_np, s_pad in chunks:
                    c_t = torch.from_numpy(idx_np).to(dev, dtype=torch.long, non_blocking=True)
                    feats = store.gather_feats(c_t, s_pad)
                    mask = mask_all[c_t]
                    actions = actions_all[c_t]
                    beh = beh_all[c_t]
                    beh_logp = beh_logp_all[c_t]

                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=self.use_amp,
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

                    mask_f = mask.unsqueeze(1)
                    imp_f_raw = (cfg.beta * f_logits + gamma * l_logits.unsqueeze(1) + f_q) / denoms_f
                    imp_f = imp_f_raw.masked_fill(~mask_f, -1e9)
                    log_pi_f_imp = F.log_softmax(imp_f, dim=-1)
                    pi_f_imp = log_pi_f_imp.exp()

                    b_size = feats.shape[0]
                    ar = torch.arange(b_size, device=dev)
                    log_p_l_taken = log_pi_l_imp[ar, actions]
                    p_l_taken = pi_l_imp[ar, actions]
                    is_ratios = torch.ones(b_size, device=dev, dtype=torch.float32)
                    f_mask_rows = beh >= 0
                    if f_mask_rows.any():
                        f_rows = ar[f_mask_rows]
                        f_ids = beh[f_mask_rows]
                        f_acts = actions[f_mask_rows]
                        p_f_taken = pi_f_imp[f_rows, f_ids, f_acts].clamp_min(1e-8)
                        fallback_is = p_l_taken[f_mask_rows] / p_f_taken
                        blp_sub = beh_logp[f_mask_rows]
                        blp_fin = torch.isfinite(blp_sub)
                        safe_blp = torch.where(blp_fin, blp_sub, torch.zeros_like(blp_sub))
                        exact_is = torch.exp((log_p_l_taken[f_mask_rows] - safe_blp).clamp(-20.0, 20.0))
                        is_ratios[f_mask_rows] = torch.where(blp_fin, exact_is, fallback_is)

                        m_sub = mask[f_rows]
                        pf_sub = pi_f_imp[f_rows, f_ids]
                        lpf_sub = log_pi_f_imp[f_rows, f_ids]
                        lpl_sub = log_pi_l_imp[f_rows]
                        kl_fl = torch.where(m_sub, pf_sub * (lpf_sub - lpl_sub), torch.zeros_like(pf_sub)).sum(dim=-1)
                        acc[5] += kl_fl.sum().to(torch.float64)
                        cpo_kl_fl_cnt += float(f_rows.numel())

                    v_exp = (pi_l_imp * l_q).sum(dim=-1)
                    if target_l_gpu is not None and target_f_gpu is not None:
                        target_l_gpu[c_t] = pi_l_imp.to(target_l_gpu.dtype)
                        target_f_gpu[c_t] = pi_f_imp.to(target_f_gpu.dtype)
                        outputs.append((idx_np, None, None, v_exp, is_ratios))
                    else:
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
                    acc[6] += compute_discrete_jsd(imp_f_raw, mask).sum().to(torch.float64)
            if target_l_gpu is not None and target_f_gpu is not None and outputs:
                cat_v = torch.cat([o[3] for o in outputs], dim=0).cpu().numpy()
                cat_is = torch.cat([o[4] for o in outputs], dim=0).cpu().numpy()
                off = 0
                new_out = []
                for idx_np, _, _, _, _ in outputs:
                    sz = len(idx_np)
                    new_out.append((idx_np, None, None, cat_v[off:off + sz], cat_is[off:off + sz]))
                    off += sz
                outputs = new_out
            vals = acc.cpu().tolist()
            stats["ent0"] = vals[0]
            stats["ent1"] = vals[1]
            stats["kl"] = vals[2]
            stats["ret0"] = vals[3]
            stats["ret1"] = vals[4]
            stats["cpo_kl_fl_sum"] = vals[5]
            stats["cpo_kl_fl_cnt"] = cpo_kl_fl_cnt
            stats["cpo_jsd_sum"] = vals[6]
        return outputs, stats

    def _run_train_microbatches_cpo_resident(
        self,
        dev: torch.device,
        net: nn.Module,
        q_head: KlentQHead,
        score_head: nn.Module | None,
        cpo_heads: CpoFollowerHeads,
        store: GpuStepBuffer,
        chunks: list[tuple[np.ndarray, int]],
        logical_m: int,
        leader_pi_w_sum: float,
        f_pi_w_sums: list[float],
        f_q_w_sums: list[float],
        step_loss_acc: torch.Tensor | None = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        gamma = self.current_kl_to_leader
        k_followers = cpo.num_followers
        totals = {
            "policy_loss": 0.0, "q_loss": 0.0, "value_loss": 0.0,
            "score_loss": 0.0, "cpo_f_loss": 0.0,
        }
        if not chunks:
            return totals
        active_f_pi = max(1, sum(1 for w in f_pi_w_sums if w > 0.0))
        active_f_q = max(1, sum(1 for w in f_q_w_sums if w > 0.0))
        mask_all = store.tensors["mask"]
        target_l_all = store.tensors["target_l"]
        target_f_all = store.tensors["target_f"]
        actions_all = store.tensors["actions"]
        g_all = store.tensors["g"]
        q_target_l_all = store.tensors["q_target_l"]
        vt_all = store.tensors["vt"]
        score_all = store.tensors["score"]
        beh_all = store.tensors["beh"]
        w_l_pi_all = store.tensors["w_l_pi"]
        assert mask_all is not None and target_l_all is not None and target_f_all is not None
        assert actions_all is not None and g_all is not None and q_target_l_all is not None and vt_all is not None
        assert beh_all is not None and w_l_pi_all is not None

        with torch.cuda.device(dev):
            alpha = self.current_alpha
            alphas_f = torch.tensor(
                [alpha * s for s in cpo.follower_scales()],
                device=dev, dtype=torch.float32,
            )
            denoms_f = (alphas_f + cfg.beta + gamma + 1e-12).view(1, k_followers, 1)
            f_pi_den = torch.tensor(
                [w if w > 0.0 else 1.0 for w in f_pi_w_sums], device=dev, dtype=torch.float32
            )
            f_q_den = torch.tensor(
                [w if w > 0.0 else 1.0 for w in f_q_w_sums], device=dev, dtype=torch.float32
            )
            k_ids = torch.arange(k_followers, device=dev).unsqueeze(0)
            scalars_t = torch.tensor(
                [leader_pi_w_sum, gamma, float(logical_m), float(active_f_pi), float(active_f_q)],
                device=dev, dtype=torch.float32,
            )
            loss_acc = step_loss_acc if step_loss_acc is not None else torch.zeros(5, device=dev, dtype=torch.float64)
            compiled_entry = self._get_compiled_cpo_fn(net, q_head, score_head, cpo_heads)
            for c_idx_np, s_pad in chunks:
                c_t = torch.from_numpy(c_idx_np).to(dev, dtype=torch.long, non_blocking=True)
                feats = store.gather_feats(c_t, s_pad)
                mask = mask_all[c_t]
                target_l = target_l_all[c_t]
                if target_l.dtype != torch.float32:
                    target_l = target_l.float()
                target_f = target_f_all[c_t]
                if target_f.dtype != torch.float32:
                    target_f = target_f.float()
                actions = actions_all[c_t]
                g_t = g_all[c_t]
                q_target_l = q_target_l_all[c_t]
                vt = vt_all[c_t]
                score_t = score_all[c_t] if score_all is not None else None
                beh = beh_all[c_t]
                w_l_pi = w_l_pi_all[c_t]

                ran_compiled = False
                if compiled_entry is not None and self._compile_enabled:
                    try:
                        if not compiled_entry[1]:
                            with self._compile_lock:
                                loss, policy_loss_l, q_loss_l, value_loss_l, score_loss, f_total_loss = compiled_entry[0](
                                    feats, mask, target_l, target_f, actions, g_t, q_target_l, vt, score_t,
                                    beh, w_l_pi, denoms_f, f_pi_den, f_q_den, k_ids, scalars_t,
                                )
                                loss.backward()
                                compiled_entry[1] = True
                        else:
                            loss, policy_loss_l, q_loss_l, value_loss_l, score_loss, f_total_loss = compiled_entry[0](
                                feats, mask, target_l, target_f, actions, g_t, q_target_l, vt, score_t,
                                beh, w_l_pi, denoms_f, f_pi_den, f_q_den, k_ids, scalars_t,
                            )
                            loss.backward()
                        if score_head is not None and score_t is not None:
                            loss_acc[3] += score_loss.detach().to(torch.float64)
                        ran_compiled = True
                    except Exception as exc:
                        logger.warning("KLENT+CPO torch.compile runtime fallback to eager: %s", exc)
                        self._compile_enabled = False
                        compiled_entry = None

                if not ran_compiled:
                    with torch.amp.autocast(
                        device_type="cuda",
                        dtype=torch.bfloat16,
                        enabled=self.use_amp,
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

                    log_p_l = F.log_softmax(l_logits.masked_fill(~mask, -1e9), dim=-1)
                    ce_l_row = -torch.where(mask, target_l * log_p_l, torch.zeros_like(log_p_l)).sum(dim=-1)
                    q_l_taken = l_q.gather(1, actions.unsqueeze(1)).squeeze(1)
                    q_l_row = (q_l_taken - q_target_l) ** 2
                    v_l_row = ((l_value - vt) ** 2).mean(dim=-1)

                    policy_loss_l = (w_l_pi * ce_l_row).sum() / leader_pi_w_sum
                    q_loss_l = (w_l_pi * q_l_row).sum() / leader_pi_w_sum
                    value_loss_l = (w_l_pi * v_l_row).sum() / leader_pi_w_sum
                    loss = policy_loss_l + cfg.q_loss_weight * q_loss_l + cfg.value_loss_weight * value_loss_l

                    if score_pred is not None and score_t is not None:
                        sc_row = ((score_pred.float() - score_t) ** 2).mean(dim=-1)
                        score_loss = (w_l_pi * sc_row).sum() / leader_pi_w_sum
                        loss = loss + self.score_loss_weight * score_loss
                        loss_acc[3] += score_loss.detach().to(torch.float64)

                    mask_f = mask.unsqueeze(1)
                    log_p_f = F.log_softmax(f_logits.masked_fill(~mask_f, -1e9), dim=-1)
                    ce_f = -torch.where(mask_f, target_f * log_p_f, torch.zeros_like(log_p_f)).sum(dim=-1)
                    act_exp = actions.view(-1, 1, 1).expand(-1, k_followers, 1)
                    q_f_taken = f_q.gather(2, act_exp).squeeze(2)
                    q_f_err = (q_f_taken - g_t.unsqueeze(1)) ** 2

                    own_mask = (beh.unsqueeze(1) == k_ids).float()
                    on_leader_mask = (beh == -1).float().unsqueeze(1)
                    f_pi_weights = own_mask + cpo.follower_on_leader_weight * on_leader_mask

                    f_pi_loss = ((f_pi_weights * ce_f).sum(dim=0) / f_pi_den).sum() / active_f_pi
                    f_q_loss = ((own_mask * q_f_err).sum(dim=0) / f_q_den).sum() / active_f_q
                    f_total_loss = f_pi_loss + cfg.q_loss_weight * f_q_loss
                    loss = loss + cpo.follower_loss_weight * f_total_loss

                    if cpo.diversity_coef > 0.0 and k_followers >= 2:
                        with torch.amp.autocast(
                            device_type="cuda",
                            dtype=torch.bfloat16,
                            enabled=self.use_amp,
                        ):
                            f_logits_det = cpo_heads.forward_follower_logits_detached_trunk(net, trunk_cache)
                        coupled_f_det = (
                            cfg.beta * f_logits_det.float() + gamma * l_logits.detach().unsqueeze(1) + f_q.detach()
                        ) / denoms_f
                        jsd_bonus = compute_discrete_jsd(coupled_f_det, mask).sum() / logical_m
                        loss = loss - cpo.diversity_coef * jsd_bonus

                    loss.backward()

                loss_acc[0] += policy_loss_l.detach().to(torch.float64)
                loss_acc[1] += q_loss_l.detach().to(torch.float64)
                loss_acc[2] += value_loss_l.detach().to(torch.float64)
                loss_acc[4] += f_total_loss.detach().to(torch.float64)

            if step_loss_acc is None:
                vals = loss_acc.cpu().tolist()
                totals["policy_loss"] = vals[0]
                totals["q_loss"] = vals[1]
                totals["value_loss"] = vals[2]
                totals["score_loss"] = vals[3]
                totals["cpo_f_loss"] = vals[4]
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
        keep_beh_logp: list[float] = []
        keep_traj_groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        f_vs_l_wins = 0.0
        f_vs_l_games = 0

        for ep_i, (start, end, ep) in enumerate(ep_slices):
            cpo_aid = int(ep.get("cpo_agent_id", -1))
            if cpo_aid >= k_followers or cpo_aid < -1:
                raise ValueError(f"Invalid ep['cpo_agent_id']={cpo_aid} for num_followers={k_followers}")
            opp_is_leader = bool(ep.get("cpo_opp_is_leader", False))
            latest_seat = ep["latest_seat"]
            players = [int(flat_samples[i]["player"]) for i in range(start, end)]
            g_vals = klent_terminal_targets(players, ep["terminal_z_values"])

            if cpo_aid >= 0 and opp_is_leader:
                eval_seat = latest_seat
                if eval_seat is None and isinstance(ep.get("cpo_seat_policy_ids"), (list, tuple)):
                    sp_ids = ep["cpo_seat_policy_ids"]
                    eval_seat = next((i for i, pid in enumerate(sp_ids) if pid == cpo_aid), None)
                if eval_seat is not None:
                    z_f = float(ep["terminal_z_values"][int(eval_seat)])
                    f_vs_l_wins += 0.5 * (z_f + 1.0)
                    f_vs_l_games += 1

            score_cache: dict[int, list[float]] = {}
            for offset, g in enumerate(g_vals):
                idx = start + offset
                p = players[offset]
                beh_id = resolve_cpo_sample_behavior_id(ep, p, cpo_aid, opp_is_leader)
                if beh_id is None:
                    continue
                k_pos = len(keep_indices)
                keep_indices.append(idx)
                keep_actions.append(int(flat_samples[idx]["action_id"]))
                keep_g.append(g)
                keep_beh.append(beh_id)
                raw_blp = flat_samples[idx].get("behavior_logp", float("nan"))
                keep_beh_logp.append(float("nan") if raw_blp is None else float(raw_blp))
                if beh_id >= 0:
                    keep_traj_groups[(ep_i, p)].append(k_pos)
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
        raw_feats_keep, feats_fixed_keep, mask_keep, actions_keep = self._apply_symmetry(
            raw_feats_keep, feats_fixed_keep, mask_keep, actions_keep
        )
        g_keep = torch.as_tensor(keep_g, dtype=torch.float32)
        beh_keep = torch.as_tensor(keep_beh, dtype=torch.long)
        beh_logp_keep = torch.as_tensor(keep_beh_logp, dtype=torch.float32)
        score_keep = (
            torch.as_tensor(keep_scores, dtype=torch.float32)
            if self.score_head is not None else None
        )

        mgpu = self._ensure_mgpu(net, q_head, cpo_heads)
        num_devices = len(self.devices) if mgpu is not None else 1
        active_devs = mgpu.devices if mgpu is not None else [self.device]
        if mgpu is not None:
            mgpu.sync_all_from_master()
            mgpu.set_eval()
        else:
            net.eval()
            q_head.eval()
            cpo_heads.eval()

        td = self.variable_token_dim
        target_dtype = torch.float16 if self.use_amp else torch.float32
        target_elem_bytes = 2 if target_dtype == torch.float16 else 4
        gpu_stores = build_gpu_step_buffers(
            active_devs,
            raw_feats_keep,
            feats_fixed_keep,
            lengths_keep,
            td,
            {
                "mask": mask_keep,
                "actions": actions_keep,
                "g": g_keep,
                "beh": beh_keep,
                "beh_logp": beh_logp_keep,
                "score": score_keep,
            },
            pool=mgpu.pool if mgpu is not None else None,
            extra_reserved_bytes=(
                n * (1 + k_followers) * self.action_space * target_elem_bytes
                + n * (2 + self.num_players) * 4
            ),
        )

        # Pre-generate epoch permutations & per-GPU minibatch shards before Step 1.
        # When `cfg.epochs == 1` on multi-GPU resident buffers, each GPU evaluates
        # ONLY the exact disjoint union of sample indices it will train on,
        # eliminating zero-init + 100% of NCCL `[N, A]` / `[N, K, A]` all_reduce.
        epoch_perms = [torch.randperm(n).numpy() for _ in range(cfg.epochs)]
        epoch_mb_plans: list[list[tuple[np.ndarray, list[list[np.ndarray]]]]] = [
            [
                (
                    perm[b0:b0 + cfg.minibatch_size],
                    plan_microbatches(
                        perm[b0:b0 + cfg.minibatch_size],
                        lengths_keep,
                        num_devices,
                        self.microbatch_cap,
                        td,
                    ),
                )
                for b0 in range(0, n, cfg.minibatch_size)
            ]
            for perm in epoch_perms
        ]

        # Step 1: evaluate Leader + all K Followers over kept states.
        infer_cap = self.microbatch_cap
        single_epoch_sharded = cfg.epochs == 1 and gpu_stores is not None and mgpu is not None
        if single_epoch_sharded:
            per_gpu_eval_idx = []
            for i in range(num_devices):
                gpu_chunks = [c for _, per_gpu in epoch_mb_plans[0] for c in per_gpu[i]]
                if gpu_chunks:
                    gpu_union = np.concatenate(gpu_chunks)
                    per_gpu_eval_idx.append(
                        plan_microbatches(gpu_union, lengths_keep, 1, infer_cap, td)[0]
                    )
                else:
                    per_gpu_eval_idx.append([])
        else:
            all_idx_np = np.arange(n, dtype=np.int64)
            per_gpu_eval_idx = plan_microbatches(
                all_idx_np, lengths_keep, num_devices, infer_cap, td
            )
        v_exp_np = np.empty(n, dtype=np.float64)
        is_ratio_np = np.ones(n, dtype=np.float64)
        stat_totals = {
            "ent0": 0.0, "ent1": 0.0, "kl": 0.0, "ret0": 0.0, "ret1": 0.0,
            "cpo_kl_fl_sum": 0.0, "cpo_kl_fl_cnt": 0.0, "cpo_jsd_sum": 0.0,
        }
        target_l_keep: torch.Tensor | None = None
        target_f_keep: torch.Tensor | None = None

        if gpu_stores is not None:
            per_gpu_eval_res: list[list[tuple[np.ndarray, int]]] = [
                [
                    (c, padded_token_count(int(lengths_keep[c[-1]]) // td) if lengths_keep is not None else 0)
                    for c in idx_list
                ]
                for idx_list in per_gpu_eval_idx
            ]
            if mgpu is None:
                with torch.cuda.device(self.device):
                    target_l_gpu = torch.empty((n, self.action_space), device=self.device, dtype=target_dtype)
                    target_f_gpu = torch.empty(
                        (n, k_followers, self.action_space), device=self.device, dtype=target_dtype
                    )
                outs, st = self._eval_targets_cpo_resident(
                    self.device, net, q_head, cpo_heads, gpu_stores[0], per_gpu_eval_res[0],
                    target_l_gpu=target_l_gpu, target_f_gpu=target_f_gpu,
                )
                gpu_stores[0].attach("target_l", target_l_gpu)
                gpu_stores[0].attach("target_f", target_f_gpu)
                eval_results = [(outs, st)]
            elif single_epoch_sharded:
                target_l_devs = []
                target_f_devs = []
                for d in mgpu.devices:
                    with torch.cuda.device(d):
                        target_l_devs.append(torch.empty((n, self.action_space), device=d, dtype=target_dtype))
                        target_f_devs.append(
                            torch.empty((n, k_followers, self.action_space), device=d, dtype=target_dtype)
                        )
                futs = [
                    mgpu.pool.submit(
                        self._eval_targets_cpo_resident,
                        mgpu.devices[i],
                        mgpu.nets[i],
                        mgpu.aux_replicas[0][i],
                        mgpu.aux_replicas[2][i],
                        gpu_stores[i],
                        per_gpu_eval_res[i],
                        target_l_devs[i],
                        target_f_devs[i],
                    )
                    for i in range(num_devices)
                    if per_gpu_eval_res[i]
                ]
                eval_results = [f.result() for f in futs]
                for i in range(num_devices):
                    gpu_stores[i].attach("target_l", target_l_devs[i])
                    gpu_stores[i].attach("target_f", target_f_devs[i])
            elif mgpu._use_nccl:
                target_l_devs = [
                    torch.zeros((n, self.action_space), device=d, dtype=target_dtype)
                    for d in mgpu.devices
                ]
                target_f_devs = [
                    torch.zeros((n, k_followers, self.action_space), device=d, dtype=target_dtype)
                    for d in mgpu.devices
                ]
                futs = [
                    mgpu.pool.submit(
                        self._eval_targets_cpo_resident,
                        mgpu.devices[i],
                        mgpu.nets[i],
                        mgpu.aux_replicas[0][i],
                        mgpu.aux_replicas[2][i],
                        gpu_stores[i],
                        per_gpu_eval_res[i],
                        target_l_devs[i],
                        target_f_devs[i],
                    )
                    for i in range(num_devices)
                    if per_gpu_eval_res[i]
                ]
                eval_results = [f.result() for f in futs]
                ok_l = mgpu.all_reduce_sum(target_l_devs)
                ok_f = mgpu.all_reduce_sum(target_f_devs) if ok_l else False
                if not (ok_l and ok_f):
                    for d in mgpu.devices:
                        torch.cuda.synchronize(d)
                    for devs_buf in (target_l_devs, target_f_devs):
                        acc_t = devs_buf[0]
                        for i in range(1, num_devices):
                            acc_t.add_(devs_buf[i].to(mgpu.devices[0]))
                        for i in range(1, num_devices):
                            devs_buf[i].copy_(acc_t, non_blocking=True)
                for i in range(num_devices):
                    gpu_stores[i].attach("target_l", target_l_devs[i])
                    gpu_stores[i].attach("target_f", target_f_devs[i])
            else:
                futs = [
                    mgpu.pool.submit(
                        self._eval_targets_cpo_resident,
                        mgpu.devices[i],
                        mgpu.nets[i],
                        mgpu.aux_replicas[0][i],
                        mgpu.aux_replicas[2][i],
                        gpu_stores[i],
                        per_gpu_eval_res[i],
                    )
                    for i in range(num_devices)
                    if per_gpu_eval_res[i]
                ]
                eval_results = [f.result() for f in futs]
                target_l_keep = torch.empty((n, self.action_space), dtype=target_dtype)
                target_f_keep = torch.empty((n, k_followers, self.action_space), dtype=target_dtype)

            for outs, st in eval_results:
                for k, v in st.items():
                    stat_totals[k] += v
                for c_idx, pl_cpu, pf_cpu, ve, isr in outs:
                    if target_l_keep is not None and pl_cpu is not None and pf_cpu is not None:
                        c_t = torch.from_numpy(c_idx)
                        target_l_keep[c_t] = pl_cpu.to(target_dtype)
                        target_f_keep[c_t] = pf_cpu.to(target_dtype)
                    v_exp_np[c_idx] = ve
                    is_ratio_np[c_idx] = isr
        else:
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
                            beh_logp_keep[s0:s1],
                        ))
                    else:
                        c_t = torch.from_numpy(c_idx)
                        if raw_feats_keep is not None:
                            f_cpu = pack_variable_feats(raw_feats_keep, c_idx, td)
                        else:
                            assert feats_fixed_keep is not None
                            f_cpu = feats_fixed_keep[c_t]
                        per_gpu_eval_chunks[dev_i].append(
                            (c_idx, f_cpu, mask_keep[c_t], actions_keep[c_t], beh_keep[c_t], beh_logp_keep[c_t])
                        )

            target_l_keep = torch.empty((n, self.action_space), dtype=torch.float32)
            target_f_keep = torch.empty((n, k_followers, self.action_space), dtype=torch.float32)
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
        q_target_l = g_keep.clone()
        v_target_l = g_keep.clone()
        q_target_np = q_target_l.numpy()
        v_target_np = v_target_l.numpy()
        g_np = g_keep.numpy()
        for traj in keep_traj_groups.values():
            if not traj:
                continue
            v_next = max(-1.0, min(1.0, float(g_np[traj[-1]])))
            for k in reversed(traj):
                q_target_np[k] = v_next
                v_pred = max(-1.0, min(1.0, float(v_exp_np[k])))
                c_trace = min(1.0, max(0.0, float(is_ratio_np[k])))
                v_curr = max(-1.0, min(1.0, v_pred + c_trace * (v_next - v_pred)))
                v_target_np[k] = v_curr
                v_next = v_curr
        if self.num_players == 2:
            vt_keep = torch.stack((v_target_l, -v_target_l), dim=1)
        elif self.team_2v2 and self.num_players == 4:
            vt_keep = torch.stack((v_target_l, -v_target_l, v_target_l, -v_target_l), dim=1)
        else:
            other_col = (-v_target_l / max(1, self.num_players - 1)).unsqueeze(1).expand(-1, self.num_players - 1)
            vt_keep = torch.cat((v_target_l.unsqueeze(1), other_col), dim=1)
        if gpu_stores is not None:
            def _attach_cpo_targets(dev_i: int) -> None:
                d = active_devs[dev_i]
                with torch.cuda.device(d):
                    if mgpu is not None and target_l_keep is not None and target_f_keep is not None:
                        gpu_stores[dev_i].attach("target_l", target_l_keep.to(d, non_blocking=True))
                        gpu_stores[dev_i].attach("target_f", target_f_keep.to(d, non_blocking=True))
                    gpu_stores[dev_i].attach("q_target_l", q_target_l.to(d, non_blocking=True))
                    gpu_stores[dev_i].attach("vt", vt_keep.to(d, non_blocking=True))
                    gpu_stores[dev_i].attach("w_l_pi", w_l_pi_keep.to(d, non_blocking=True))
            if mgpu is None:
                _attach_cpo_targets(0)
            else:
                futs_a = [mgpu.pool.submit(_attach_cpo_targets, i) for i in range(num_devices)]
                for f in futs_a:
                    f.result()
                for d in mgpu.devices:
                    torch.cuda.synchronize(d)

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
        step_loss_accs = (
            [torch.zeros(5, device=d, dtype=torch.float64) for d in active_devs]
            if gpu_stores is not None else None
        )
        batches = 0
        total_mb_planned = sum(len(mb_plan) for mb_plan in epoch_mb_plans)
        for mb_plan in epoch_mb_plans:
            for mb_idx_np, per_gpu_indices in mb_plan:
                logical_m = len(mb_idx_np)
                mb_idx_t = torch.from_numpy(mb_idx_np)
                leader_pi_w_sum = max(float(w_l_pi_keep[mb_idx_t].sum().item()), 1e-8)
                beh_mb = beh_keep[mb_idx_t]
                n_lead_mb = float((beh_mb == -1).sum().item())
                f_q_w_sums = [float((beh_mb == i).sum().item()) for i in range(k_followers)]
                f_pi_w_sums = [
                    f_q_w_sums[i] + cpo.follower_on_leader_weight * n_lead_mb
                    for i in range(k_followers)
                ]
                mb_stats: dict[str, float] | None = None
                if gpu_stores is not None:
                    assert step_loss_accs is not None
                    per_gpu_chunks: list[list[tuple[np.ndarray, int]]] = [
                        [
                            (c, padded_token_count(int(lengths_keep[c[-1]]) // td) if lengths_keep is not None else 0)
                            for c in idx_list
                        ]
                        for idx_list in per_gpu_indices
                    ]
                    if mgpu is None:
                        optimizer.zero_grad(set_to_none=True)
                        self._run_train_microbatches_cpo_resident(
                            self.device, net, q_head, self.score_head, cpo_heads,
                            gpu_stores[0], per_gpu_chunks[0], logical_m,
                            leader_pi_w_sum, f_pi_w_sums, f_q_w_sums,
                            step_loss_acc=step_loss_accs[0],
                        )
                    else:
                        active_gpus = [i for i in range(num_devices) if per_gpu_chunks[i]]
                        for i in active_gpus:
                            with torch.cuda.device(mgpu.devices[i]):
                                for p in mgpu.param_lists[i]:
                                    p.grad = None
                        futs = [
                            mgpu.pool.submit(
                                self._run_train_microbatches_cpo_resident,
                                mgpu.devices[i],
                                mgpu.nets[i],
                                mgpu.aux_replicas[0][i],
                                mgpu.aux_replicas[1][i],
                                mgpu.aux_replicas[2][i],
                                gpu_stores[i],
                                per_gpu_chunks[i],
                                logical_m,
                                leader_pi_w_sum,
                                f_pi_w_sums,
                                f_q_w_sums,
                                step_loss_accs[i],
                            )
                            for i in active_gpus
                        ]
                        for f in futs:
                            f.result()
                        mgpu.reduce_grads_to_master(len(active_gpus), grad_clip_norm=grad_clip_norm)
                else:
                    assert target_l_keep is not None and target_f_keep is not None
                    per_gpu_batches: list[list[tuple]] = [[] for _ in range(num_devices)]
                    for dev_i, idx_list in enumerate(per_gpu_indices):
                        for c_idx in idx_list:
                            c_t = torch.from_numpy(c_idx)
                            if raw_feats_keep is not None:
                                f_cpu = pack_variable_feats(raw_feats_keep, c_idx, td)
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
                                q_target_l[c_t],
                                vt_keep[c_t],
                                score_keep[c_t] if score_keep is not None else None,
                                beh_keep[c_t],
                                w_l_pi_keep[c_t],
                            ))

                    if mgpu is None:
                        optimizer.zero_grad(set_to_none=True)
                        mb_stats = self._run_train_microbatches_cpo(
                            self.device, net, q_head, self.score_head, cpo_heads,
                            per_gpu_batches[0], logical_m, leader_pi_w_sum,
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
                        mgpu.reduce_grads_to_master(len(active_gpus), grad_clip_norm=grad_clip_norm)

                if mgpu is None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)
                optimizer.step()
                if ema_update_fn is not None:
                    ema_update_fn()
                batches += 1
                if mgpu is not None and batches < total_mb_planned:
                    mgpu.broadcast_params_from_master()

                if mb_stats is not None:
                    for k, v in mb_stats.items():
                        if k == "score_loss" and self.score_head is None:
                            continue
                        totals[k] += v

        if step_loss_accs is not None:
            summed = [0.0, 0.0, 0.0, 0.0, 0.0]
            for acc_d in step_loss_accs:
                vals = acc_d.cpu().tolist()
                for j in range(5):
                    summed[j] += vals[j]
            totals["policy_loss"] = summed[0]
            totals["q_loss"] = summed[1]
            totals["value_loss"] = summed[2]
            if self.score_head is not None:
                totals["score_loss"] = summed[3]
            totals["cpo_f_loss"] = summed[4]

        if cpo.ess_target is not None and bool(follower_rows.any().item()):
            updated_gamma = self.current_kl_to_leader * math.exp(
                cpo.kl_to_leader_lr * (cpo.ess_target - cpo_ess)
            )
            self.current_kl_to_leader = min(
                cpo.kl_to_leader_max, max(cpo.kl_to_leader_min, updated_gamma)
            )

        out = {k: v / max(1, batches) for k, v in totals.items()}
        kl_fl_cnt = stat_totals["cpo_kl_fl_cnt"]
        out.update({
            "alpha": float(self.current_alpha),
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
            "cpo_gamma": float(self.current_kl_to_leader),
        })
        return out
