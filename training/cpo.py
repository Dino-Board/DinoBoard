"""Coupled Policy Optimization (CPO) shared primitives for KLENT and PPO.

Adapts CPO (Shitanda et al., ICLR 2026, "Rethinking Policy Diversity in Ensemble
Policy Gradient in Large-Scale Reinforcement Learning", arXiv:2603.01741) to
DinoBoard's discrete-action two-player/multiplayer board game selfplay:

- Leader + K Followers share one trunk (`net`, either MLP `PVNet` or
  `TokenTransformerPVNet` fixed/variable token), while each Follower has its own
  agent-specific FiLM conditioning vector + lightweight policy head + Q/V head.
  For `TokenTransformerPVNet`, every Follower reuses `net.project_action_head`
  so card / hex-cell pointer heads stay 100% permutation-equivariant and only
  ONE trunk forward pass is needed per state batch.
- Exploits DinoBoard's discrete legal action space:
  * Exact analytical Follower-to-Leader KL coupling (zero AWAC exp-clipping variance).
  * Exact differentiable Jensen-Shannon divergence I(A; Y | S) diversity bonus
    (replaces the 4-layer MLP discriminator from Appendix A.4 with zero extra net).
  * Exact normalized ESS Rate (Eq. 5) and Mean IS Ratio Deviation (Table 2) metrics.
- Zero C++ selfplay engine changes: each Follower exports a standard `(features) ->
  (logits, value)` ONNX wrapper consumed directly by C++ `policy_sampling`, with
  board-game-native matchup modes (`vs_leader`, `mirror`, `mixed`).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import TokenTransformerPVNet

_CPO_KEYS = {
    "num_followers",
    "kl_to_leader",
    "leader_episode_ratio",
    "matchup_mode",
    "follower_self_ratio",
    "off_policy_weight",
    "is_clip",
    "follower_loss_weight",
    "follower_on_leader_weight",
    "follower_alpha_min_scale",
    "follower_alpha_max_scale",
    "diversity_coef",
    "init_noise_std",
}

_CPO_OPTIONAL_KEYS = {
    "follower_alpha_scales",
    "ess_target",
    "kl_to_leader_lr",
    "kl_to_leader_min",
    "kl_to_leader_max",
}

_VALID_MATCHUP_MODES = ("vs_leader", "mirror", "mixed")


@dataclass(frozen=True)
class CpoConfig:
    num_followers: int
    kl_to_leader: float
    leader_episode_ratio: float
    matchup_mode: str  # "vs_leader" | "mirror" | "mixed"
    follower_self_ratio: float
    off_policy_weight: float
    is_clip: float
    follower_loss_weight: float
    follower_on_leader_weight: float
    follower_alpha_min_scale: float
    follower_alpha_max_scale: float
    diversity_coef: float
    init_noise_std: float
    follower_alpha_scales: tuple[float, ...] | None = None
    ess_target: float | None = None
    kl_to_leader_lr: float = 0.02
    kl_to_leader_min: float = 0.005
    kl_to_leader_max: float = 1.0

    def follower_scales(self) -> list[float]:
        """Per-follower exploration multipliers (explicit list or linear in [min, max])."""
        if self.follower_alpha_scales is not None:
            return list(self.follower_alpha_scales)
        k = self.num_followers
        if k == 1:
            return [0.5 * (self.follower_alpha_min_scale + self.follower_alpha_max_scale)]
        lo = self.follower_alpha_min_scale
        hi = self.follower_alpha_max_scale
        return [lo + (hi - lo) * i / (k - 1) for i in range(k)]


def parse_cpo_config(block: Any, *, parent_path: str) -> CpoConfig | None:
    """Strictly parse an optional `cpo` dict inside `training.klent` or `training.ppo`."""
    if block is None:
        return None
    if (
        not isinstance(block, dict)
        or not _CPO_KEYS.issubset(block)
        or not set(block).issubset(_CPO_KEYS | _CPO_OPTIONAL_KEYS)
    ):
        raise ValueError(
            f"{parent_path}.cpo must be an object with exactly required {sorted(_CPO_KEYS)} "
            f"(plus optional {sorted(_CPO_OPTIONAL_KEYS)}), got {block!r}"
        )
    if isinstance(block["num_followers"], bool):
        raise ValueError(f"{parent_path}.cpo.num_followers must be int >= 1")
    raw_scales = block.get("follower_alpha_scales")
    parsed_scales: tuple[float, ...] | None = None
    if raw_scales is not None:
        if not isinstance(raw_scales, (list, tuple)) or any(isinstance(x, bool) for x in raw_scales):
            raise ValueError(f"{parent_path}.cpo.follower_alpha_scales must be a list of positive floats")
        parsed_scales = tuple(float(x) for x in raw_scales)
    raw_ess = block.get("ess_target")
    if isinstance(raw_ess, bool):
        raise ValueError(f"{parent_path}.cpo.ess_target must be float in (0, 1)")
    cfg = CpoConfig(
        num_followers=int(block["num_followers"]),
        kl_to_leader=float(block["kl_to_leader"]),
        leader_episode_ratio=float(block["leader_episode_ratio"]),
        matchup_mode=str(block["matchup_mode"]),
        follower_self_ratio=float(block["follower_self_ratio"]),
        off_policy_weight=float(block["off_policy_weight"]),
        is_clip=float(block["is_clip"]),
        follower_loss_weight=float(block["follower_loss_weight"]),
        follower_on_leader_weight=float(block["follower_on_leader_weight"]),
        follower_alpha_min_scale=float(block["follower_alpha_min_scale"]),
        follower_alpha_max_scale=float(block["follower_alpha_max_scale"]),
        diversity_coef=float(block["diversity_coef"]),
        init_noise_std=float(block["init_noise_std"]),
        follower_alpha_scales=parsed_scales,
        ess_target=float(raw_ess) if raw_ess is not None else None,
        kl_to_leader_lr=float(block.get("kl_to_leader_lr", 0.02)),
        kl_to_leader_min=float(block.get("kl_to_leader_min", 0.005)),
        kl_to_leader_max=float(block.get("kl_to_leader_max", 1.0)),
    )
    if cfg.num_followers < 1:
        raise ValueError(f"{parent_path}.cpo.num_followers must be >= 1, got {cfg.num_followers}")
    if not (math.isfinite(cfg.kl_to_leader) and cfg.kl_to_leader > 0.0):
        raise ValueError(f"{parent_path}.cpo.kl_to_leader must be finite > 0, got {cfg.kl_to_leader}")
    if not (math.isfinite(cfg.leader_episode_ratio) and 0.0 < cfg.leader_episode_ratio < 1.0):
        raise ValueError(
            f"{parent_path}.cpo.leader_episode_ratio must be in (0, 1), got {cfg.leader_episode_ratio}"
        )
    if cfg.matchup_mode not in _VALID_MATCHUP_MODES:
        raise ValueError(
            f"{parent_path}.cpo.matchup_mode must be one of {_VALID_MATCHUP_MODES}, got {cfg.matchup_mode!r}"
        )
    if not (math.isfinite(cfg.follower_self_ratio) and 0.0 <= cfg.follower_self_ratio <= 1.0):
        raise ValueError(
            f"{parent_path}.cpo.follower_self_ratio must be in [0, 1], got {cfg.follower_self_ratio}"
        )
    if cfg.matchup_mode == "vs_leader" and cfg.follower_self_ratio != 0.0:
        raise ValueError(
            f"{parent_path}.cpo.follower_self_ratio must be 0.0 when matchup_mode='vs_leader', "
            f"got {cfg.follower_self_ratio}"
        )
    if cfg.matchup_mode == "mirror" and cfg.follower_self_ratio != 1.0:
        raise ValueError(
            f"{parent_path}.cpo.follower_self_ratio must be 1.0 when matchup_mode='mirror', "
            f"got {cfg.follower_self_ratio}"
        )
    if cfg.matchup_mode == "mixed" and not (0.0 < cfg.follower_self_ratio < 1.0):
        raise ValueError(
            f"{parent_path}.cpo.follower_self_ratio must be in (0, 1) when matchup_mode='mixed', "
            f"got {cfg.follower_self_ratio}"
        )
    for name in ("off_policy_weight", "follower_on_leader_weight", "diversity_coef", "init_noise_std"):
        v = getattr(cfg, name)
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"{parent_path}.cpo.{name} must be finite >= 0, got {v}")
    if not (math.isfinite(cfg.is_clip) and cfg.is_clip >= 1.0):
        raise ValueError(f"{parent_path}.cpo.is_clip must be finite >= 1.0, got {cfg.is_clip}")
    if not (math.isfinite(cfg.follower_loss_weight) and cfg.follower_loss_weight > 0.0):
        raise ValueError(
            f"{parent_path}.cpo.follower_loss_weight must be finite > 0, got {cfg.follower_loss_weight}"
        )
    if not (math.isfinite(cfg.follower_alpha_min_scale) and cfg.follower_alpha_min_scale > 0.0):
        raise ValueError(
            f"{parent_path}.cpo.follower_alpha_min_scale must be finite > 0, got {cfg.follower_alpha_min_scale}"
        )
    if not (math.isfinite(cfg.follower_alpha_max_scale) and cfg.follower_alpha_max_scale >= cfg.follower_alpha_min_scale):
        raise ValueError(
            f"{parent_path}.cpo.follower_alpha_max_scale must be >= follower_alpha_min_scale, "
            f"got {cfg.follower_alpha_max_scale} < {cfg.follower_alpha_min_scale}"
        )
    if cfg.follower_alpha_scales is not None:
        if len(cfg.follower_alpha_scales) != cfg.num_followers:
            raise ValueError(
                f"{parent_path}.cpo.follower_alpha_scales length must equal num_followers ({cfg.num_followers}), "
                f"got {len(cfg.follower_alpha_scales)}"
            )
        if not all(math.isfinite(s) and s > 0.0 for s in cfg.follower_alpha_scales):
            raise ValueError(
                f"{parent_path}.cpo.follower_alpha_scales entries must be finite > 0, got {cfg.follower_alpha_scales}"
            )
    if cfg.ess_target is not None and not (math.isfinite(cfg.ess_target) and 0.0 < cfg.ess_target < 1.0):
        raise ValueError(f"{parent_path}.cpo.ess_target must be in (0, 1), got {cfg.ess_target}")
    if not (math.isfinite(cfg.kl_to_leader_lr) and cfg.kl_to_leader_lr > 0.0):
        raise ValueError(f"{parent_path}.cpo.kl_to_leader_lr must be finite > 0, got {cfg.kl_to_leader_lr}")
    if not (math.isfinite(cfg.kl_to_leader_min) and cfg.kl_to_leader_min > 0.0):
        raise ValueError(f"{parent_path}.cpo.kl_to_leader_min must be finite > 0, got {cfg.kl_to_leader_min}")
    if not (math.isfinite(cfg.kl_to_leader_max) and cfg.kl_to_leader_max >= cfg.kl_to_leader_min):
        raise ValueError(
            f"{parent_path}.cpo.kl_to_leader_max must be >= kl_to_leader_min, "
            f"got {cfg.kl_to_leader_max} < {cfg.kl_to_leader_min}"
        )
    return cfg


def split_cpo_episodes(total_episodes: int, cpo_cfg: CpoConfig) -> tuple[int, list[int]]:
    """Split `total_episodes` into `(leader_episodes, [f0_eps, ..., f_{K-1}_eps])`.

    Guarantees at least 1 episode for Leader and each Follower when
    `total_episodes >= 1 + num_followers`.
    """
    k = cpo_cfg.num_followers
    if total_episodes < 1 + k:
        raise ValueError(
            f"CPO needs episodes_per_step >= 1 + num_followers ({1 + k}), got {total_episodes}"
        )
    n_leader = max(1, min(total_episodes - k, int(round(total_episodes * cpo_cfg.leader_episode_ratio))))
    rem = total_episodes - n_leader
    base, extra = divmod(rem, k)
    f_counts = [base + (1 if i < extra else 0) for i in range(k)]
    return n_leader, f_counts


class CpoFollowerHeads(nn.Module):
    """K Follower heads conditioned on agent-specific FiLM embeddings over `net`'s shared trunk.

    - `with_q_heads=True` (KLENT): each Follower has a policy head + tanh Q(s, a) head.
    - `with_q_heads=False` (PPO):  each Follower has a policy head + state-value V(s) head.

    Policy heads are initialized by cloning Leader's current policy head + small
    symmetry-breaking noise `init_noise_std`, so Followers begin inside Leader's
    KL neighborhood (ESS ~ 1.0) while breaking clone symmetry from step 1.
    """

    def __init__(
        self,
        net: nn.Module,
        *,
        num_followers: int,
        action_space: int,
        num_players: int,
        with_q_heads: bool,
        zero_init_q: bool = True,
        init_noise_std: float = 0.02,
        leader_q_head: nn.Module | None = None,
    ):
        super().__init__()
        self.num_followers = int(num_followers)
        self.action_space = int(action_space)
        self.num_players = int(num_players)
        self.with_q_heads = bool(with_q_heads)
        self.is_token_transformer = isinstance(net, TokenTransformerPVNet)
        d_model = int(net.embedding_dim)
        self.d_model = d_model

        # Agent-specific FiLM conditioning vectors: h_i = h * (1 + scale_i) + shift_i.
        # Applying the same per-channel FiLM across all tokens preserves exact
        # permutation equivariance for TokenTransformerPVNet.
        self.film_scale = nn.Parameter(torch.zeros(self.num_followers, d_model))
        self.film_shift = nn.Parameter(torch.zeros(self.num_followers, d_model))
        if init_noise_std > 0.0:
            with torch.no_grad():
                nn.init.normal_(self.film_scale, 0.0, init_noise_std)
                nn.init.normal_(self.film_shift, 0.0, init_noise_std)

        if self.is_token_transformer:
            num_ptr_heads = int(net.pointer_head.out_features)
            self.policy_pointer_heads = nn.ModuleList([
                nn.Linear(d_model, num_ptr_heads) for _ in range(self.num_followers)
            ])
            self.policy_global_heads = nn.ModuleList([
                nn.Linear(d_model, self.action_space) for _ in range(self.num_followers)
            ])
            with torch.no_grad():
                for i in range(self.num_followers):
                    self.policy_pointer_heads[i].weight.copy_(net.pointer_head.weight)
                    self.policy_pointer_heads[i].bias.copy_(net.pointer_head.bias)
                    self.policy_global_heads[i].weight.copy_(net.global_policy.weight)
                    self.policy_global_heads[i].bias.copy_(net.global_policy.bias)
                    if init_noise_std > 0.0:
                        self.policy_pointer_heads[i].weight.add_(
                            torch.randn_like(self.policy_pointer_heads[i].weight) * init_noise_std
                        )
                        self.policy_global_heads[i].weight.add_(
                            torch.randn_like(self.policy_global_heads[i].weight) * init_noise_std
                        )
            if self.with_q_heads:
                self.q_pointer_heads = nn.ModuleList([
                    nn.Linear(d_model, num_ptr_heads) for _ in range(self.num_followers)
                ])
                self.q_global_heads = nn.ModuleList([
                    nn.Linear(d_model, self.action_space) for _ in range(self.num_followers)
                ])
                l_q_ptr = getattr(leader_q_head, "pointer_head", None)
                l_q_glb = getattr(leader_q_head, "global_head", None)
                if isinstance(l_q_ptr, nn.Linear) and isinstance(l_q_glb, nn.Linear):
                    with torch.no_grad():
                        for i in range(self.num_followers):
                            self.q_pointer_heads[i].weight.copy_(l_q_ptr.weight)
                            self.q_pointer_heads[i].bias.copy_(l_q_ptr.bias)
                            self.q_global_heads[i].weight.copy_(l_q_glb.weight)
                            self.q_global_heads[i].bias.copy_(l_q_glb.bias)
                elif zero_init_q:
                    for i in range(self.num_followers):
                        nn.init.zeros_(self.q_pointer_heads[i].weight)
                        nn.init.zeros_(self.q_pointer_heads[i].bias)
                        nn.init.zeros_(self.q_global_heads[i].weight)
                        nn.init.zeros_(self.q_global_heads[i].bias)
            else:
                self.value_heads = nn.ModuleList([
                    nn.Linear(d_model, self.num_players) for _ in range(self.num_followers)
                ])
                with torch.no_grad():
                    for i in range(self.num_followers):
                        if isinstance(net.value_head, nn.Linear):
                            self.value_heads[i].weight.copy_(net.value_head.weight)
                            self.value_heads[i].bias.copy_(net.value_head.bias)
        else:
            self.policy_heads = nn.ModuleList([
                nn.Linear(d_model, self.action_space) for _ in range(self.num_followers)
            ])
            with torch.no_grad():
                leader_ph = getattr(net, "policy_head", None)
                for i in range(self.num_followers):
                    if isinstance(leader_ph, nn.Linear) and leader_ph.in_features == d_model:
                        self.policy_heads[i].weight.copy_(leader_ph.weight)
                        self.policy_heads[i].bias.copy_(leader_ph.bias)
                    if init_noise_std > 0.0:
                        self.policy_heads[i].weight.add_(
                            torch.randn_like(self.policy_heads[i].weight) * init_noise_std
                        )
            if self.with_q_heads:
                self.q_heads = nn.ModuleList([
                    nn.Linear(d_model, self.action_space) for _ in range(self.num_followers)
                ])
                l_qh = getattr(leader_q_head, "head", None)
                if isinstance(l_qh, nn.Linear) and l_qh.in_features == d_model:
                    with torch.no_grad():
                        for i in range(self.num_followers):
                            self.q_heads[i].weight.copy_(l_qh.weight)
                            self.q_heads[i].bias.copy_(l_qh.bias)
                elif zero_init_q:
                    for i in range(self.num_followers):
                        nn.init.zeros_(self.q_heads[i].weight)
                        nn.init.zeros_(self.q_heads[i].bias)
            else:
                self.value_heads = nn.ModuleList([
                    nn.Linear(d_model, self.num_players) for _ in range(self.num_followers)
                ])
                with torch.no_grad():
                    leader_vh = getattr(net, "value_head", None)
                    for i in range(self.num_followers):
                        if isinstance(leader_vh, nn.Linear) and leader_vh.in_features == d_model:
                            self.value_heads[i].weight.copy_(leader_vh.weight)
                            self.value_heads[i].bias.copy_(leader_vh.bias)

    def _modulate_tokens(
        self, h: torch.Tensor, g: torch.Tensor, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scale = 1.0 + self.film_scale[idx]
        shift = self.film_shift[idx]
        return h * scale.view(1, 1, -1) + shift.view(1, 1, -1), g * scale.view(1, -1) + shift.view(1, -1)

    def _modulate_emb(self, emb: torch.Tensor, idx: int) -> torch.Tensor:
        scale = 1.0 + self.film_scale[idx]
        shift = self.film_shift[idx]
        return emb * scale.view(1, -1) + shift.view(1, -1)

    def forward_single_follower_klent(
        self, net: nn.Module, x: torch.Tensor, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(leader_logits, leader_value, follower_logits, follower_q)` for follower `idx`."""
        assert self.with_q_heads, "CpoFollowerHeads was built without Q heads"
        if self.is_token_transformer:
            h, g, n, anchor = net.forward_tokens(x)
            l_logits = net.project_action_head(h, g, n, anchor, net.pointer_head, net.global_policy)
            l_value = net.value_head(g)
            h_i, g_i = self._modulate_tokens(h, g, idx)
            f_logits = net.project_action_head(
                h_i, g_i, n, anchor, self.policy_pointer_heads[idx], self.policy_global_heads[idx]
            )
            f_q = torch.tanh(net.project_action_head(
                h_i, g_i, n, anchor, self.q_pointer_heads[idx], self.q_global_heads[idx]
            ))
            return l_logits, l_value, f_logits, f_q
        l_logits, l_value, emb = net.forward_with_embedding(x)
        emb_i = self._modulate_emb(emb, idx)
        return l_logits, l_value, self.policy_heads[idx](emb_i), torch.tanh(self.q_heads[idx](emb_i))

    def forward_single_follower_ppo(
        self, net: nn.Module, x: torch.Tensor, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(follower_logits, follower_value)` for follower `idx`."""
        assert not self.with_q_heads, "CpoFollowerHeads was built with Q heads (KLENT mode)"
        if self.is_token_transformer:
            h, g, n, anchor = net.forward_tokens(x)
            h_i, g_i = self._modulate_tokens(h, g, idx)
            f_logits = net.project_action_head(
                h_i, g_i, n, anchor, self.policy_pointer_heads[idx], self.policy_global_heads[idx]
            )
            f_val = torch.tanh(self.value_heads[idx](g_i))
            return f_logits, f_val
        _, _, emb = net.forward_with_embedding(x)
        emb_i = self._modulate_emb(emb, idx)
        return self.policy_heads[idx](emb_i), torch.tanh(self.value_heads[idx](emb_i))

    def _project_token_followers_fused(
        self,
        net: nn.Module,
        h: torch.Tensor,
        g: torch.Tensor,
        n: int,
        anchor: torch.Tensor | None,
        ptr_heads: list[nn.Linear],
        glob_heads: list[nn.Linear],
        scales: torch.Tensor,
        shifts: torch.Tensor,
    ) -> torch.Tensor:
        """Algebraically fuse FiLM `(h * s_i + t_i) @ W_i^T + b_i` across M
        heads into two batched GEMMs + one batched anchor scatter.

        Identical gradients to looping per follower, without materializing M
        copies of `[B, S, D]` token activations.
        """
        m = len(ptr_heads)
        b_size, seq_len, d_model = h.shape
        n_ptr = ptr_heads[0].out_features
        a_space = glob_heads[0].out_features
        has_static_ptr = bool(getattr(net, "has_static_ptr", True))

        w_glob = torch.stack([mod.weight for mod in glob_heads], dim=0)  # [M, A, D]
        b_glob = torch.stack([mod.bias for mod in glob_heads], dim=0)    # [M, A]
        w_glob_eff = (w_glob * scales.unsqueeze(1)).reshape(m * a_space, d_model)
        b_glob_eff = (torch.einsum("md,mad->ma", shifts, w_glob) + b_glob).reshape(m * a_space)
        g_in = g if (torch.is_autocast_enabled() or g.dtype == w_glob_eff.dtype) else g.to(w_glob_eff.dtype)
        out = F.linear(g_in, w_glob_eff, b_glob_eff).reshape(b_size * m, a_space)

        if not has_static_ptr and not net.num_anchors:
            return out.reshape(b_size, m, a_space)

        w_ptr = torch.stack([mod.weight for mod in ptr_heads], dim=0)  # [M, H, D]
        b_ptr = torch.stack([mod.bias for mod in ptr_heads], dim=0)    # [M, H]
        w_ptr_eff = (w_ptr * scales.unsqueeze(1)).reshape(m * n_ptr, d_model)
        b_ptr_eff = (torch.einsum("md,mhd->mh", shifts, w_ptr) + b_ptr).reshape(m * n_ptr)
        h_in = h if (torch.is_autocast_enabled() or h.dtype == w_ptr_eff.dtype) else h.to(w_ptr_eff.dtype)
        ptr_all = F.linear(h_in, w_ptr_eff, b_ptr_eff)  # [B, S, M*H]
        ptr_bm = ptr_all.reshape(b_size, seq_len, m, n_ptr).permute(0, 2, 1, 3).reshape(b_size * m, seq_len, n_ptr)

        if has_static_ptr:
            ptr_logits = ptr_bm.flatten(1).index_select(1, net.ptr_index)
            out = torch.where(net.ptr_mask, ptr_logits, out)
        if net.num_anchors:
            assert anchor is not None
            anchor_bm = anchor.unsqueeze(1).expand(-1, m, -1).reshape(b_size * m, n)
            anchor_logits = ptr_bm.new_zeros(b_size * m, net.num_anchors + 1, n_ptr).scatter(
                1, anchor_bm.unsqueeze(-1).expand(-1, -1, n_ptr), ptr_bm[:, 1:1 + n]
            )[:, 1:].flatten(1)
            out = torch.where(net.anchor_mask, anchor_logits.index_select(1, net.anchor_index), out)
        return out.reshape(b_size, m, a_space)

    def _project_mlp_followers_fused(
        self,
        emb: torch.Tensor,
        heads: list[nn.Linear],
        scales: torch.Tensor,
        shifts: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse FiLM + M linear heads over `[B, D]` into one `F.linear` call."""
        m = len(heads)
        out_dim = heads[0].out_features
        d_model = emb.shape[-1]
        w = torch.stack([mod.weight for mod in heads], dim=0)  # [M, O, D]
        b = torch.stack([mod.bias for mod in heads], dim=0)    # [M, O]
        w_eff = (w * scales.unsqueeze(1)).reshape(m * out_dim, d_model)
        b_eff = (torch.einsum("md,mod->mo", shifts, w) + b).reshape(m * out_dim)
        emb_in = emb if (torch.is_autocast_enabled() or emb.dtype == w_eff.dtype) else emb.to(w_eff.dtype)
        return F.linear(emb_in, w_eff, b_eff).reshape(emb.shape[0], m, out_dim)

    def forward_all_klent(
        self, net: nn.Module, q_head: nn.Module, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
        """Single-trunk-pass forward returning Leader + all K Followers for KLENT+CPO.

        Returns `(l_logits[B,A], l_value[B,P], emb[B,D], l_q[B,A], f_logits[B,K,A], f_q[B,K,A], trunk_cache)`.
        """
        assert self.with_q_heads
        k = self.num_followers
        scales = 1.0 + self.film_scale  # [K, D]
        shifts = self.film_shift        # [K, D]
        ones_l = scales.new_ones((2, scales.shape[1]))
        zeros_l = shifts.new_zeros((2, shifts.shape[1]))
        all_scales = torch.cat((ones_l, scales, scales), dim=0)
        all_shifts = torch.cat((zeros_l, shifts, shifts), dim=0)
        if self.is_token_transformer:
            h, g, n, anchor = net.forward_tokens(x)
            l_value = net.value_head(g)
            # Fuse Leader (policy, Q) + all K Followers (policy, Q) into one batched projection.
            all_out = self._project_token_followers_fused(
                net, h, g, n, anchor,
                [net.pointer_head, q_head.pointer_head, *self.policy_pointer_heads, *self.q_pointer_heads],
                [net.global_policy, q_head.global_head, *self.policy_global_heads, *self.q_global_heads],
                all_scales, all_shifts,
            )
            l_logits = all_out[:, 0]
            l_q = torch.tanh(all_out[:, 1])
            f_logits = all_out[:, 2:2 + k]
            f_q = torch.tanh(all_out[:, 2 + k:])
            return l_logits, l_value, g, l_q, f_logits, f_q, (h, g, n, anchor)
        l_logits, l_value, emb = net.forward_with_embedding(x)
        ones_q = scales.new_ones((1, scales.shape[1]))
        zeros_q = shifts.new_zeros((1, shifts.shape[1]))
        all_out = self._project_mlp_followers_fused(
            emb,
            [q_head.head, *self.policy_heads, *self.q_heads],
            torch.cat((ones_q, scales, scales), dim=0),
            torch.cat((zeros_q, shifts, shifts), dim=0),
        )
        return (
            l_logits, l_value, emb, torch.tanh(all_out[:, 0]),
            all_out[:, 1:1 + k], torch.tanh(all_out[:, 1 + k:]), (emb,),
        )

    def forward_all_ppo(
        self, net: nn.Module, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple]:
        """Single-trunk-pass forward returning Leader + all K Followers for PPO+CPO.

        Returns `(l_logits[B,A], l_value[B,P], emb[B,D], f_logits[B,K,A], f_values[B,K,P], trunk_cache)`.
        """
        assert not self.with_q_heads
        scales = 1.0 + self.film_scale
        shifts = self.film_shift
        ones_l = scales.new_ones((1, scales.shape[1]))
        zeros_l = shifts.new_zeros((1, shifts.shape[1]))
        all_scales = torch.cat((ones_l, scales), dim=0)
        all_shifts = torch.cat((zeros_l, shifts), dim=0)
        if self.is_token_transformer:
            h, g, n, anchor = net.forward_tokens(x)
            l_value = net.value_head(g)
            all_logits = self._project_token_followers_fused(
                net, h, g, n, anchor,
                [net.pointer_head, *self.policy_pointer_heads],
                [net.global_policy, *self.policy_global_heads],
                all_scales, all_shifts,
            )
            l_logits = all_logits[:, 0]
            f_logits = all_logits[:, 1:]
            f_values = torch.tanh(self._project_mlp_followers_fused(g, list(self.value_heads), scales, shifts))
            return l_logits, l_value, g, f_logits, f_values, (h, g, n, anchor)
        l_logits, l_value, emb = net.forward_with_embedding(x)
        f_logits = self._project_mlp_followers_fused(emb, list(self.policy_heads), scales, shifts)
        f_values = torch.tanh(self._project_mlp_followers_fused(emb, list(self.value_heads), scales, shifts))
        return l_logits, l_value, emb, f_logits, f_values, (emb,)

    def forward_follower_logits_detached_trunk(
        self, net: nn.Module, trunk_cache: tuple
    ) -> torch.Tensor:
        """Re-project Follower policy logits with detached trunk + FiLM features for pure
        head-level JSD diversity repulsion (never distorts shared trunk or Follower Q-heads)."""
        scales = 1.0 + self.film_scale.detach()
        shifts = self.film_shift.detach()
        if self.is_token_transformer:
            h, g, n, anchor = trunk_cache
            return self._project_token_followers_fused(
                net, h.detach(), g.detach(), n, anchor,
                list(self.policy_pointer_heads), list(self.policy_global_heads),
                scales, shifts,
            )
        (emb,) = trunk_cache
        return self._project_mlp_followers_fused(emb.detach(), list(self.policy_heads), scales, shifts)


class KlentCpoFollowerSelfplayWrapper(nn.Module):
    """ONNX wrapper for Follower `i` in KLENT+CPO.

    Emits `(improved_logits_Fi, leader_value)` where:
        improved_logits_Fi = (beta * logits_Fi + kl_to_leader * logits_L + Q_Fi)
                             / (alpha_i + beta + kl_to_leader)
    Over any legal action mask, softmax(improved_logits_Fi) is algebraically
    identical to the exact KL-coupled closed-form solution.
    """

    def __init__(
        self,
        net: nn.Module,
        cpo_heads: CpoFollowerHeads,
        follower_idx: int,
        alpha_i: float,
        beta: float,
        kl_to_leader: float,
    ):
        super().__init__()
        self.net = net
        self.cpo_heads = cpo_heads
        self.follower_idx = int(follower_idx)
        self.alpha_i = float(alpha_i)
        self.beta = float(beta)
        self.kl_to_leader = float(kl_to_leader)
        dev = next(net.parameters()).device
        self.register_buffer("coef_f_logits", torch.empty(1, dtype=torch.float32, device=dev))
        self.register_buffer("coef_f_leader", torch.empty(1, dtype=torch.float32, device=dev))
        self.register_buffer("coef_f_q", torch.empty(1, dtype=torch.float32, device=dev))
        self.set_hyperparams(alpha_i, kl_to_leader)

    def set_hyperparams(self, alpha: float, kl_to_leader: float) -> None:
        self.alpha_i = float(alpha)
        self.kl_to_leader = float(kl_to_leader)
        denom = self.alpha_i + self.beta + self.kl_to_leader + 1e-12
        with torch.no_grad():
            self.coef_f_logits.fill_(self.beta / denom)
            self.coef_f_leader.fill_(self.kl_to_leader / denom)
            self.coef_f_q.fill_(1.0 / denom)

    @property
    def variable_tokens(self) -> bool:
        return bool(getattr(self.net, "variable_tokens", False))

    @property
    def token_dim(self) -> int:
        return int(getattr(self.net, "token_dim", 0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        l_logits, l_value, f_logits, f_q = self.cpo_heads.forward_single_follower_klent(
            self.net, x, self.follower_idx
        )
        improved = f_logits * self.coef_f_logits + l_logits * self.coef_f_leader + f_q * self.coef_f_q
        return improved, l_value


CpoKlentFollowerWrapper = KlentCpoFollowerSelfplayWrapper


class PpoCpoFollowerSelfplayWrapper(nn.Module):
    """ONNX wrapper for Follower `i` in PPO+CPO emitting `(logits_Fi, value_Fi)`."""

    def __init__(self, net: nn.Module, cpo_heads: CpoFollowerHeads, follower_idx: int):
        super().__init__()
        self.net = net
        self.cpo_heads = cpo_heads
        self.follower_idx = int(follower_idx)

    @property
    def variable_tokens(self) -> bool:
        return bool(getattr(self.net, "variable_tokens", False))

    @property
    def token_dim(self) -> int:
        return int(getattr(self.net, "token_dim", 0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cpo_heads.forward_single_follower_ppo(self.net, x, self.follower_idx)


class FusedKlentCpoSelfplayWrapper(nn.Module):
    """Single-trunk multi-head ONNX wrapper for Leader + K Followers in KLENT+CPO.

    Evaluates the shared trunk (`net`) once and projects Leader + all K Followers,
    returning `(all_improved_logits[B, (1 + K) * A], leader_value[B, P])`.

    Pre-divided linear combination weights (`beta / denom_l`, `1 / denom_l`,
    `beta / denom_f_i`, `gamma / denom_f_i`, `1 / denom_f_i`) are stored as
    registered 1D float32 buffers rather than Python float constants or cross-buffer
    expressions so `FastOnnxExporter` verifies 100% of initializers bit-exact and
    updates `alpha` / `beta` / `kl_to_leader` (`gamma`) dynamically in `raw_data`
    with zero TorchScript re-tracing.
    """

    def __init__(
        self,
        net: nn.Module,
        q_head: nn.Module,
        cpo_heads: CpoFollowerHeads,
        alpha: float,
        beta: float,
        kl_to_leader: float,
        follower_scales: list[float] | tuple[float, ...],
    ):
        super().__init__()
        if len(follower_scales) != cpo_heads.num_followers:
            raise ValueError(
                f"follower_scales length {len(follower_scales)} != num_followers {cpo_heads.num_followers}"
            )
        self.net = net
        self.q_head = q_head
        self.cpo_heads = cpo_heads
        self._beta = float(beta)
        self._follower_scales = tuple(float(s) for s in follower_scales)
        k = cpo_heads.num_followers
        dev = next(net.parameters()).device
        self.register_buffer("coef_l_logits", torch.empty(1, dtype=torch.float32, device=dev))
        self.register_buffer("coef_l_q", torch.empty(1, dtype=torch.float32, device=dev))
        self.register_buffer("coef_f_logits", torch.empty(k, dtype=torch.float32, device=dev))
        self.register_buffer("coef_f_leader", torch.empty(k, dtype=torch.float32, device=dev))
        self.register_buffer("coef_f_q", torch.empty(k, dtype=torch.float32, device=dev))
        self.update_coefficients(alpha, beta, kl_to_leader, follower_scales)

    def set_hyperparams(self, alpha: float, kl_to_leader: float) -> None:
        self.update_coefficients(alpha, self._beta, kl_to_leader, self._follower_scales)

    def update_coefficients(
        self,
        alpha: float,
        beta: float,
        kl_to_leader: float,
        follower_scales: list[float] | tuple[float, ...],
    ) -> None:
        self._beta = float(beta)
        self._follower_scales = tuple(float(s) for s in follower_scales)
        a = float(alpha)
        b = float(beta)
        g = float(kl_to_leader)
        denom_l = a + b + 1e-12
        denoms_f = [a * float(s) + b + g + 1e-12 for s in follower_scales]
        with torch.no_grad():
            self.coef_l_logits.fill_(b / denom_l)
            self.coef_l_q.fill_(1.0 / denom_l)
            self.coef_f_logits.copy_(
                torch.tensor([b / d for d in denoms_f], dtype=torch.float32, device=self.coef_f_logits.device)
            )
            self.coef_f_leader.copy_(
                torch.tensor([g / d for d in denoms_f], dtype=torch.float32, device=self.coef_f_leader.device)
            )
            self.coef_f_q.copy_(
                torch.tensor([1.0 / d for d in denoms_f], dtype=torch.float32, device=self.coef_f_q.device)
            )

    @property
    def num_heads(self) -> int:
        return 1 + self.cpo_heads.num_followers

    @property
    def variable_tokens(self) -> bool:
        return bool(getattr(self.net, "variable_tokens", False))

    @property
    def token_dim(self) -> int:
        return int(getattr(self.net, "token_dim", 0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.cpo_heads.with_q_heads, "CpoFollowerHeads was built without Q heads"
        k = self.cpo_heads.num_followers
        # Project per follower directly against `h_i` / `emb_i` rather than folding
        # `w * (1 + film_scale)` across two parameters, so TorchScript ONNX export
        # preserves 1-to-1 state_dict initializers for `FastOnnxExporter`.
        if self.cpo_heads.is_token_transformer:
            h, g, n, anchor = self.net.forward_tokens(x)
            l_logits = self.net.project_action_head(
                h, g, n, anchor, self.net.pointer_head, self.net.global_policy
            )
            l_q = torch.tanh(self.net.project_action_head(
                h, g, n, anchor, self.q_head.pointer_head, self.q_head.global_head
            ))
            l_value = self.net.value_head(g)
            f_logits_list: list[torch.Tensor] = []
            f_q_list: list[torch.Tensor] = []
            for idx in range(k):
                h_i, g_i = self.cpo_heads._modulate_tokens(h, g, idx)
                f_logits_list.append(self.net.project_action_head(
                    h_i, g_i, n, anchor,
                    self.cpo_heads.policy_pointer_heads[idx],
                    self.cpo_heads.policy_global_heads[idx],
                ))
                f_q_list.append(torch.tanh(self.net.project_action_head(
                    h_i, g_i, n, anchor,
                    self.cpo_heads.q_pointer_heads[idx],
                    self.cpo_heads.q_global_heads[idx],
                )))
            f_logits = torch.stack(f_logits_list, dim=1)
            f_q = torch.stack(f_q_list, dim=1)
        else:
            l_logits, l_value, emb = self.net.forward_with_embedding(x)
            l_q = torch.tanh(self.q_head.head(emb))
            f_logits_list = []
            f_q_list = []
            for idx in range(k):
                emb_i = self.cpo_heads._modulate_emb(emb, idx)
                f_logits_list.append(self.cpo_heads.policy_heads[idx](emb_i))
                f_q_list.append(torch.tanh(self.cpo_heads.q_heads[idx](emb_i)))
            f_logits = torch.stack(f_logits_list, dim=1)
            f_q = torch.stack(f_q_list, dim=1)

        imp_l = l_logits * self.coef_l_logits + l_q * self.coef_l_q
        imp_f = (
            f_logits * self.coef_f_logits.view(1, k, 1)
            + l_logits.unsqueeze(1) * self.coef_f_leader.view(1, k, 1)
            + f_q * self.coef_f_q.view(1, k, 1)
        )
        return torch.cat((imp_l, imp_f.flatten(1, 2)), dim=-1), l_value


class FusedPpoCpoSelfplayWrapper(nn.Module):
    """Single-trunk multi-head ONNX wrapper for Leader + K Followers in PPO+CPO.

    Emits `(all_logits[B, (1 + K) * A], all_values[B, (1 + K) * P])`.
    """

    def __init__(self, net: nn.Module, cpo_heads: CpoFollowerHeads):
        super().__init__()
        self.net = net
        self.cpo_heads = cpo_heads

    @property
    def num_heads(self) -> int:
        return 1 + self.cpo_heads.num_followers

    @property
    def variable_tokens(self) -> bool:
        return bool(getattr(self.net, "variable_tokens", False))

    @property
    def token_dim(self) -> int:
        return int(getattr(self.net, "token_dim", 0))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert not self.cpo_heads.with_q_heads, "CpoFollowerHeads was built with Q heads (KLENT mode)"
        k = self.cpo_heads.num_followers
        if self.cpo_heads.is_token_transformer:
            h, g, n, anchor = self.net.forward_tokens(x)
            l_logits = self.net.project_action_head(
                h, g, n, anchor, self.net.pointer_head, self.net.global_policy
            )
            l_value = self.net.value_head(g)
            f_logits_list: list[torch.Tensor] = []
            f_val_list: list[torch.Tensor] = []
            for idx in range(k):
                h_i, g_i = self.cpo_heads._modulate_tokens(h, g, idx)
                f_logits_list.append(self.net.project_action_head(
                    h_i, g_i, n, anchor,
                    self.cpo_heads.policy_pointer_heads[idx],
                    self.cpo_heads.policy_global_heads[idx],
                ))
                f_val_list.append(torch.tanh(self.cpo_heads.value_heads[idx](g_i)))
            f_logits = torch.stack(f_logits_list, dim=1)
            f_vals = torch.stack(f_val_list, dim=1)
        else:
            l_logits, l_value, emb = self.net.forward_with_embedding(x)
            f_logits_list = []
            f_val_list = []
            for idx in range(k):
                emb_i = self.cpo_heads._modulate_emb(emb, idx)
                f_logits_list.append(self.cpo_heads.policy_heads[idx](emb_i))
                f_val_list.append(torch.tanh(self.cpo_heads.value_heads[idx](emb_i)))
            f_logits = torch.stack(f_logits_list, dim=1)
            f_vals = torch.stack(f_val_list, dim=1)
        return (
            torch.cat((l_logits, f_logits.flatten(1, 2)), dim=-1),
            torch.cat((l_value, f_vals.flatten(1, 2)), dim=-1),
        )


def compute_ess_and_is_dev(is_ratios: torch.Tensor) -> tuple[float, float]:
    """Compute normalized ESS Rate in (0, 1] (CPO Eq. 5) and Mean |1 - r| (Table 2)."""
    if is_ratios.numel() == 0:
        return 1.0, 0.0
    w = is_ratios.double().clamp_min(0.0)
    s = float(w.sum().item())
    n = w.numel()
    if s <= 1e-12:
        ess_rate = 0.0
    else:
        w_norm = w / s
        ess = 1.0 / max(float((w_norm * w_norm).sum().item()), 1e-18)
        ess_rate = min(1.0, ess / n)
    is_dev = float((w - 1.0).abs().mean().item())
    return ess_rate, is_dev


def compute_discrete_jsd(f_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact differentiable JSD = I(A; Y | S) across K followers `[B, K, A] -> [B]`."""
    m = mask.unsqueeze(1)  # [B, 1, A]
    log_p = F.log_softmax(f_logits.masked_fill(~m, -1e9), dim=-1)
    p = log_p.exp()
    zero = torch.zeros_like(p)
    h_each = -torch.where(m, p * log_p, zero).sum(dim=-1)  # [B, K]
    log_p_bar = torch.logsumexp(log_p, dim=1) - math.log(f_logits.shape[1])
    p_bar = log_p_bar.exp()
    h_bar = -torch.where(mask, p_bar * log_p_bar, torch.zeros_like(p_bar)).sum(dim=-1)  # [B]
    return (h_bar - h_each.mean(dim=1)).clamp_min(0.0)


def cpo_seat_policy_ids(
    num_players: int,
    *,
    cpo_agent_id: int,
    opp_is_leader: bool,
    team_2v2: bool = False,
    rng: random.Random | None = None,
    team_0_is_learner: bool | None = None,
    latest_seat: int | None = None,
) -> list[int | None]:
    """Assign per-seat CPO policy ids (`-1`=Leader, `0..K-1`=Follower, `None`=pool opp).

    For 4-player 2v2 (`team_2v2=True` and `num_players == 4`), teammates `(0, 2)`
    and `(1, 3)` share the same policy so partner play stays coherent and
    `vs_leader` pits Follower team vs Leader team (randomly flipping sides when
    neither `team_0_is_learner` nor `latest_seat` is fixed).
    """
    if team_2v2 and num_players == 4:
        if cpo_agent_id == -1 and not opp_is_leader and team_0_is_learner is None and latest_seat is None:
            return [-1, -1, -1, -1]
        if team_0_is_learner is not None:
            learner_team = 0 if team_0_is_learner else 1
        elif latest_seat is not None:
            learner_team = int(latest_seat) % 2
        else:
            learner_team = (rng if rng is not None else random).randrange(2)
        learner_id = int(cpo_agent_id)
        opp_id: int | None = -1 if opp_is_leader else None
        return [learner_id if (s % 2 == learner_team) else opp_id for s in range(4)]

    if latest_seat is None:
        return [int(cpo_agent_id)] * num_players
    opp_id = -1 if opp_is_leader else None
    return [int(cpo_agent_id) if s == int(latest_seat) else opp_id for s in range(num_players)]


def resolve_cpo_sample_behavior_id(
    ep: dict[str, Any],
    seat: int,
    cpo_aid: int,
    opp_is_leader: bool,
) -> int | None:
    """Resolve behavior agent id (`-1`=Leader, `0..K-1`=Follower, `None`=skip) for `seat`."""
    seat_policies = ep.get("cpo_seat_policy_ids")
    if seat_policies is not None:
        raw = seat_policies[seat]
        return None if raw is None else int(raw)
    latest_seat = ep.get("latest_seat")
    if cpo_aid == -1:
        if latest_seat is not None and seat != latest_seat:
            return None
        return -1
    if latest_seat is None or seat == latest_seat:
        return cpo_aid
    return -1 if opp_is_leader else None
