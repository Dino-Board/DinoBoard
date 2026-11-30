"""On-policy PPO for the selfplay pipeline (`training.algorithm = "ppo"`).

Selfplay runs with the engine's `policy_sampling` switch: every ply samples
its move from the network policy without search and records log pi(a) and
V(s) of the sampling network. Each step trains on that step's episodes only:

- advantages: GAE over each seat's own decision sequence, reward = the seat's
  terminal value at its last decision, gamma = 1;
- policy: clipped surrogate (Schulman et al. 2017) plus an entropy bonus and a
  reverse-KL penalty KL(pi || magnet) whose coefficient decays geometrically
  from `magnet.coef_initial` to `magnet.coef_final` over the PPO steps
  (Ataraxos' damped self-play: strong regularization early, weak late). The
  magnet is the network as it was at the first PPO step ("init", i.e. the
  heuristic-cloned start) or the uniform policy over legal moves;
- value: MSE to the lambda-returns, seat-rotated like the AlphaZero target
  (mover first, other seats share the negated return).

Steps that still play heuristic-guided moves are supervised (the pipeline's
replay path); PPO starts once the guidance ratio is 0, and the guidance
schedule must switch off in one step (steps == hold_steps + 1).

Performance architecture (single-process multi-GPU + length bucketing + AMP):
- When `devices` contains multiple CUDA GPUs, `PpoTrainer` replicates the small
  PV model across all devices inside the same process (no torchrun/mp.spawn
  overhead, seamless with C++ concurrent selfplay), runs microbatches in
  parallel via a persistent thread pool, and synchronizes gradients/weights via
  a single flat-buffer NCCL reduce + broadcast (~0.6 ms for ~1M params).
- For variable-length token encoders (`variable_token_dim > 0`), each randomly
  shuffled logical minibatch is split into length-sorted compact microbatches
  and snake-distributed across GPUs for balanced O(S^2) compute, avoiding
  padding every early-game position to the step's longest endgame sequence
  while preserving exact random-minibatch gradients (advantage normalization
  and gradient weighting stay at the logical minibatch level).
- CUDA bf16 autocast accelerates the transformer trunk while keeping policy
  log-softmax, importance ratios, and losses in fp32 for full numerical
  stability.
"""
from __future__ import annotations

import concurrent.futures
import copy
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .config import parse_algorithm
from .model import padded_token_count
from .on_policy_runtime import (
    DEFAULT_VAR_TOKEN_MICROBATCH_CAP as _VAR_TOKEN_MICROBATCH_CAP,
    MultiGpuReplicas as _MultiGpuReplicas,
    pack_variable_feats as _pack_variable_feats,
    plan_microbatches as _plan_microbatches_shared,
    resolve_amp_mode,
    resolve_devices,
    stack_bool_masks as _stack_bool_masks,
)

_PPO_KEYS = {
    "clip", "epochs", "minibatch_size", "gae_lambda", "value_loss_weight",
    "entropy_coef", "magnet", "policy_temperature", "target_kl",
}
_MAGNET_KEYS = {"policy", "coef_initial", "coef_final"}

# Upper bound on flat token buffer size kept resident on each training GPU per
# step (~1.5 GiB for 400 carcassonne_rtok episodes, ~6.2 GiB for 1600). Larger
# steps automatically fall back to CPU packing.
_GPU_FLAT_STORE_MAX_BYTES = 8 * 1024 ** 3


@dataclass
class _GpuStepStore:
    """Per-GPU resident buffer for one PPO step's samples so epoch loops run
    with zero CPU feature-packing and zero H2D traffic."""
    device: torch.device
    token_dim: int
    # Variable-token path: [total_tokens + 1, token_dim] with last row all-zero sentinel.
    flat_tokens: torch.Tensor | None
    sentinel: int
    tok_starts: torch.Tensor | None
    tok_lens: torch.Tensor | None
    # Fixed-feature path: [N, F]
    feats_fixed: torch.Tensor | None
    mask: torch.Tensor
    action: torch.Tensor
    old_logp: torch.Tensor
    adv: torch.Tensor
    vt: torch.Tensor
    score: torch.Tensor | None
    lc: torch.Tensor

    def gather_feats(self, c_t: torch.Tensor, s_pad: int) -> torch.Tensor:
        if self.flat_tokens is not None:
            assert self.tok_starts is not None and self.tok_lens is not None
            col = torch.arange(s_pad, device=self.device, dtype=torch.long).unsqueeze(0)
            starts = self.tok_starts[c_t].unsqueeze(1)
            lens = self.tok_lens[c_t].unsqueeze(1)
            gather_idx = torch.where(col < lens, starts + col, self.sentinel)
            out = self.flat_tokens[gather_idx].reshape(c_t.shape[0], s_pad * self.token_dim)
            return out if out.dtype == torch.float32 else out.float()
        assert self.feats_fixed is not None
        out = self.feats_fixed[c_t]
        return out if out.dtype == torch.float32 else out.float()


@dataclass(frozen=True)
class PpoConfig:
    clip: float
    epochs: int
    minibatch_size: int
    gae_lambda: float
    value_loss_weight: float
    entropy_coef: float
    magnet_policy: str  # "init" | "uniform"
    magnet_coef_initial: float
    magnet_coef_final: float
    policy_temperature: float
    # Stop the epoch loop early once the mean approximate KL to the behavior
    # policy exceeds this (0 = never).
    target_kl: float


def parse_ppo_config(train_cfg: dict) -> PpoConfig | None:
    """`training.algorithm` = "alphazero" (default), "ppo", or "klent"; "ppo"
    needs a `training.ppo` block with exactly the _PPO_KEYS."""
    algorithm = parse_algorithm(train_cfg)
    if algorithm != "ppo":
        if "ppo" in train_cfg:
            raise ValueError("training.ppo is set but training.algorithm is not 'ppo'")
        return None
    block = train_cfg["ppo"]
    if not isinstance(block, dict) or set(block) != _PPO_KEYS:
        raise ValueError(f"training.ppo must have exactly {sorted(_PPO_KEYS)}, got {block!r}")
    magnet = block["magnet"]
    if not isinstance(magnet, dict) or set(magnet) != _MAGNET_KEYS:
        raise ValueError(f"training.ppo.magnet must have exactly {sorted(_MAGNET_KEYS)}, got {magnet!r}")
    if magnet["policy"] not in ("init", "uniform"):
        raise ValueError(f"training.ppo.magnet.policy must be 'init' or 'uniform', got {magnet['policy']!r}")
    cfg = PpoConfig(
        clip=float(block["clip"]),
        epochs=int(block["epochs"]),
        minibatch_size=int(block["minibatch_size"]),
        gae_lambda=float(block["gae_lambda"]),
        value_loss_weight=float(block["value_loss_weight"]),
        entropy_coef=float(block["entropy_coef"]),
        magnet_policy=str(magnet["policy"]),
        magnet_coef_initial=float(magnet["coef_initial"]),
        magnet_coef_final=float(magnet["coef_final"]),
        policy_temperature=float(block["policy_temperature"]),
        target_kl=float(block["target_kl"]),
    )
    if not 0.0 < cfg.clip < 1.0:
        raise ValueError(f"training.ppo.clip must be in (0, 1), got {cfg.clip}")
    if cfg.epochs < 1 or cfg.minibatch_size < 1:
        raise ValueError("training.ppo.epochs and minibatch_size must be >= 1")
    if not 0.0 <= cfg.gae_lambda <= 1.0:
        raise ValueError(f"training.ppo.gae_lambda must be in [0, 1], got {cfg.gae_lambda}")
    for name in ("value_loss_weight", "entropy_coef", "target_kl"):
        v = getattr(cfg, name)
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"training.ppo.{name} must be a finite value >= 0, got {v}")
    if not (cfg.magnet_coef_initial >= cfg.magnet_coef_final >= 0.0):
        raise ValueError(
            "training.ppo.magnet needs coef_initial >= coef_final >= 0, got "
            f"{cfg.magnet_coef_initial}, {cfg.magnet_coef_final}")
    if not (math.isfinite(cfg.policy_temperature) and cfg.policy_temperature > 0.0):
        raise ValueError(f"training.ppo.policy_temperature must be > 0, got {cfg.policy_temperature}")
    return cfg


def gae_targets(values: list[float], final_reward: float, lam: float) -> tuple[list[float], list[float]]:
    """GAE with gamma = 1 over one seat's decisions: rewards are 0 except
    `final_reward` after the last decision, the value after it is 0.
    Returns (advantages, lambda-returns = advantages + values)."""
    n = len(values)
    adv = [0.0] * n
    running = 0.0
    for t in range(n - 1, -1, -1):
        next_v = values[t + 1] if t + 1 < n else 0.0
        reward = final_reward if t == n - 1 else 0.0
        delta = reward + next_v - values[t]
        running = delta + lam * running
        adv[t] = running
    return adv, [a + v for a, v in zip(adv, values)]


def magnet_coef(cfg: PpoConfig, step: int, start_step: int, total_steps: int) -> float:
    """Geometric decay from coef_initial (first PPO step) to coef_final (last step)."""
    if cfg.magnet_coef_initial == 0.0:
        return 0.0
    span = max(1, total_steps - start_step)
    progress = min(1.0, max(0.0, (step - start_step) / span))
    if cfg.magnet_coef_final == 0.0:
        return cfg.magnet_coef_initial * (1.0 - progress)
    return cfg.magnet_coef_initial * (cfg.magnet_coef_final / cfg.magnet_coef_initial) ** progress



class PpoTrainer:
    """Holds the magnet and runs one PPO update per pipeline step."""

    def __init__(self, cfg: PpoConfig, *, num_players: int, action_space: int, device,
                 # Feature rows -> one float32 CPU tensor [N, F] (minibatches move to `device`).
                 features_to_tensor: Callable[[list], torch.Tensor],
                 score_head: torch.nn.Module | None, score_loss_weight: float,
                 score_targets: Callable[[dict, int], list[float]] | None,
                 devices: Sequence[torch.device] | None = None,
                 variable_token_dim: int = 0,
                 use_amp: bool | None = None,
                 amp_mode: str = "auto",
                 microbatch_cap: int = _VAR_TOKEN_MICROBATCH_CAP,
                 use_gpu_store: bool = False):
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
            raise ValueError(f"PPO microbatch_cap must be >= 1, got {self.microbatch_cap}")
        self.use_gpu_store = bool(use_gpu_store)
        self.use_amp = resolve_amp_mode(self.device, amp_mode=amp_mode, use_amp=use_amp, label="PPO")
        self.magnet_net: torch.nn.Module | None = None
        self.start_step: int | None = None
        self._mgpu: _MultiGpuReplicas | None = None
        self._mgpu_net_id: int | None = None
        self._prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)

    def close(self) -> None:
        if self._mgpu is not None:
            self._mgpu.close()
            self._mgpu = None
            self._mgpu_net_id = None
        self._prefetch_pool.shutdown(wait=False)

    def state_dict(self) -> dict[str, Any]:
        return {
            "start_step": self.start_step,
            "magnet_state_dict": self.magnet_net.state_dict() if self.magnet_net is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any], net: torch.nn.Module) -> None:
        self.start_step = state["start_step"]
        if state["magnet_state_dict"] is not None:
            self.magnet_net = copy.deepcopy(net).requires_grad_(False)
            self.magnet_net.load_state_dict(state["magnet_state_dict"])

    def _begin(self, net: torch.nn.Module, step: int) -> None:
        self.start_step = step
        if self.cfg.magnet_policy == "init":
            self.magnet_net = copy.deepcopy(net).requires_grad_(False)

    def build_rows(self, episodes: list[dict[str, Any]]) -> list[tuple]:
        """(features, legal_mask, action_id, behavior_logp, advantage, value_target, score_target)
        for every kept decision; pool episodes keep only the latest seat."""
        rows = []
        for ep in episodes:
            latest_seat = ep["latest_seat"]
            by_seat: dict[int, list[dict]] = defaultdict(list)
            for s in ep["samples"]:
                # Opening-exploration plies only move the game to a new start;
                # each seat's trajectory begins at its first policy-sampled ply.
                if s["opening_exploration"] or s.get("midgame_start"):
                    continue
                if not s["policy_sampled"]:
                    raise ValueError(
                        "PPO step got a sample that was not sampled from the policy "
                        "(heuristic-guided or searched); PPO steps need guidance ratio 0")
                if latest_seat is not None and s["player"] != latest_seat:
                    continue
                by_seat[s["player"]].append(s)
            z = ep["terminal_z_values"]
            if len(z) != self.num_players:
                raise ValueError(f"episode terminal_z_values has {len(z)} entries, expected {self.num_players}")
            score = None
            for seat, seq in by_seat.items():
                values = [float(s["behavior_value"]) for s in seq]
                adv, ret = gae_targets(values, float(z[seat]), self.cfg.gae_lambda)
                if self.score_targets is not None:
                    score = self.score_targets(ep, seat)
                for s, a, g in zip(seq, adv, ret):
                    other = -g / max(1, self.num_players - 1)
                    value_target = [g] + [other] * (self.num_players - 1)
                    rows.append((s["features"], s["legal_mask"], int(s["action_id"]),
                                 float(s["behavior_logp"]), a, value_target, score))
        return rows

    def _ensure_mgpu(self, net: torch.nn.Module) -> _MultiGpuReplicas | None:
        if len(self.devices) <= 1 or self.device.type != "cuda":
            return None
        if self._mgpu is None or self._mgpu_net_id != id(net):
            if self._mgpu is not None:
                self._mgpu.close()
            self._mgpu = _MultiGpuReplicas(self.devices, net, [self.score_head])
            self._mgpu_net_id = id(net)
        return self._mgpu

    def _plan_microbatches(
        self,
        mb_idx_np: np.ndarray,
        lengths: np.ndarray | None,
        num_devices: int,
    ) -> list[list[np.ndarray]]:
        return _plan_microbatches_shared(
            mb_idx_np,
            lengths,
            num_devices,
            self.microbatch_cap,
            self.variable_token_dim,
        )

    def _prepare_logical_minibatch(
        self,
        mb_idx_np: np.ndarray,
        raw_feats: list | None,
        feats_fixed: torch.Tensor | None,
        lengths: np.ndarray | None,
        mask_all: torch.Tensor,
        action_all: torch.Tensor,
        old_logp_all: torch.Tensor,
        adv_all: torch.Tensor,
        vt_all: torch.Tensor,
        score_all: torch.Tensor | None,
        legal_count_all: torch.Tensor,
        num_devices: int,
    ) -> tuple[int, list[list[tuple]]]:
        """Prepare CPU tensors for all microbatches of one logical minibatch.
        Advantage normalization is computed over the full logical minibatch so
        microbatching and multi-GPU splitting remain mathematically exact."""
        m = len(mb_idx_np)
        mb_idx_t = torch.from_numpy(mb_idx_np)
        adv_mb = adv_all[mb_idx_t]
        adv_mean = adv_mb.mean()
        adv_std = adv_mb.std(unbiased=False) + 1e-8

        per_gpu_indices = self._plan_microbatches(mb_idx_np, lengths, num_devices)
        per_gpu_batches: list[list[tuple]] = [[] for _ in range(num_devices)]
        for dev_i, idx_list in enumerate(per_gpu_indices):
            for c_idx in idx_list:
                c_t = torch.from_numpy(c_idx)
                if raw_feats is not None:
                    feats_cpu = _pack_variable_feats(raw_feats, c_idx, self.variable_token_dim)
                else:
                    assert feats_fixed is not None
                    feats_cpu = feats_fixed[c_t]
                mask_cpu = mask_all[c_t]
                action_cpu = action_all[c_t]
                old_logp_cpu = old_logp_all[c_t]
                adv_cpu = (adv_all[c_t] - adv_mean) / adv_std
                vt_cpu = vt_all[c_t]
                score_cpu = score_all[c_t] if score_all is not None else None
                lc_cpu = legal_count_all[c_t]
                per_gpu_batches[dev_i].append((
                    len(c_idx), feats_cpu, mask_cpu, action_cpu, old_logp_cpu,
                    adv_cpu, vt_cpu, score_cpu, lc_cpu,
                ))
        return m, per_gpu_batches

    def _run_gpu_microbatches(
        self,
        dev: torch.device,
        net: torch.nn.Module,
        score_head: torch.nn.Module | None,
        magnet_net: torch.nn.Module | None,
        microbatches: list[tuple],
        logical_m: int,
        coef_m: float,
        inv_t: float,
    ) -> dict[str, float]:
        """Run forward + weighted backward for all microbatches assigned to `dev`."""
        cfg = self.cfg
        non_blocking = dev.type == "cuda"
        use_amp = self.use_amp and dev.type == "cuda"
        run_init_magnet = cfg.magnet_policy == "init" and coef_m > 0.0 and magnet_net is not None

        if dev.type == "cuda":
            torch.cuda.set_device(dev)

        net.zero_grad(set_to_none=True)
        if score_head is not None:
            score_head.zero_grad(set_to_none=True)

        zero_acc = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "magnet_kl": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
            "score_loss": 0.0,
        }
        if not microbatches:
            return zero_acc

        # Accumulate metrics on-device to avoid per-microbatch `.item()` sync stalls.
        acc_t = torch.zeros(7, device=dev, dtype=torch.float64)

        for (m_size, feats_cpu, mask_cpu, action_cpu, old_logp_cpu,
             adv_cpu, vt_cpu, score_cpu, lc_cpu) in microbatches:
            feats = feats_cpu.to(dev, non_blocking=non_blocking)
            if feats.dtype != torch.float32:
                feats = feats.float()
            mask = mask_cpu.to(dev, non_blocking=non_blocking)
            action = action_cpu.to(dev, non_blocking=non_blocking)
            old_logp = old_logp_cpu.to(dev, non_blocking=non_blocking)
            adv = adv_cpu.to(dev, non_blocking=non_blocking)
            vt = vt_cpu.to(dev, non_blocking=non_blocking)
            lc = lc_cpu.to(dev, non_blocking=non_blocking)
            score_t = score_cpu.to(dev, non_blocking=non_blocking) if score_cpu is not None else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if score_head is not None:
                    logits_raw, value_raw, embedding = net.forward_with_embedding(feats)
                    score_pred_raw = score_head(embedding)
                else:
                    logits_raw, value_raw = net(feats)
                    score_pred_raw = None

            # Keep policy log-softmax, ratios, KL and losses in fp32 for exactness.
            logits = (logits_raw.float() * inv_t).masked_fill(~mask, -1e9)
            value_pred = value_raw.float()
            logp_all = torch.log_softmax(logits, dim=-1)
            probs = logp_all.exp()
            logp = logp_all.gather(1, action.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - old_logp)
            surr = torch.min(ratio * adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv)
            policy_loss = -surr.mean()
            plogp = torch.where(mask, probs * logp_all, torch.zeros_like(probs))
            entropy = -plogp.sum(dim=-1).mean()

            if run_init_magnet:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    m_logits_raw, _ = magnet_net(feats)
                m_logp = torch.log_softmax((m_logits_raw.float() * inv_t).masked_fill(~mask, -1e9), dim=-1)
                kl_terms = torch.where(mask, probs * (logp_all - m_logp), torch.zeros_like(probs))
                magnet_kl = kl_terms.sum(dim=-1).mean()
            elif cfg.magnet_policy == "uniform":
                magnet_kl = (plogp.sum(dim=-1) + torch.log(lc)).mean()
            else:
                # magnet_policy == "init" with coef_m == 0.0: skip redundant magnet forward.
                magnet_kl = logits.new_zeros(())

            value_loss = torch.nn.functional.mse_loss(value_pred, vt)
            loss = (policy_loss + cfg.value_loss_weight * value_loss
                    - cfg.entropy_coef * entropy + coef_m * magnet_kl)
            if score_head is not None:
                assert score_pred_raw is not None and score_t is not None
                score_loss = torch.nn.functional.mse_loss(score_pred_raw.float(), score_t)
                loss = loss + self.score_loss_weight * score_loss
            else:
                score_loss = logits.new_zeros(())

            weight = m_size / logical_m
            (loss * weight).backward()

            with torch.no_grad():
                approx_kl = (old_logp - logp).mean()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                acc_t[0] += policy_loss.detach().double() * m_size
                acc_t[1] += value_loss.detach().double() * m_size
                acc_t[2] += entropy.detach().double() * m_size
                acc_t[3] += magnet_kl.detach().double() * m_size
                acc_t[4] += approx_kl.double() * m_size
                acc_t[5] += clip_frac.double() * m_size
                acc_t[6] += score_loss.detach().double() * m_size

        vals = acc_t.cpu().tolist()
        return {
            "policy_loss": vals[0],
            "value_loss": vals[1],
            "entropy": vals[2],
            "magnet_kl": vals[3],
            "approx_kl": vals[4],
            "clip_frac": vals[5],
            "score_loss": vals[6],
        }

    def _build_gpu_stores(
        self,
        devices: list[torch.device],
        raw_feats: list | None,
        feats_fixed: torch.Tensor | None,
        lengths: np.ndarray | None,
        mask_all: torch.Tensor,
        action_all: torch.Tensor,
        old_logp_all: torch.Tensor,
        adv_all: torch.Tensor,
        vt_all: torch.Tensor,
        score_all: torch.Tensor | None,
        legal_count_all: torch.Tensor,
    ) -> list[_GpuStepStore] | None:
        """Upload one step's compact features & targets once onto each training
        GPU so multi-epoch training does zero CPU padding/packing."""
        if not self.use_gpu_store or self.device.type != "cuda":
            return None
        td = self.variable_token_dim
        if raw_feats is not None:
            assert lengths is not None and td > 0
            first = raw_feats[0]
            dtype = np.float16 if (isinstance(first, np.ndarray) and first.dtype == np.float16) else np.float32
            total_elems = int(lengths.sum())
            est_bytes = (total_elems + td) * np.dtype(dtype).itemsize + mask_all.numel()
            if est_bytes > _GPU_FLAT_STORE_MAX_BYTES:
                return None
            total_tokens = total_elems // td
            flat_np = np.empty((total_tokens + 1, td), dtype=dtype)
            # Single C-level concatenation into the first `total_tokens` rows; last row = 0 sentinel.
            np.concatenate(raw_feats, out=flat_np[:total_tokens].reshape(-1), casting="unsafe")
            flat_np[total_tokens].fill(0)
            flat_cpu = torch.from_numpy(flat_np)
            tok_lens_np = (lengths // td).astype(np.int64, copy=False)
            tok_starts_np = np.empty_like(tok_lens_np)
            tok_starts_np[0] = 0
            if len(tok_lens_np) > 1:
                np.cumsum(tok_lens_np[:-1], out=tok_starts_np[1:])
            tok_starts_cpu = torch.from_numpy(tok_starts_np)
            tok_lens_cpu = torch.from_numpy(tok_lens_np)
            sentinel = total_tokens
            fixed_cpu = None
        else:
            assert feats_fixed is not None
            if feats_fixed.nbytes + mask_all.numel() > _GPU_FLAT_STORE_MAX_BYTES:
                return None
            flat_cpu = None
            tok_starts_cpu = None
            tok_lens_cpu = None
            sentinel = 0
            fixed_cpu = feats_fixed

        def _upload(dev: torch.device) -> _GpuStepStore:
            with torch.cuda.device(dev):
                return _GpuStepStore(
                    device=dev,
                    token_dim=td,
                    flat_tokens=flat_cpu.to(dev, non_blocking=True) if flat_cpu is not None else None,
                    sentinel=sentinel,
                    tok_starts=tok_starts_cpu.to(dev, non_blocking=True) if tok_starts_cpu is not None else None,
                    tok_lens=tok_lens_cpu.to(dev, non_blocking=True) if tok_lens_cpu is not None else None,
                    feats_fixed=fixed_cpu.to(dev, non_blocking=True) if fixed_cpu is not None else None,
                    mask=mask_all.to(dev, non_blocking=True),
                    action=action_all.to(dev, non_blocking=True),
                    old_logp=old_logp_all.to(dev, non_blocking=True),
                    adv=adv_all.to(dev, non_blocking=True),
                    vt=vt_all.to(dev, non_blocking=True),
                    score=score_all.to(dev, non_blocking=True) if score_all is not None else None,
                    lc=legal_count_all.to(dev, non_blocking=True),
                )

        if len(devices) == 1:
            return [_upload(devices[0])]
        assert self._mgpu is not None
        futs = [self._mgpu.pool.submit(_upload, d) for d in devices]
        stores = [f.result() for f in futs]
        for d in devices:
            torch.cuda.synchronize(d)
        return stores

    def _run_gpu_microbatches_resident(
        self,
        dev: torch.device,
        net: torch.nn.Module,
        score_head: torch.nn.Module | None,
        magnet_net: torch.nn.Module | None,
        store: _GpuStepStore,
        chunks: list[tuple[np.ndarray, int]],
        adv_mean: float,
        adv_std: float,
        logical_m: int,
        coef_m: float,
        inv_t: float,
    ) -> dict[str, float]:
        """Run forward + weighted backward using GPU-resident flat token gather
        (zero CPU packing, zero H2D feature transfer)."""
        cfg = self.cfg
        use_amp = self.use_amp and dev.type == "cuda"
        run_init_magnet = cfg.magnet_policy == "init" and coef_m > 0.0 and magnet_net is not None

        torch.cuda.set_device(dev)
        net.zero_grad(set_to_none=True)
        if score_head is not None:
            score_head.zero_grad(set_to_none=True)

        zero_acc = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "magnet_kl": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
            "score_loss": 0.0,
        }
        if not chunks:
            return zero_acc

        acc_t = torch.zeros(7, device=dev, dtype=torch.float64)
        for c_idx_np, s_pad in chunks:
            m_size = len(c_idx_np)
            c_t = torch.from_numpy(c_idx_np).to(dev, dtype=torch.long, non_blocking=True)
            feats = store.gather_feats(c_t, s_pad)
            mask = store.mask[c_t]
            action = store.action[c_t]
            old_logp = store.old_logp[c_t]
            adv = (store.adv[c_t] - adv_mean) / adv_std
            vt = store.vt[c_t]
            lc = store.lc[c_t]
            score_t = store.score[c_t] if store.score is not None else None

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if score_head is not None:
                    logits_raw, value_raw, embedding = net.forward_with_embedding(feats)
                    score_pred_raw = score_head(embedding)
                else:
                    logits_raw, value_raw = net(feats)
                    score_pred_raw = None

            logits = (logits_raw.float() * inv_t).masked_fill(~mask, -1e9)
            value_pred = value_raw.float()
            logp_all = torch.log_softmax(logits, dim=-1)
            probs = logp_all.exp()
            logp = logp_all.gather(1, action.unsqueeze(1)).squeeze(1)
            ratio = torch.exp(logp - old_logp)
            surr = torch.min(ratio * adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv)
            policy_loss = -surr.mean()
            plogp = torch.where(mask, probs * logp_all, torch.zeros_like(probs))
            entropy = -plogp.sum(dim=-1).mean()

            if run_init_magnet:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    m_logits_raw, _ = magnet_net(feats)
                m_logp = torch.log_softmax((m_logits_raw.float() * inv_t).masked_fill(~mask, -1e9), dim=-1)
                kl_terms = torch.where(mask, probs * (logp_all - m_logp), torch.zeros_like(probs))
                magnet_kl = kl_terms.sum(dim=-1).mean()
            elif cfg.magnet_policy == "uniform":
                magnet_kl = (plogp.sum(dim=-1) + torch.log(lc)).mean()
            else:
                magnet_kl = logits.new_zeros(())

            value_loss = torch.nn.functional.mse_loss(value_pred, vt)
            loss = (policy_loss + cfg.value_loss_weight * value_loss
                    - cfg.entropy_coef * entropy + coef_m * magnet_kl)
            if score_head is not None:
                assert score_pred_raw is not None and score_t is not None
                score_loss = torch.nn.functional.mse_loss(score_pred_raw.float(), score_t)
                loss = loss + self.score_loss_weight * score_loss
            else:
                score_loss = logits.new_zeros(())

            weight = m_size / logical_m
            (loss * weight).backward()

            with torch.no_grad():
                approx_kl = (old_logp - logp).mean()
                clip_frac = ((ratio - 1.0).abs() > cfg.clip).float().mean()
                acc_t[0] += policy_loss.detach().double() * m_size
                acc_t[1] += value_loss.detach().double() * m_size
                acc_t[2] += entropy.detach().double() * m_size
                acc_t[3] += magnet_kl.detach().double() * m_size
                acc_t[4] += approx_kl.double() * m_size
                acc_t[5] += clip_frac.double() * m_size
                acc_t[6] += score_loss.detach().double() * m_size

        vals = acc_t.cpu().tolist()
        return {
            "policy_loss": vals[0],
            "value_loss": vals[1],
            "entropy": vals[2],
            "magnet_kl": vals[3],
            "approx_kl": vals[4],
            "clip_frac": vals[5],
            "score_loss": vals[6],
        }

    def update(self, net: torch.nn.Module, optimizer: torch.optim.Optimizer,
               episodes: list[dict[str, Any]], step: int, total_steps: int,
               grad_clip_norm: float) -> dict[str, float]:
        if self.start_step is None:
            self._begin(net, step)
        cfg = self.cfg
        coef_m = magnet_coef(cfg, step, self.start_step, total_steps)
        rows = self.build_rows(episodes)
        if not rows:
            raise ValueError(f"PPO step {step}: no decisions to train on")
        n = len(rows)

        if self.variable_token_dim > 0:
            raw_feats: list | None = [r[0] for r in rows]
            lengths: np.ndarray | None = np.fromiter(
                (len(f) for f in raw_feats), dtype=np.int32, count=n)
            feats_fixed: torch.Tensor | None = None
        else:
            raw_feats = None
            lengths = None
            feats_fixed = self.features_to_tensor([r[0] for r in rows])

        mask_all = _stack_bool_masks([r[1] for r in rows])
        action_all = torch.as_tensor([r[2] for r in rows], dtype=torch.long)
        old_logp_all = torch.as_tensor([r[3] for r in rows], dtype=torch.float32)
        adv_all = torch.as_tensor([r[4] for r in rows], dtype=torch.float32)
        vt_all = torch.as_tensor([r[5] for r in rows], dtype=torch.float32)
        score_all = (torch.as_tensor([r[6] for r in rows], dtype=torch.float32)
                     if self.score_head is not None else None)
        legal_count_all = mask_all.sum(dim=-1).clamp_min(1).float()

        mgpu = self._ensure_mgpu(net)
        num_devices = len(self.devices) if mgpu is not None else 1
        active_devs = mgpu.devices if mgpu is not None else [self.device]

        if mgpu is not None:
            mgpu.sync_all_from_master()
            mgpu.set_train()
            if cfg.magnet_policy == "init" and coef_m > 0.0 and self.magnet_net is not None:
                mgpu.ensure_magnets(self.magnet_net)
            master_params = mgpu.param_lists[0]
        else:
            net.train()
            if self.score_head is not None:
                self.score_head.train()
            master_params = list(net.parameters()) + (
                list(self.score_head.parameters()) if self.score_head is not None else []
            )

        gpu_stores = self._build_gpu_stores(
            active_devs, raw_feats, feats_fixed, lengths,
            mask_all, action_all, old_logp_all, adv_all, vt_all,
            score_all, legal_count_all,
        )

        totals: dict[str, float] = defaultdict(float)
        batches = 0
        stopped_early = False
        inv_t = 1.0 / cfg.policy_temperature
        td = self.variable_token_dim

        for _epoch in range(cfg.epochs):
            perm_np = torch.randperm(n).numpy()
            mb_slices = [
                perm_np[b0:b0 + cfg.minibatch_size]
                for b0 in range(0, n, cfg.minibatch_size)
            ]
            epoch_kl = 0.0
            epoch_batches = 0

            if gpu_stores is not None:
                # Zero-CPU-packing GPU-resident path.
                for idx_np in mb_slices:
                    logical_m = len(idx_np)
                    adv_mb = adv_all[torch.from_numpy(idx_np)]
                    adv_mean = float(adv_mb.mean().item())
                    adv_std = float(adv_mb.std(unbiased=False).item()) + 1e-8
                    per_gpu_idx = self._plan_microbatches(idx_np, lengths, num_devices)
                    per_gpu_chunks: list[list[tuple[np.ndarray, int]]] = [
                        [
                            (c, padded_token_count(int(lengths[c[-1]]) // td) if lengths is not None else 0)
                            for c in idx_list
                        ]
                        for idx_list in per_gpu_idx
                    ]

                    if mgpu is not None:
                        active_gpus = sum(1 for chs in per_gpu_chunks if chs)
                        futs = [
                            mgpu.pool.submit(
                                self._run_gpu_microbatches_resident,
                                mgpu.devices[i], mgpu.nets[i], mgpu.scores[i],
                                mgpu.magnets[i], gpu_stores[i], per_gpu_chunks[i],
                                adv_mean, adv_std, logical_m, coef_m, inv_t,
                            )
                            for i in range(active_gpus)
                        ]
                        gpu_accs = [f.result() for f in futs]
                        mgpu.reduce_grads_to_master(active_gpus)
                        with torch.cuda.device(self.device):
                            if grad_clip_norm > 0:
                                torch.nn.utils.clip_grad_norm_(master_params, grad_clip_norm)
                            optimizer.step()
                        mgpu.broadcast_params_from_master()
                        mb_metrics = {k: sum(a[k] for a in gpu_accs) / logical_m for k in gpu_accs[0]}
                    else:
                        acc = self._run_gpu_microbatches_resident(
                            self.device, net, self.score_head, self.magnet_net,
                            gpu_stores[0], per_gpu_chunks[0],
                            adv_mean, adv_std, logical_m, coef_m, inv_t,
                        )
                        if grad_clip_norm > 0:
                            torch.nn.utils.clip_grad_norm_(master_params, grad_clip_norm)
                        optimizer.step()
                        mb_metrics = {k: v / logical_m for k, v in acc.items()}

                    totals["policy_loss"] += mb_metrics["policy_loss"]
                    totals["value_loss"] += mb_metrics["value_loss"]
                    totals["entropy"] += mb_metrics["entropy"]
                    totals["magnet_kl"] += mb_metrics["magnet_kl"]
                    totals["approx_kl"] += mb_metrics["approx_kl"]
                    totals["clip_frac"] += mb_metrics["clip_frac"]
                    if self.score_head is not None:
                        totals["score_loss"] += mb_metrics["score_loss"]
                    batches += 1
                    epoch_kl += mb_metrics["approx_kl"]
                    epoch_batches += 1
            else:
                def _prep(idx_np: np.ndarray):
                    return self._prepare_logical_minibatch(
                        idx_np, raw_feats, feats_fixed, lengths,
                        mask_all, action_all, old_logp_all, adv_all, vt_all,
                        score_all, legal_count_all, num_devices,
                    )

                next_fut = self._prefetch_pool.submit(_prep, mb_slices[0]) if mb_slices else None
                for bi in range(len(mb_slices)):
                    assert next_fut is not None
                    logical_m, per_gpu_batches = next_fut.result()
                    if bi + 1 < len(mb_slices):
                        next_fut = self._prefetch_pool.submit(_prep, mb_slices[bi + 1])
                    else:
                        next_fut = None

                    if mgpu is not None:
                        active_gpus = sum(1 for bs in per_gpu_batches if bs)
                        futs = [
                            mgpu.pool.submit(
                                self._run_gpu_microbatches,
                                mgpu.devices[i], mgpu.nets[i], mgpu.scores[i],
                                mgpu.magnets[i], per_gpu_batches[i],
                                logical_m, coef_m, inv_t,
                            )
                            for i in range(active_gpus)
                        ]
                        gpu_accs = [f.result() for f in futs]
                        mgpu.reduce_grads_to_master(active_gpus)
                        with torch.cuda.device(self.device):
                            if grad_clip_norm > 0:
                                torch.nn.utils.clip_grad_norm_(master_params, grad_clip_norm)
                            optimizer.step()
                        mgpu.broadcast_params_from_master()

                        mb_metrics = {k: sum(a[k] for a in gpu_accs) / logical_m for k in gpu_accs[0]}
                    else:
                        acc = self._run_gpu_microbatches(
                            self.device, net, self.score_head, self.magnet_net,
                            per_gpu_batches[0], logical_m, coef_m, inv_t,
                        )
                        if grad_clip_norm > 0:
                            torch.nn.utils.clip_grad_norm_(master_params, grad_clip_norm)
                        optimizer.step()
                        mb_metrics = {k: v / logical_m for k, v in acc.items()}

                    totals["policy_loss"] += mb_metrics["policy_loss"]
                    totals["value_loss"] += mb_metrics["value_loss"]
                    totals["entropy"] += mb_metrics["entropy"]
                    totals["magnet_kl"] += mb_metrics["magnet_kl"]
                    totals["approx_kl"] += mb_metrics["approx_kl"]
                    totals["clip_frac"] += mb_metrics["clip_frac"]
                    if self.score_head is not None:
                        totals["score_loss"] += mb_metrics["score_loss"]
                    batches += 1
                    epoch_kl += mb_metrics["approx_kl"]
                    epoch_batches += 1

            if cfg.target_kl > 0.0 and epoch_kl / max(1, epoch_batches) > cfg.target_kl:
                stopped_early = True
                break

        with torch.no_grad():
            returns = vt_all[:, 0]
            old_values = returns - adv_all
            var_r = returns.var(unbiased=False).item()
            explained = 1.0 - (returns - old_values).var(unbiased=False).item() / var_r if var_r > 0 else 0.0
        out = {k: v / max(1, batches) for k, v in totals.items()}
        out.update({
            "samples": float(n),
            "magnet_coef": coef_m,
            "explained_var": explained,
            "minibatches": float(batches),
            "stopped_early": float(stopped_early),
        })
        return out
