"""On-policy PPO for the selfplay pipeline (`training.algorithm = "ppo"`).

Selfplay runs with the engine's `policy_sampling` switch: every ply samples
its move from the network policy without search and records log pi(a) and
V(s) of the sampling network. Each step trains on that step's episodes only:

- advantages: pure Monte Carlo (z - V(s_t)) over each seat's decisions,
  reward = the seat's terminal outcome z (no GAE/lambda bootstrapping);
- policy: clipped surrogate (Schulman et al. 2017) plus an entropy bonus and a
  reverse-KL penalty KL(pi || magnet) whose coefficient decays geometrically
  from `magnet.coef_initial` to `magnet.coef_final` over the PPO steps
  (Ataraxos' damped self-play: strong regularization early, weak late). The
  magnet is the network as it was at the first PPO step ("init", i.e. the
  heuristic-cloned start) or the uniform policy over legal moves;
- value: MSE to the pure terminal outcome z, seat-rotated like the AlphaZero target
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
from .cpo import (
    CpoConfig,
    CpoFollowerHeads,
    compute_discrete_jsd,
    compute_ess_and_is_dev,
    parse_cpo_config,
    resolve_cpo_sample_behavior_id,
)
from .game_ids import is_team_2v2_game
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
from .selfplay_eval import rotate_z_values

_PPO_KEYS = {
    "clip", "epochs", "minibatch_size", "value_loss_weight",
    "entropy_coef", "magnet", "policy_temperature", "target_kl",
}
_PPO_OPTIONAL_KEYS = {"cpo"}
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
    value_loss_weight: float
    entropy_coef: float
    magnet_policy: str  # "init" | "uniform"
    magnet_coef_initial: float
    magnet_coef_final: float
    policy_temperature: float
    # Stop the epoch loop early once the mean approximate KL to the behavior
    # policy exceeds this (0 = never).
    target_kl: float
    cpo: CpoConfig | None = None


def parse_ppo_config(train_cfg: dict) -> PpoConfig | None:
    """`training.algorithm` = "alphazero" (default), "ppo", or "klent"; "ppo"
    needs a `training.ppo` block with _PPO_KEYS (plus optional `cpo` block)."""
    algorithm = parse_algorithm(train_cfg)
    if algorithm != "ppo":
        if "ppo" in train_cfg:
            raise ValueError("training.ppo is set but training.algorithm is not 'ppo'")
        return None
    block = train_cfg["ppo"]
    if isinstance(block, dict) and "gae_lambda" in block:
        raise ValueError(
            "training.ppo.gae_lambda has been removed: PPO supervises pure terminal z "
            "without GAE/lambda bootstrapping. Remove 'gae_lambda' from training.ppo."
        )
    if not isinstance(block, dict):
        raise ValueError(f"training.ppo must be an object, got {block!r}")
    keys = set(block)
    missing = _PPO_KEYS - keys
    extra = keys - (_PPO_KEYS | _PPO_OPTIONAL_KEYS)
    if missing or extra:
        raise ValueError(
            f"training.ppo requires {sorted(_PPO_KEYS)} (optional {sorted(_PPO_OPTIONAL_KEYS)}), "
            f"missing={sorted(missing)}, extra={sorted(extra)}"
        )
    magnet = block["magnet"]
    if not isinstance(magnet, dict) or set(magnet) != _MAGNET_KEYS:
        raise ValueError(f"training.ppo.magnet must have exactly {sorted(_MAGNET_KEYS)}, got {magnet!r}")
    if magnet["policy"] not in ("init", "uniform"):
        raise ValueError(f"training.ppo.magnet.policy must be 'init' or 'uniform', got {magnet['policy']!r}")
    cpo_cfg = parse_cpo_config(block.get("cpo"), parent_path="training.ppo")
    cfg = PpoConfig(
        clip=float(block["clip"]),
        epochs=int(block["epochs"]),
        minibatch_size=int(block["minibatch_size"]),
        value_loss_weight=float(block["value_loss_weight"]),
        entropy_coef=float(block["entropy_coef"]),
        magnet_policy=str(magnet["policy"]),
        magnet_coef_initial=float(magnet["coef_initial"]),
        magnet_coef_final=float(magnet["coef_final"]),
        policy_temperature=float(block["policy_temperature"]),
        target_kl=float(block["target_kl"]),
        cpo=cpo_cfg,
    )
    if not 0.0 < cfg.clip < 1.0:
        raise ValueError(f"training.ppo.clip must be in (0, 1), got {cfg.clip}")
    if cfg.epochs < 1 or cfg.minibatch_size < 1:
        raise ValueError("training.ppo.epochs and minibatch_size must be >= 1")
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


def mc_targets(values: list[float], final_reward: float) -> tuple[list[float], list[float]]:
    """Pure Monte Carlo terminal-z targets (no GAE/lambda bootstrapping).
    Returns (advantages = z - values, returns = [z, ..., z])."""
    ret = [final_reward] * len(values)
    adv = [final_reward - v for v in values]
    return adv, ret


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
                 use_gpu_store: bool = True,
                 game_id: str = "",
                 team_2v2: bool = False):
        self.cfg = cfg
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
            raise ValueError(f"PPO microbatch_cap must be >= 1, got {self.microbatch_cap}")
        self.use_gpu_store = bool(use_gpu_store)
        self.use_amp = resolve_amp_mode(self.device, amp_mode=amp_mode, use_amp=use_amp, label="PPO")
        self.magnet_net: torch.nn.Module | None = None
        self.start_step: int | None = None
        self._mgpu: _MultiGpuReplicas | None = None
        self._mgpu_net_id: tuple[int, int] | None = None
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
                adv, ret = mc_targets(values, float(z[seat]))
                if self.score_targets is not None:
                    score = self.score_targets(ep, seat)
                value_target = rotate_z_values(z, seat, self.num_players)
                for s, a, g in zip(seq, adv, ret):
                    rows.append((s["features"], s["legal_mask"], int(s["action_id"]),
                                 float(s["behavior_logp"]), a, value_target, score))
        return rows

    def _ensure_mgpu(
        self, net: torch.nn.Module, cpo_heads: CpoFollowerHeads | None = None
    ) -> _MultiGpuReplicas | None:
        if len(self.devices) <= 1 or self.device.type != "cuda":
            return None
        key = (id(net), id(cpo_heads) if cpo_heads is not None else 0)
        if self._mgpu is None or self._mgpu_net_id != key:
            if self._mgpu is not None:
                self._mgpu.close()
            aux = [self.score_head] if cpo_heads is None else [self.score_head, cpo_heads]
            self._mgpu = _MultiGpuReplicas(self.devices, net, aux)
            self._mgpu_net_id = key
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
            for d in devices:
                free_bytes, _ = torch.cuda.mem_get_info(d)
                if est_bytes > int(free_bytes * 0.45):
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
            est_bytes = feats_fixed.nbytes + mask_all.numel()
            if est_bytes > _GPU_FLAT_STORE_MAX_BYTES:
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
               grad_clip_norm: float,
               ema_update_fn: Callable[[], None] | None = None,
               cpo_heads: CpoFollowerHeads | None = None) -> dict[str, float]:
        if self.start_step is None:
            self._begin(net, step)
        if self.cfg.cpo is not None:
            if cpo_heads is None:
                raise ValueError("PPO+CPO requires cpo_heads to be passed to PpoTrainer.update")
            return self._update_cpo(
                net, cpo_heads, optimizer, episodes, step, total_steps, grad_clip_norm,
                ema_update_fn=ema_update_fn,
            )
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
        total_mb_planned = cfg.epochs * ((n + cfg.minibatch_size - 1) // cfg.minibatch_size)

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
                        mgpu.reduce_grads_to_master(active_gpus, grad_clip_norm=grad_clip_norm)
                        with torch.cuda.device(self.device):
                            optimizer.step()
                            if ema_update_fn is not None:
                                ema_update_fn()
                        if batches + 1 < total_mb_planned:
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
                        if ema_update_fn is not None:
                            ema_update_fn()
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
                        mgpu.reduce_grads_to_master(active_gpus, grad_clip_norm=grad_clip_norm)
                        with torch.cuda.device(self.device):
                            optimizer.step()
                        if batches + 1 < total_mb_planned:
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

    def _eval_cpo_on_device(
        self,
        dev: torch.device,
        net: torch.nn.Module,
        cpo_heads: CpoFollowerHeads,
        chunks: list[tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        inv_t: float,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], dict[str, float]]:
        non_blocking = dev.type == "cuda"
        use_amp = self.use_amp and dev.type == "cuda"
        outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        stats = {"cpo_kl_fl_sum": 0.0, "cpo_kl_fl_cnt": 0.0, "cpo_jsd_sum": 0.0}

        def _run() -> None:
            with torch.no_grad():
                for idx_np, feats_cpu, mask_cpu, actions_cpu, beh_cpu in chunks:
                    feats = feats_cpu.to(dev, non_blocking=non_blocking)
                    if feats.dtype != torch.float32:
                        feats = feats.float()
                    mask = mask_cpu.to(dev, non_blocking=non_blocking)
                    actions = actions_cpu.to(dev, non_blocking=non_blocking)
                    beh = beh_cpu.to(dev, non_blocking=non_blocking)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        l_logits, l_val, _, f_logits, f_vals, _ = cpo_heads.forward_all_ppo(net, feats)

                    l_logits = (l_logits.float() * inv_t).masked_fill(~mask, -1e9)
                    l_logp = torch.log_softmax(l_logits, dim=-1)
                    l_val0 = l_val.float()[:, 0]

                    mask_f = mask.unsqueeze(1)
                    f_logits_s = (f_logits.float() * inv_t).masked_fill(~mask_f, -1e9)
                    f_logp = torch.log_softmax(f_logits_s, dim=-1)
                    f_val0 = f_vals.float()[:, :, 0]  # [B, K]

                    b_size = feats.shape[0]
                    ar = torch.arange(b_size, device=dev)
                    l_taken_logp = l_logp[ar, actions]
                    beh_logp = l_taken_logp.clone()
                    f_v_own = l_val0.clone()
                    is_ratios = torch.ones(b_size, device=dev, dtype=torch.float32)

                    f_rows_mask = beh >= 0
                    if f_rows_mask.any():
                        f_rows = ar[f_rows_mask]
                        f_ids = beh[f_rows_mask]
                        f_acts = actions[f_rows_mask]
                        f_taken_lp = f_logp[f_rows, f_ids, f_acts]
                        beh_logp[f_rows_mask] = f_taken_lp
                        f_v_own[f_rows_mask] = f_val0[f_rows, f_ids]
                        is_ratios[f_rows_mask] = torch.exp(
                            (l_taken_logp[f_rows_mask] - f_taken_lp).clamp(-20.0, 20.0)
                        )

                        m_sub = mask[f_rows]
                        lpf_sub = f_logp[f_rows, f_ids]
                        pf_sub = lpf_sub.exp()
                        lpl_sub = l_logp[f_rows]
                        kl_fl = torch.where(m_sub, pf_sub * (lpf_sub - lpl_sub), torch.zeros_like(pf_sub)).sum(dim=-1)
                        stats["cpo_kl_fl_sum"] += kl_fl.sum().item()
                        stats["cpo_kl_fl_cnt"] += float(f_rows.numel())

                    stats["cpo_jsd_sum"] += compute_discrete_jsd(f_logits.float() * inv_t, mask).sum().item()
                    outputs.append((
                        idx_np,
                        l_val0.cpu().numpy(),
                        f_v_own.cpu().numpy(),
                        beh_logp.cpu().numpy(),
                        is_ratios.cpu().numpy(),
                    ))

        if dev.type == "cuda":
            with torch.cuda.device(dev):
                _run()
        else:
            _run()
        return outputs, stats

    def _run_cpo_microbatches(
        self,
        dev: torch.device,
        net: torch.nn.Module,
        score_head: torch.nn.Module | None,
        cpo_heads: CpoFollowerHeads,
        magnet_net: torch.nn.Module | None,
        microbatches: list[tuple],
        logical_m: int,
        leader_w_sum: float,
        leader_val_w_sum: float,
        f_own_counts: list[float],
        n_lead_mb: float,
        adv_l_mean: float,
        adv_l_std: float,
        adv_f_mean: float,
        adv_f_std: float,
        coef_m: float,
        inv_t: float,
    ) -> dict[str, float]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        k_followers = cpo.num_followers
        use_amp = self.use_amp and dev.type == "cuda"
        non_blocking = dev.type == "cuda"
        run_init_magnet = cfg.magnet_policy == "init" and coef_m > 0.0 and magnet_net is not None
        ent_scales = torch.tensor(cpo.follower_scales(), device=dev, dtype=torch.float32)  # [K]
        active_f_own = max(1, sum(1 for c in f_own_counts if c > 0.0))
        f_own_den = torch.tensor(
            [c if c > 0.0 else 1.0 for c in f_own_counts], device=dev, dtype=torch.float32
        )

        acc = {
            "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0,
            "magnet_kl": 0.0, "approx_kl": 0.0, "clip_frac": 0.0,
            "score_loss": 0.0, "cpo_f_loss": 0.0,
            "on_kl_sum": 0.0, "on_kl_cnt": 0.0,
        }

        def _run() -> None:
            for (m_size, feats_cpu, mask_cpu, action_cpu, beh_logp_cpu,
                 adv_l_cpu, adv_f_cpu, vt_cpu, score_cpu, lc_cpu,
                 beh_cpu, w_l_pol_cpu, w_l_val_cpu) in microbatches:
                feats = feats_cpu.to(dev, non_blocking=non_blocking)
                if feats.dtype != torch.float32:
                    feats = feats.float()
                mask = mask_cpu.to(dev, non_blocking=non_blocking)
                action = action_cpu.to(dev, non_blocking=non_blocking)
                beh_logp = beh_logp_cpu.to(dev, non_blocking=non_blocking)
                adv_l = (adv_l_cpu.to(dev, non_blocking=non_blocking) - adv_l_mean) / adv_l_std
                adv_f = (adv_f_cpu.to(dev, non_blocking=non_blocking) - adv_f_mean) / adv_f_std
                vt = vt_cpu.to(dev, non_blocking=non_blocking)
                score_t = score_cpu.to(dev, non_blocking=non_blocking) if score_cpu is not None else None
                lc = lc_cpu.to(dev, non_blocking=non_blocking)
                beh = beh_cpu.to(dev, non_blocking=non_blocking)
                w_l_pol = w_l_pol_cpu.to(dev, non_blocking=non_blocking)
                w_l_val = w_l_val_cpu.to(dev, non_blocking=non_blocking)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    l_logits_raw, l_val_raw, emb, f_logits_raw, f_vals_raw, trunk_cache = (
                        cpo_heads.forward_all_ppo(net, feats)
                    )
                    score_pred_raw = score_head(emb) if score_head is not None else None

                l_logits = (l_logits_raw.float() * inv_t).masked_fill(~mask, -1e9)
                l_logp_all = torch.log_softmax(l_logits, dim=-1)
                l_probs = l_logp_all.exp()
                l_val = l_val_raw.float()

                # --- Leader PPO surrogate (on-policy + off-policy IS, CPO Eq. 2) ---
                l_logp = l_logp_all.gather(1, action.unsqueeze(1)).squeeze(1)
                ratio_l = torch.exp((l_logp - beh_logp).clamp(-20.0, 20.0))
                surr_l = torch.min(
                    ratio_l * adv_l,
                    ratio_l.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv_l,
                )
                policy_loss_l = -(w_l_pol * surr_l).sum() / leader_w_sum
                plogp_l = torch.where(mask, l_probs * l_logp_all, torch.zeros_like(l_probs))
                entropy_l = -(w_l_pol * plogp_l.sum(dim=-1)).sum() / leader_w_sum

                if run_init_magnet:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        m_logits_raw, _ = magnet_net(feats)
                    m_logp = torch.log_softmax((m_logits_raw.float() * inv_t).masked_fill(~mask, -1e9), dim=-1)
                    kl_m_row = torch.where(mask, l_probs * (l_logp_all - m_logp), torch.zeros_like(l_probs)).sum(dim=-1)
                    magnet_kl = (w_l_pol * kl_m_row).sum() / leader_w_sum
                elif cfg.magnet_policy == "uniform":
                    magnet_kl = (w_l_pol * (plogp_l.sum(dim=-1) + torch.log(lc))).sum() / leader_w_sum
                else:
                    magnet_kl = l_logits.new_zeros(())

                v_l_row = ((l_val - vt) ** 2).mean(dim=-1)
                value_loss_l = (w_l_val * v_l_row).sum() / leader_val_w_sum
                loss = (
                    policy_loss_l + cfg.value_loss_weight * value_loss_l
                    - cfg.entropy_coef * entropy_l + coef_m * magnet_kl
                )
                if score_pred_raw is not None and score_t is not None:
                    sc_row = ((score_pred_raw.float() - score_t) ** 2).mean(dim=-1)
                    score_loss = (w_l_val * sc_row).sum() / leader_val_w_sum
                    loss = loss + self.score_loss_weight * score_loss
                else:
                    score_loss = l_logits.new_zeros(())

                # --- Followers PPO + discrete KL coupling to Leader ---
                mask_f = mask.unsqueeze(1)  # [B, 1, A]
                f_logits = (f_logits_raw.float() * inv_t).masked_fill(~mask_f, -1e9)
                f_logp_all = torch.log_softmax(f_logits, dim=-1)
                f_probs = f_logp_all.exp()
                f_vals = f_vals_raw.float()

                act_exp = action.view(-1, 1, 1).expand(-1, k_followers, 1)
                f_logp_taken = f_logp_all.gather(2, act_exp).squeeze(2)  # [B, K]
                ratio_f = torch.exp((f_logp_taken - beh_logp.unsqueeze(1)).clamp(-20.0, 20.0))
                adv_f_exp = adv_f.unsqueeze(1)
                surr_f = torch.min(
                    ratio_f * adv_f_exp,
                    ratio_f.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * adv_f_exp,
                )
                f_v_err = ((f_vals - vt.unsqueeze(1)) ** 2).mean(dim=-1)  # [B, K]

                # Reverse KL on Follower own states: D_KL(pi_F || pi_L.detach())
                l_logp_det = l_logp_all.detach().unsqueeze(1)
                l_probs_det = l_probs.detach().unsqueeze(1)
                kl_f_to_l = torch.where(
                    mask_f, f_probs * (f_logp_all - l_logp_det), torch.zeros_like(f_probs)
                ).sum(dim=-1)  # [B, K]
                ent_f = -torch.where(
                    mask_f, f_probs * f_logp_all, torch.zeros_like(f_probs)
                ).sum(dim=-1)  # [B, K]

                k_ids = torch.arange(k_followers, device=dev).unsqueeze(0)
                own_mask = (beh.unsqueeze(1) == k_ids).float()  # [B, K]
                f_own_row = (
                    -surr_f
                    + cfg.value_loss_weight * f_v_err
                    + cpo.kl_to_leader * kl_f_to_l
                    - (cfg.entropy_coef * ent_scales.unsqueeze(0)) * ent_f
                )
                f_loss = ((own_mask * f_own_row).sum(dim=0) / f_own_den).sum() / active_f_own

                # Forward KL on Leader states: D_KL(pi_L.detach() || pi_F) (CPO Eq. 10 counterpart)
                if cpo.follower_on_leader_weight > 0.0 and n_lead_mb > 0.0:
                    on_leader = (beh == -1).float().unsqueeze(1)  # [B, 1]
                    kl_l_to_f = torch.where(
                        mask_f, l_probs_det * (l_logp_det - f_logp_all), torch.zeros_like(f_probs)
                    ).sum(dim=-1)  # [B, K]
                    f_on_lead_loss = (on_leader * kl_l_to_f).sum() / (n_lead_mb * k_followers)
                    f_loss = f_loss + cpo.follower_on_leader_weight * cpo.kl_to_leader * f_on_lead_loss

                loss = loss + cpo.follower_loss_weight * f_loss

                # Optional exact discrete JSD diversity bonus (trunk-detached).
                if cpo.diversity_coef > 0.0 and k_followers >= 2:
                    f_logits_det = cpo_heads.forward_follower_logits_detached_trunk(net, trunk_cache).float() * inv_t
                    jsd_bonus = compute_discrete_jsd(f_logits_det, mask).sum() / logical_m
                    loss = loss - cpo.diversity_coef * jsd_bonus

                loss.backward()

                with torch.no_grad():
                    on_l_mask = beh == -1
                    if on_l_mask.any():
                        acc["on_kl_sum"] += (beh_logp[on_l_mask] - l_logp[on_l_mask]).sum().item()
                        acc["on_kl_cnt"] += float(on_l_mask.sum().item())
                    acc["policy_loss"] += policy_loss_l.item()
                    acc["value_loss"] += value_loss_l.item()
                    acc["entropy"] += entropy_l.item()
                    acc["magnet_kl"] += magnet_kl.item()
                    acc["approx_kl"] += (w_l_pol * (beh_logp - l_logp)).sum().item() / leader_w_sum
                    acc["clip_frac"] += (w_l_pol * ((ratio_l - 1.0).abs() > cfg.clip).float()).sum().item() / leader_w_sum
                    acc["score_loss"] += score_loss.item()
                    acc["cpo_f_loss"] += f_loss.item()

        if dev.type == "cuda":
            with torch.cuda.device(dev):
                _run()
        else:
            _run()
        return acc

    def _update_cpo(
        self,
        net: torch.nn.Module,
        cpo_heads: CpoFollowerHeads,
        optimizer: torch.optim.Optimizer,
        episodes: list[dict[str, Any]],
        step: int,
        total_steps: int,
        grad_clip_norm: float,
        ema_update_fn: Callable[[], None] | None = None,
    ) -> dict[str, float]:
        cfg = self.cfg
        cpo = cfg.cpo
        assert cpo is not None
        assert self.start_step is not None
        k_followers = cpo.num_followers
        coef_m = magnet_coef(cfg, step, self.start_step, total_steps)
        inv_t = 1.0 / cfg.policy_temperature

        # Collect kept decisions with behavior agent id (-1=Leader, 0..K-1=Follower).
        raw_feats_list: list = []
        masks_list: list = []
        actions_list: list[int] = []
        z_list: list[float] = []
        vt_list: list[list[float]] = []
        scores_list: list[list[float]] = []
        beh_list: list[int] = []
        f_vs_l_wins = 0.0
        f_vs_l_games = 0

        for ep in episodes:
            cpo_aid = int(ep.get("cpo_agent_id", -1))
            if cpo_aid >= k_followers or cpo_aid < -1:
                raise ValueError(f"Invalid ep['cpo_agent_id']={cpo_aid} for num_followers={k_followers}")
            opp_is_leader = bool(ep.get("cpo_opp_is_leader", False))
            latest_seat = ep["latest_seat"]
            z_all = ep["terminal_z_values"]
            if len(z_all) != self.num_players:
                raise ValueError(f"episode terminal_z_values has {len(z_all)} entries, expected {self.num_players}")

            if cpo_aid >= 0 and opp_is_leader:
                eval_seat = latest_seat
                if eval_seat is None and isinstance(ep.get("cpo_seat_policy_ids"), (list, tuple)):
                    sp_ids = ep["cpo_seat_policy_ids"]
                    eval_seat = next((i for i, pid in enumerate(sp_ids) if pid == cpo_aid), None)
                if eval_seat is not None:
                    z_f = float(z_all[int(eval_seat)])
                    f_vs_l_wins += 0.5 * (z_f + 1.0)
                    f_vs_l_games += 1

            score_cache: dict[int, list[float]] = {}
            for s in ep["samples"]:
                if s.get("opening_exploration", False) or s.get("midgame_start", False):
                    continue
                if not s.get("policy_sampled", False):
                    raise ValueError(
                        "PPO+CPO step got a sample that was not policy_sampled "
                        "(heuristic-guided or searched); PPO steps need guidance ratio 0"
                    )
                p = int(s["player"])
                beh_id = resolve_cpo_sample_behavior_id(ep, p, cpo_aid, opp_is_leader)
                if beh_id is None:
                    continue
                g = float(z_all[p])
                if self.team_2v2 and self.num_players == 4:
                    vt = [g, -g, g, -g]
                elif len(z_all) == self.num_players:
                    vt = rotate_z_values(z_all, p, self.num_players)
                else:
                    other = -g / max(1, self.num_players - 1)
                    vt = [g] + [other] * (self.num_players - 1)
                raw_feats_list.append(s["features"])
                masks_list.append(s["legal_mask"])
                actions_list.append(int(s["action_id"]))
                z_list.append(g)
                vt_list.append(vt)
                beh_list.append(beh_id)
                if self.score_head is not None and self.score_targets is not None:
                    if p not in score_cache:
                        score_cache[p] = self.score_targets(ep, p)
                    scores_list.append(score_cache[p])

        n = len(actions_list)
        if n == 0:
            raise ValueError(f"PPO+CPO step {step}: no decisions to train on")

        if self.variable_token_dim > 0:
            raw_feats: list | None = raw_feats_list
            lengths: np.ndarray | None = np.fromiter((len(f) for f in raw_feats_list), dtype=np.int32, count=n)
            feats_fixed: torch.Tensor | None = None
        else:
            raw_feats = None
            lengths = None
            feats_fixed = self.features_to_tensor(raw_feats_list)

        mask_all = _stack_bool_masks(masks_list)
        action_all = torch.as_tensor(actions_list, dtype=torch.long)
        z_all_t = torch.as_tensor(z_list, dtype=torch.float32)
        vt_all = torch.as_tensor(vt_list, dtype=torch.float32)
        beh_all = torch.as_tensor(beh_list, dtype=torch.long)
        score_all = torch.as_tensor(scores_list, dtype=torch.float32) if self.score_head is not None else None
        lc_all = mask_all.sum(dim=-1).clamp_min(1).float()

        mgpu = self._ensure_mgpu(net, cpo_heads)
        num_devices = len(self.devices) if mgpu is not None else 1
        if mgpu is not None:
            mgpu.sync_all_from_master()
            mgpu.set_eval()
            if cfg.magnet_policy == "init" and coef_m > 0.0 and self.magnet_net is not None:
                mgpu.ensure_magnets(self.magnet_net)
            master_params = mgpu.param_lists[0]
        else:
            net.eval()
            cpo_heads.eval()
            master_params = (
                list(net.parameters()) + list(cpo_heads.parameters())
                + (list(self.score_head.parameters()) if self.score_head is not None else [])
            )

        # Step 1: pre-update forward to compute exact Leader V_L(s), Follower V_F(s),
        # behavior log-probs, IS ratios, ESS, and KL/JSD diagnostics (CPO Alg. 1).
        all_idx_np = np.arange(n, dtype=np.int64)
        infer_cap = max(cfg.minibatch_size, self.microbatch_cap) if lengths is None else self.microbatch_cap
        per_gpu_eval_idx = _plan_microbatches_shared(
            all_idx_np, lengths, num_devices, infer_cap, self.variable_token_dim
        )
        per_gpu_eval_chunks: list[list[tuple]] = [[] for _ in range(num_devices)]
        for dev_i, idx_list in enumerate(per_gpu_eval_idx):
            for c_idx in idx_list:
                c_t = torch.from_numpy(c_idx)
                f_cpu = (
                    _pack_variable_feats(raw_feats, c_idx, self.variable_token_dim)
                    if raw_feats is not None else feats_fixed[c_t]
                )
                per_gpu_eval_chunks[dev_i].append((c_idx, f_cpu, mask_all[c_t], action_all[c_t], beh_all[c_t]))

        v_l_np = np.empty(n, dtype=np.float64)
        v_f_np = np.empty(n, dtype=np.float64)
        beh_logp_np = np.empty(n, dtype=np.float64)
        is_ratio_np = np.ones(n, dtype=np.float64)
        eval_stats = {"cpo_kl_fl_sum": 0.0, "cpo_kl_fl_cnt": 0.0, "cpo_jsd_sum": 0.0}

        if mgpu is None:
            outs, st = self._eval_cpo_on_device(self.device, net, cpo_heads, per_gpu_eval_chunks[0], inv_t)
            eval_results = [(outs, st)]
        else:
            futs = [
                mgpu.pool.submit(
                    self._eval_cpo_on_device,
                    mgpu.devices[i], mgpu.nets[i], mgpu.aux_replicas[1][i],
                    per_gpu_eval_chunks[i], inv_t,
                )
                for i in range(num_devices)
                if per_gpu_eval_chunks[i]
            ]
            eval_results = [f.result() for f in futs]

        for outs, st in eval_results:
            for k, v in st.items():
                eval_stats[k] += v
            for c_idx, vl, vf, blp, isr in outs:
                v_l_np[c_idx] = vl
                v_f_np[c_idx] = vf
                beh_logp_np[c_idx] = blp
                is_ratio_np[c_idx] = isr

        v_l_t = torch.as_tensor(v_l_np, dtype=torch.float32)
        v_f_t = torch.as_tensor(v_f_np, dtype=torch.float32)
        beh_logp_all = torch.as_tensor(beh_logp_np, dtype=torch.float32)
        is_ratio_t = torch.as_tensor(is_ratio_np, dtype=torch.float32)
        adv_l_all = z_all_t - v_l_t
        adv_f_all = z_all_t - v_f_t

        follower_rows = beh_all >= 0
        cpo_ess, cpo_is_dev = compute_ess_and_is_dev(is_ratio_t[follower_rows])
        w_l_pol_all = torch.where(
            follower_rows,
            torch.full_like(is_ratio_t, cpo.off_policy_weight),
            torch.ones_like(is_ratio_t),
        )
        w_l_val_all = torch.where(
            follower_rows,
            cpo.off_policy_weight * is_ratio_t.clamp(0.0, cpo.is_clip),
            torch.ones_like(is_ratio_t),
        )

        # Step 2: multi-epoch PPO+CPO optimization.
        if mgpu is not None:
            mgpu.set_train()
        else:
            net.train()
            cpo_heads.train()
            if self.score_head is not None:
                self.score_head.train()

        totals: dict[str, float] = defaultdict(float)
        batches = 0
        stopped_early = False

        for _epoch in range(cfg.epochs):
            perm_np = torch.randperm(n).numpy()
            epoch_kl = 0.0
            epoch_batches = 0
            for b0 in range(0, n, cfg.minibatch_size):
                mb_idx_np = perm_np[b0:b0 + cfg.minibatch_size]
                logical_m = len(mb_idx_np)
                mb_t = torch.from_numpy(mb_idx_np)
                beh_mb = beh_all[mb_t]
                leader_w_sum = max(float(w_l_pol_all[mb_t].sum().item()), 1e-8)
                leader_val_w_sum = max(float(w_l_val_all[mb_t].sum().item()), 1e-8)
                n_lead_mb = float((beh_mb == -1).sum().item())
                f_own_counts = [float((beh_mb == i).sum().item()) for i in range(k_followers)]

                adv_l_mb = adv_l_all[mb_t]
                adv_l_mean = float(adv_l_mb.mean().item())
                adv_l_std = float(adv_l_mb.std(unbiased=False).item()) + 1e-8
                f_mb_mask = beh_mb >= 0
                if f_mb_mask.any():
                    adv_f_sub = adv_f_all[mb_t][f_mb_mask]
                    adv_f_mean = float(adv_f_sub.mean().item())
                    adv_f_std = float(adv_f_sub.std(unbiased=False).item()) + 1e-8
                else:
                    adv_f_mean, adv_f_std = 0.0, 1.0

                per_gpu_idx = self._plan_microbatches(mb_idx_np, lengths, num_devices)
                per_gpu_batches: list[list[tuple]] = [[] for _ in range(num_devices)]
                for dev_i, idx_list in enumerate(per_gpu_idx):
                    for c_idx in idx_list:
                        c_t = torch.from_numpy(c_idx)
                        f_cpu = (
                            _pack_variable_feats(raw_feats, c_idx, self.variable_token_dim)
                            if raw_feats is not None else feats_fixed[c_t]
                        )
                        per_gpu_batches[dev_i].append((
                            len(c_idx), f_cpu, mask_all[c_t], action_all[c_t],
                            beh_logp_all[c_t], adv_l_all[c_t], adv_f_all[c_t],
                            vt_all[c_t], score_all[c_t] if score_all is not None else None,
                            lc_all[c_t], beh_all[c_t], w_l_pol_all[c_t], w_l_val_all[c_t],
                        ))

                if mgpu is None:
                    optimizer.zero_grad(set_to_none=True)
                    mb_acc = self._run_cpo_microbatches(
                        self.device, net, self.score_head, cpo_heads, self.magnet_net,
                        per_gpu_batches[0], logical_m, leader_w_sum, leader_val_w_sum,
                        f_own_counts, n_lead_mb, adv_l_mean, adv_l_std, adv_f_mean, adv_f_std,
                        coef_m, inv_t,
                    )
                else:
                    active_gpus = [i for i in range(num_devices) if per_gpu_batches[i]]
                    for i in active_gpus:
                        with torch.cuda.device(mgpu.devices[i]):
                            for p in mgpu.param_lists[i]:
                                p.grad = None
                    futs = [
                        mgpu.pool.submit(
                            self._run_cpo_microbatches,
                            mgpu.devices[i], mgpu.nets[i], mgpu.aux_replicas[0][i],
                            mgpu.aux_replicas[1][i], mgpu.magnets[i],
                            per_gpu_batches[i], logical_m, leader_w_sum, leader_val_w_sum,
                            f_own_counts, n_lead_mb, adv_l_mean, adv_l_std, adv_f_mean, adv_f_std,
                            coef_m, inv_t,
                        )
                        for i in active_gpus
                    ]
                    mb_acc = defaultdict(float)
                    for f in futs:
                        st = f.result()
                        for k, v in st.items():
                            mb_acc[k] += v
                    mgpu.reduce_grads_to_master(len(active_gpus), grad_clip_norm=grad_clip_norm)

                if mgpu is None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(master_params, grad_clip_norm)
                optimizer.step()
                if ema_update_fn is not None:
                    ema_update_fn()
                if mgpu is not None and batches + 1 < cfg.epochs * ((n + cfg.minibatch_size - 1) // cfg.minibatch_size):
                    mgpu.broadcast_params_from_master()

                for k in ("policy_loss", "value_loss", "entropy", "magnet_kl", "approx_kl", "clip_frac", "cpo_f_loss"):
                    totals[k] += mb_acc[k]
                if self.score_head is not None:
                    totals["score_loss"] += mb_acc["score_loss"]
                batches += 1
                # Use on-policy Leader KL for target_kl early stopping when available.
                mb_on_kl = (
                    mb_acc["on_kl_sum"] / mb_acc["on_kl_cnt"]
                    if mb_acc["on_kl_cnt"] > 0.0 else mb_acc["approx_kl"]
                )
                epoch_kl += mb_on_kl
                epoch_batches += 1

            if cfg.target_kl > 0.0 and epoch_kl / max(1, epoch_batches) > cfg.target_kl:
                stopped_early = True
                break

        with torch.no_grad():
            var_r = z_all_t.var(unbiased=False).item()
            explained = 1.0 - (z_all_t - v_l_t).var(unbiased=False).item() / var_r if var_r > 0 else 0.0
        out = {k: v / max(1, batches) for k, v in totals.items()}
        kl_fl_cnt = eval_stats["cpo_kl_fl_cnt"]
        out.update({
            "samples": float(n),
            "magnet_coef": coef_m,
            "explained_var": explained,
            "minibatches": float(batches),
            "stopped_early": float(stopped_early),
            "cpo_ess": cpo_ess,
            "cpo_is_dev": cpo_is_dev,
            "cpo_kl_fl": eval_stats["cpo_kl_fl_sum"] / kl_fl_cnt if kl_fl_cnt > 0 else 0.0,
            "cpo_jsd": eval_stats["cpo_jsd_sum"] / n,
            "cpo_f_winrate": f_vs_l_wins / f_vs_l_games if f_vs_l_games > 0 else 0.5,
        })
        return out
