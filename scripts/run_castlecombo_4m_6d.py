#!/usr/bin/env python3
"""6-Day (144.0h) 3-Stage Production Supervisor for Castle Combo (城堡嘉年华, 4.02M Net).

Hardware calibrated on EBCloud 2x RTX 4090 (2x 24GB VRAM, 20 CPU cores, 200GB RAM):
  - Network: TokenTransformer d_model=256, num_layers=5, num_heads=8 (dh=32), ffn_dim=480,
    value_pool="type_pool", r=2, anchor_embedding=true -> exact 4,019,012 (4.02M) Leader params.
  - Game variant: `castlecombo` (MixMode::kMixAll = 50% Base 78-card / 50% Expansion 90-card).
  - Benchmark: `rule_v1` heuristic (`eval_benchmarks: ["heuristic_free"]`, PUCT-2500, world_cap=64, 200 games).
  - Schedule (144.0h = 6.00 days total from T0=2026-12-26T23:44:50):
      * Stage 0 (~0.61h / 120 steps, DONE): Ultra-light `rule_v1` guidance (0.50 -> 0 by step 60, pure PUCT-256
        steps 61..120) + `klent_q_warmstart` to smoothly initialize trunk, score_head, & klent_q_head.
      * Stage 1 (up to 29,000 steps, hard SIGTERM deadline at T0 + 120.0h, 2+1 async 2x4090 @ 14.5s/step):
        CPO-KLENT (`--devices 1 --train-devices 0,1`, 3 followers, alpha 0.045 -> 0.018 cosine w/ 300 hold,
        beta=0.85, kl_to_leader=0.09, ess_target=0.88, kl_to_leader_lr=0.02, scales=[0.5, 1.35, 2.2],
        episodes=4096, mb_size=4096, epochs=1, lr 2.5e-4 -> 1.0e-5 cosine, async_selfplay=true,
        workers=1024, ev_batch=512, num_inference_threads=2, save_every=500, eval_every=2500).
      * Stage 2 (~24.00h / 5:1 ratio, ~895 steps @ 96.2s/step, hard SIGTERM deadline at T0 + 144.0h):
        Native `--resume` into pure `PUCT-800` (`--devices 0,1`, `world_cap=32`, NO playout_cap, NO Gumbel,
        episodes=224, batch_size=4096, target_replay_ratio=0.85, replay_buffer=524288 fp16,
        monotonic LR from Stage-1 final lr_S -> cosine 3.0e-6, workers=128, leaf_batch=16, ev_batch=512,
        num_inference_threads=2, save_every=30, eval_every=300).
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path("/root/DinoBoard")
RUNS_DIR = REPO / "runs"
CFG_DIR = RUNS_DIR / "castlecombo_4m_6d_configs"
S0_DIR = RUNS_DIR / "castlecombo_4m_s0"
MAIN_DIR = RUNS_DIR / "castlecombo_4m_6d"
STATE_FILE = CFG_DIR / "pipeline_state.json"
SUPERVISOR_LOG = RUNS_DIR / "castlecombo_4m_6d_supervisor.log"

TOTAL_BUDGET_HOURS = 144.0      # 6.00 days
STAGE1_DEADLINE_HOURS = 120.0   # Stage 0 (~0.61h) + Stage 1 (~119.39h) -> leaves exact 24.0h (5:1) for Stage 2
STAGE1_TARGET_STEPS = 29000     # 1000 done + ~28,000 steps @ 14.5s/step steady-state on 2x4090 (2+1 async)


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [SUPERVISOR] {msg}"
    print(line, flush=True)
    SUPERVISOR_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(SUPERVISOR_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def network_4m_cfg() -> dict:
    return {
        "type": "token_transformer",
        "d_model": 256,
        "num_layers": 5,
        "num_heads": 8,
        "ffn_dim": 480,
        "attention": "fused",
        "value_pool": "type_pool",
        "relative_position_radius": 2,
        "anchor_embedding": True,
    }


def eval_overrides_cfg() -> dict:
    return {
        "simulations": 2500,
        "c_puct": 1.4,
        "fpu_reduction": 0.2,
        "world_cap": 64,
        "temperature": 0.0,
        "opponent_selection": "puct",
        "search": {},
    }


def build_stage0_config() -> dict:
    return {
        "network": network_4m_cfg(),
        "training": {
            "algorithm": "alphazero",
            "klent_q_warmstart": {"loss_weight": 1.0, "zero_init_q": True},
            "optimizer": {"type": "muon", "momentum": 0.95, "ns_steps": 5},
            "steps": 120,
            "episodes_per_step": 256,
            "batch_size": 4096,
            "target_replay_ratio": 0.85,
            "learning_rate": 0.00025,
            "lr_schedule": {"type": "cosine", "lr_min": 0.00025},
            "grad_clip_norm": 1.0,
            "weight_decay": 0.0001,
            "alphazero_amp": "bf16",
            "alphazero_microbatch_size": 2048,
            "replay_buffer_size": 131072,
            "compact_replay": {"features_dtype": "float16"},
            "opening_exploration": {
                "episode_ratio": 0.20,
                "min_plies": 2,
                "max_plies": 6,
                "temperature": 1.25,
                "uniform_mix": 0.15,
            },
            "midgame_start": {
                "episode_ratio": 0.15,
                "min_plies": 6,
                "max_plies": 18,
                "temperature": 0.75,
                "fork_min_choices": 3,
                "fork_max_choices": 8,
            },
            "playout_cap": {
                "full_simulations": 256,
                "fast_simulations": 64,
                "full_search_prob": 0.25,
            },
            "score_head": {"loss_weight": 0.5, "scale": 70.0},
            "ema": {"decay": 0.99},
            "opponent_pool_enabled": True,
            "opponent_pool_self_ratio": 0.80,
            "opponent_pool_size": 24,
            "opponent_pool_target_score": 0.55,
            "inference_precision": "fp16",
            "checkpoint_every": 30,
            "eval_heuristic": "rule_v1",
            "eval_benchmarks": ["heuristic_free"],
            "mcts_selfplay_overrides": {
                "simulations": 256,
                "world_cap": 32,
                "c_puct": 1.4,
                "fpu_reduction": 0.2,
                "dirichlet_alpha": 0.0,
                "dirichlet_total_alpha": 10.83,
                "dirichlet_shaped": True,
                "dirichlet_epsilon": 0.25,
                "root_policy_temperature": {
                    "initial": 1.25,
                    "final": 1.10,
                    "halflife_plies": 3.0,
                },
                "temperature": 1.0,
                "temperature_schedule": {
                    "enabled": True,
                    "initial": 0.85,
                    "final": 0.10,
                    "halflife_plies": 3.0,
                },
                "opponent_selection": "puct",
                "search": {},
            },
            "mcts_eval_overrides": eval_overrides_cfg(),
            "selfplay_concurrency": {
                "enabled": True,
                "leaf_batch_size": 16,
                "eval_leaf_batch_size": 16,
                "opponent_pool_max_distinct": 4,
                "evaluator": {
                    "batch_size": 512,
                    "batch_timeout_us": 35,
                    "max_queue_size": 32768,
                    "intra_op_num_threads": 1,
                    "num_inference_threads": 2,
                    "providers": [],
                },
            },
        },
        "heuristic_guidance": {
            "name": "rule_v1",
            "initial_ratio": 0.50,
            "hold_steps": 20,
            "steps": 60,
            "temperature": 0.0,
        },
        "runtime": {
            "workers": 64,
            "eval_every": 120,
            "eval_games": 200,
            "save_every": 60,
            "seed": 20261226,
        },
    }


def build_stage1_config() -> dict:
    return {
        "network": network_4m_cfg(),
        "training": {
            "algorithm": "klent",
            "klent": {
                "alpha": 0.045,
                "alpha_schedule": {
                    "type": "cosine",
                    "alpha_min": 0.018,
                    "hold_steps": 300,
                },
                "beta": 0.85,
                "epochs": 1,
                "minibatch_size": 4096,
                "q_loss_weight": 1.0,
                "value_loss_weight": 0.5,
                "zero_init_q": True,
                "cpo": {
                    "num_followers": 3,
                    "kl_to_leader": 0.09,
                    "ess_target": 0.88,
                    "kl_to_leader_lr": 0.02,
                    "kl_to_leader_min": 0.01,
                    "kl_to_leader_max": 0.5,
                    "leader_episode_ratio": 0.34,
                    "matchup_mode": "vs_leader",
                    "follower_self_ratio": 0.0,
                    "off_policy_weight": 0.75,
                    "is_clip": 2.0,
                    "follower_loss_weight": 1.0,
                    "follower_on_leader_weight": 0.25,
                    "follower_alpha_min_scale": 0.5,
                    "follower_alpha_max_scale": 2.2,
                    "follower_alpha_scales": [0.5, 1.35, 2.2],
                    "diversity_coef": 0.02,
                    "init_noise_std": 0.02,
                },
            },
            "optimizer": {"type": "muon", "momentum": 0.95, "ns_steps": 5},
            "steps": STAGE1_TARGET_STEPS,
            "episodes_per_step": 4096,
            "batch_size": 4096,
            "learning_rate": 0.00025,
            "lr_schedule": {"type": "cosine", "lr_min": 1e-05},
            "grad_clip_norm": 1.0,
            "weight_decay": 0.0001,
            "on_policy_amp": "bf16",
            "on_policy_microbatch_size": 4096,
            "async_selfplay": True,
            "compact_replay": {"features_dtype": "float16"},
            "opening_exploration": {
                "episode_ratio": 0.20,
                "min_plies": 2,
                "max_plies": 6,
                "temperature": 1.25,
                "uniform_mix": 0.15,
            },
            "midgame_start": {
                "episode_ratio": 0.15,
                "min_plies": 6,
                "max_plies": 18,
                "temperature": 0.75,
                "fork_min_choices": 3,
                "fork_max_choices": 8,
            },
            "score_head": {"loss_weight": 0.5, "scale": 70.0},
            "ema": {"decay": 0.99},
            "opponent_pool_enabled": True,
            "opponent_pool_self_ratio": 0.80,
            "opponent_pool_size": 24,
            "opponent_pool_target_score": 0.55,
            "inference_precision": "fp16",
            "checkpoint_every": 200,
            "eval_heuristic": "rule_v1",
            "eval_benchmarks": [{"name": "step2500_bench", "model": "games/castlecombo/model/castlecombo_step02500_bench.onnx"}],
            "mcts_eval_overrides": eval_overrides_cfg(),
            "selfplay_concurrency": {
                "enabled": True,
                "leaf_batch_size": 1,
                "eval_leaf_batch_size": 16,
                "opponent_pool_max_distinct": 4,
                "evaluator": {
                    "batch_size": 512,
                    "batch_timeout_us": 25,
                    "max_queue_size": 65536,
                    "intra_op_num_threads": 1,
                    "num_inference_threads": 2,
                    "providers": [],
                },
            },
        },
        "heuristic_guidance": {
            "name": "rule_v1",
            "initial_ratio": 0.0,
            "hold_steps": 0,
            "steps": 0,
            "temperature": 0.0,
        },
        "runtime": {
            "workers": 1024,
            "eval_every": 2500,
            "eval_games": 200,
            "save_every": 500,
            "seed": 20261227,
        },
    }


def compute_stage1_final_lr(step_s: int, total_s1_steps: int = STAGE1_TARGET_STEPS) -> float:
    base_lr = 0.00025
    lr_min = 1e-05
    if step_s >= total_s1_steps:
        return lr_min
    if total_s1_steps <= 1:
        return base_lr
    progress = max(0.0, min(1.0, (step_s - 1) / float(total_s1_steps - 1)))
    return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + math.cos(math.pi * progress))


def build_stage2_config(stage1_end_step: int, stage1_end_lr: float, k_steps: int) -> dict:
    total_steps = stage1_end_step + k_steps
    lr_min = min(3e-06, stage1_end_lr)
    return {
        "network": network_4m_cfg(),
        "training": {
            "algorithm": "alphazero",
            "optimizer": {"type": "muon", "momentum": 0.95, "ns_steps": 5},
            "steps": total_steps,
            "episodes_per_step": 224,
            "batch_size": 4096,
            "target_replay_ratio": 0.85,
            "learning_rate": round(stage1_end_lr, 10),
            "lr_schedule": {
                "type": "cosine",
                "lr_min": lr_min,
                "start_step": stage1_end_step + 1,
                "end_step": total_steps,
            },
            "grad_clip_norm": 1.0,
            "weight_decay": 0.0001,
            "alphazero_amp": "bf16",
            "alphazero_microbatch_size": 2048,
            "replay_buffer_size": 524288,
            "compact_replay": {"features_dtype": "float16"},
            "opening_exploration": {
                "episode_ratio": 0.20,
                "min_plies": 2,
                "max_plies": 6,
                "temperature": 1.25,
                "uniform_mix": 0.15,
            },
            "midgame_start": {
                "episode_ratio": 0.15,
                "min_plies": 6,
                "max_plies": 18,
                "temperature": 0.75,
                "fork_min_choices": 3,
                "fork_max_choices": 8,
            },
            "score_head": {"loss_weight": 0.5, "scale": 70.0},
            "ema": {"decay": 0.99},
            "opponent_pool_enabled": True,
            "opponent_pool_self_ratio": 0.80,
            "opponent_pool_size": 24,
            "opponent_pool_target_score": 0.55,
            "inference_precision": "fp16",
            "checkpoint_every": 30,
            "eval_heuristic": "rule_v1",
            "eval_benchmarks": [{"name": "step2500_bench", "model": "games/castlecombo/model/castlecombo_step02500_bench.onnx"}],
            "mcts_selfplay_overrides": {
                "simulations": 800,
                "world_cap": 32,
                "c_puct": 1.4,
                "fpu_reduction": 0.2,
                "dirichlet_alpha": 0.0,
                "dirichlet_total_alpha": 10.83,
                "dirichlet_shaped": True,
                "dirichlet_epsilon": 0.25,
                "root_policy_temperature": {
                    "initial": 1.25,
                    "final": 1.05,
                    "halflife_plies": 3.0,
                },
                "temperature": 1.0,
                "temperature_schedule": {
                    "enabled": True,
                    "initial": 0.80,
                    "final": 0.10,
                    "halflife_plies": 2.5,
                },
                "opponent_selection": "puct",
                "search": {},
            },
            "mcts_eval_overrides": eval_overrides_cfg(),
            "selfplay_concurrency": {
                "enabled": True,
                "leaf_batch_size": 16,
                "eval_leaf_batch_size": 16,
                "opponent_pool_max_distinct": 4,
                "evaluator": {
                    "batch_size": 512,
                    "batch_timeout_us": 35,
                    "max_queue_size": 32768,
                    "intra_op_num_threads": 1,
                    "num_inference_threads": 2,
                    "providers": [],
                },
            },
        },
        "heuristic_guidance": {
            "name": "rule_v1",
            "initial_ratio": 0.0,
            "hold_steps": 0,
            "steps": 0,
            "temperature": 0.0,
        },
        "runtime": {
            "workers": 128,
            "eval_every": 300,
            "eval_games": 200,
            "save_every": 30,
            "seed": 20261228,
        },
    }


def load_or_init_state() -> dict:
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    now = time.time()
    st = {
        "pipeline_start_epoch": now,
        "pipeline_start_iso": datetime.fromtimestamp(now).isoformat(),
        "stage0_done": False,
        "stage1_done": False,
        "stage2_done": False,
    }
    save_state(st)
    return st


def save_state(st: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATE_FILE)


def run_with_deadline(
    stage_name: str,
    cmd: list[str],
    deadline_epoch: float | None,
) -> int:
    env = os.environ.copy()
    env["DINO_PREFER_FP16"] = "1"
    env["DINO_EVAL_CACHE_MAX"] = "6"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    log(f"Launching {stage_name}: {' '.join(cmd)}")
    if deadline_epoch is not None:
        rem_h = (deadline_epoch - time.time()) / 3600.0
        log(f"{stage_name} wall-clock deadline in {rem_h:.2f} hours ({datetime.fromtimestamp(deadline_epoch).isoformat()})")

    proc = subprocess.Popen(cmd, cwd=str(REPO), env=env)
    sent_sigterm = False
    sigterm_time = 0.0

    while True:
        ret = proc.poll()
        if ret is not None:
            log(f"{stage_name} exited with return code {ret}")
            return ret
        now = time.time()
        if deadline_epoch is not None and not sent_sigterm and now >= deadline_epoch:
            log(f"{stage_name} reached wall-clock deadline! Sending graceful SIGTERM to PID {proc.pid}...")
            proc.send_signal(signal.SIGTERM)
            sent_sigterm = True
            sigterm_time = now
        elif sent_sigterm and (now - sigterm_time) > 420.0:
            log(f"WARNING: {stage_name} did not exit within 420s after SIGTERM; sending SIGKILL")
            proc.kill()
        time.sleep(5.0)


def read_checkpoint_step(ckpt_path: Path) -> int:
    import torch
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return int(ckpt["step"])


def main() -> None:
    st = load_or_init_state()
    t0 = float(st["pipeline_start_epoch"])
    s1_deadline = t0 + STAGE1_DEADLINE_HOURS * 3600.0
    s2_deadline = t0 + TOTAL_BUDGET_HOURS * 3600.0

    log(f"=== Castle Combo 4.02M 6-Day Pipeline Supervisor Started (T0={st['pipeline_start_iso']}) ===")

    # Write static Stage 0 and Stage 1 configs
    s0_cfg_path = CFG_DIR / "stage0_warmstart.json"
    s1_cfg_path = CFG_DIR / "stage1_cpo_klent.json"
    s2_cfg_path = CFG_DIR / "stage2_puct800.json"
    s0_cfg_path.write_text(json.dumps(build_stage0_config(), indent=2), encoding="utf-8")
    s1_cfg_path.write_text(json.dumps(build_stage1_config(), indent=2), encoding="utf-8")
    # Write a preview Stage 2 template (>STAGE1_TARGET_STEPS) for inspection; overwritten dynamically before Stage 2
    if not st.get("stage2_done", False):
        s2_cfg_path.write_text(json.dumps(build_stage2_config(STAGE1_TARGET_STEPS, 1e-5, 895), indent=2), encoding="utf-8")

    # ---------------- STAGE 0 ----------------
    if not st["stage0_done"]:
        cmd0 = [
            sys.executable, "-m", "training.cli",
            "--game", "castlecombo",
            "--train-config", str(s0_cfg_path),
            "--output", str(S0_DIR),
            "--providers", "cuda,cpu",
            "--devices", "0,1",
        ]
        if (S0_DIR / "checkpoint.pt").exists():
            cmd0.extend(["--resume", str(S0_DIR)])
        rc = run_with_deadline("Stage0_UltraLight_Warmstart", cmd0, deadline_epoch=None)
        if rc != 0:
            raise SystemExit(f"Stage 0 failed with rc={rc}")
        s0_step = read_checkpoint_step(S0_DIR / "checkpoint.pt")
        log(f"Stage 0 completed cleanly at step={s0_step}")
        st["stage0_done"] = True
        st["stage0_end_iso"] = datetime.now().isoformat()
        save_state(st)

    # ---------------- STAGE 1 ----------------
    if not st["stage1_done"]:
        cmd1 = [
            sys.executable, "-m", "training.cli",
            "--game", "castlecombo",
            "--train-config", str(s1_cfg_path),
            "--output", str(MAIN_DIR),
            "--providers", "cuda,cpu",
            "--devices", "1",
            "--train-devices", "0,1",
        ]
        if (MAIN_DIR / "checkpoint.pt").exists():
            cmd1.extend(["--resume", str(MAIN_DIR)])
        else:
            cmd1.extend(["--init-from", str(S0_DIR / "checkpoint.pt")])
        rc = run_with_deadline("Stage1_CPO_KLENT", cmd1, deadline_epoch=s1_deadline)
        if rc != 0:
            raise SystemExit(f"Stage 1 failed with rc={rc}")
        s1_step = read_checkpoint_step(MAIN_DIR / "checkpoint.pt")
        s1_lr = compute_stage1_final_lr(s1_step, total_s1_steps=STAGE1_TARGET_STEPS)
        log(f"Stage 1 completed cleanly at step={s1_step}, terminal_lr={s1_lr:.8e}")
        st["stage1_done"] = True
        st["stage1_end_step"] = s1_step
        st["stage1_end_lr"] = s1_lr
        st["stage1_end_iso"] = datetime.now().isoformat()
        save_state(st)

    # ---------------- STAGE 2 ----------------
    if not st["stage2_done"]:
        s1_step = int(st.get("stage1_end_step") or read_checkpoint_step(MAIN_DIR / "checkpoint.pt"))
        s1_lr = float(st.get("stage1_end_lr") or compute_stage1_final_lr(s1_step, total_s1_steps=STAGE1_TARGET_STEPS))
        if "k_steps" in st:
            k_steps = int(st["k_steps"])
        else:
            rem_sec = max(86400.0, s2_deadline - time.time())
            # Empirical 2x4090 PUCT-800 (224 eps/step, w=32, workers=128, t=2) = 96.2s/step + ~3 evals (~260s)
            k_steps = max(800, min(1000, int(round((rem_sec - 260.0) / 96.2))))
            st["k_steps"] = k_steps
            save_state(st)

        s2_cfg = build_stage2_config(s1_step, s1_lr, k_steps)
        s2_cfg_path.write_text(json.dumps(s2_cfg, indent=2), encoding="utf-8")
        log(f"Generated Stage 2 PUCT-800 config: start_step={s1_step + 1}, end_step={s1_step + k_steps} "
            f"(+{k_steps} steps), monotonic lr={s1_lr:.8e} -> 3.0e-06")

        cmd2 = [
            sys.executable, "-m", "training.cli",
            "--game", "castlecombo",
            "--train-config", str(s2_cfg_path),
            "--output", str(MAIN_DIR),
            "--resume", str(MAIN_DIR),
            "--providers", "cuda,cpu",
            "--devices", "0,1",
        ]
        rc = run_with_deadline("Stage2_PUCT800_FineTune", cmd2, deadline_epoch=s2_deadline)
        if rc != 0:
            raise SystemExit(f"Stage 2 failed with rc={rc}")
        s2_step = read_checkpoint_step(MAIN_DIR / "checkpoint.pt")
        log(f"Stage 2 completed cleanly at final step={s2_step}! Final model: {MAIN_DIR / 'models' / 'model_latest.onnx'}")
        st["stage2_done"] = True
        st["stage2_end_step"] = s2_step
        st["stage2_end_iso"] = datetime.now().isoformat()
        save_state(st)

    log("=== ALL 3 STAGES OF 6-DAY CASTLE COMBO 4.02M TRAINING COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
