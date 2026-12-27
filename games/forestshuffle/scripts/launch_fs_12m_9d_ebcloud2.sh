#!/usr/bin/env bash
trap '' HUP
set -euo pipefail

export PATH="/root/miniconda3/bin:$PATH"
cd /root/DinoBoard
source /root/DinoBoard/scripts/gpu_env_ebcloud2.sh
export DINO_PREFER_FP16=1
export DINO_EVAL_CACHE_MAX=6
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

PYTHON_BIN="/root/miniconda3/bin/python"
RUN_ROOT="/root/DinoBoard/runs/fs_mix_12m_9d"
mkdir -p "$RUN_ROOT"

banner() {
    printf '[%s] ============================================================\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$1"
    printf '[%s] ============================================================\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')"
}

STAGE0_DIR="$RUN_ROOT/stage0_puct256"
STAGE1_DIR="$RUN_ROOT/stage1_cpo_klent"
STAGE2_DIR="$RUN_ROOT/stage2_puct800"

STAGE0_LOG="$RUN_ROOT/stage0_warmstart.log"
STAGE1_LOG="$RUN_ROOT/stage1_cpo_klent.log"
STAGE2_LOG="$RUN_ROOT/stage2_puct800.log"

banner "LAUNCHING FOREST SHUFFLE 12M 9.0-DAY 3-STAGE TRAINING ON EBCLOUD2 (4x RTX 4090)"
printf '[%s] RUN_ROOT=%s | PID=$$\n' "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$RUN_ROOT"

# ---------------------------------------------------------------------------
# Stage 0: PUCT-256 + rule_v1 Heuristic Guidance + KLENT Q-Head Warmstart (210 steps)
# ---------------------------------------------------------------------------
banner "STAGE 0 START: PUCT-256 Warmstart (steps=210, ep/step=120) -> $STAGE0_DIR"
"$PYTHON_BIN" -m training.cli \
    --game forestshuffle_mix \
    --train-config games/forestshuffle/config/train_puct_warmstart_mix.json \
    --output "$STAGE0_DIR" \
    >"$STAGE0_LOG" 2>&1

if [[ ! -f "$STAGE0_DIR/checkpoint.pt" || ! -f "$STAGE0_DIR/belief_checkpoint.pt" ]]; then
    printf '[%s] ERROR: Stage 0 missing checkpoint.pt or belief_checkpoint.pt in %s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$STAGE0_DIR" >&2
    exit 1
fi
banner "STAGE 0 COMPLETE: Verified checkpoint.pt & belief_checkpoint.pt in $STAGE0_DIR"

# ---------------------------------------------------------------------------
# Stage 1: CPO-KLENT Main Training (42,000 steps, async 3+1 GPU split)
# Note: --init-from automatically loads PV, score_head, klent_q_head from
#       $STAGE0_DIR/checkpoint.pt AND belief_net from $STAGE0_DIR/belief_checkpoint.pt.
# ---------------------------------------------------------------------------
banner "STAGE 1 START: CPO-KLENT Main Run (steps=42000, ep/step=256) -> $STAGE1_DIR"
"$PYTHON_BIN" -m training.cli \
    --game forestshuffle_mix \
    --train-config games/forestshuffle/config/train_cpo_klent_mix.json \
    --init-from "$STAGE0_DIR/checkpoint.pt" \
    --output "$STAGE1_DIR" \
    >"$STAGE1_LOG" 2>&1

if [[ ! -f "$STAGE1_DIR/checkpoint.pt" || ! -f "$STAGE1_DIR/belief_checkpoint.pt" ]]; then
    printf '[%s] ERROR: Stage 1 missing checkpoint.pt or belief_checkpoint.pt in %s\n' \
        "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$STAGE1_DIR" >&2
    exit 1
fi
banner "STAGE 1 COMPLETE: Keeping $STAGE1_DIR intact as untouched Stage 1 backup snapshot"

# ---------------------------------------------------------------------------
# Stage 2: PUCT-800 High-Simulation Fine-Tuning (steps 42001..42840 = +840 steps)
# Copy Stage 1 snapshot directory -> $STAGE2_DIR and resume cleanly at step 42001.
# ---------------------------------------------------------------------------
banner "STAGE 1 -> STAGE 2 SNAPSHOT COPY: cp -a $STAGE1_DIR -> $STAGE2_DIR"
rm -rf "$STAGE2_DIR"
cp -a "$STAGE1_DIR" "$STAGE2_DIR"

banner "STAGE 2 START: PUCT-800 Fine-Tune (steps=42001..42840, ep/step=60) -> $STAGE2_DIR"
"$PYTHON_BIN" -m training.cli \
    --game forestshuffle_mix \
    --train-config games/forestshuffle/config/train_puct800_finetune_mix.json \
    --resume "$STAGE2_DIR" \
    --output "$STAGE2_DIR" \
    >"$STAGE2_LOG" 2>&1

banner "ALL 3 STAGES COMPLETE (S0=210, S1=42000, S1+S2=42840)! Final model in $STAGE2_DIR/models/model_latest.onnx"
