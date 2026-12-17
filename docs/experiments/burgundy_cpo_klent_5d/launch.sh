#!/usr/bin/env bash
set -eo pipefail
export PATH=/root/miniconda3/bin:$PATH
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export DINO_PREFER_FP16=1
export DINO_DISABLE_CUDA_GRAPH=1
export DINO_EVAL_CACHE_MAX=128
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONPATH=/root/autodl-tmp/DinoBoard_opt3
TRAIN_DEVS=${TRAIN_DEVS:-0,1,2}
SELFPLAY_DEVS=${SELFPLAY_DEVS:-3}
RUN_DIR=/root/autodl-tmp/runs/burgundy_cpo_klent_5d
cd /root/autodl-tmp/DinoBoard_opt3
source scripts/gpu_env.sh || true

RESUME_ARGS=()
if [ -f "$RUN_DIR/checkpoint.pt" ]; then
  RESUME_ARGS=(--resume "$RUN_DIR")
fi

nohup python -u -m training.cli \
  --game burgundy \
  --train-config "$RUN_DIR/train_cpo_klent_5d.json" \
  "${RESUME_ARGS[@]}" \
  --output "$RUN_DIR" \
  --providers cuda,cpu \
  --train-devices "$TRAIN_DEVS" \
  --devices "$SELFPLAY_DEVS" \
  >> "$RUN_DIR/console.log" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$RUN_DIR/train.pid"
echo "Launched burgundy_cpo_klent_5d PID=$PID train=$TRAIN_DEVS selfplay=$SELFPLAY_DEVS resume=${RESUME_ARGS[*]:-fresh}"
