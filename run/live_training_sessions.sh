#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/aida-conv/Desktop/Sinan/Calf_barrier_clean"
cd "$ROOT"

if [ -d "$ROOT/.venv" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

MODE="${1:-quick}"
SESSION_STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="$ROOT/run/session_logs/$SESSION_STAMP"
mkdir -p "$LOG_DIR"

case "$MODE" in
  quick)
    TOTAL_TIMESTEPS=1500
    LEARNING_STARTS=100
    BATCH_SIZE=16
    BUFFER_SIZE=4096
    BURN_IN_LEN=4
    TRAIN_SEQ_LEN=8
    LOG_EVERY=100
    CHECKPOINT_EVERY=1500
    ;;
  medium)
    TOTAL_TIMESTEPS=6000
    LEARNING_STARTS=500
    BATCH_SIZE=32
    BUFFER_SIZE=12000
    BURN_IN_LEN=8
    TRAIN_SEQ_LEN=16
    LOG_EVERY=200
    CHECKPOINT_EVERY=3000
    ;;
  long)
    TOTAL_TIMESTEPS=12000
    LEARNING_STARTS=1000
    BATCH_SIZE=64
    BUFFER_SIZE=24000
    BURN_IN_LEN=8
    TRAIN_SEQ_LEN=24
    LOG_EVERY=250
    CHECKPOINT_EVERY=4000
    ;;
  *)
    echo "Unknown mode: $MODE"
    echo "Usage: bash run/live_training_sessions.sh [quick|medium|long]"
    exit 1
    ;;
esac

COMMON_ARGS=(
  --total-timesteps "$TOTAL_TIMESTEPS"
  --learning-starts "$LEARNING_STARTS"
  --batch-size "$BATCH_SIZE"
  --buffer-size "$BUFFER_SIZE"
  --burn-in-len "$BURN_IN_LEN"
  --train-seq-len "$TRAIN_SEQ_LEN"
  --log-every "$LOG_EVERY"
  --checkpoint-every "$CHECKPOINT_EVERY"
  --eval-every 999999
  --no-tensorboard
  --no-cuda
)

run_session() {
  local name="$1"
  shift
  echo
  echo "=================================================================="
  echo "[live-training] starting session: $name"
  echo "[live-training] logs: $LOG_DIR/$name.log"
  echo "[live-training] command: python -u run/train_safe_mhlb.py ${COMMON_ARGS[*]} $*"
  echo "=================================================================="
  python -u run/train_safe_mhlb.py "${COMMON_ARGS[@]}" "$@" 2>&1 | tee "$LOG_DIR/$name.log"
}

run_session \
  stage1_actor_only \
  --seed 1 \
  --fallback-controller none \
  --no-shield-enabled \
  --no-lyapunov-enabled \
  --safety-enabled \
  --no-barrier-enabled

run_session \
  shield_nominal \
  --seed 2 \
  --fallback-controller nominal \
  --shield-enabled \
  --no-lyapunov-enabled \
  --safety-enabled \
  --no-barrier-enabled

run_session \
  stage3_refine \
  --seed 3 \
  --fallback-controller none \
  --no-shield-enabled \
  --lyapunov-enabled \
  --lyapunov-in-actor \
  --safety-enabled \
  --no-barrier-enabled \
  --method-preset legacy_full

echo
echo "[live-training] all sessions finished"
echo "[live-training] session logs saved under: $LOG_DIR"