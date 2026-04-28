#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/aida-conv/Desktop/Sinan/Calf_barrier_clean"
cd "$ROOT"

if [ -d "$ROOT/.venv" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

SEED="${SEED:-202}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-300000}"
LEARNING_STARTS="${LEARNING_STARTS:-2000}"
BATCH_SIZE="${BATCH_SIZE:-64}"
BUFFER_SIZE="${BUFFER_SIZE:-100000}"
BURN_IN_LEN="${BURN_IN_LEN:-8}"
TRAIN_SEQ_LEN="${TRAIN_SEQ_LEN:-16}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-1500}"
LOG_EVERY="${LOG_EVERY:-200}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-5000}"
LIVE_EVAL_EVERY="${LIVE_EVAL_EVERY:-20000}"
LIVE_EVAL_EPISODES="${LIVE_EVAL_EPISODES:-1}"
LIVE_EVAL_MAX_EPISODE_STEPS="${LIVE_EVAL_MAX_EPISODE_STEPS:-1500}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-20}"
FINAL_VIS_TIMEOUT="${FINAL_VIS_TIMEOUT:-12}"
CURRICULUM_STAGE="${CURRICULUM_STAGE:-safety_first}"
START_MARGIN="${START_MARGIN:-0.10}"
TRAIN_RENDER_STYLE="${TRAIN_RENDER_STYLE:-default}"
TRAIN_RENDER_EVERY_N_STEPS="${TRAIN_RENDER_EVERY_N_STEPS:-10}"
LIVE_EVAL_RENDER_STYLE="${LIVE_EVAL_RENDER_STYLE:-default}"
ENABLE_LIVE_PLOT="${ENABLE_LIVE_PLOT:-1}"
ENABLE_TENSORBOARD="${ENABLE_TENSORBOARD:-1}"

SESSION_STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="$ROOT/run/session_logs/$SESSION_STAMP"
mkdir -p "$LOG_DIR"
TRAIN_LOG="$LOG_DIR/full_train.log"

RENDER_ARGS=()
if [ -n "${DISPLAY:-}" ]; then
  RENDER_ARGS=(--train-render-enabled --train-render-style "$TRAIN_RENDER_STYLE" --train-render-every-n-steps "$TRAIN_RENDER_EVERY_N_STEPS")
else
  echo "[full-run] DISPLAY is not set, so live training visualization is disabled for this shell session."
fi

LIVE_EVAL_RENDER_ARGS=()
if [ -n "${DISPLAY:-}" ]; then
  LIVE_EVAL_RENDER_ARGS=(--eval-render-enabled --eval-render-style "$LIVE_EVAL_RENDER_STYLE")
fi

COMMON_TRAIN_ARGS=(
  --seed "$SEED"
  --method-preset shield_heavy
  --fallback-controller mpc
  --shield-enabled
  --lyapunov-enabled
  --lyapunov-in-actor
  --no-safety-enabled
  --barrier-enabled
  --barrier-in-actor
  --stage2-barrier-in-actor
  --store-fallback-transitions
  --curriculum-stage "$CURRICULUM_STAGE"
  --start-below-bad-zone
  --start-y-margin-below-bad-zone "$START_MARGIN"
  --total-timesteps "$TOTAL_TIMESTEPS"
  --learning-starts "$LEARNING_STARTS"
  --batch-size "$BATCH_SIZE"
  --buffer-size "$BUFFER_SIZE"
  --burn-in-len "$BURN_IN_LEN"
  --train-seq-len "$TRAIN_SEQ_LEN"
  --max-episode-steps "$MAX_EPISODE_STEPS"
  --log-every "$LOG_EVERY"
  --checkpoint-every "$CHECKPOINT_EVERY"
  --eval-every "$LIVE_EVAL_EVERY"
  --eval-episodes "$LIVE_EVAL_EPISODES"
  --eval-max-episode-steps "$LIVE_EVAL_MAX_EPISODE_STEPS"
  --eval-policy-mode shielded
  --render-style default
  #--no-cuda
)

if [ "$ENABLE_TENSORBOARD" != "1" ]; then
  COMMON_TRAIN_ARGS+=(--no-tensorboard)
fi

echo "=================================================================="
echo "[full-run] starting full safe training run"
echo "[full-run] session logs: $LOG_DIR"
echo "[full-run] training log: $TRAIN_LOG"
echo "=================================================================="
if [ "$ENABLE_TENSORBOARD" = "1" ]; then
  echo "[full-run] tensorboard command: tensorboard --logdir $ROOT/run/experiments"
fi

PLOT_PID=""
if [ "$ENABLE_LIVE_PLOT" = "1" ]; then
  (
    while true; do
      sleep 60
      RUN_DIR_CANDIDATE="$(grep -oP 'run_dir=\K\S+' "$TRAIN_LOG" | tail -n 1 || true)"
      if [ -n "$RUN_DIR_CANDIDATE" ] && [ -f "$RUN_DIR_CANDIDATE/train_metrics.csv" ]; then
        PYTHONPATH="$ROOT" python - <<'PY' "$RUN_DIR_CANDIDATE/train_metrics.csv" "$RUN_DIR_CANDIDATE/live_training_plot.png" "$RUN_DIR_CANDIDATE/live_eval.csv" "$RUN_DIR_CANDIDATE/live_eval_summary.png"
from pathlib import Path
import sys
from utils.plotting import plot_live_eval_csv, plot_training_csv

csv_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])
eval_csv_path = Path(sys.argv[3])
eval_out_path = Path(sys.argv[4])
try:
    if csv_path.exists() and csv_path.stat().st_size > 0:
        plot_training_csv(csv_path, out_path)
    if eval_csv_path.exists() and eval_csv_path.stat().st_size > 0:
        plot_live_eval_csv(eval_csv_path, eval_out_path)
except Exception:
    pass
PY
      fi
    done
  ) &
  PLOT_PID="$!"
fi

python -u run/train_safe_mhlb.py "${COMMON_TRAIN_ARGS[@]}" "${RENDER_ARGS[@]}" "${LIVE_EVAL_RENDER_ARGS[@]}" 2>&1 | tee "$TRAIN_LOG"

if [ -n "$PLOT_PID" ]; then
  kill "$PLOT_PID" >/dev/null 2>&1 || true
fi

RUN_DIR="$(grep -oP 'run_dir=\K\S+' "$TRAIN_LOG" | tail -n 1 || true)"
MODEL_PATH="$(grep -oP 'model_path=\K\S+' "$TRAIN_LOG" | tail -n 1 || true)"

if [ -z "$RUN_DIR" ] || [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
  echo "[full-run] ERROR: could not locate the trained model path from $TRAIN_LOG"
  exit 1
fi

echo "[full-run] training completed"
echo "[full-run] run_dir: $RUN_DIR"
echo "[full-run] model_path: $MODEL_PATH"

EVAL_LOG="$RUN_DIR/eval_after_train.log"
python -u run/eval_safe_mhlb.py "$MODEL_PATH" \
  --policy-mode shielded \
  --fallback-controller mpc \
  --grid-nx 7 \
  --grid-ny 7 \
  --timeout "$EVAL_TIMEOUT" 2>&1 | tee "$EVAL_LOG"

if [ -n "${DISPLAY:-}" ]; then
  echo "[full-run] launching final human visualization"
  python -u run/visualize_safe_mhlb.py "$MODEL_PATH" \
    --policy-mode shielded \
    --fallback-controller mpc \
    --timeout "$FINAL_VIS_TIMEOUT"
fi

echo "[full-run] complete"
echo "[full-run] inspect: $RUN_DIR"