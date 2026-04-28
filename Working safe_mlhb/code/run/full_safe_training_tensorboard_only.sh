#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/aida-conv/Desktop/Sinan/Calf_barrier_clean"
cd "$ROOT"

if [ -d "$ROOT/.venv" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

SEED="${SEED:-203}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-500000}"
LEARNING_STARTS="${LEARNING_STARTS:-6000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
BUFFER_SIZE="${BUFFER_SIZE:-310000}"
BURN_IN_LEN="${BURN_IN_LEN:-8}"
TRAIN_SEQ_LEN="${TRAIN_SEQ_LEN:-32}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-1500}"
LOG_EVERY="${LOG_EVERY:-200}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-20000}"
LIVE_EVAL_EVERY="${LIVE_EVAL_EVERY:-20000}"
LIVE_EVAL_EPISODES="${LIVE_EVAL_EPISODES:-1}"
LIVE_EVAL_MAX_EPISODE_STEPS="${LIVE_EVAL_MAX_EPISODE_STEPS:-2000}"
EVAL_TIMEOUT="${EVAL_TIMEOUT:-30}"
CURRICULUM_STAGE="${CURRICULUM_STAGE:-safety_first}"
START_BELOW_BAD_ZONE="${START_BELOW_BAD_ZONE:-0}"
START_MARGIN="${START_MARGIN:-0.10}"
STAGE1_FRACTION="${STAGE1_FRACTION:-0.43}"
STAGE2_FRACTION="${STAGE2_FRACTION:-0.71}"
EVAL_CAPTURE_VIDEO="${EVAL_CAPTURE_VIDEO:-1}"
EVAL_CAPTURE_FRAME_SKIP="${EVAL_CAPTURE_FRAME_SKIP:-4}"
ENABLE_TENSORBOARD="${ENABLE_TENSORBOARD:-1}"
FALLBACK_CONTROLLER="${FALLBACK_CONTROLLER:-mpc}"
POLICY_MODE="${POLICY_MODE:-shielded}"

ENABLE_SHIELD="${ENABLE_SHIELD:-1}"
ENABLE_LYAPUNOV="${ENABLE_LYAPUNOV:-1}"
ENABLE_LYAPUNOV_IN_ACTOR="${ENABLE_LYAPUNOV_IN_ACTOR:-1}"
ENABLE_SAFETY="${ENABLE_SAFETY:-0}"
ENABLE_BARRIER="${ENABLE_BARRIER:-1}"
ENABLE_BARRIER_IN_ACTOR="${ENABLE_BARRIER_IN_ACTOR:-1}"
ENABLE_STAGE2_BARRIER_IN_ACTOR="${ENABLE_STAGE2_BARRIER_IN_ACTOR:-1}"
ENABLE_STORE_FALLBACK_TRANSITIONS="${ENABLE_STORE_FALLBACK_TRANSITIONS:-1}"
ENABLE_IMITATION="${ENABLE_IMITATION:-1}"
TERMINATE_ON_BAD_ZONE="${TERMINATE_ON_BAD_ZONE:-1}"

SHIELD_WARMUP_STEPS="${SHIELD_WARMUP_STEPS:-1600}"
SHIELD_RAMP_STEPS="${SHIELD_RAMP_STEPS:-5000}"
MIN_ACTOR_OVERRIDE_PROB="${MIN_ACTOR_OVERRIDE_PROB:-0.10}"
IMITATION_WEIGHT="${IMITATION_WEIGHT:-1.1}"
SEQUENCE_LAMBDA="${SEQUENCE_LAMBDA:-0.9}"
TARGET_C="${TARGET_C:-0.10}"
FIXED_LAMBDA_B="${FIXED_LAMBDA_B:-0.5}"
SAFETY_THRESHOLD_H1="${SAFETY_THRESHOLD_H1:-0.10}"
SAFETY_THRESHOLD_H4="${SAFETY_THRESHOLD_H4:-0.12}"
SAFETY_THRESHOLD_H8="${SAFETY_THRESHOLD_H8:-0.15}"
BARRIER_THRESHOLD_H1="${BARRIER_THRESHOLD_H1:-0.15}"
BARRIER_THRESHOLD_H4="${BARRIER_THRESHOLD_H4:-0.10}"
BARRIER_THRESHOLD_H8="${BARRIER_THRESHOLD_H8:-0.06}"
BARRIER_MARGIN_FLOOR="${BARRIER_MARGIN_FLOOR:-0.10}"

ENV_REWARD_TIME_PENALTY="${ENV_REWARD_TIME_PENALTY:-0.03}"
ENV_REWARD_PROGRESS_WEIGHT="${ENV_REWARD_PROGRESS_WEIGHT:-2.0}"
ENV_REWARD_GOAL_CLOSENESS_WEIGHT="${ENV_REWARD_GOAL_CLOSENESS_WEIGHT:-1.0}"
ENV_REWARD_SUCCESS_BONUS="${ENV_REWARD_SUCCESS_BONUS:-350.0}"
ENV_REWARD_BAD_ZONE_PENALTY="${ENV_REWARD_BAD_ZONE_PENALTY:-5.2}"
ENV_REWARD_UNSAFE_TERMINAL_PENALTY="${ENV_REWARD_UNSAFE_TERMINAL_PENALTY:-70.0}"
ENV_REWARD_CONTROL_PENALTY="${ENV_REWARD_CONTROL_PENALTY:-0.01}"
ENV_REWARD_OBSTACLE_PROXIMITY_WEIGHT="${ENV_REWARD_OBSTACLE_PROXIMITY_WEIGHT:-1.2}"
ENV_REWARD_OBSTACLE_PROXIMITY_RADIUS="${ENV_REWARD_OBSTACLE_PROXIMITY_RADIUS:-0.08}"
ENV_REWARD_CLEARANCE_WEIGHT="${ENV_REWARD_CLEARANCE_WEIGHT:-1.9}"
ENV_REWARD_CLEARANCE_FOCUS_RADIUS="${ENV_REWARD_CLEARANCE_FOCUS_RADIUS:-0.27}"
ENV_REWARD_BORDER_PENALTY="${ENV_REWARD_BORDER_PENALTY:-0.25}"

MPC_HORIZON="${MPC_HORIZON:-10}"
MPC_N_SAMPLES="${MPC_N_SAMPLES:-500}"
MPC_PLAN_STEP_MULTIPLIER="${MPC_PLAN_STEP_MULTIPLIER:-6}"
MPC_SAFE_MARGIN="${MPC_SAFE_MARGIN:-0.08}"
MPC_HIGH_COST_PENALTY="${MPC_HIGH_COST_PENALTY:-100000}"
MPC_BORDER_HIT_PENALTY="${MPC_BORDER_HIT_PENALTY:-400}"
MPC_BORDER_SOFT_PENALTY="${MPC_BORDER_SOFT_PENALTY:-80}"

CUDA_INFO="$(python - <<'PY'
import torch
if torch.cuda.is_available():
    print(f"CUDA active on {torch.cuda.get_device_name(0)}")
else:
    raise SystemExit("CUDA unavailable")
PY
)"

STAGE_BOUNDS="$(python - <<PY
total = int(${TOTAL_TIMESTEPS})
stage1 = max(1, min(int(total * float(${STAGE1_FRACTION})), total))
stage2 = max(stage1 + 1, min(int(total * float(${STAGE2_FRACTION})), total)) if total > 1 else total
print(f"stage1=[1,{stage1}] stage2=[{stage1 + 1},{stage2}] stage3=[{stage2 + 1},{total}]")
PY
)"

SESSION_STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="$ROOT/run/session_logs/$SESSION_STAMP"
mkdir -p "$LOG_DIR"
TRAIN_LOG="$LOG_DIR/full_train.log"

COMMON_TRAIN_ARGS=(
  --seed "$SEED"
  --method-preset shield_heavy
  --fallback-controller "$FALLBACK_CONTROLLER"
  --curriculum-stage "$CURRICULUM_STAGE"
  --stage1-fraction "$STAGE1_FRACTION"
  --stage2-fraction "$STAGE2_FRACTION"
  --start-y-margin-below-bad-zone "$START_MARGIN"
  --shield-warmup-steps "$SHIELD_WARMUP_STEPS"
  --shield-ramp-steps "$SHIELD_RAMP_STEPS"
  --min-actor-override-prob "$MIN_ACTOR_OVERRIDE_PROB"
  --imitation-weight "$IMITATION_WEIGHT"
  --sequence-lambda "$SEQUENCE_LAMBDA"
  --target-c "$TARGET_C"
  --fixed-lambda-b "$FIXED_LAMBDA_B"
  --safety-threshold-h1 "$SAFETY_THRESHOLD_H1"
  --safety-threshold-h4 "$SAFETY_THRESHOLD_H4"
  --safety-threshold-h8 "$SAFETY_THRESHOLD_H8"
  --barrier-threshold-h1 "$BARRIER_THRESHOLD_H1"
  --barrier-threshold-h4 "$BARRIER_THRESHOLD_H4"
  --barrier-threshold-h8 "$BARRIER_THRESHOLD_H8"
  --barrier-margin-floor "$BARRIER_MARGIN_FLOOR"
  --env-reward-time-penalty "$ENV_REWARD_TIME_PENALTY"
  --env-reward-progress-weight "$ENV_REWARD_PROGRESS_WEIGHT"
  --env-reward-goal-closeness-weight "$ENV_REWARD_GOAL_CLOSENESS_WEIGHT"
  --env-reward-success-bonus "$ENV_REWARD_SUCCESS_BONUS"
  --env-reward-bad-zone-penalty "$ENV_REWARD_BAD_ZONE_PENALTY"
  --env-reward-unsafe-terminal-penalty "$ENV_REWARD_UNSAFE_TERMINAL_PENALTY"
  --env-reward-control-penalty "$ENV_REWARD_CONTROL_PENALTY"
  --env-reward-obstacle-proximity-weight "$ENV_REWARD_OBSTACLE_PROXIMITY_WEIGHT"
  --env-reward-obstacle-proximity-radius "$ENV_REWARD_OBSTACLE_PROXIMITY_RADIUS"
  --env-reward-clearance-weight "$ENV_REWARD_CLEARANCE_WEIGHT"
  --env-reward-clearance-focus-radius "$ENV_REWARD_CLEARANCE_FOCUS_RADIUS"
  --env-reward-border-penalty "$ENV_REWARD_BORDER_PENALTY"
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
  --eval-policy-mode "$POLICY_MODE"
  --render-style default
  --cuda
)

if [ "$ENABLE_SHIELD" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--shield-enabled)
else
  COMMON_TRAIN_ARGS+=(--no-shield-enabled)
fi

if [ "$ENABLE_LYAPUNOV" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--lyapunov-enabled)
else
  COMMON_TRAIN_ARGS+=(--no-lyapunov-enabled)
fi

if [ "$ENABLE_LYAPUNOV_IN_ACTOR" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--lyapunov-in-actor)
else
  COMMON_TRAIN_ARGS+=(--no-lyapunov-in-actor)
fi

if [ "$ENABLE_SAFETY" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--safety-enabled)
else
  COMMON_TRAIN_ARGS+=(--no-safety-enabled)
fi

if [ "$ENABLE_BARRIER" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--barrier-enabled)
else
  COMMON_TRAIN_ARGS+=(--no-barrier-enabled)
fi

if [ "$ENABLE_BARRIER_IN_ACTOR" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--barrier-in-actor)
else
  COMMON_TRAIN_ARGS+=(--no-barrier-in-actor)
fi

if [ "$ENABLE_STAGE2_BARRIER_IN_ACTOR" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--stage2-barrier-in-actor)
else
  COMMON_TRAIN_ARGS+=(--no-stage2-barrier-in-actor)
fi

if [ "$ENABLE_STORE_FALLBACK_TRANSITIONS" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--store-fallback-transitions)
else
  COMMON_TRAIN_ARGS+=(--no-store-fallback-transitions)
fi

if [ "$ENABLE_IMITATION" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--imitation-enabled)
else
  COMMON_TRAIN_ARGS+=(--no-imitation-enabled)
fi

if [ "$TERMINATE_ON_BAD_ZONE" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--terminate-on-bad-zone)
else
  COMMON_TRAIN_ARGS+=(--no-terminate-on-bad-zone)
fi

if [ "$START_BELOW_BAD_ZONE" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--start-below-bad-zone)
fi

if [ "$EVAL_CAPTURE_VIDEO" = "1" ]; then
  COMMON_TRAIN_ARGS+=(--eval-capture-video --eval-capture-frame-skip "$EVAL_CAPTURE_FRAME_SKIP")
fi

if [ "$ENABLE_TENSORBOARD" != "1" ]; then
  COMMON_TRAIN_ARGS+=(--no-tensorboard)
fi

echo "=================================================================="
echo "[tensorboard-run] starting long safe training run (tensorboard only)"
echo "[tensorboard-run] session logs: $LOG_DIR"
echo "[tensorboard-run] training log: $TRAIN_LOG"
echo "[tensorboard-run] live visualization: disabled"
echo "[tensorboard-run] live plot sidecar: disabled"
echo "[tensorboard-run] $CUDA_INFO"
echo "[tensorboard-run] $STAGE_BOUNDS"
echo "[tensorboard-run] eval/video cadence: every $LIVE_EVAL_EVERY steps"
echo "=================================================================="
if [ "$ENABLE_TENSORBOARD" = "1" ]; then
  echo "[tensorboard-run] tensorboard command: tensorboard --logdir $ROOT/run/experiments"
fi

python -u run/train_safe_mhlb.py "${COMMON_TRAIN_ARGS[@]}" 2>&1 | tee "$TRAIN_LOG"

RUN_DIR="$(grep -oP 'run_dir=\K\S+' "$TRAIN_LOG" | tail -n 1 || true)"
MODEL_PATH="$(grep -oP 'model_path=\K\S+' "$TRAIN_LOG" | tail -n 1 || true)"

if [ -z "$RUN_DIR" ] || [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
  echo "[tensorboard-run] ERROR: could not locate the trained model path from $TRAIN_LOG"
  exit 1
fi

echo "[tensorboard-run] training completed"
echo "[tensorboard-run] run_dir: $RUN_DIR"
echo "[tensorboard-run] model_path: $MODEL_PATH"

EVAL_LOG="$RUN_DIR/eval_after_train.log"
python -u run/eval_safe_mhlb.py "$MODEL_PATH" \
  --policy-mode "$POLICY_MODE" \
  --fallback-controller "$FALLBACK_CONTROLLER" \
  --grid-nx 7 \
  --grid-ny 7 \
  --timeout "$EVAL_TIMEOUT" 2>&1 | tee "$EVAL_LOG"

echo "[tensorboard-run] complete"
echo "[tensorboard-run] inspect: $RUN_DIR"