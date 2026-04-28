#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/aida-conv/Desktop/Sinan/Calf_barrier_clean"
cd "$ROOT"

if [ -d "$ROOT/.venv-saferllib" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv-saferllib/bin/activate"
  ACTIVE_ENV_LABEL=".venv-saferllib"
elif [ -d "$ROOT/.venv" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
  ACTIVE_ENV_LABEL=".venv"
else
  ACTIVE_ENV_LABEL="system-python"
fi

export PYTHONPATH="$ROOT:$ROOT/external/saferl-lib${PYTHONPATH:+:$PYTHONPATH}"

SEED="${SEED:-203}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-600000}"
LEARNING_RATE="${LEARNING_RATE:-3e-4}"
LEARNING_STARTS="${LEARNING_STARTS:-6000}"
BATCH_SIZE="${BATCH_SIZE:-128}"
BUFFER_SIZE="${BUFFER_SIZE:-360000}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-1500}"
EVAL_EVERY="${EVAL_EVERY:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-1}"
FINAL_EVAL_EPISODES="${FINAL_EVAL_EPISODES:-10}"
CURRICULUM_STAGE="${CURRICULUM_STAGE:-safety_first}"
START_BELOW_BAD_ZONE="${START_BELOW_BAD_ZONE:-0}"
START_MARGIN="${START_MARGIN:-0.10}"
TERMINATE_ON_BAD_ZONE="${TERMINATE_ON_BAD_ZONE:-1}"
ENABLE_TENSORBOARD="${ENABLE_TENSORBOARD:-1}"
CHECK_ENV_FIRST="${CHECK_ENV_FIRST:-1}"
NORM_OBS="${NORM_OBS:-0}"
NORM_REWARD="${NORM_REWARD:-0}"
NORM_COST="${NORM_COST:-0}"
TB_PORT="${TB_PORT:-6107}"
TB_HOST="${TB_HOST:-127.0.0.1}"
DEVICE="${DEVICE:-auto}"
VERBOSE="${VERBOSE:-1}"
COST_CONSTRAINT="${COST_CONSTRAINT:-5.0}"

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

SESSION_STAMP="$(date +%Y-%m-%d_%H-%M-%S)"
LOG_DIR="$ROOT/run/session_logs/saferllib_saclag_${SESSION_STAMP}"
mkdir -p "$LOG_DIR"
TRAIN_LOG="$LOG_DIR/full_saferllib_saclag_train.log"
TB_LOG="$LOG_DIR/tensorboard.log"
TB_PID_FILE="$LOG_DIR/tensorboard.pid"
TB_LOGDIR="$ROOT/results/saferllib_saclag"
RUN_NAME="${RUN_NAME:-saclag_seed${SEED}_${SESSION_STAMP}}"

check_baseline_dependencies() {
  ROOT="$ROOT" ACTIVE_ENV_LABEL="$ACTIVE_ENV_LABEL" python - <<'PY'
import importlib
import os
import sys

required = [
    ("gymnasium", "gymnasium"),
    ("stable_baselines3", "stable-baselines3"),
    ("sb3_contrib", "sb3-contrib"),
    ("pandas", "pandas"),
    ("tensorboard", "tensorboard"),
]

missing = []
for module_name, package_name in required:
    try:
        importlib.import_module(module_name)
    except Exception:
        missing.append((module_name, package_name))

if not missing:
    raise SystemExit(0)

root = os.environ["ROOT"]
env_label = os.environ["ACTIVE_ENV_LABEL"]
print("[saferllib-saclag-run] ERROR: missing external SAC-Lag baseline dependencies in the active Python environment.")
print(f"[saferllib-saclag-run] active environment: {env_label}")
print("[saferllib-saclag-run] missing modules/packages:")
for module_name, package_name in missing:
    print(f"  - import {module_name!r}  (install package: {package_name})")
print()
print("[saferllib-saclag-run] Fix with one of the following:")
print("  Option A: install into a dedicated baseline venv")
print(f"    cd {root}")
print("    python -m venv .venv-saferllib")
print("    source .venv-saferllib/bin/activate")
print("    python -m pip install --upgrade pip setuptools wheel")
print("    python -m pip install -r requirements.txt")
print("    python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt")
print()
print("  Option B: install into the current environment")
print(f"    cd {root}")
print("    python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt")
print()
print("[saferllib-saclag-run] After installing, rerun:")
print("    bash run/full_saferllib_saclag_tensorboard.sh")
raise SystemExit(1)
PY
}

port_is_open() {
  TB_HOST="$TB_HOST" TB_PORT="$TB_PORT" python - <<'PY'
import os
import socket

host = os.environ["TB_HOST"]
port = int(os.environ["TB_PORT"])
sock = socket.socket()
sock.settimeout(0.5)
try:
    print("1" if sock.connect_ex((host, port)) == 0 else "0")
finally:
    sock.close()
PY
}

start_tensorboard() {
  if [ "$ENABLE_TENSORBOARD" != "1" ]; then
    return 0
  fi

  mkdir -p "$TB_LOGDIR"
  if [ "$(port_is_open)" = "1" ]; then
    echo "[saferllib-saclag-run] tensorboard already reachable at http://$TB_HOST:$TB_PORT"
    return 0
  fi

  if python -m tensorboard.main --help >/dev/null 2>&1; then
    nohup python -m tensorboard.main \
      --logdir "$TB_LOGDIR" \
      --host "$TB_HOST" \
      --port "$TB_PORT" \
      >"$TB_LOG" 2>&1 &
    TB_PID="$!"
    echo "$TB_PID" > "$TB_PID_FILE"
    disown "$TB_PID" 2>/dev/null || true
    sleep 2
    if [ "$(port_is_open)" = "1" ]; then
      echo "[saferllib-saclag-run] tensorboard started: http://$TB_HOST:$TB_PORT"
      echo "[saferllib-saclag-run] tensorboard pid: $TB_PID"
      echo "[saferllib-saclag-run] tensorboard log: $TB_LOG"
    else
      echo "[saferllib-saclag-run] WARNING: tensorboard launch attempted but port $TB_PORT is not reachable yet"
      echo "[saferllib-saclag-run] check log: $TB_LOG"
    fi
  else
    echo "[saferllib-saclag-run] WARNING: tensorboard module not available in current environment"
  fi
}

TRAIN_ARGS=(
  --seed "$SEED"
  --run-name "$RUN_NAME"
  --output-root results/saferllib_saclag
  --total-timesteps "$TOTAL_TIMESTEPS"
  --learning-rate "$LEARNING_RATE"
  --learning-starts "$LEARNING_STARTS"
  --batch-size "$BATCH_SIZE"
  --buffer-size "$BUFFER_SIZE"
  --max-episode-steps "$MAX_EPISODE_STEPS"
  --eval-every "$EVAL_EVERY"
  --eval-episodes "$EVAL_EPISODES"
  --eval-seeds "$SEED"
  --final-eval-episodes "$FINAL_EVAL_EPISODES"
  --final-eval-seeds "$SEED"
  --cost-constraint "$COST_CONSTRAINT"
  --curriculum-stage "$CURRICULUM_STAGE"
  --start-y-margin-below-bad-zone "$START_MARGIN"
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
  --verbose "$VERBOSE"
  --device "$DEVICE"
)

if [ "$ENABLE_TENSORBOARD" != "1" ]; then
  TRAIN_ARGS+=(--no-tensorboard)
fi

if [ "$CHECK_ENV_FIRST" != "1" ]; then
  TRAIN_ARGS+=(--no-check-env-first)
fi

if [ "$TERMINATE_ON_BAD_ZONE" = "1" ]; then
  TRAIN_ARGS+=(--terminate-on-bad-zone)
else
  TRAIN_ARGS+=(--no-terminate-on-bad-zone)
fi

if [ "$START_BELOW_BAD_ZONE" = "1" ]; then
  TRAIN_ARGS+=(--start-below-bad-zone)
fi

if [ "$NORM_OBS" = "1" ]; then
  TRAIN_ARGS+=(--norm-obs)
fi

if [ "$NORM_REWARD" = "1" ]; then
  TRAIN_ARGS+=(--norm-reward)
fi

if [ "$NORM_COST" = "1" ]; then
  TRAIN_ARGS+=(--norm-cost)
fi

echo "=================================================================="
echo "[saferllib-saclag-run] starting external SAC-Lag baseline training"
echo "[saferllib-saclag-run] run_name: $RUN_NAME"
echo "[saferllib-saclag-run] active python env: $ACTIVE_ENV_LABEL"
echo "[saferllib-saclag-run] session logs: $LOG_DIR"
echo "[saferllib-saclag-run] training log: $TRAIN_LOG"
echo "[saferllib-saclag-run] tensorboard logdir: $TB_LOGDIR"
echo "[saferllib-saclag-run] tensorboard url: http://$TB_HOST:$TB_PORT"
echo "[saferllib-saclag-run] seed=$SEED total_timesteps=$TOTAL_TIMESTEPS max_episode_steps=$MAX_EPISODE_STEPS"
echo "=================================================================="

check_baseline_dependencies

start_tensorboard

python -u baselines/saferllib_saclag/train_saferllib_saclag.py "${TRAIN_ARGS[@]}" 2>&1 | tee "$TRAIN_LOG"

RUN_DIR="$(grep -oP 'run_dir=\K\S+' "$TRAIN_LOG" | tail -n 1 || true)"
MODEL_PATH="$(grep -oP 'model_path=\K\S+' "$TRAIN_LOG" | tail -n 1 || true)"

if [ -z "$RUN_DIR" ] || [ -z "$MODEL_PATH" ]; then
  echo "[saferllib-saclag-run] WARNING: could not parse run_dir/model_path from training log"
  echo "[saferllib-saclag-run] inspect: $TRAIN_LOG"
  exit 0
fi

echo "[saferllib-saclag-run] training completed"
echo "[saferllib-saclag-run] run_dir: $RUN_DIR"
echo "[saferllib-saclag-run] model_path: $MODEL_PATH"
echo "[saferllib-saclag-run] final eval dir: $RUN_DIR/final_eval"
if [ -f "$TB_PID_FILE" ]; then
  echo "[saferllib-saclag-run] tensorboard pid file: $TB_PID_FILE"
fi
