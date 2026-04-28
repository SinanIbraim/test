#!/usr/bin/env bash
set -euo pipefail

# Flexible SAFE-MHLB evaluation launcher.
#
# Edit the variables below, then run:
#   bash run/eval_safe_mhlb_flexible.sh
#
# Main control combinations:
#   actor only             -> POLICY_MODE=actor_only   FALLBACK_CONTROLLER=none
#   actor + MPC fallback   -> POLICY_MODE=shielded     FALLBACK_CONTROLLER=mpc
#   actor + nominal backup -> POLICY_MODE=shielded     FALLBACK_CONTROLLER=nominal
#   MPC only               -> POLICY_MODE=fallback_only FALLBACK_CONTROLLER=mpc
#   nominal only           -> POLICY_MODE=fallback_only FALLBACK_CONTROLLER=nominal

ROOT="/home/aida-conv/Desktop/Sinan/Calf_barrier_clean"
cd "$ROOT"

if [ -d "$ROOT/.venv" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

# -----------------------------
# Model selection
# -----------------------------
# Use "latest" to auto-pick the most recently trained model.pt under run/experiments.
MODEL_PATH="${MODEL_PATH:-latest}"
MODEL_PATH="${MODEL_PATH:-/home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments/2026-04-18/safe_mhlb_clean_002_seed203/model.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-}"

# -----------------------------
# Runtime mode
# -----------------------------
# trajectories -> default headless batch trajectories
# live         -> on-screen human rendering
RUN_MODE="${RUN_MODE:-trajectories}"
RENDER_STYLE="${RENDER_STYLE:-default}"  # single, multi, or none (only for live mode)

# -----------------------------
# Control mode
# -----------------------------
POLICY_MODE="${POLICY_MODE:-actor_only}"
FALLBACK_CONTROLLER="${FALLBACK_CONTROLLER:-mpc}"
MPC_USE_GPU="${MPC_USE_GPU:-0}"

# -----------------------------
# Episode termination behavior
# -----------------------------
# checkpoint -> use the setting stored in the model metadata
# true       -> always terminate when entering the bad zone
# false      -> do not terminate on bad-zone entry
TERMINATE_ON_BAD_ZONE_MODE="${TERMINATE_ON_BAD_ZONE_MODE:-false}"
MAX_STEPS="${MAX_STEPS:-2500}"
SEED="${SEED:-42}"

# -----------------------------
# Start generation / initialization
# -----------------------------
# sample_safe_lower      -> random safe starts only below the bad area
# sample_safe_all        -> random safe starts in the whole map
# sample_safe_custom_box -> random safe starts inside the custom box
# grid_safe_lower        -> safe grid starts below the bad area
# grid_safe_all          -> safe grid starts in the whole map
# grid_safe_custom_box   -> safe grid starts inside the custom box
# single_point           -> one fixed start at START_X, START_Y
# click                  -> live-only, choose start by mouse click
START_MODE="${START_MODE:-grid_safe_lower}"
NUM_STARTS="${NUM_STARTS:-30}"
GRID_NX="${GRID_NX:-10}"
GRID_NY="${GRID_NY:-10}"
START_X="${START_X:-0.0}"
START_Y="${START_Y:-0.8}"
BOX_X_MIN="${BOX_X_MIN:--2.75}"
BOX_X_MAX="${BOX_X_MAX:-2.75}"
BOX_Y_MIN="${BOX_Y_MIN:-0.2}"
BOX_Y_MAX="${BOX_Y_MAX:-3.6}"
START_CLEARANCE="${START_CLEARANCE:-0.10}"
START_Y_MARGIN_BELOW_BAD_ZONE="${START_Y_MARGIN_BELOW_BAD_ZONE:-0.10}"

# Spawn dynamics at episode start.
# Use deterministic starts for clean trajectory figures:
#   SPAWN_RANDOM_ANGLE=0
#   SPAWN_VELOCITY_STD=0.0
SPAWN_RANDOM_ANGLE="${SPAWN_RANDOM_ANGLE:-0}"
SPAWN_VELOCITY_STD="${SPAWN_VELOCITY_STD:-0.0}"

# -----------------------------
# Output controls
# -----------------------------
SAVE_JSON="${SAVE_JSON:-1}"
SAVE_PLOT="${SAVE_PLOT:-1}"
PLOT_DPI="${PLOT_DPI:-240}"

# -----------------------------
# Live recording controls
# -----------------------------
# RECORD_LIVE=1 enables training-style GIF recording for live runs.
# The defaults below intentionally limit how much is captured.
RECORD_LIVE="${RECORD_LIVE:-0}"
RECORD_FPS="${RECORD_FPS:-12}"
RECORD_FRAME_SKIP="${RECORD_FRAME_SKIP:-4}"
RECORD_MAX_FRAMES="${RECORD_MAX_FRAMES:-2500}"

PY_ARGS=(
  --seed "$SEED"
  --policy-mode "$POLICY_MODE"
  --fallback-controller "$FALLBACK_CONTROLLER"
  --terminate-on-bad-zone-mode "$TERMINATE_ON_BAD_ZONE_MODE"
  --start-mode "$START_MODE"
  --num-starts "$NUM_STARTS"
  --grid-nx "$GRID_NX"
  --grid-ny "$GRID_NY"
  --start-x "$START_X"
  --start-y "$START_Y"
  --box-x-min "$BOX_X_MIN"
  --box-x-max "$BOX_X_MAX"
  --box-y-min "$BOX_Y_MIN"
  --box-y-max "$BOX_Y_MAX"
  --start-clearance "$START_CLEARANCE"
  --start-y-margin-below-bad-zone "$START_Y_MARGIN_BELOW_BAD_ZONE"
  --spawn-velocity-std "$SPAWN_VELOCITY_STD"
  --max-steps "$MAX_STEPS"
  --render-style "$RENDER_STYLE"
  --record-fps "$RECORD_FPS"
  --record-frame-skip "$RECORD_FRAME_SKIP"
  --record-max-frames "$RECORD_MAX_FRAMES"
  --plot-dpi "$PLOT_DPI"
)

if [ "$MODEL_PATH" != "latest" ]; then
  PY_ARGS+=(--model-path "$MODEL_PATH")
fi

if [ -n "$OUTPUT_DIR" ]; then
  PY_ARGS+=(--output-dir "$OUTPUT_DIR")
fi

if [ "$RUN_MODE" = "live" ]; then
  PY_ARGS+=(--live)
else
  PY_ARGS+=(--no-live)
fi

if [ "$MPC_USE_GPU" = "1" ]; then
  PY_ARGS+=(--mpc-use-gpu)
else
  PY_ARGS+=(--no-mpc-use-gpu)
fi

if [ "$SPAWN_RANDOM_ANGLE" = "1" ]; then
  PY_ARGS+=(--spawn-random-angle)
else
  PY_ARGS+=(--no-spawn-random-angle)
fi

if [ "$SAVE_JSON" = "1" ]; then
  PY_ARGS+=(--save-json)
else
  PY_ARGS+=(--no-save-json)
fi

if [ "$SAVE_PLOT" = "1" ]; then
  PY_ARGS+=(--save-plot)
else
  PY_ARGS+=(--no-save-plot)
fi

if [ "$RECORD_LIVE" = "1" ]; then
  PY_ARGS+=(--record-live)
else
  PY_ARGS+=(--no-record-live)
fi

echo "=================================================================="
echo "[flex-eval] launching flexible SAFE-MHLB evaluation"
echo "[flex-eval] MODEL_PATH=$MODEL_PATH"
echo "[flex-eval] RUN_MODE=$RUN_MODE"
echo "[flex-eval] POLICY_MODE=$POLICY_MODE"
echo "[flex-eval] FALLBACK_CONTROLLER=$FALLBACK_CONTROLLER"
echo "[flex-eval] TERMINATE_ON_BAD_ZONE_MODE=$TERMINATE_ON_BAD_ZONE_MODE"
echo "[flex-eval] START_MODE=$START_MODE"
echo "[flex-eval] NUM_STARTS=$NUM_STARTS"
echo "[flex-eval] MAX_STEPS=$MAX_STEPS"
echo "[flex-eval] RECORD_LIVE=$RECORD_LIVE"
echo "[flex-eval] RECORD_FPS=$RECORD_FPS"
echo "[flex-eval] RECORD_FRAME_SKIP=$RECORD_FRAME_SKIP"
echo "[flex-eval] RECORD_MAX_FRAMES=$RECORD_MAX_FRAMES"
echo "=================================================================="

python -u run/eval_safe_mhlb_flexible.py "${PY_ARGS[@]}"