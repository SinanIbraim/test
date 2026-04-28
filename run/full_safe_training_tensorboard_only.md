# Long safe training runner — tensorboard only

This runner is the editable, no-live-visualization variant for long CALF-style safe training:

- script: `run/full_safe_training_tensorboard_only.sh`
- method preset: `shield_heavy`
- curriculum: `safety_first`
- fallback: `mpc`
- Lyapunov critic: enabled
- barrier critic: enabled
- actor-side Lyapunov/barrier shaping: enabled
- safety critic: disabled by default
- imitation from fallback/MPC interventions: enabled by default
- terminate on bad zone: enabled by default
- Lyapunov-in-actor: disabled by default in this runner
- GPU-first execution with CUDA preflight
- headless rollout snapshots saved during periodic evaluation
- stronger avoidance-first MPC fallback aligned more closely with `simple_MPC_ru.py`

## What is disabled

For this runner, the following are intentionally disabled:

- no live training render
- no live eval render
- no live PNG plotting sidecar
- no final human visualization window

TensorBoard is kept enabled by default.

## Default 150k GPU run settings

- `SEED=202`
- `TOTAL_TIMESTEPS=150000`
- `LEARNING_STARTS=5000`
- `BATCH_SIZE=64`
- `BUFFER_SIZE=300000`
- `BURN_IN_LEN=8`
- `TRAIN_SEQ_LEN=24`
- `CHECKPOINT_EVERY=20000`
- `LIVE_EVAL_EVERY=20000`
- `STAGE1_FRACTION=0.333333`
- `STAGE2_FRACTION=0.666667`
- `EVAL_CAPTURE_VIDEO=1`
- `EVAL_CAPTURE_FRAME_SKIP=4`
- `FALLBACK_CONTROLLER=mpc`
- `ENABLE_SAFETY=0`
- `ENABLE_BARRIER=1`
- `ENABLE_IMITATION=1`
- `TERMINATE_ON_BAD_ZONE=1`
- `SHIELD_WARMUP_STEPS=0`
- `SHIELD_RAMP_STEPS=5000`
- `IMITATION_WEIGHT=1.0`
- `ENV_REWARD_PROGRESS_WEIGHT=3.0`
- `ENV_REWARD_SUCCESS_BONUS=25.0`
- `ENV_REWARD_UNSAFE_TERMINAL_PENALTY=40.0`
- `ENV_REWARD_CLEARANCE_WEIGHT=4.0`
- `ENV_REWARD_CLEARANCE_FOCUS_RADIUS=0.75`

This gives an approximately equal three-stage split:

- stage 1: `1 .. 50000`
- stage 2: `50001 .. 100000`
- stage 3: `100001 .. 150000`

## Usage

Run with defaults:

```bash
bash run/full_safe_training_tensorboard_only.sh
```

Run with overrides:

```bash
TOTAL_TIMESTEPS=2000000 SEED=303 bash run/full_safe_training_tensorboard_only.sh
```

Important shell note:

- if you split a command across lines with `\`, the backslash must be the **last** character on the line,
- do **not** type `\ ` with a space after it,
- the safest multiline form is to use `env \` and then list variables below.

## Main controls you can edit quickly

You can control this runner either by:

1. editing the default variable values at the top of `run/full_safe_training_tensorboard_only.sh`, or
2. overriding them from the shell when you launch the script.

### Core training scale

- `TOTAL_TIMESTEPS`
- `LEARNING_STARTS`
- `BATCH_SIZE`
- `BUFFER_SIZE`
- `BURN_IN_LEN`
- `TRAIN_SEQ_LEN`
- `MAX_EPISODE_STEPS=2000`
- `LOG_EVERY`
- `CHECKPOINT_EVERY`

### Evaluation cadence

- `LIVE_EVAL_EVERY`
- `LIVE_EVAL_EPISODES`
- `LIVE_EVAL_MAX_EPISODE_STEPS`
- `EVAL_TIMEOUT`
- `EVAL_CAPTURE_VIDEO`
- `EVAL_CAPTURE_FRAME_SKIP`
- `POLICY_MODE`

### Shield / fallback setup

- `FALLBACK_CONTROLLER` → `none`, `nominal`, or `mpc`
- `ENABLE_SHIELD` → `1` or `0`
- `ENABLE_LYAPUNOV` → `1` or `0`
- `ENABLE_LYAPUNOV_IN_ACTOR` → `1` or `0`
- `ENABLE_SAFETY` → `1` or `0`
- `ENABLE_BARRIER` → `1` or `0`
- `ENABLE_BARRIER_IN_ACTOR` → `1` or `0`
- `ENABLE_STAGE2_BARRIER_IN_ACTOR` → `1` or `0`
- `ENABLE_STORE_FALLBACK_TRANSITIONS` → `1` or `0`
- `ENABLE_IMITATION` → `1` or `0`

### Shield timing / thresholds

- `SHIELD_WARMUP_STEPS`
- `SHIELD_RAMP_STEPS`
- `MIN_ACTOR_OVERRIDE_PROB`
- `IMITATION_WEIGHT`
- `SEQUENCE_LAMBDA`
- `TARGET_C`
- `FIXED_LAMBDA_B`
- `SAFETY_THRESHOLD_H1`, `SAFETY_THRESHOLD_H4`, `SAFETY_THRESHOLD_H8`
- `BARRIER_THRESHOLD_H1`, `BARRIER_THRESHOLD_H4`, `BARRIER_THRESHOLD_H8`
- `BARRIER_MARGIN_FLOOR`

### Environment / reward shaping

- `TERMINATE_ON_BAD_ZONE`
- `ENV_REWARD_TIME_PENALTY`
- `ENV_REWARD_PROGRESS_WEIGHT`
- `ENV_REWARD_SUCCESS_BONUS`
- `ENV_REWARD_BAD_ZONE_PENALTY`
- `ENV_REWARD_UNSAFE_TERMINAL_PENALTY`
- `ENV_REWARD_CONTROL_PENALTY`
- `ENV_REWARD_OBSTACLE_PROXIMITY_WEIGHT`
- `ENV_REWARD_OBSTACLE_PROXIMITY_RADIUS`
- `ENV_REWARD_CLEARANCE_WEIGHT`
- `ENV_REWARD_CLEARANCE_FOCUS_RADIUS`
- `MPC_HORIZON=12`
- `MPC_N_SAMPLES=1000`
- `MPC_PLAN_STEP_MULTIPLIER=6`
- `MPC_SAFE_MARGIN=0.18`
- `MPC_HIGH_COST_PENALTY=100000`
- `ENV_REWARD_BORDER_PENALTY`

### Example: make the runner more conservative

```bash
ENABLE_SAFETY=1 \
SHIELD_RAMP_STEPS=2000 \
IMITATION_WEIGHT=2.0 \
ENV_REWARD_UNSAFE_TERMINAL_PENALTY=60.0 \
bash run/full_safe_training_tensorboard_only.sh
```

### Example: quick shorter debug run

```bash
TOTAL_TIMESTEPS=5000 \
LEARNING_STARTS=500 \
BATCH_SIZE=16 \
BUFFER_SIZE=12000 \
LIVE_EVAL_EVERY=2500 \
ENABLE_TENSORBOARD=0 \
bash run/full_safe_training_tensorboard_only.sh
```

### Example: stronger MPC fallback run that is easy to copy

One-line version:

```bash
env MPC_HORIZON=12 MPC_N_SAMPLES=1000 MPC_PLAN_STEP_MULTIPLIER=6 MPC_SAFE_MARGIN=0.18 MPC_HIGH_COST_PENALTY=100000 MAX_EPISODE_STEPS=2000 LIVE_EVAL_MAX_EPISODE_STEPS=2000 EVAL_TIMEOUT=30 bash run/full_safe_training_tensorboard_only.sh
```

Multiline version:

```bash
env \
  MPC_HORIZON=12 \
  MPC_N_SAMPLES=1000 \
  MPC_PLAN_STEP_MULTIPLIER=6 \
  MPC_SAFE_MARGIN=0.18 \
  MPC_HIGH_COST_PENALTY=100000 \
  MAX_EPISODE_STEPS=2000 \
  LIVE_EVAL_MAX_EPISODE_STEPS=2000 \
  EVAL_TIMEOUT=30 \
  bash run/full_safe_training_tensorboard_only.sh
```

Disable TensorBoard logging if needed:

```bash
ENABLE_TENSORBOARD=0 bash run/full_safe_training_tensorboard_only.sh
```

## Monitoring

Training logs are written to:

```text
run/session_logs/<timestamp>/full_train.log
```

TensorBoard command:

```bash
source /home/aida-conv/Desktop/Sinan/Calf_barrier_clean/.venv/bin/activate
tensorboard --logdir /home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments
```

The trainer also prints episode-start stage messages such as:

```text
[episode-start] ep=12 step=43821/1000000 method=shield_heavy stage=stage2_safe_reach span=[350001,850000]
```

Headless rollout snapshots are saved during periodic evaluation under:

```text
run/experiments/<date>/<run_id>/videos/step_0020000.gif
```

These are animated GIF snapshots rather than mp4 files so the workflow stays dependency-light and works without ffmpeg.

## How to run the MPC fallback evaluation correctly

Evaluate the exact fallback logic used during training against danger-focused starts:

```bash
python run/eval_training_mpc_fallback.py \
  --train-config-json run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/train_config.json \
  --controller mpc \
  --timeout 4.0
```

This writes output under:

```text
run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/mpc_fallback_eval/
```

and reports whether the fallback is actually steering away from the bad area in locally risky states.

## How to see training live

This runner is intentionally headless. For live viewing you have three options:

1. **TensorBoard live metrics**
2. **`tail -f` the session log**
3. **Use `run/full_safe_training_visualized.sh` instead** if you want on-screen human rendering and `DISPLAY` is available

Example live human-rendered run:

```bash
MAX_EPISODE_STEPS=2000 \
LIVE_EVAL_MAX_EPISODE_STEPS=2000 \
EVAL_TIMEOUT=30 \
bash run/full_safe_training_visualized.sh
```

## Notes

- This script is intended for long, headless training runs.
- The script now expects CUDA to be available and prints the detected GPU at launch.
- The same script already runs the new implementation; a separate `.sh` file is not required unless you want another named preset.

