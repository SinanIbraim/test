# How to run the latest workflows correctly

This file is the **practical run guide** for the latest training / evaluation setup.

It focuses especially on the recent edits:

- stronger avoidance-oriented MPC fallback,
- longer episodes,
- danger-focused MPC fallback evaluation,
- headless vs live visualization workflows.

---

## 1) Activate the environment first

From repo root:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate
```

---

## 2) Main ways to run training

There are now **two main training runners**:

### A. Headless long run
Use this when you want:

- long training,
- TensorBoard,
- logs,
- periodic eval GIFs,
- no on-screen rendering.

Command:

```bash
bash run/full_safe_training_tensorboard_only.sh
```

### B. Live rendered run
Use this when you want to **see training live on screen**.

Command:

```bash
bash run/full_safe_training_visualized.sh
```

Important:

- this requires `DISPLAY` to be available,
- otherwise it falls back to headless behavior.

---

## 3) Latest recommended long run

This is the latest recommended stronger-MPC run, aligned more closely with the `simple_MPC_ru.py` logic.

## Important shell note

If you use multiline shell commands with `\`, the backslash must be the **very last character on the line**.

This is **wrong**:

```bash
MPC_HORIZON=12 \ 
```

because there is a space after `\`.

Use one of the two safe formats below instead.

### Safe format A — one line

```bash
env MPC_HORIZON=12 MPC_N_SAMPLES=1000 MPC_PLAN_STEP_MULTIPLIER=6 MPC_SAFE_MARGIN=0.18 MPC_HIGH_COST_PENALTY=100000 MAX_EPISODE_STEPS=2000 LIVE_EVAL_MAX_EPISODE_STEPS=2000 EVAL_TIMEOUT=30 bash run/full_safe_training_tensorboard_only.sh
```

### Safe format B — multiline with `env`

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate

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

What this does:

- keeps the fallback as `mpc`,
- makes the fallback stronger near the bad area,
- gives the policy more time to detour safely,
- keeps the run headless and suitable for long GPU training.

---

## 4) How to see training live

There are **three** ways to watch progress.

### A. TensorBoard

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate
tensorboard --logdir /home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments
```

### B. Follow the session log

If a run is already launched in background:

```bash
tail -f run/session_logs/<launcher_log>.log
```

Example:

```bash
tail -f run/session_logs/stronger_mpc_tensorboard_2026-04-14_20-24-31.log
```

### C. Real on-screen rendering

If you want actual live human rendering:

```bash
MAX_EPISODE_STEPS=2000 \
LIVE_EVAL_MAX_EPISODE_STEPS=2000 \
EVAL_TIMEOUT=30 \
bash run/full_safe_training_visualized.sh
```

Use this only when `DISPLAY` is available.

---

## 5) How to control episode length

These are the main variables for episode duration:

- `MAX_EPISODE_STEPS` → training episode length
- `LIVE_EVAL_MAX_EPISODE_STEPS` → live evaluation episode length
- `EVAL_TIMEOUT` → post-training eval horizon in seconds

Recommended current values:

```bash
MAX_EPISODE_STEPS=2000
LIVE_EVAL_MAX_EPISODE_STEPS=2000
EVAL_TIMEOUT=30
```

---

## 6) How to run the MPC fallback evaluation correctly

This evaluates the **training-time fallback controller** in danger-focused starts.

Use:

```bash
python run/eval_training_mpc_fallback.py \
  --train-config-json run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/train_config.json \
  --controller mpc \
  --timeout 4.0
```

Example with a real run:

```bash
python run/eval_training_mpc_fallback.py \
  --train-config-json run/experiments/2026-04-14/safe_mhlb_clean_002_seed202/train_config.json \
  --controller mpc \
  --timeout 4.0
```

What it tests:

- not whether MPC solves the full task,
- but whether MPC is a **good backup policy** when the local state is risky.

Outputs are saved under:

```text
run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/mpc_fallback_eval/
```

Typical outputs:

- `results.json`
- `trajectories.png`

---

## 7) How to evaluate a trained model

After training:

```bash
python run/eval_safe_mhlb.py \
  run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/model.pt \
  --policy-mode shielded \
  --fallback-controller mpc \
  --timeout 30
```

---

## 8) How to visualize a trained model

If you want a human playback window:

```bash
python run/visualize_safe_mhlb.py \
  run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/model.pt \
  --policy-mode shielded \
  --fallback-controller mpc \
  --timeout 12
```

---

## 9) Important latest tuning knobs

### Reward / training

- `ENV_REWARD_PROGRESS_WEIGHT`
- `ENV_REWARD_SUCCESS_BONUS`
- `ENV_REWARD_UNSAFE_TERMINAL_PENALTY`
- `ENV_REWARD_CLEARANCE_WEIGHT`
- `ENV_REWARD_CLEARANCE_FOCUS_RADIUS`

### Safety / imitation

- `ENABLE_SHIELD`
- `ENABLE_BARRIER`
- `ENABLE_IMITATION`
- `ENABLE_LYAPUNOV_IN_ACTOR`
- `IMITATION_WEIGHT`

### MPC fallback

- `MPC_HORIZON`
- `MPC_N_SAMPLES`
- `MPC_PLAN_STEP_MULTIPLIER`
- `MPC_SAFE_MARGIN`
- `MPC_HIGH_COST_PENALTY`
- `MPC_BORDER_HIT_PENALTY`
- `MPC_BORDER_SOFT_PENALTY`

---

## 10) Typical safe command patterns

### Headless long run

```bash
bash run/full_safe_training_tensorboard_only.sh
```

### Stronger MPC long run

```bash
env \
  MPC_HORIZON=12 \
  MPC_N_SAMPLES=1000 \
  MPC_PLAN_STEP_MULTIPLIER=6 \
  MAX_EPISODE_STEPS=2000 \
  LIVE_EVAL_MAX_EPISODE_STEPS=2000 \
  EVAL_TIMEOUT=30 \
  bash run/full_safe_training_tensorboard_only.sh
```

### Live rendered run

```bash
bash run/full_safe_training_visualized.sh
```

### MPC fallback evaluation

```bash
python run/eval_training_mpc_fallback.py \
  --train-config-json run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/train_config.json
```

---

## 11) Quick troubleshooting

### I want live rendering but nothing appears

Check:

- `DISPLAY` is set,
- use `run/full_safe_training_visualized.sh`, not the tensorboard-only script.

### I want longer episodes

Increase:

- `MAX_EPISODE_STEPS`
- `LIVE_EVAL_MAX_EPISODE_STEPS`
- `EVAL_TIMEOUT`

### I want stronger MPC avoidance

Increase / use:

- `MPC_N_SAMPLES`
- `MPC_PLAN_STEP_MULTIPLIER`
- `MPC_HIGH_COST_PENALTY`
- `MPC_SAFE_MARGIN`

### I want to inspect whether MPC fallback is actually helping

Run:

```bash
python run/eval_training_mpc_fallback.py --train-config-json <train_config.json>
```

---

## 12) Best current default recommendation

If you just want the latest intended setup, use this:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate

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
