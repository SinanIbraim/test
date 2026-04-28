# Calf_barrier_clean

Clean SAFE-MHLB training for the underwater drone task, with:

- pure PyTorch training
- recurrent actor/critic rollout support
- TensorBoard logging
- live console logging during training
- live in-training evaluation episodes
- optional fallback controller: `none`, `nominal`, `mpc`
- optional shield on/off
- staged simplified method: reach first, then safe reach, then optional Lyapunov refinement
- actor + twin reward critics + safety critic by default, with optional Lyapunov/barrier critics
- evaluation and visualization entrypoints

## Structure

```text
src/      algorithm core
envs/     underwater env + adapter
utils/    seeding, paths, plotting
MPC/      nominal and avoidance MPC fallback controllers
run/      train / eval / visualize entrypoints
tests/    smoke tests
timeline/ change log / implementation notes
```

## Setup

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Main entrypoints

- `run/train_safe_mhlb.py`
- `run/eval_safe_mhlb.py`
- `run/visualize_safe_mhlb.py`
- `run/full_safe_training_visualized.sh`

## Default training behavior

The default `TrainConfig` is now aligned with the requested workflow:

- training episodes are capped at about **1500 steps** via `--max-episode-steps 1500`
- live evaluation runs every **2000 training timesteps** via `--eval-every 2000`
- each live evaluation trigger runs **1 episode** via `--eval-episodes 1`
- each live evaluation episode is capped at **1500 steps** via `--eval-max-episode-steps 1500`
- TensorBoard stays enabled by default

Default staged `new_method` schedule:

1. **Stage 1**: learn to reach with SAC first
2. **Stage 2**: enable safety critic + runtime shield/fallback
3. **Stage 3**: optional Lyapunov refinement only if enabled

## Current method: how training works

This repo currently trains a recurrent off-policy safe actor-critic method around
an underwater drone navigation task with a bad area and a target opening at the
water surface.

### Observation, action, and memory

- observation: `obs = [x, y, cos(theta), sin(theta), v_x, v_y, omega]`
- action: `a = [F_long, F_lat]`
- policy and critics are **recurrent** and consume not only the current
  observation, but also:
  - previous executed action,
  - previous reward,
  - previous done flag.

This is handled through recurrent sequence rollout plus replay-buffer sequence
sampling with burn-in.

### Neural networks used

The main networks are defined in `src/networks.py`.

1. **Recurrent Gaussian actor**
   - outputs a stochastic continuous control distribution,
   - used for training, evaluation, and visualization,
   - recurrent hidden state is carried online during rollouts.

2. **Twin recurrent reward critic**
   - SAC-style twin Q critics,
   - trained on the scaled environment reward,
   - target network is soft-updated.

3. **Recurrent multi-horizon safety critic**
   - predicts multi-step discounted safety cost for the configured horizons,
   - used both for learning and for runtime shield risk checks.

4. **Optional recurrent multi-horizon barrier critic**
   - predicts a learned barrier-style safety margin target,
   - can be used in actor loss and in the runtime shield.

5. **Optional recurrent multi-horizon Lyapunov critic**
   - predicts a Lyapunov-style target related to goal-reaching stability,
   - can be used in actor loss and optionally in runtime comparisons.

### Replay buffer contents

The replay buffer in `src/replay_buffer.py` stores episode-aware sequences with:

- observation,
- **executed action**,
- reward,
- next observation,
- done,
- previous action / reward / done context,
- safety cost,
- squared goal distance,
- minimum safety margin,
- info / next_info payloads.

The important point is that replay now reflects the action that actually reached
the environment when fallback/shielding changes the proposed action. This is the
correct off-policy transition for critic learning.

### Sequence training and burn-in

Training is recurrent, so each update samples sequences rather than isolated
transitions:

- `burn_in_len` steps are used to warm hidden state,
- `train_seq_len` steps are used for actual losses and gradients.

Burn-in is run without gradient updates to reconstruct the hidden state that the
networks would have had online.

### Training stages

The stage logic is defined in `src/new_method.py`.

For the simplified staged workflow, training is split into:

1. **stage1_reach**
   - early actor shaping can be disabled or partially enabled depending on
     curriculum and config,
   - focuses on establishing a usable reaching policy.

2. **stage2_safe_reach**
   - safety shaping is active,
   - optional barrier and Lyapunov penalties can also shape the actor,
   - shield/fallback can be active.

3. **stage3_refine**
   - full refinement with the enabled auxiliary critics and optional dual logic.

### What updates when

The update loop is in `src/trainer.py`.

#### Before learning starts

- actions are sampled from the environment action space,
- transitions are still collected,
- no gradient updates happen until `step > learning_starts` and replay has at
  least `batch_size` available transitions.

#### At every training step after warm-up

1. A sequence batch is sampled from replay.
2. Burn-in is run through actor and critics to reconstruct hidden state.
3. **Reward critic update** happens every optimizer step:
   - next action is sampled from the actor,
   - SAC target Q is built,
   - twin reward critic MSE is minimized.
4. **Safety critic update** happens every optimizer step if enabled:
   - target is multi-horizon discounted safety cost plus bootstrap.
5. **Lyapunov critic update** happens every optimizer step if enabled:
   - target is multi-horizon discounted goal-distance-based signal plus
     bootstrap,
   - includes bounded/descent regularization.
6. **Barrier critic update** happens every optimizer step if enabled:
   - target is the discounted minimum safety margin over the horizon.

#### Policy / alpha / target updates

Every `policy_update_freq` steps:

1. **Actor update**
   - actor samples actions on the train segment,
   - reward critic provides `min(Q1, Q2)`,
   - actor loss combines:
     - SAC reward term,
     - safety penalty if enabled for the current stage,
     - barrier penalty if enabled for the current stage,
     - Lyapunov penalty if enabled for the current stage.

2. **Entropy temperature (`alpha`) update**
   - if autotuning is enabled,
   - updated using the SAC target-entropy objective.

3. **Target-network soft updates**
   - reward target,
   - safety target,
   - barrier target,
   - Lyapunov target,
   all updated with coefficient `tau`.

4. **Dual updates**
   - only if explicitly enabled,
   - otherwise fixed stage weights are used.

### Runtime shield and fallback

At rollout time, if shielding is enabled and a fallback controller exists:

1. the actor proposes an action,
2. the safety critic estimates multi-horizon risk,
3. the barrier critic can reject actions whose learned barrier value is too low,
4. the Lyapunov critic can optionally compare actor vs fallback trajectories,
5. hard known-geometry checks can also reject actions,
6. if rejected, the fallback controller action is executed instead.

The fallback options are:

- `none`
- `nominal`: a simple PD-style reach controller
- `mpc`: a random-shooting **avoidance-first MPC** adapted from
  `MPC/simple_MPC_ru.py`

The MPC fallback is meant to produce a safer action near the bad area; it is not
the main learning controller.

### Evaluation and visualization

- evaluation and visualization both roll recurrent hidden state forward online,
- they do not run the actor in a memoryless one-step mode,
- shielded evaluation uses the same style of runtime decision logic as training.

### What is the guarantee?

The learned critics improve safety shaping and provide runtime risk estimates,
but they are **not by themselves a formal proof of safety**.

The strongest practical safety mechanism in this repo is the combination of:

- known-geometry safety checks,
- shield action rejection,
- fallback controller override.

So the guarantee is operational rather than formal:

- if the shield is enabled,
- the geometry is known,
- and the fallback is safer than the actor in the local situation,

then the executed action can be safer than the raw learned action. Without the
shield/fallback, the learned policy alone has no strict formal safety guarantee.

## Quick training examples

Basic shielded training:

```bash
python run/train_safe_mhlb.py --total-timesteps 20000 --fallback-controller nominal --shield-enabled
```

Pure actor, no fallback:

```bash
python run/train_safe_mhlb.py --fallback-controller none --no-shield-enabled
```

Recommended small recurrent SAC smoke run:

```bash
python -u run/train_safe_mhlb.py \
  --total-timesteps 200 \
  --learning-starts 20 \
  --batch-size 8 \
  --buffer-size 512 \
  --burn-in-len 4 \
  --train-seq-len 8 \
  --fallback-controller none \
  --no-shield-enabled \
  --no-tensorboard \
  --no-cuda
```

Legacy-style fully coupled ablation:

```bash
python run/train_safe_mhlb.py --method-preset legacy_full --lyapunov-in-actor --barrier-in-actor --dual-updates-enabled
```

More conservative shield-first mode:

```bash
python run/train_safe_mhlb.py --method-preset shield_heavy --fallback-controller nominal --shield-enabled
```

## Proper full training workflow

For a single full safe-training run that:

- starts below the bad zone,
- uses the shield-heavy safe-reaching setup,
- keeps TensorBoard enabled,
- runs **one live evaluation episode every 2000 training timesteps**,
- uses about **1500 steps per episode**,
- evaluates automatically after training,
- and optionally opens a final human visualization,

use:

```bash
bash run/full_safe_training_visualized.sh
```

If `DISPLAY` is available, the training run can render live, and the in-training evaluation can also render. If `DISPLAY` is not available, the workflow stays headless and still produces logs, CSVs, plots, checkpoints, and post-training evaluation.

## TensorBoard

Start TensorBoard with:

```bash
tensorboard --logdir /home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments
```

Useful TensorBoard groups now include:

- `train/*`
- `loss/*`
- `shield/*`
- `dual/*`
- `live_eval/*`

## In-training live evaluation

Training now supports a separate evaluation environment that runs while optimization continues. This is meant to let you inspect policy quality during training without mixing those transitions into the replay buffer.

Important flags:

- `--eval-every`: run live evaluation every N training timesteps
- `--eval-episodes`: number of episodes per live evaluation trigger
- `--eval-max-episode-steps`: max length of each live evaluation episode
- `--eval-policy-mode {actor_only,shielded,fallback_only}`
- `--eval-render-enabled / --no-eval-render-enabled`
- `--eval-render-style {default,simple,heatmap}`

Example matching your requested setup:

```bash
python -u run/train_safe_mhlb.py \
  --total-timesteps 30000 \
  --max-episode-steps 1500 \
  --eval-every 2000 \
  --eval-episodes 1 \
  --eval-max-episode-steps 1500 \
  --eval-policy-mode shielded \
  --fallback-controller nominal \
  --shield-enabled
```

## Evaluation after training

```bash
python run/eval_safe_mhlb.py \
  run/experiments/YYYY-MM-DD/safe_mhlb_clean_001_seed1/model.pt \
  --policy-mode shielded \
  --fallback-controller nominal
```

Evaluation and visualization roll recurrent hidden state forward using previous action/reward/done, rather than calling the actor in a memoryless mode.

## Final visualization

```bash
python run/visualize_safe_mhlb.py \
  run/experiments/YYYY-MM-DD/safe_mhlb_clean_001_seed1/model.pt \
  --timeout 10
```

## Multi-session runner

To launch several live training sessions back-to-back with predefined configs:

```bash
bash run/live_training_sessions.sh quick
```

Available presets are `quick`, `medium`, and `long`. Each session streams live console output and saves logs under `run/session_logs/<timestamp>/`.

## Output files and where they come from

Run directories are created by `utils/paths.py` under:

```text
run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedSEED/
```

Typical files in a run directory:

- `model.pt` — latest checkpoint
- `train_config.json` — saved config and device info
- `train_metrics.csv` — training metrics over time
- `training_summary.png` — summary plot from `utils/plotting.py`
- `live_eval.csv` — live in-training evaluation metrics
- `live_eval_summary.png` — live evaluation plot from `utils/plotting.py`
- `tensorboard/` — TensorBoard event files
- `evals_clean/results.json` — post-training evaluation output
- `evals_clean/trajectories.png` — post-training trajectory plot

## How to change the behavior

If you want a single editable long-run entrypoint for the new implementation, use:

```bash
bash run/full_safe_training_tensorboard_only.sh
```

The easiest way to control it is through the environment variables documented in:

```text
run/full_safe_training_tensorboard_only.md
```

You can either:

- edit the default values near the top of `run/full_safe_training_tensorboard_only.sh`, or
- override only the values you care about at launch time.

Example:

```bash
TOTAL_TIMESTEPS=300000 \
FALLBACK_CONTROLLER=mpc \
ENABLE_IMITATION=1 \
ENABLE_SAFETY=0 \
ENABLE_LYAPUNOV_IN_ACTOR=0 \
IMITATION_WEIGHT=1.5 \
ENV_REWARD_CLEARANCE_WEIGHT=4.0 \
ENV_REWARD_UNSAFE_TERMINAL_PENALTY=50.0 \
bash run/full_safe_training_tensorboard_only.sh
```

For a stronger avoidance fallback more aligned with `simple_MPC_ru.py`, you can also override the MPC settings used by the training-time fallback:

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

If you prefer a one-line version that is easy to copy:

```bash
env MPC_HORIZON=12 MPC_N_SAMPLES=1000 MPC_PLAN_STEP_MULTIPLIER=6 MPC_SAFE_MARGIN=0.18 MPC_HIGH_COST_PENALTY=100000 MAX_EPISODE_STEPS=2000 LIVE_EVAL_MAX_EPISODE_STEPS=2000 EVAL_TIMEOUT=30 bash run/full_safe_training_tensorboard_only.sh
```

For the current diagnosis, the recommended next experiment is:

- keep MPC as a **local avoidance fallback**,
- keep imitation on intervention states,
- keep barrier enabled,
- and keep `ENABLE_LYAPUNOV_IN_ACTOR=0` so Lyapunov does not dominate the actor update while we fix safety-aware reaching.

The new reward control most relevant to this is:

- `ENV_REWARD_CLEARANCE_WEIGHT`
- `ENV_REWARD_CLEARANCE_FOCUS_RADIUS`

These make the reward safety-aware near the bad area by rewarding increases in clearance and penalizing clearance collapse near obstacle boundaries.

For testing the backup policy itself, use:

```bash
python run/eval_training_mpc_fallback.py --train-config-json run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/train_config.json
```

A more explicit recommended command is:

```bash
python run/eval_training_mpc_fallback.py \
  --train-config-json run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/train_config.json \
  --controller mpc \
  --timeout 4.0
```

This evaluates the training-time fallback in danger-focused starts and is intended to answer:

> does the fallback reliably steer the agent away from the bad area when the local state is risky?

The results are written to:

```text
run/experiments/YYYY-MM-DD/safe_mhlb_clean_XXX_seedYYY/mpc_fallback_eval/
```

If you want to **see training live**:

- `run/full_safe_training_tensorboard_only.sh` is intentionally headless
- use TensorBoard and `tail -f` for live monitoring there
- if you want actual live rendering, use:

```bash
bash run/full_safe_training_visualized.sh
```

with `DISPLAY` available.

### Episode length

- training episode cap: `--max-episode-steps`
- live evaluation episode cap: `--eval-max-episode-steps`
- final evaluation horizon: `run/eval_safe_mhlb.py --timeout ...`

### Live evaluation frequency

- `--eval-every 2000` means every 2000 **training timesteps**
- `--eval-episodes 1` means one evaluation episode each time

### Rendering

- training render: `--train-render-enabled --train-render-style default`
- training render cadence: `--train-render-every-n-steps`
- live eval render: `--eval-render-enabled --eval-render-style default`
- final playback: `run/visualize_safe_mhlb.py`

### Shielding / fallback

- `--fallback-controller {none,nominal,mpc}`
- `--shield-enabled / --no-shield-enabled`
- `--lyapunov-enabled / --no-lyapunov-enabled`
- `--safety-enabled / --no-safety-enabled`
- `--barrier-enabled / --no-barrier-enabled`

### Curriculum / start-state control

- `--curriculum-stage {safety_first,balanced,goal_seeking}`
- `--start-below-bad-zone`
- `--start-y-margin-below-bad-zone 0.10`

### Performance / training scale

- `--total-timesteps`
- `--learning-starts`
- `--batch-size`
- `--buffer-size`
- `--burn-in-len`
- `--train-seq-len`
- `--checkpoint-every`
- `--log-every`

## Validation

Per repo instructions:

```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests
```

Useful extra checks:

```bash
bash -n run/full_safe_training_visualized.sh
python -m py_compile src/*.py run/*.py utils/*.py envs/*.py
```

## Notes

- `mpc` now uses a random-shooting avoidance controller adapted from `MPC/simple_MPC_ru.py`, while `nominal` remains the simpler PD-style fallback.
- The environment file was preserved from the existing repo to keep task behavior familiar.
- The hard safety story comes from the runtime shield/fallback when known geometry is available; the learned critics are training aids and runtime risk estimates, not the sole guarantee.
- `utils/plotting.py` is the standard helper for both training-summary plots and live-eval plots.
- `utils/paths.py` is the standard helper for creating dated run directories.

## 2026-04-14 safety-learning refactor summary

The latest refactor changes the repo toward a clearer separation of responsibilities:

- **Twin recurrent reward critics** remain the task-learning critics.
- **Barrier critic** is now the primary safety-shaping critic and shield signal.
- **Lyapunov critic** remains available for convergence/stability shaping.
- **Safety critic** is now disabled by default so it is no longer treated as a mandatory duplicate safety channel.

The training/evaluation workflow now defaults to **MPC fallback**, not nominal fallback, so intervention data comes from an avoidance-oriented controller rather than a simple reach controller.

The environment reward was also made more compatible with unsafe termination:

- near-zero living penalty,
- stronger positive progress/success incentives,
- strong terminal bad-zone penalty,
- explicit control regularization,
- denser safety-cost signal near obstacles/bad areas.

To transfer safe runtime behavior into the learned actor, replay now stores:

- fallback actions,
- intervention mask,
- executed actions,

and actor training adds an **imitation/distillation loss** on intervention steps so the policy is directly nudged toward the fallback/MPC action in states where it was overridden.

## Latest validation status

Post-refactor validation has already been run:

- smoke tests: `11 passed`
- short integration training run completed successfully using the updated
  `run/full_safe_training_tensorboard_only.sh` workflow

Validation run artifacts were written to:

```text
run/experiments/2026-04-14/safe_mhlb_clean_001_seed202/
```

Important note:

- this short run was only an **integration sanity check**,
- it verified that the refactored pipeline trains, checkpoints, and evaluates,
- but it was **not long enough** to demonstrate final safe-reaching performance.

See:

```text
timeline/2026-04-14_15-51-smoke-and-short-training-validation.md
```

for the exact smoke-test result, short-run command shape, and observed metrics.
