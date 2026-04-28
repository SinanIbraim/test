# 2026-04-09 14:15 — Full safe visualized training workflow

## What changed

This update adds a more complete end-to-end workflow for the underwater drone task with a stronger emphasis on safe reaching, training-time visibility, and post-training evaluation.

## Environment / reward / starts

- Added `start_below_bad_zone` and `start_y_margin_below_bad_zone` support to `envs/underwaterdrone.py`.
- Start-state sampling can now enforce that sampled initial `y` stays below the lower edge of the bad zone while still avoiding unsafe initialization.
- Kept the environment-side reward logic in the env, not the trainer, per repo rules.
- Preserved the existing reach-first reward structure and tightened obstacle proximity handling consistency.

## Training runtime

- Extended `TrainConfig` with:
  - `train_render_enabled`
  - `train_render_every_n_steps`
  - `train_render_style`
  - `curriculum_stage`
  - `start_below_bad_zone`
  - `start_y_margin_below_bad_zone`
- Trainer env construction now forwards curriculum/start controls into the env.
- Added optional live training render support in `src/trainer.py`.
- When enabled and supported by the env, training now feeds the reward critic back into the env heatmap callback so the environment can visualize a live value-style background during learning.
- Training now saves a `training_summary.png` based on CSV metrics when possible.

## Plotting

- Updated `utils/plotting.py` to match the current CSV schema.
- The plotting helper now handles small/single-row CSV outputs more safely.

## New shell workflow

- Added `run/full_safe_training_visualized.sh`.
- This script is intended to:
  1. train with the current best shield-heavy safe-reaching setup,
  2. keep starts below the bad zone,
  3. render training live when `DISPLAY` is available,
  4. evaluate automatically after training,
  5. optionally launch a final human visualization rollout.

## Robustness follow-up

- Adjusted the full-run script defaults away from training-time `heatmap` rendering, because live Q-heatmap rendering can be too heavy for a long run and may get the process killed.
- The script now defaults to `simple` training render and updates rendering every few steps instead of every single step.
- Added an optional background live plotting loop that periodically regenerates a training PNG from the CSV while training runs.

## Visualization source of truth

- Confirmed that the repo already contains the richer environment visualization directly inside `envs/underwaterdrone.py`.
- The proper animated/color version is `render_style="default"`, which includes:
  - underwater gradient background,
  - moving water lines,
  - water-surface wave,
  - bubbles,
  - raft/target icon,
  - obstacle contours and drone overlays.
- Updated the full visualized training workflow and final human visualization to use `default` instead of `simple`.
- Updated viewport mapping so the visible world is a square view over `x∈[-2,2]` and `y∈[0,4]` with margins, reducing horizontal stretching.
- Added a visible boundary rectangle for the displayed world window.

## TensorBoard

- The full workflow now keeps TensorBoard enabled by default.
- Recommended command:

```bash
tensorboard --logdir /home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments
```

## Validation targets

Recommended checks:

```bash
source .venv/bin/activate
PYTHONPATH=/home/aida-conv/Desktop/Sinan/Calf_barrier_clean PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests
bash -n run/full_safe_training_visualized.sh
```