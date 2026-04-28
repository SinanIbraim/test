# 2026-04-13 21:43 — GPU-first 150k runner with headless rollout snapshots

## What changed

Updated the tensorboard-only training workflow to better match the current experiment goals:

- GPU-first training on CUDA
- `150000` total timesteps by default
- approximately equal three-stage curriculum split
- no live simulation windows
- periodic headless rollout snapshots every `20000` steps

## Key updates

### Runner defaults

`run/full_safe_training_tensorboard_only.sh` now defaults to:

- `TOTAL_TIMESTEPS=150000`
- `STAGE1_FRACTION=0.333333`
- `STAGE2_FRACTION=0.666667`
- `LIVE_EVAL_EVERY=20000`
- CUDA enabled explicitly

This yields an approximately even `50k / 50k / 50k` stage split for the current `new_method.py` schedule.

### Headless qualitative monitoring

Training remains headless, but periodic evaluation now saves animated GIF rollout snapshots in the run directory. This provides visual checkpoints without slowing the main training loop with live rendering.

### Documentation

Updated `run/full_safe_training_tensorboard_only.md` to describe the GPU-first, headless-snapshot workflow.

## Why

The earlier long-run setup removed live visualization, but it still lacked lightweight qualitative monitoring during training. Saving periodic off-screen rollout snapshots is a better fit for long GPU runs.
