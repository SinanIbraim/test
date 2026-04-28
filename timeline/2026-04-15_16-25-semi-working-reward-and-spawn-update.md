# 2026-04-15 16:25 — Semi-working archive, reward update, and spawn sampling update

## What changed

- Created a repo-root `Semi-working/` snapshot containing:
  - the semi-working experiment run from `run/experiments/2026-04-14/safe_mhlb_clean_002_seed203/`
  - key code files used to train/evaluate it
  - a checksum manifest (`SHA256SUMS.txt`)
  - a short archive README

- Updated `envs/underwaterdrone.py` to improve the model-free reach objective:
  - replaced quadratic `progress * abs(progress)` shaping with linear progress shaping
  - added a stronger positive quadratic goal-closeness reward term
  - increased the success bonus modestly
  - added a commented tiny anti-stall term placeholder, disabled by default

- Updated valid start-state sampling in `envs/underwaterdrone.py`:
  - keeps support over the whole valid free-space region
  - biases sampling toward lower and middle heights
  - still rejects starts that intersect the bad area / obstacle clearance zone

- Wired the new reward parameter through:
  - `src/config.py`
  - `src/trainer.py`
  - `run/eval_safe_mhlb.py`
  - `run/visualize_safe_mhlb.py`
  - `run/eval_training_mpc_fallback.py`
  - `run/full_safe_training_tensorboard_only.sh`

## Reward intent

The goal of this update is to stay model-free while making safe completion more attractive than safe stagnation:

- linear progress keeps dense signal alive even when local progress is small
- quadratic goal closeness grows more strongly near the target
- success bonus now more clearly dominates hovering near a safe pocket
- anti-stall shaping was prepared in code but intentionally left disabled for now

## Training launcher intent

The tensorboard training launcher now passes the environment reward explicitly instead of leaving those settings commented out.
It also no longer forces `--start-below-bad-zone` by default; that behavior is now controlled by `START_BELOW_BAD_ZONE` and defaults to off.
