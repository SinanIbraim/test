# 2026-04-07 19:01 — Simplified staged method implementation

## What changed

This update separates **runtime safety guarantees** from **learning aids**.

The new default path now follows a staged training ladder instead of pushing Lyapunov, safety, and barrier terms into the actor at full strength from the beginning.

## Main code changes

### New file: `src/new_method.py`

Added a dedicated method module that defines:

- staged presets
- stage resolution by training step
- fixed-weight actor penalties for safety / barrier / Lyapunov
- optional legacy full-coupling mode for later comparison

### Updated: `src/config.py`

Added method controls and simplified defaults:

- `method_name=new_method`
- `method_preset` with `simplified_default`, `shield_heavy`, `legacy_full`
- stage fractions for the 3-stage schedule
- fixed actor penalty weights
- toggles for whether Lyapunov / barrier enter the actor
- `live_console` for visible training progress

Defaults were changed to make the method simpler:

- horizons default to `(1, 4)`
- barrier is disabled by default
- dual updates are disabled by default
- Lyapunov is not in the actor by default

### Updated: `src/trainer.py`

Trainer now:

- resolves the active method stage on each step
- enables shield / fallback by stage instead of all at once
- stores fallback transitions according to stage policy
- computes the actor loss through `src/new_method.py`
- only updates dual variables in stages that explicitly allow it
- prints live console training summaries so smoke runs are easy to watch

### Updated docs and repo instructions

- `README.md` now explains the staged method and example presets
- `AGENTS.md` now requires timeline documentation for meaningful changes

## New default training ladder

1. **Stage 1 — reach baseline**
   - optimize reward only
   - no Lyapunov in actor
   - no barrier in actor
   - shield/fallback can stay off by default

2. **Stage 2 — safe reach**
   - keep SAC reward objective
   - add a modest safety penalty
   - turn on runtime shield and fallback

3. **Stage 3 — optional refinement**
   - keep safety setup
   - optionally add Lyapunov refinement later

## Why this was done

The previous coupling made the actor optimize too many partially conflicting objectives at once. The new design keeps:

- guarantees in the runtime safety layer
- learning in the reward/safety critics
- Lyapunov guidance as an optional later refinement

## Validation plan

Run:

```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests
python -u run/train_safe_mhlb.py --total-timesteps 200 --learning-starts 20 --batch-size 8 --buffer-size 512 --log-every 20 --checkpoint-every 200 --eval-every 1000 --tensorboard False --cuda False
```

The `-u` flag keeps the console output live so training progress is visible during the smoke test.