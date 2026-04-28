# 2026-04-12 22:39 — Tensorboard-only long training runner

## What changed

Added a new editable runner for long safe training without live visualization:

- `run/full_safe_training_tensorboard_only.sh`

Also added in-folder usage documentation:

- `run/full_safe_training_tensorboard_only.md`

## Why

The previous long-run shell script was convenient, but on machines with a display it could still enable:

- live training render,
- live eval render,
- and a visualization-oriented workflow.

For this run we only want:

- long safe training,
- Lyapunov + barrier critics enabled,
- TensorBoard logging,
- no live visualization windows.

## Runner behavior

The new script keeps the desired safe-training setup:

- `shield_heavy` preset
- `safety_first` curriculum
- nominal fallback
- shield enabled
- Lyapunov enabled and used in actor shaping
- barrier enabled and used in actor shaping
- stage-2 barrier-in-actor enabled
- fallback transitions stored

while disabling live visualization behavior by design.

## Outcome

This provides a cleaner long-run entrypoint that is easier to edit and rerun for future headless experiments.
