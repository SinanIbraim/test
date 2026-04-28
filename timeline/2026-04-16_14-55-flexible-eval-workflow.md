# 2026-04-16 14:55 — flexible evaluation workflow

## What changed

Added a new flexible evaluation workflow focused on post-training model inspection without disturbing the existing training and legacy evaluation entrypoints.

### New files

- `run/eval_safe_mhlb_flexible.py`
- `run/eval_safe_mhlb_flexible.sh`
- `run/HOW_TO_RUN_FLEXIBLE_EVAL.md`

## Why this was added

The goal was to provide a single evaluation flow where the user can control all main evaluation dimensions from one shell entrypoint:

- latest trained model by default, but overridable,
- actor only vs shielded actor vs fallback-only,
- MPC fallback vs nominal fallback,
- terminate on bad-zone entry or not,
- lower-map vs all-map safe initialization,
- fixed point vs sampled starts vs mouse-click start,
- default multi-trajectory figure generation,
- optional live human-rendered rollout.

## Design notes

This was implemented mainly by **adding** new files instead of rewriting the existing evaluation scripts.

The new Python runner:

- auto-detects the latest checkpoint when no explicit model path is provided,
- loads the checkpoint and runtime metadata,
- reconstructs env reward/termination settings from the checkpoint,
- supports multiple start generation modes,
- supports live click-to-spawn using the env pixel/world conversion helpers,
- stores a JSON summary and a high-quality trajectory figure.

The new shell launcher exposes the important knobs as editable variables near the top of the file so the workflow is easy to use without rebuilding commands every time.

## Start generation behavior

The new workflow supports:

- `sample_safe_lower`
- `sample_safe_all`
- `sample_safe_custom_box`
- `grid_safe_lower`
- `grid_safe_all`
- `grid_safe_custom_box`
- `single_point`
- `click`

The safe-start filters exclude starts that are:

- outside the map,
- too close to the goal opening,
- inside or too close to the bad area according to the configured clearance threshold.

## Runtime behavior

The workflow supports the following control combinations:

- actor only,
- actor + MPC fallback,
- actor + nominal fallback,
- MPC only,
- nominal only.

This is done through the pair:

- `POLICY_MODE`
- `FALLBACK_CONTROLLER`

in the new shell launcher.

## Documentation added

Added `run/HOW_TO_RUN_FLEXIBLE_EVAL.md` as the dedicated usage guide for the new workflow, including example commands for the requested use cases.

## Existing files intentionally preserved

The following existing entrypoints were intentionally not replaced:

- `run/eval_safe_mhlb.py`
- `run/visualize_safe_mhlb.py`

The new workflow sits alongside them as the more configurable evaluation path.