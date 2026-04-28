# 2026-04-24 16:45 — saferl-lib SAC-Lag flexible evaluation workflow

Added a separate SAC-Lag flexible evaluation workflow similar in usability to the SAFE-MHLB flexible evaluation launcher, without modifying any SAFE-MHLB evaluation files.

## Added

- `run/eval_saferllib_saclag_flexible.sh`
- `run/HOW_TO_RUN_SAFERLLIB_SACLAG_EVAL.md`
- `baselines/saferllib_saclag/eval_saferllib_saclag_flexible.py`

## Design

- supports latest-model or explicit checkpoint selection
- supports trajectories vs live mode
- supports safe-lower/grid/custom-box/single-point/click start modes
- supports live GIF recording
- keeps SAC-Lag env fairness knobs explicit
- avoids SAFE-MHLB-specific shield/fallback controls that do not apply to this baseline
