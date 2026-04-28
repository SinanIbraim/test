# 2026-04-23 23:20 — saferl-lib SAC-Lag launcher and run guide

Added a new standalone launcher for the external SAC-Lag baseline without touching any SAFE-MHLB training files.

## Added

- `run/full_saferllib_saclag_tensorboard.sh`
- `run/HOW_TO_RUN_SAFERLLIB_SACLAG.md`

## Behavior

- launches the external SAC-Lag baseline with fairness-oriented env defaults
- checks for missing external baseline dependencies before training starts
- writes dedicated session logs under `run/session_logs/`
- auto-starts TensorBoard in the background when enabled
- keeps outputs isolated under `results/saferllib_saclag/`

## Non-goals

- no edits to existing SAFE-MHLB launchers or docs
- no shield/fallback/barrier/Lyapunov logic in the SAC-Lag launcher
