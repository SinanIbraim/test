# 2026-04-23 21:15 — external saferl-lib SAC-Lag baseline integration

Implemented a new external SAC-Lag baseline path by **pulling upstream `saferl-lib`** into `external/saferl-lib/` and adding only new local bridge code under `baselines/saferllib_saclag/`.

## What was added

- thin environment wrapper mapping local `info["safety_cost"]` to upstream `info["cost"]`
- standalone train/eval/aggregate scripts for the baseline
- baseline-specific config module
- baseline-specific dependency list and README
- implementation note documenting reward/cost/success/violation mapping

## What was not changed

- `envs/underwaterdrone.py`
- existing adapter logic
- main trainer / shielding / fallback / losses / replay buffer / current algorithm

## Mapping used

- reward: unchanged env reward
- cost: `info["safety_cost"]`
- hard violation: `info["is_in_high_cost_area"]`
- success: `info["is_success"]`

## Upstream patch status

- no upstream source patch was needed

## Validation

- baseline files compile
- wrapper smoke stepping succeeds locally
- `check_env(...)` is built into the training entrypoint and will run once baseline dependencies are installed
