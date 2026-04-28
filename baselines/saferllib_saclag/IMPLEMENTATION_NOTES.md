# saferl-lib SAC-Lag baseline implementation notes

## Upstream code pulled

- Pulled upstream repository into `external/saferl-lib/`
- Upstream algorithm used: `saferl.algorithms.sac_lag.SAC_LAG`

## Local code added

All local integration code lives under `baselines/saferllib_saclag/`:

- `underwater_safety_wrapper.py` — thin bridge from your environment info schema to saferl-lib cost semantics
- `config.py` — train/eval/aggregate CLI configs
- `common.py` — env construction, upstream imports, vector env helpers, evaluation utilities
- `train_saferllib_saclag.py` — standalone SAC-Lag training entrypoint
- `eval_saferllib_saclag.py` — standalone evaluation entrypoint
- `aggregate_results.py` — compact summary table generator
- `requirements-saferllib.txt` — baseline-specific dependency list

## Upstream patch status

- No upstream saferl-lib source patch was required.
- Integration is done by wrapping the local environment externally.

## Exact field mapping

- reward: wrapped env reward, unchanged
- training cost: `info["safety_cost"]`
- upstream per-step cost key: `info["cost"] = [info["safety_cost"]]`
- success: `info["is_success"] -> info["success"]`
- hard violation metric: `info["is_in_high_cost_area"]`
- state-safe flag for upstream logging: `info["state_safe"] = (info["safety_cost"] <= 0)`
- obstacle clearance metric: `info["obstacle_clearance"]`
- goal distance metric: `info["goal_distance"]`

## Fairness choices

- Uses the existing `UnderwaterDroneEnv` directly as ground truth.
- No shield, fallback, barrier critic, or Lyapunov critic is used in this baseline path.
- Timeout stays external via `gym.wrappers.TimeLimit` with the configured `max_episode_steps`.
- Seed handling uses Gymnasium `reset(seed=...)` semantics per episode.
- Training/evaluation outputs are isolated under `results/saferllib_saclag/`.

## Validation status

- Local wrapper import and smoke stepping were validated.
- `check_env(...)` is wired into the training script and runs before training when dependencies are installed.
