# 2026-04-14 20:22 — stronger MPC fallback runner and live-usage docs

## Scope

This change prepares the next long training session so the fallback MPC used during training behaves more like `MPC/simple_MPC_ru.py`.

## Main changes

### 1) Stronger in-training MPC fallback

Updated `MPC/nominal_controller.py` so the `mpc` fallback is more aligned with the older stronger random-shooting logic:

- increased default planning samples,
- longer effective planning horizon via plan-step multiplier,
- stronger obstacle / bad-area penalties,
- stronger border penalties,
- explicit goal / velocity / heading / omega cost terms,
- mixed candidate generation using both nominal-centered and broad random samples.

This keeps the controller in the current repo architecture while making its avoidance behavior closer to `simple_MPC_ru.py`.

### 2) Longer episode defaults for the next run

Updated `run/full_safe_training_tensorboard_only.sh` defaults to:

- `MAX_EPISODE_STEPS=2000`
- `LIVE_EVAL_MAX_EPISODE_STEPS=2000`
- `EVAL_TIMEOUT=30`

so the agent has more time to detour safely instead of being judged on too-short episodes.

### 3) MPC controls exposed through runner environment variables

The tensorboard-only runner now exports environment-driven MPC tuning parameters such as:

- `MPC_HORIZON`
- `MPC_N_SAMPLES`
- `MPC_PLAN_STEP_MULTIPLIER`
- `MPC_SAFE_MARGIN`
- `MPC_HIGH_COST_PENALTY`
- `MPC_BORDER_HIT_PENALTY`
- `MPC_BORDER_SOFT_PENALTY`

This makes the next long run easy to reproduce and retune from the shell.

### 4) Documentation for MPC fallback evaluation and live viewing

Updated:

- `run/full_safe_training_tensorboard_only.md`
- `README.md`

to explain:

- how to correctly run `run/eval_training_mpc_fallback.py`,
- where its outputs are saved,
- why `run/full_safe_training_tensorboard_only.sh` is headless,
- and how to see training live using TensorBoard, `tail -f`, or `run/full_safe_training_visualized.sh` with `DISPLAY`.