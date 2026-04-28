# 2026-04-14 15:43 — safety-learning refactor toward MPC-guided avoidance

## Scope

This change set refactors the safety-learning workflow so the policy is more directly trained to both:

1. reach the goal,
2. avoid the bad area,
3. and absorb safe behavior from fallback interventions.

## Main changes

### 1) Restored and reintroduced `MPC/nominal_controller.py`

- Added a concrete `UnderwaterDroneNominalController`.
- Added a concrete `UnderwaterDroneSimpleMPCController`.
- Added `build_fallback_controller(...)` again so training/eval/visualization imports resolve consistently.

The MPC controller is safety-oriented and uses random-shooting rollout cost with:

- obstacle-clearance penalties,
- border-clearance penalties,
- unsafe penetration penalties,
- control-effort regularization,
- weak goal-progress shaping.

### 2) Workflow defaults switched to MPC fallback

Updated long-run scripts to prefer:

- `--fallback-controller mpc`
- `--no-safety-enabled`

for the default safety-learning workflow.

This matches the diagnosis that the nominal fallback was not the correct target for learning bad-area avoidance.

### 3) Environment reward/termination redesigned for unsafe-region learning

Updated `envs/underwaterdrone.py` with:

- explicit `reward_unsafe_terminal_penalty`,
- explicit `reward_control_penalty`,
- support for `terminate_on_bad_zone`,
- denser `safety_cost` based on proximity as well as direct bad-area entry.

This avoids the old situation where mostly-negative reward could make short unsafe episodes unintentionally attractive.

### 4) Replay now stores intervention supervision

Updated `src/replay_buffer.py` to store and batch:

- `fallback_actions`,
- `intervention_mask`,
- `executed_actions`.

This makes it possible to supervise the actor directly on states where the shield rejected it.

### 5) Actor now learns from fallback/MPC overrides

Updated `src/trainer.py` so actor training includes an imitation loss on intervention steps:

- the actor mean action is compared against the fallback/MPC action,
- only timesteps with `intervention_mask == 1` contribute,
- the loss is weighted by `imitation_weight`.

This turns intervention data into a DAgger-like learning signal instead of relying only on indirect critic shaping.

### 6) Shielding is more proactive by default

Updated defaults in `src/config.py`:

- shield warmup reduced to `0`,
- ramp reduced,
- barrier thresholds raised above zero,
- bad-zone termination enabled,
- stronger barrier weight,
- stronger reward shaping for success + progress.

### 7) Evaluation/visualization now respect saved reward/termination settings

Updated:

- `run/eval_safe_mhlb.py`
- `run/visualize_safe_mhlb.py`

to build the environment using the saved checkpoint metadata for reward and unsafe termination behavior.

## Validation targets

This refactor should be validated with:

```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests
```

and a training smoke / compile pass.

## Intended behavioral effect

The expected outcome is:

- success stays high,
- violation rate falls,
- actor accepted rate improves over time,
- intervention rate drops because the actor starts matching safe fallback behavior earlier.