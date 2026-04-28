# 2026-04-12 17:03 — CALF barrier/Lyapunov safe-reach fix

## What was wrong

I inspected the failing run `run/experiments/2026-04-09/safe_mhlb_clean_008_seed202` and the main issue was **not horizon selection first**. The run configuration itself disabled the main CALF-style ingredients:

- `lyapunov_enabled = false`
- `barrier_enabled = false`
- `lyapunov_in_actor = false`
- `barrier_in_actor = false`

At the same time, the run relied on:

- `shield_enabled = true`
- `fallback_controller = nominal`

So the policy was mostly learning to **reach the target**, while the shield/fallback tried to rescue it near the bad area. This produced the observed failure mode:

- final eval achieved target reaching,
- but with frequent bad-area violations,
- and high intervention counts.

This was visible in the artifacts:

- `train_metrics.csv`: `barrier_loss` and `lyapunov_loss` were `nan` for the inspected run because those critics were not enabled.
- `live_eval.csv` and `evals_clean/results.json`: success improved, but safety margins eventually became negative and violation/intervention rates rose sharply.

## Root-cause analysis

There were two structural problems in the training setup:

1. **Barrier/Lyapunov learning was disabled in the main workflow script** (`run/full_safe_training_visualized.sh`).
2. **Stage scheduling favored reach-first behavior too strongly**: in the default `shield_heavy` preset, stage 1 had no actor-side safety/barrier/Lyapunov shaping, so the actor learned an unsafe shortcut before safety objectives became relevant.
3. **Replay data consistency under shielding/fallback was weak**: when the environment executed a fallback action, the replay buffer could still store the actor action as the main action field. For off-policy actor-critic training, the replay should reflect the action that actually generated the transition.

Context from SB3 / general off-policy practice supports storing the **executed** action in replay when action replacement/filtering occurs.

## Fixes made

### 1) Re-enabled CALF-style training in the main training script

Updated `run/full_safe_training_visualized.sh` to train with:

- `--lyapunov-enabled`
- `--lyapunov-in-actor`
- `--barrier-enabled`
- `--barrier-in-actor`
- `--stage2-barrier-in-actor`
- `--store-fallback-transitions`

This changes the workflow from “reach + shield rescue” to “learn safe reach + use shield as backup”.

### 2) Added explicit actor-side barrier margin floor

Updated `src/config.py` with:

- `barrier_margin_floor: float = 0.05`

and wired it into actor loss computation through `src/trainer.py`.

This makes the actor optimize not just for nonnegative barrier values, but for a small positive safety buffer.

### 3) Strengthened stage-1 safety shaping for `safety_first`

Updated `src/new_method.py` so that when curriculum is `safety_first`:

- stage 1 can already use safety, barrier, and Lyapunov penalties in the actor,
- with smaller initial weights,
- instead of waiting until later stages.

This avoids teaching the actor an unsafe nominal route too early.

### 4) Enabled Lyapunov shaping in stage 2 as well

Previously stage 2 only used safety + optional barrier-in-actor.

Now stage 2 can also use Lyapunov actor penalties when enabled.

This better matches the requirement: **reach target and avoid bad area with barrier + Lyapunov functions as the main mechanism**.

### 5) Fixed replay storage to use the action actually executed in the env

Updated `src/trainer.py` so the replay buffer stores `exec_action` as the main transition action when a shield/fallback changes the applied control.

This is important because critic targets should be learned from real environment transitions, not hypothetical actor actions that were never applied.

### 6) Allowed stage-1 fallback transitions to be retained when safety-first shaping is active

Updated `src/new_method.py` so stage 1 can store fallback transitions when:

- `store_fallback_transitions = true`, and
- stage 1 is actually using safety/barrier/Lyapunov actor shaping.

This helps the critics learn from near-boundary behavior earlier.

## Validation

Validated with:

```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests/test_train_smoke.py tests/test_env_smoke.py
```

Result:

- `8 passed`

Additional regression coverage was added to verify:

- safety-first `shield_heavy` now activates CALF terms in actor training,
- replay buffer behavior is consistent when executed action differs from actor proposal.

## Notes on horizons

The suggestion about increasing horizon emphasis (e.g. pushing longer-horizon safety importance) is still reasonable as a **secondary tuning lever**. However, the inspected failure was primarily caused by the system **not actually training the barrier/Lyapunov objectives** in the main run.

So the best first fix was to restore correct objective wiring and replay semantics before tuning horizons.