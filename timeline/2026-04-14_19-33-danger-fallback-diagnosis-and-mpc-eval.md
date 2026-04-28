# 2026-04-14 19:33 — danger-focused diagnosis of safe_mhlb_clean_002_seed202

## Diagnosis summary

The `run/experiments/2026-04-14/safe_mhlb_clean_002_seed202` run fails in a very specific way:

- it does **not** learn to reach,
- and after enough training it also starts entering the bad area.

The latest metrics show:

- `success_rate = 0.0` in live eval throughout,
- `violation_rate` goes from `0.0` at 20k to `1.0` from 40k onward,
- final post-training grid eval shows `success_rate = 0.0`, `violation_rate = 1.0`.

## Important correction to the control interpretation

The MPC used during training should **not** be treated as the full task-solving teacher.
Its correct role is:

- a **local safety fallback**,
- only activated when the actor is heading into / through the bad area,
- used to provide a safer local detour action.

So the right question is not:

> can MPC solve the whole reach-and-avoid task alone?

but:

> when the local state is dangerous, does MPC reliably steer the system away from the bad area?

## Main cause identified

The strongest issue is reward misalignment:

- goal-progress reward still pays for moving upward even when that path collapses clearance,
- unsafe termination is not comparatively bad enough relative to long unsuccessful rollouts,
- barrier shaping remains too weak in the actor objective,
- actor-side Lyapunov shaping can dominate scale without solving the actual avoidance behavior.

## Implemented direction

To address this, the reward shaping was updated so that near dangerous regions it now also uses **clearance progress**:

- positive if clearance increases,
- negative if clearance decreases,
- activated only when the state is within a configurable clearance-focus radius.

This keeps the actor responsible for learning reach-and-avoid, while letting the MPC stay a local fallback policy.

## New tool added

Added:

```text
run/eval_training_mpc_fallback.py
```

This evaluates the training-time fallback controller in **danger-focused starts** and reports:

- violation rate,
- clearance-improved rate,
- mean start / end / minimum clearance,
- trajectory plots,
- JSON summary.

This is the correct professional test for the fallback policy in this project.