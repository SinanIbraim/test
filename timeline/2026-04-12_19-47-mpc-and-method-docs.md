# 2026-04-12 19:47 — avoidance MPC wiring + full method documentation

## Scope

This change set does three focused things:

1. replaces the old fake `mpc` fallback stub with a real avoidance-oriented MPC,
2. extends the horizontal environment box by `0.5` on each side without stretching,
3. expands the README with a full description of the current training method.

## 1) MPC fallback now uses real random-shooting avoidance logic

Previously:

- `fallback_controller="mpc"` returned `UnderwaterDroneSimpleMPCController`,
- but that class was only `pass`,
- so `mpc` did not actually implement MPC behavior.

Now:

- `MPC/nominal_controller.py` contains a real
  `UnderwaterDroneSimpleMPCController`,
- the implementation is adapted from `MPC/simple_MPC_ru.py`,
- it performs random shooting over short horizons,
- rolls candidate trajectories forward with the underwater dynamics,
- and minimizes an **avoidance-first** cost built from:
  - obstacle penetration / low-clearance penalties,
  - border penalties,
  - velocity / angular-rate penalties,
  - small control-effort regularization.

This fallback is deliberately safety-oriented and is not meant to be the main
goal-reaching controller.

## 2) Horizontal environment box widened by 0.5 each side

The horizontal simulation bound was widened from:

- `MAX_X = 2.5`

to:

- `MAX_X = 3.0`

The visible viewport was updated accordingly from `[-2.5, 2.5]` to
`[-3.0, 3.0]`, so the world is actually wider instead of only being visually
rescaled. The default start range and evaluation plotting/grid range were also
shifted to match the larger horizontal box.

## 3) README now describes the current method in detail

Added a full method description covering:

- recurrent observation/action memory usage,
- actor + reward/safety/barrier/Lyapunov network roles,
- sequence replay and burn-in,
- stage schedule,
- exact update timing for critics, actor, alpha, and target networks,
- shield/fallback runtime decision flow,
- practical safety guarantees and their limits.

## Validation

Focused tests should cover:

- env smoke,
- widened horizontal viewport,
- MPC fallback controller instantiation and action bounds,
- existing training/config smoke coverage.