# 2026-04-14 15:51 — smoke tests + short validation training run

## Scope

After the safety-learning refactor, I ran:

1. the repo smoke tests,
2. a short training/eval session following the structure of `run/full_safe_training_tensorboard_only.sh`.

## 1) Smoke test result

Command used:

```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests
```

Result:

- `11 passed`
- only one external warning from `pygame/pkgdata.py` / `pkg_resources` deprecation.

## 2) Short validation training run

Command shape:

```bash
TOTAL_TIMESTEPS=3000 \
LEARNING_STARTS=200 \
BATCH_SIZE=16 \
BUFFER_SIZE=6000 \
BURN_IN_LEN=8 \
TRAIN_SEQ_LEN=16 \
CHECKPOINT_EVERY=1000 \
LIVE_EVAL_EVERY=1500 \
LIVE_EVAL_EPISODES=1 \
LIVE_EVAL_MAX_EPISODE_STEPS=800 \
MAX_EPISODE_STEPS=800 \
EVAL_TIMEOUT=12 \
EVAL_CAPTURE_VIDEO=0 \
ENABLE_TENSORBOARD=0 \
bash run/full_safe_training_tensorboard_only.sh
```

Output run directory:

```text
run/experiments/2026-04-14/safe_mhlb_clean_001_seed202/
```

## Observations

### Live eval during training

From `live_eval.csv`:

- step `1500`: success `0.0`, violation `0.0`, intervention `0.0`, episode length `800`
- step `3000`: success `0.0`, violation `0.0`, intervention `0.0`, episode length `800`

Interpretation:

- the short run is enough to verify the pipeline runs,
- but it is **not long enough** to learn reaching,
- and it is also too short to meaningfully test the new imitation-from-MPC pathway.

### Post-training grid evaluation

From `evals_clean/results.json`:

- fallback controller: `mpc`
- success rate: `0.0`
- violation rate: about `0.654`

Interpretation:

- the system is still far from a useful safe-reaching policy after only `3000` steps,
- so this run should be treated as a **sanity / integration validation**, not a performance benchmark.

## Conclusion

The important outcome is:

- the refactored code compiles,
- tests pass,
- the updated training/eval workflow executes end-to-end,
- checkpoints/eval artifacts are produced correctly.

The next meaningful step is a longer run using the updated `mpc` fallback workflow to assess whether:

- success rate increases,
- violation rate decreases,
- and intervention rate eventually drops as the actor begins copying safe fallback behavior.