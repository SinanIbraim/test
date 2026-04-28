# 2026-04-07 21:47 — Recurrent stage-0/stage-1 stabilization

## Summary

This update finishes the most urgent recurrent migration gaps so the repo is closer to a runnable base recurrent SAC path before later safety/barrier/Lyapunov refinements.

## What changed

### Metrics and rollout summaries

- `src/metrics.py` now matches trainer usage again.
- Added support for:
  - `success_rate`
  - `violation_rate`
  - `min_safety_margin`
  - `actor_accepted_rate`

### Replay-side cached recurrent targets

- `src/replay_buffer.py` now stores per-transition cached scalar targets needed by the recurrent trainer hot path:
  - stage safety cost
  - squared goal distance
  - minimum safety margin
- Sequence sampling now returns these tensors directly, so training no longer recomputes them from Python info lists for every update.

### Trainer stabilization

- `src/trainer.py` now writes replay transitions with cached geometry/safety scalars.
- Multi-horizon safety/Lyapunov/barrier targets now read those tensors directly from replay batches.
- Runtime shield selection during training is now critic-informed on recurrent hidden state instead of passing empty risk dictionaries.
- Recurrent rollout hidden state for safety/barrier/Lyapunov critics is maintained across environment steps and reset cleanly at episode boundaries.

### Checkpoint compatibility

- `src/checkpointing.py` now stores explicit checkpoint metadata for:
  - observation dimension
  - action dimension
  - action bounds
- Added `inspect_checkpoint(...)` so eval/visualize do not depend on stale feedforward key names.

### Recurrent eval/visualize

- `run/eval_safe_mhlb.py` now performs recurrent rollouts with:
  - actor hidden state
  - previous action
  - previous reward
  - previous done
- Shielded evaluation now queries recurrent safety/barrier critics consistently.
- `run/visualize_safe_mhlb.py` now uses the same recurrent rollout pattern and supports actor/fallback/shielded playback more faithfully.

### Tests/docs

- Added checkpoint inspection roundtrip coverage in `tests/test_train_smoke.py`.
- Updated `README.md` with a recommended fallback-free recurrent Stage-1 smoke command and clarified recurrent evaluation behavior.

## Remaining risks

- Shielded eval/visualize still uses a single-step actor proposal plus critic screening; this is correct for runtime filtering, but long-horizon ablation reporting may still need richer diagnostics.
- The vectorization improvement is surgical and replay-based; further adapter-side tensor-native batching may still be worthwhile later.
- Stage-2/3 actor penalty tuning and stronger tests are still pending.

## Recommended validation

```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests
python -u run/train_safe_mhlb.py --total-timesteps 200 --learning-starts 20 --batch-size 8 --buffer-size 512 --burn-in-len 4 --train-seq-len 8 --fallback-controller none --no-shield-enabled --tensorboard False --cuda False
```