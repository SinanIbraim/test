# 2026-04-12 22:35 — Episode-start stage logging for long safe training

## What changed

Added explicit **episode-start stage logging** in `src/trainer.py` for the staged `new_method.py` training flow.

On the first episode and after every environment reset during training, the trainer now prints a line like:

```text
[episode-start] ep=12 step=43821/1000000 method=shield_heavy stage=stage2_safe_reach span=[350001,850000]
```

## Why

The method schedule is defined in `src/new_method.py` and changes by **global training step**, not by episode count. For long runs, it is useful to see which stage a new episode starts in, especially when training with:

- `--method-preset shield_heavy`
- `--curriculum-stage safety_first`
- `--lyapunov-enabled`
- `--barrier-enabled`

This makes the console output easier to interpret during long CALF-style safe training runs.

## Implementation details

- Added `_log_episode_stage_start(...)` helper in `src/trainer.py`
- Print once after the initial `env.reset(seed=cfg.seed)`
- Print again whenever an episode ends and the next episode is reset
- Resolve the stage using `resolve_training_stage(...)` so the log always reflects the actual schedule from `src/new_method.py`

## Notes

- This prints the **stage at episode start**.
- A very long episode can still cross a stage boundary mid-episode; that is not logged separately in this change.
