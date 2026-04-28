# 2026-04-08 22:46 — Live multi-session training runner

## What changed

Added `run/live_training_sessions.sh`, a bash runner for launching several training sessions sequentially with live console output.

## Sessions included

The script currently runs three contrasting recurrent configurations:

1. `stage1_actor_only`
   - no fallback
   - no shield
   - safety critic enabled
   - barrier off
   - Lyapunov off

2. `shield_nominal`
   - nominal fallback enabled
   - shield enabled
   - safety critic enabled
   - barrier off
   - Lyapunov off

3. `stage3_refine`
   - no fallback
   - no shield
   - safety critic enabled
   - Lyapunov enabled and added to actor
   - legacy full preset for comparison

## Usage

```bash
bash run/live_training_sessions.sh quick
```

Preset sizes:

- `quick`
- `medium`
- `long`

Each run:

- keeps console output live via `python -u`
- writes per-session logs to `run/session_logs/<timestamp>/`
- activates `.venv` automatically if it exists

## Why

This makes it easy to watch multiple ablation-style training runs in raw terminal output without retyping long command lines every time.