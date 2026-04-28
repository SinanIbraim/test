# AGENTS

## Repo rules

- Work from repo root: `/home/aida-conv/Desktop/Sinan/Calf_barrier_clean`
- Prefer the CLI entrypoints in `run/`.
- Keep env-specific logic in `envs/underwater_adapter.py`, not in the trainer.
- Keep runtime shielding separate from optimization logic.
- Document meaningful repo changes in `timeline/` using obvious timestamped `.md` files.

## Main entrypoints

- `run/train_safe_mhlb.py`
- `run/eval_safe_mhlb.py`
- `run/visualize_safe_mhlb.py`

## Important toggles

- `--fallback-controller {none,nominal,mpc}`
- `--shield-enabled / --no-shield-enabled`
- `--lyapunov-enabled / --no-lyapunov-enabled`
- `--safety-enabled / --no-safety-enabled`
- `--barrier-enabled / --no-barrier-enabled`

## Validation

```bash
source .venv/bin/activate
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -q tests
```

## Methodology

1. ask questions if you don't undertsand something
2. run everything in the venv
3. document the changes
