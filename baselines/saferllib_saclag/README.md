# saferl-lib SAC-Lag baseline

This directory adds a **separate external SAC-Lag baseline** using the upstream `saferl-lib` implementation without modifying your existing environment logic, adapter logic, trainer, shield, fallback, replay buffer, or losses.

## Layout

- upstream repo: `external/saferl-lib/`
- local bridge code: `baselines/saferllib_saclag/`
- outputs: `results/saferllib_saclag/`

## What is wrapped

The baseline uses `UnderwaterDroneEnv` unchanged and only adds a thin wrapper that maps:

- `info["safety_cost"]` -> `info["cost"] = [safety_cost]`
- `info["is_success"]` -> `info["success"]`
- `info["safety_cost"] <= 0` -> `info["state_safe"]`

Hard violations remain separately available as `info["is_in_high_cost_area"]` and are reported in evaluation summaries.

## Exact upstream clone / update commands

Clone if missing:

```bash
git clone https://github.com/nrgrp/saferl-lib external/saferl-lib
```

Update if already present:

```bash
git -C external/saferl-lib pull --ff-only
```

Optional reference-only repo:

```bash
git clone https://github.com/liuzuxin/FSRL external/fsrl_ref
# or
git -C external/fsrl_ref pull --ff-only
```

## Install dependencies in an isolated environment

Example using a dedicated virtualenv:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
python -m venv .venv-saferllib
source .venv-saferllib/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt
```

Notes:

- `saferl-lib` itself currently has no local `setup.py`/`pyproject.toml`; the training/eval scripts add `external/saferl-lib` to `sys.path` automatically.
- this local underwater baseline path does **not** require `safety-gymnasium`.
- the upstream utility module was made tolerant of missing Hydra/Safety-Gymnasium so the baseline can use SAC-Lag directly on the wrapped local environment without pulling the full upstream Hydra experiment stack.

## Train SAC-Lag on the underwater environment

Default fair-budget run:

```bash
source .venv-saferllib/bin/activate
python baselines/saferllib_saclag/train_saferllib_saclag.py \
  --seed 1 \
  --total-timesteps 120000 \
  --max-episode-steps 1500 \
  --terminate-on-bad-zone True \
  --eval-every 2000 \
  --eval-episodes 1 \
  --eval-seeds 1 \
  --final-eval-episodes 10 \
  --final-eval-seeds 1
```

Example multi-seed training launches:

```bash
source .venv-saferllib/bin/activate
python baselines/saferllib_saclag/train_saferllib_saclag.py --seed 1 --run-name saclag_seed1
python baselines/saferllib_saclag/train_saferllib_saclag.py --seed 2 --run-name saclag_seed2
python baselines/saferllib_saclag/train_saferllib_saclag.py --seed 3 --run-name saclag_seed3
```

## Evaluate a trained model

```bash
source .venv-saferllib/bin/activate
python baselines/saferllib_saclag/eval_saferllib_saclag.py \
  --model-path results/saferllib_saclag/<run_dir>/final_model.zip \
  --vecnormalize-path results/saferllib_saclag/<run_dir>/vecnormalize.pkl \
  --seeds 1 2 3 \
  --episodes-per-seed 20
```

If normalization is disabled, `--vecnormalize-path` may be omitted.

## Aggregate summaries across runs

```bash
source .venv-saferllib/bin/activate
python baselines/saferllib_saclag/aggregate_results.py \
  --input-root results/saferllib_saclag \
  --output-dir results/saferllib_saclag/aggregate
```

## Output artifacts

Training and evaluation write separate baseline results including:

- per-episode CSV/JSON
- per-seed summary CSV/JSON
- aggregate summary CSV/JSON
- saved model checkpoint(s)
- optional `vecnormalize.pkl`

## Validation

- The training script calls `stable_baselines3.common.env_checker.check_env` before training by default.
- The local wrapper asserts observation shape/dtype, action bounds, finite reward/cost, and presence/type of the safety fields.