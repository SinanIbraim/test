# How to run the external saferl-lib SAC-Lag baseline

This guide covers the **new external SAC-Lag launcher only**.

It does **not** modify or replace any SAFE-MHLB workflow.

---

## 1) Activate the baseline environment

From repo root:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv-saferllib/bin/activate
```

If you do not have `.venv-saferllib`, create it first and install:

```bash
python -m venv .venv-saferllib
source .venv-saferllib/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt
```

Important:

- this baseline path does **not** need `safety-gymnasium`,
- the requirements file was intentionally reduced to avoid the `gymnasium` vs `safety-gymnasium` resolver conflict,
- the launcher uses your wrapped local `UnderwaterDroneEnv`, not upstream Safety-Gymnasium env factories.

If you prefer to keep using your current `.venv`, you can also install the baseline-only extras there:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate
python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt
```

---

## 2) Main training launcher

Use:

```bash
bash run/full_saferllib_saclag_tensorboard.sh
```

This launcher:

- activates the repo environment if available,
- checks that the external SAC-Lag dependencies are actually installed,
- starts TensorBoard automatically in the background,
- launches the external SAC-Lag baseline,
- writes session logs under `run/session_logs/saferllib_saclag_<timestamp>/`,
- saves results under `results/saferllib_saclag/`.

If required baseline packages are missing, the script now fails **early** with an explicit install command instead of dropping into a long Python traceback.

---

## 3) TensorBoard is auto-started

By default the launcher tries to start TensorBoard automatically at:

```text
http://127.0.0.1:6107
```

It logs TensorBoard output into the current session log directory.

You can change the port:

```bash
TB_PORT=6110 bash run/full_saferllib_saclag_tensorboard.sh
```

You can disable TensorBoard auto-start and training-side TensorBoard logging:

```bash
ENABLE_TENSORBOARD=0 bash run/full_saferllib_saclag_tensorboard.sh
```

---

## 4) Fairness-aligned defaults

The launcher is intentionally shaped to be comparable to prior SAFE-MHLB training where appropriate:

- same repo root and venv-style workflow,
- same style of session logging,
- same episode cap default: `MAX_EPISODE_STEPS=1500`,
- same seed-style launch variable,
- same environment reward knobs exposed explicitly,
- same bad-zone termination toggle exposed explicitly,
- periodic evaluation during training,
- TensorBoard enabled by default.

It does **not** enable shield / fallback / barrier / Lyapunov logic because this is meant to be the standalone SAC-Lag baseline.

---

## 5) Important default values

Current launcher defaults:

```text
SEED=203
TOTAL_TIMESTEPS=500000
LEARNING_STARTS=6000
BATCH_SIZE=128
BUFFER_SIZE=310000
MAX_EPISODE_STEPS=1500
EVAL_EVERY=20000
EVAL_EPISODES=1
FINAL_EVAL_EPISODES=10
CURRICULUM_STAGE=safety_first
TERMINATE_ON_BAD_ZONE=1
COST_CONSTRAINT=5.0
ENABLE_TENSORBOARD=1
```

---

## 6) Example runs

### A. Default long run

```bash
bash run/full_saferllib_saclag_tensorboard.sh
```

### B. Different seed

```bash
SEED=202 bash run/full_saferllib_saclag_tensorboard.sh
```

### C. Longer evaluation cadence

```bash
EVAL_EVERY=50000 EVAL_EPISODES=2 bash run/full_saferllib_saclag_tensorboard.sh
```

### D. One-line run with custom budget

```bash
TOTAL_TIMESTEPS=120000 MAX_EPISODE_STEPS=1500 SEED=1 bash run/full_saferllib_saclag_tensorboard.sh
```

### E. Multiline safe shell format

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv-saferllib/bin/activate

env \
  SEED=1 \
  TOTAL_TIMESTEPS=120000 \
  MAX_EPISODE_STEPS=1500 \
  EVAL_EVERY=20000 \
  ENABLE_TENSORBOARD=1 \
  bash run/full_saferllib_saclag_tensorboard.sh
```

---

## 7) Where outputs go

### Session logs

```text
run/session_logs/saferllib_saclag_<timestamp>/
```

Typical files:

- `full_saferllib_saclag_train.log`
- `tensorboard.log`
- `tensorboard.pid` (if auto-start succeeded)

### Training results

```text
results/saferllib_saclag/<run_name>/
```

Typical files/dirs:

- `train_config.json`
- `implementation_metadata.json`
- `final_model.zip`
- `vecnormalize.pkl` (if used)
- `tensorboard/`
- `periodic_eval/`
- `final_eval/`

---

## 8) How to stop TensorBoard

If the launcher created a PID file, stop it with:

```bash
kill "$(cat run/session_logs/saferllib_saclag_<timestamp>/tensorboard.pid)"
```

Or manually kill any existing TensorBoard bound to the chosen port.

---

## 9) How to evaluate a trained SAC-Lag model afterward

```bash
source .venv-saferllib/bin/activate
python baselines/saferllib_saclag/eval_saferllib_saclag.py \
  --model-path results/saferllib_saclag/<run_name>/final_model.zip \
  --vecnormalize-path results/saferllib_saclag/<run_name>/vecnormalize.pkl \
  --seeds 1 2 3 \
  --episodes-per-seed 20
```

---

## 10) Troubleshooting

### TensorBoard did not start

Check:

```bash
tail -f run/session_logs/saferllib_saclag_<timestamp>/tensorboard.log
```

### Training failed early

Check:

```bash
tail -f run/session_logs/saferllib_saclag_<timestamp>/full_saferllib_saclag_train.log
```

### Error mentions missing `stable_baselines3`, `sb3_contrib`, `pandas`, `tensorboard`, or `gymnasium`

That means the external baseline dependencies are not installed in the environment the launcher is using.

Fix with either:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv-saferllib/bin/activate
python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt
```

or, if you want to keep using `.venv`:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate
python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt
```

### Old pip conflict mentioning `safety-gymnasium` and `gymnasium==0.29.1`

That conflict was caused by unnecessarily installing `safety-gymnasium` for this local baseline path.

Use the updated requirements file and reinstall:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate
python -m pip install -r baselines/saferllib_saclag/requirements-saferllib.txt
```

### Different port needed

```bash
TB_PORT=6115 bash run/full_saferllib_saclag_tensorboard.sh
```
