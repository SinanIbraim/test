# my_rep — My Modifications & Scripts (calf-enhance fork)

> **This README describes the `my_rep/` folder:** custom bash wrappers, MLflow helpers, and evaluation/plotting scripts that are **not** part of the original [calf-enhance](https://github.com/aidagroup/calf-enhance) repo. The original repo uses `reproduce/` for training; here we use `my_rep/` scripts that call `run/*.py` with different defaults and workflows.

---

## How this differs from the original repo

| Original repo | This fork (my_rep) |
|---------------|--------------------|
| `reproduce/train_calf_enhance_5seeds.sh`, `train_td3_5seeds.sh`, etc. | `my_rep/quick_train.sh`, `run_training_with_mlflow.sh`, `train_calf_arcs.sh`, `train_td3_arcs.sh` |
| Standard CALF/TD3 training | Same + **arc-based training** (CALF/TD3 with spawn arcs), **batch evaluation** on a grid, **success-rate plotting** |
| MLflow via `mlflow ui` (manual) | Scripts that start/restart MLflow UI and fix malformed-metrics issues |
| No GPU monitor script | `monitor_gpu.sh` |
| No `run/eval_td3_batch.py` / `run/train_*_arcs.py` in docs | These are used by the bash scripts below |

**Python scripts used by my_rep (live in `run/`):**

- `run/train_calf_enhance.py` — CALF training (used by `quick_train.sh`, `quick_train_simple.sh`, `run_training_with_mlflow.sh`)
- `run/train_calf_arcs.py` — CALF with arc-based spawn (used by `train_calf_arcs.sh`)
- `run/train_td3_arcs.py` — TD3 with arc-based spawn (used by `train_td3_arcs.sh`, `quick_train_arcs.sh`)
- `run/eval_td3_batch.py` — Grid evaluation for TD3 (used by `run_eval_td3.sh`, `run_latest_eval.sh`)

**Python script in my_rep:**

- `plot_eval_success.py` — Reads `evals/eval_XXX/results.json`, plots success rate vs eval number; run manually.

---

## Fixing MLflow “malformed metrics” errors

If you see:

```
INTERNAL_ERROR: Metric 'charts/episodic_length' is malformed
```

run:

```bash
cd /path/to/calf-enhance/my_rep
./clean_and_restart_mlflow.sh
```

(Replace `/path/to/calf-enhance` with your repo root; scripts currently hardcode `/home/gun_wsl/GitHub/calf-enhance` — adjust if needed.)

---

## Required run message (train_td3_arcs.sh / train_calf_arcs.sh)

When you run `train_td3_arcs.sh` or `train_calf_arcs.sh`, you are prompted for a short description of the run. The message is required (empty = run aborted). It is saved as `RUN_MESSAGE.md` and in the run config JSON in the run folder (e.g. `run/map_runs/YYYY-MM-DD/td3_arcs_XXX_seedYY/`). Useful for documenting experiments.

---

## Scripts overview

### 1. `clean_and_restart_mlflow.sh` — Reset MLflow

- Stops all MLflow processes  
- Backs up current `run/mlruns`  
- Creates a clean MLflow structure  
- Starts MLflow UI again

```bash
./clean_and_restart_mlflow.sh
```

### 2. `quick_train.sh` — Quick CALF demo

- Starts MLflow UI  
- Runs CALF training for 50,000 steps with video, seed 42  
- Calls: `run/train_calf_enhance.py`  

```bash
./quick_train.sh
```

### 3. `quick_train_simple.sh` — Quick CALF with simple rendering

- Same idea as `quick_train.sh` but temporarily patches `run/train_calf_enhance.py` to use `render_style="simple"`, then restores it.  
- Calls: `run/train_calf_enhance.py`  

```bash
./quick_train_simple.sh
```

### 4. `run_training_with_mlflow.sh` — Full CALF training with MLflow

- Ensures MLflow UI is running, then runs CALF training with configurable steps, seed, video, learning rate, render style, etc.  
- Calls: `run/train_calf_enhance.py`  

```bash
./run_training_with_mlflow.sh
# With options (examples):
./run_training_with_mlflow.sh --total-timesteps 1000000 --seed 123 --capture-video --render-style simple
```

### 5. `train_calf_arcs.sh` — CALF with arc-based spawns

- Long-running CALF training with arc generator (spawn areas along arcs).  
- Calls: `run/train_calf_arcs.py`  
- You can override options at the end of the command.

```bash
./train_calf_arcs.sh
./train_calf_arcs.sh --seed 23 --full-cycle-repeats 3 --arc-repeats 5 --no-with-circle-obstacle
```

### 6. `train_td3_arcs.sh` — TD3 with arc-based spawns

- Long-running TD3 training with the same arc setup.  
- Calls: `run/train_td3_arcs.py`  

```bash
./train_td3_arcs.sh
./train_td3_arcs.sh --seed 2 --full-cycle-repeats 3 --arc-repeats 5 --eval-grid-size 15
```

### 7. `quick_train_arcs.sh` — Short TD3 arcs run

- Shorter TD3 arcs run for quick tests (fewer steps, smaller repeats).  
- Calls: `run/train_td3_arcs.py`  

```bash
./quick_train_arcs.sh
```

### 8. `run_eval_td3.sh` — Batch TD3 evaluation on a grid

- Runs `run/eval_td3_batch.py` for a given model (folder or `model.pt` path).  
- Options: grid size, timeout, seed, circle obstacle, fast mode, early stop.

```bash
./run_eval_td3.sh run/map_runs/2025-09-17/td3_arcs_016_seed1
./run_eval_td3.sh run/map_runs/2025-09-17/td3_arcs_016_seed1 --grid 31x31 --timeout 60 --seed 123 --no-circle --no-fast
```

### 9. `run_latest_eval.sh` — Evaluate latest TD3 model

- Finds the newest `model.pt` under `run/map_runs` and runs batch evaluation.  
- First argument: timeout (default 30.0); rest passed to `eval_td3_batch.py`.  

```bash
./run_latest_eval.sh
./run_latest_eval.sh 45.0
```

### 10. `start_mlflow_ui.sh` — Start MLflow UI only

- Starts MLflow UI (or reports if already running).  

```bash
./start_mlflow_ui.sh
```

### 11. `monitor_gpu.sh` — GPU monitoring

- Checks GPUs and runs a 1-second refresh view of utilization, memory, temperature, power.  
- Requires `nvidia-smi`.  

```bash
./monitor_gpu.sh
```

### 12. `plot_eval_success.py` — Success rate vs eval number

- Reads `evals/eval_XXX/results.json` under a model directory and plots success rate vs eval index.  
- Not called by any bash script; run manually from repo root.  

```bash
uv run python my_rep/plot_eval_success.py run/map_runs/.../calf_arcs_XXX_seedYY [--output success_vs_eval.png]
```

---

## Recommended workflow

**First time or after MLflow errors:**

```bash
cd /path/to/calf-enhance/my_rep
./clean_and_restart_mlflow.sh
./quick_train.sh
```

**Normal use:**

```bash
cd /path/to/calf-enhance/my_rep
./quick_train.sh
# or
./run_training_with_mlflow.sh
# or for arc-based training
./train_calf_arcs.sh
./train_td3_arcs.sh
```

**View results**

- MLflow UI: http://localhost:5000  
- Videos: `../run/videos/<experiment_name>/`  
- MLflow log: `tail -f ../mlflow_ui.log`  

---

## GPU monitoring (manual)

```bash
watch -n 1 nvidia-smi
# or
nvidia-smi --query-gpu=timestamp,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv -l 1
# or
pip install gpustat && gpustat -i 1
```

---

## Useful commands

```bash
# Stop MLflow UI
pkill -f 'mlflow ui'

# Check MLflow processes
ps aux | grep mlflow

# View MLflow log
tail -f ../mlflow_ui.log

# List experiments
ls -la ../run/mlruns/

# Check GPU
nvidia-smi

# Check PyTorch sees GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Devices:', torch.cuda.device_count())"
```

---

## Quick start after an error

```bash
cd /path/to/calf-enhance/my_rep
./clean_and_restart_mlflow.sh
./quick_train.sh
```

Then open http://localhost:5000 in your browser.
