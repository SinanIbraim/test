# Flexible SAC-Lag evaluation guide

This guide explains the **feature-complete SAC-Lag flexible evaluation workflow**.

It is intentionally similar in usability to `run/eval_safe_mhlb_flexible.sh`, but it does **not** modify any SAFE-MHLB file.

Main launcher:

```bash
bash run/eval_saferllib_saclag_flexible.sh
```

The shell file is the main user-facing control surface.

---

## 1) Activate the environment first

From repo root:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate
```

or, if you use the dedicated baseline env:

```bash
source .venv-saferllib/bin/activate
```

---

## 2) Default behavior

If you run:

```bash
bash run/eval_saferllib_saclag_flexible.sh
```

the workflow will, by default:

- auto-pick the latest SAC-Lag checkpoint under `results/saferllib_saclag/`,
- run in **trajectory mode** (headless, not live),
- use **safe grid starts below the bad area**,
- generate about **30 starts**,
- save:
  - `results.json`
  - `trajectories.png`

under a timestamped directory inside the selected SAC-Lag run folder:

```text
results/saferllib_saclag/.../flexible_eval/flex_eval_.../
```

---

## 3) Main shell variables

Open `run/eval_saferllib_saclag_flexible.sh` and edit the block near the top.

### Model selection

```bash
MODEL_PATH=latest
LATEST_RUN_NAME=
OUTPUT_DIR=
```

- `latest` means: use the most recent SAC-Lag run/checkpoint under `results/saferllib_saclag/`
- or set an explicit `final_model.zip`
- or set an explicit run directory

Example explicit run name:

```bash
LATEST_RUN_NAME=saclag_seed203_2026-04-24_01-51-41
```

---

### Runtime mode

```bash
RUN_MODE=trajectories
```

Options:

- `trajectories` → headless batch evaluation + trajectory figure
- `live` → human-rendered live run(s)

### Live recording

You can optionally record live runs to **GIF**.

```bash
RECORD_LIVE=1
RECORD_FPS=12
RECORD_FRAME_SKIP=4
RECORD_MAX_FRAMES=250
```

Notes:

- recording is intended for `RUN_MODE=live`
- output format is **GIF**
- recordings are saved under the output directory in `live_recordings/`

---

### Episode termination behavior

```bash
TERMINATE_ON_BAD_ZONE_MODE=checkpoint
```

Options:

- `checkpoint` → use what the SAC-Lag run stored in `train_config.json`
- `true` → force bad-zone termination
- `false` → do not terminate on bad-zone entry

---

## 4) Start generation / initialization modes

The SAC-Lag flexible evaluator supports the same practical start-generation modes:

```bash
START_MODE=sample_safe_lower
```

### Available modes

#### `sample_safe_lower`
Random safe starts only below the bad area.

#### `sample_safe_all`
Random safe starts over the whole map.

#### `sample_safe_custom_box`
Random safe starts inside your custom box.

#### `grid_safe_lower`
Safe starts from a filtered grid below the bad area.

#### `grid_safe_all`
Safe starts from a filtered grid over the whole map.

#### `grid_safe_custom_box`
Safe starts from a filtered custom box grid.

#### `single_point`
Use one fixed point:

```bash
START_MODE=single_point
START_X=0.0
START_Y=0.8
```

#### `click`
Live-only mouse click initialization.

---

## 5) Number of initialization points

For trajectory runs, the main knob is:

```bash
NUM_STARTS=30
```

Grid density is controlled by:

```bash
GRID_NX=10
GRID_NY=10
```

---

## 6) Safe-start controls

You can control start validity through:

```bash
START_CLEARANCE=0.10
START_Y_MARGIN_BELOW_BAD_ZONE=0.10
```

Custom box limits:

```bash
BOX_X_MIN=-2.75
BOX_X_MAX=2.75
BOX_Y_MIN=0.2
BOX_Y_MAX=3.6
```

---

## 7) Spawn dynamics controls

For deterministic starts, keep:

```bash
SPAWN_RANDOM_ANGLE=0
SPAWN_VELOCITY_STD=0.0
```

You can loosen them if you want noisier initialization.

---

## 8) Deterministic vs stochastic SAC-Lag evaluation

```bash
DETERMINISTIC=1
```

- `1` → deterministic actions
- `0` → stochastic policy sampling

---

## 9) Example runs

### A. Default trajectory run

```bash
bash run/eval_saferllib_saclag_flexible.sh
```

### B. Evaluate a specific run

```bash
LATEST_RUN_NAME=saclag_seed203_2026-04-24_01-51-41 bash run/eval_saferllib_saclag_flexible.sh
```

### C. Evaluate a specific checkpoint path

```bash
MODEL_PATH=/home/aida-conv/Desktop/Sinan/Calf_barrier_clean/results/saferllib_saclag/saclag_seed203_2026-04-24_01-51-41/final_model.zip \
bash run/eval_saferllib_saclag_flexible.sh
```

### D. Live evaluation with click-to-start

```bash
RUN_MODE=live START_MODE=click RECORD_LIVE=1 bash run/eval_saferllib_saclag_flexible.sh
```

### E. Many safe sampled starts below the bad zone

```bash
START_MODE=sample_safe_lower NUM_STARTS=100 bash run/eval_saferllib_saclag_flexible.sh
```

### F. Stochastic evaluation

```bash
DETERMINISTIC=0 bash run/eval_saferllib_saclag_flexible.sh
```

---

## 10) Output layout

Outputs are saved under:

```text
results/saferllib_saclag/<run_dir>/flexible_eval/flex_eval_.../
```

Typical files:

- `results.json`
- `trajectories.png`
- `live_recordings/*.gif` (if enabled)

---

## 11) Important difference from SAFE-MHLB flexible eval

This SAC-Lag workflow mirrors the **render/start/output usability** of SAFE-MHLB flexible eval, but it does **not** expose SAFE-MHLB-specific shield/fallback policy modes.

That is intentional: SAC-Lag here is evaluated as a standalone learned baseline.
