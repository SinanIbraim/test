# Flexible SAFE-MHLB evaluation guide

This guide explains the new flexible evaluation workflow added around the existing SAFE-MHLB evaluation scripts.

It is built for the request to control:

- which model is evaluated,
- actor-only vs actor+fallback vs fallback-only,
- MPC vs nominal fallback,
- whether the episode terminates on bad-zone entry,
- how start states are generated,
- whether evaluation is trajectory-based or live,
- whether live mode starts from mouse click or from a predefined initialization process.

The main launcher is:

```bash
bash run/eval_safe_mhlb_flexible.sh
```

The shell file is intentionally the main user-facing control surface.

---

## 1) Activate the environment first

From repo root:

```bash
cd /home/aida-conv/Desktop/Sinan/Calf_barrier_clean
source .venv/bin/activate
```

---

## 2) Default behavior

If you run:

```bash
bash run/eval_safe_mhlb_flexible.sh
```

the workflow will, by default:

- auto-pick the **latest** `model.pt` under `run/experiments/`,
- run in **trajectory mode** (headless, not live),
- use **shielded policy mode with MPC fallback**,
- use **safe random starts below the bad area**,
- generate about **100 starts**,
- save:
  - `results.json`
  - `trajectories.png`

under a timestamped directory inside the selected model folder:

```text
run/experiments/.../flexible_eval/flex_eval_.../
```

---

## 3) Main shell variables

Open `run/eval_safe_mhlb_flexible.sh` and edit the block near the top.

### Model selection

```bash
MODEL_PATH=latest
```

- `latest` means: use the most recently trained `model.pt`
- or set an explicit checkpoint path

Example:

```bash
MODEL_PATH=/home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments/2026-04-15/safe_mhlb_clean_003_seed203/model.pt
```

---

### Runtime mode

```bash
RUN_MODE=trajectories
```

Options:

- `trajectories` → headless batch evaluation, trajectory picture generation
- `live` → human-rendered live run(s)

### Live recording

You can optionally record live runs to **GIF** from the shell file.

This now follows the same basic style used by training-time GIF generation: sampled frame capture with a hard cap on total frames.

```bash
RECORD_LIVE=1
RECORD_FPS=12
RECORD_FRAME_SKIP=4
RECORD_MAX_FRAMES=250
```

Notes:

- recording is intended for `RUN_MODE=live`
- output format is now **GIF**
- frame capture is intentionally limited by `RECORD_FRAME_SKIP` and `RECORD_MAX_FRAMES`
- this is meant to avoid the freeze/RAM blow-up you were seeing
- recordings are saved under the run output directory in `live_recordings/`

---

### Control mode

These two variables work together:

```bash
POLICY_MODE=shielded
FALLBACK_CONTROLLER=mpc
```

#### Actor only

```bash
POLICY_MODE=actor_only
FALLBACK_CONTROLLER=none
```

#### Actor + MPC fallback

```bash
POLICY_MODE=shielded
FALLBACK_CONTROLLER=mpc
```

#### Actor + nominal fallback

```bash
POLICY_MODE=shielded
FALLBACK_CONTROLLER=nominal
```

#### MPC only

```bash
POLICY_MODE=fallback_only
FALLBACK_CONTROLLER=mpc
```

#### Nominal only

```bash
POLICY_MODE=fallback_only
FALLBACK_CONTROLLER=nominal
```

---

### Bad-zone termination behavior

```bash
TERMINATE_ON_BAD_ZONE_MODE=checkpoint
```

Options:

- `checkpoint` → use what the model was trained/evaluated with
- `true` → force episode termination when entering the bad area
- `false` → do **not** terminate the episode on bad-zone entry

---

## 4) Start generation / initialization modes

The new workflow supports several start generation modes through:

```bash
START_MODE=sample_safe_lower
```

### Available modes

#### `sample_safe_lower`
Random safe starts only in the lower part of the map, i.e. below the bad area.

#### `sample_safe_all`
Random safe starts over the whole map, excluding unsafe placements.

#### `sample_safe_custom_box`
Random safe starts only inside your custom box:

```bash
BOX_X_MIN=-2.75
BOX_X_MAX=2.75
BOX_Y_MIN=0.2
BOX_Y_MAX=3.0
```

#### `grid_safe_lower`
Safe starts from a filtered grid in the lower part of the map.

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

You click in the window to choose the drone start location.

---

## 5) Number of initialization points

For trajectory runs, the number of starts is controlled by:

```bash
NUM_STARTS=100
```

This is the main knob for “high quality” multi-trajectory pictures.

If you want about 100 trajectories, keep:

```bash
NUM_STARTS=100
```

For grid modes, `GRID_NX` and `GRID_NY` also matter:

```bash
GRID_NX=10
GRID_NY=10
```

The grid is filtered for safe starts, then optionally downsampled to at most `NUM_STARTS`.

---

## 6) Start-state dynamics quality knobs

For clean and repeatable trajectory figures, use deterministic starts:

```bash
SPAWN_RANDOM_ANGLE=0
SPAWN_VELOCITY_STD=0.0
```

If you want more natural/randomized initialization:

```bash
SPAWN_RANDOM_ANGLE=1
SPAWN_VELOCITY_STD=0.15
```

You can also control minimum obstacle clearance for accepted starts:

```bash
START_CLEARANCE=0.10
```

And the lower-mode safety margin below the bad area:

```bash
START_Y_MARGIN_BELOW_BAD_ZONE=0.10
```

---

## 7) Episode length

Episode length is controlled directly in **timesteps**:

```bash
MAX_STEPS=1500
```

This applies both to:

- trajectory batch evaluation,
- live runs,
- click-to-spawn live evaluation.

---

## 8) Live evaluation

To run live on screen:

```bash
RUN_MODE=live \
START_MODE=single_point \
START_X=0.0 \
START_Y=0.8 \
MAX_STEPS=1500 \
bash run/eval_safe_mhlb_flexible.sh
```

### Live + click-to-spawn

```bash
RUN_MODE=live \
START_MODE=click \
MAX_STEPS=1500 \
bash run/eval_safe_mhlb_flexible.sh
```

Behavior:

- the render window opens,
- you left-click the desired start point,
- the episode runs from that point,
- it ends after `MAX_STEPS`, goal reach, or any other terminal condition.

### Live + recording to GIF

```bash
RUN_MODE=live \
START_MODE=click \
RECORD_LIVE=1 \
RECORD_FPS=12 \
RECORD_FRAME_SKIP=4 \
RECORD_MAX_FRAMES=250 \
bash run/eval_safe_mhlb_flexible.sh
```

If you need an even lighter capture, increase `RECORD_FRAME_SKIP` or decrease `RECORD_MAX_FRAMES`.

---

## 9) Example workflows

### A. Default high-quality trajectory figure from the latest model

```bash
bash run/eval_safe_mhlb_flexible.sh
```

### B. Actor only, all safe map starts, 100 trajectories

```bash
POLICY_MODE=actor_only \
FALLBACK_CONTROLLER=none \
START_MODE=sample_safe_all \
NUM_STARTS=100 \
bash run/eval_safe_mhlb_flexible.sh
```

### C. MPC only, do not terminate on bad zone

```bash
POLICY_MODE=fallback_only \
FALLBACK_CONTROLLER=mpc \
TERMINATE_ON_BAD_ZONE_MODE=false \
START_MODE=sample_safe_all \
NUM_STARTS=80 \
bash run/eval_safe_mhlb_flexible.sh
```

### D. Shielded actor with MPC fallback, lower-map starts only

```bash
POLICY_MODE=shielded \
FALLBACK_CONTROLLER=mpc \
START_MODE=sample_safe_lower \
NUM_STARTS=100 \
bash run/eval_safe_mhlb_flexible.sh
```

### E. Evaluate a specific model instead of the latest one

```bash
MODEL_PATH=/home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments/2026-04-15/safe_mhlb_clean_003_seed203/model.pt \
bash run/eval_safe_mhlb_flexible.sh
```

### F. Live run from a mouse click with MPC only

```bash
RUN_MODE=live \
START_MODE=click \
POLICY_MODE=fallback_only \
FALLBACK_CONTROLLER=mpc \
MAX_STEPS=1500 \
bash run/eval_safe_mhlb_flexible.sh
```

---

## 10) Direct Python usage

If you prefer to run the Python entrypoint directly:

```bash
python run/eval_safe_mhlb_flexible.py --help
```

Example:

```bash
python run/eval_safe_mhlb_flexible.py \
  --policy-mode shielded \
  --fallback-controller mpc \
  --start-mode sample_safe_lower \
  --num-starts 100 \
  --max-steps 1500
```

If `--model-path` is omitted, the latest model is used automatically.

---

## 11) Outputs

By default the workflow saves:

- `results.json`
- `trajectories.png`

If live recording is enabled, it also saves one file per live episode in:

- `live_recordings/episode_001.gif`

These can be controlled with:

```bash
SAVE_JSON=1
SAVE_PLOT=1
PLOT_DPI=240
RECORD_LIVE=0
```

---

## 12) Notes

- This workflow was added **without replacing** the existing `run/eval_safe_mhlb.py` and `run/visualize_safe_mhlb.py` entrypoints.
- It is meant to be the new **single configurable evaluation workflow** for the use cases requested in this repo.
- For meaningful repo history, the change is also documented in `timeline/`.