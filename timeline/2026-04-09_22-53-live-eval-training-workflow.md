# 2026-04-09 22:53 — Live eval training workflow and 1500-step episodes

## Summary

This update aligns the training workflow with the requested runtime behavior for the underwater SAFE-MHLB setup:

- training episodes target about `1500` steps,
- one live evaluation episode runs every `2000` training timesteps,
- TensorBoard remains part of the default workflow,
- training, live-eval, and final evaluation artifacts are documented and saved in the run directory.

## Config updates

- Changed `TrainConfig.max_episode_steps` default from `1200` to `1500`.
- Changed `TrainConfig.eval_every` default from `20000` to `2000`.
- Added live-eval specific controls:
  - `eval_episodes`
  - `eval_max_episode_steps`
  - `eval_policy_mode`
  - `eval_render_enabled`
  - `eval_render_style`

## Trainer updates

- Added a separate in-training evaluation path in `src/trainer.py`.
- Live evaluation uses its own environment so training replay/state are not polluted.
- The live-eval path rolls recurrent hidden state forward the same way as the post-training evaluation path.
- At each eval trigger, the trainer records:
  - mean reward,
  - reward std,
  - success rate,
  - violation rate,
  - intervention rate,
  - actor accepted rate,
  - mean episode length,
  - mean minimum safety margin.

## Artifacts

- Training still writes `train_metrics.csv` and `training_summary.png`.
- Live evaluation now writes:
  - `live_eval.csv`
  - `live_eval_summary.png`
- TensorBoard now includes a `live_eval/*` group.

## Workflow script updates

- Updated `run/full_safe_training_visualized.sh` to default to:
  - `MAX_EPISODE_STEPS=1500`
  - `LIVE_EVAL_EVERY=2000`
  - `LIVE_EVAL_EPISODES=1`
  - `LIVE_EVAL_MAX_EPISODE_STEPS=1500`
- The script now keeps the live plotting loop aware of both training and live-eval CSV outputs.

## Documentation updates

- Expanded `README.md` with:
  - the proper full-run command,
  - TensorBoard usage,
  - live-eval behavior,
  - run artifacts,
  - the main knobs for changing episode length, evaluation frequency, rendering, shielding, and curriculum.

## Notes

- The live evaluation trigger is based on **training timesteps**, not completed episodes.
- This choice matches the existing trainer structure and gives predictable periodic monitoring during optimization.