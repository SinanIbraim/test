Working safe_mlhb reproducibility bundle

Source experiment snapshot:
/home/aida-conv/Desktop/Sinan/Calf_barrier_clean/run/experiments/2026-04-18/safe_mhlb_clean_002_seed203

What this bundle contains:
- run_snapshot/safe_mhlb_clean_002_seed203/: copied training outputs and evaluation artifacts
- code/: snapshot of the current code, runner scripts, environment code, MPC code, and utility modules used to reproduce the result
- SHA256SUMS.txt: integrity hashes for all files in this bundle

Key confirmed settings from run_snapshot/safe_mhlb_clean_002_seed203/train_config.json:
- seed: 203
- env_id: UnderwaterDrone-v0
- method_name: new_method
- method_preset: shield_heavy
- recurrent_enabled: true
- rnn_type: gru
- total_timesteps: 500000
- max_episode_steps: 1500
- eval_policy_mode: shielded
- fallback_controller: mpc
- shield_enabled: true
- lyapunov_enabled: true
- safety_enabled: false
- barrier_enabled: true
- imitation_enabled: true
- terminate_on_bad_zone: true
- curriculum_stage: safety_first

Key runner defaults mirrored in code/run/full_safe_training_tensorboard_only.sh:
- SEED=203
- TOTAL_TIMESTEPS=500000
- LEARNING_STARTS=6000
- BATCH_SIZE=128
- BUFFER_SIZE=310000
- BURN_IN_LEN=8
- TRAIN_SEQ_LEN=32
- MAX_EPISODE_STEPS=1500
- CHECKPOINT_EVERY=20000
- LIVE_EVAL_EVERY=20000
- FALLBACK_CONTROLLER=mpc
- POLICY_MODE=shielded

Suggested reproduction flow from repo root:
1. source .venv/bin/activate
2. export PYTHONPATH="/home/aida-conv/Desktop/Sinan/Calf_barrier_clean:${PYTHONPATH:+:$PYTHONPATH}"
3. bash run/full_safe_training_tensorboard_only.sh

Useful artifacts inside the snapshot:
- model.pt
- train_config.json
- train_metrics.csv
- eval_after_train.log
- evals_clean/
- flexible_eval/
- tensorboard/
- videos/
