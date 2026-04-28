from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal


@dataclass
class TrainConfig:
    seed: int = 1
    env_id: str = "UnderwaterDrone-v0"
    method_name: str = "new_method"
    method_preset: Literal["simplified_default", "shield_heavy", "legacy_full"] = "simplified_default"
    recurrent_enabled: bool = True
    rnn_type: Literal["gru", "lstm"] = "gru"
    burn_in_len: int = 8
    train_seq_len: int = 24
    rnn_hidden_size: int = 256
    feature_dim: int = 256
    total_timesteps: int = 120_000
    max_episode_steps: int = 1500
    learning_starts: int = 5_000
    batch_size: int = 256
    buffer_size: int = 300_000
    gamma: float = 0.99
    beta: float = 0.99
    gamma_c: float = 0.99
    lambda_barrier: float = 0.99
    tau: float = 0.005
    actor_lr: float = 2e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    alpha_init: float = 0.25
    alpha_autotune: bool = True
    target_entropy: float = -1.0
    policy_update_freq: int = 2
    hidden_sizes: tuple[int, ...] = (512, 640, 256)
    horizons: tuple[int, ...] = (1, 4, 8)
    log_every: int = 200
    eval_every: int = 2_000
    eval_episodes: int = 1
    eval_max_episode_steps: int = 1500
    eval_policy_mode: Literal["actor_only", "shielded", "fallback_only"] = "shielded"
    eval_render_enabled: bool = False
    eval_render_style: Literal["default", "simple", "heatmap"] = "default"
    eval_capture_video: bool = False
    eval_capture_frame_skip: int = 4
    eval_capture_max_frames: int = 250
    checkpoint_every: int = 20_000
    tensorboard: bool = True
    cuda: bool = True
    train_render_enabled: bool = False
    train_render_every_n_steps: int = 1
    reward_scale: float = 0.05
    reward_clip_abs: float = 50.0
    gradient_clip_norm: float = 10.0
    target_u: float = 0.5
    target_c: float = 0.1
    dual_lr: float = 3e-4
    lambda_u_max: float = 30.0
    lambda_c_max: float = 30.0
    lambda_b_max: float = 25.0
    safety_mse_weight: float = 1.0
    safety_constraint_weight: float = 0.5
    bounded_weight: float = 0.1
    descent_weight: float = 0.1
    lyapunov_enabled: bool = False
    safety_enabled: bool = False
    barrier_enabled: bool = True
    shield_enabled: bool = True
    fallback_controller: Literal["none", "nominal", "mpc"] = "mpc"
    shield_warmup_steps: int = 0
    shield_ramp_steps: int = 5_000
    min_actor_override_prob: float = 0.10
    store_fallback_transitions: bool = False
    use_known_geometry: bool = True
    use_lyapunov_compare: bool = False
    lyapunov_in_actor: bool = False
    barrier_in_actor: bool = False
    dual_updates_enabled: bool = False
    fixed_lambda_u: float = 0.02
    fixed_lambda_c: float = 0.2
    fixed_lambda_b: float = 0.5
    stage1_fraction: float = 0.35
    stage2_fraction: float = 0.85
    stage1_shield_enabled: bool = False
    stage1_fallback_enabled: bool = False
    stage2_barrier_in_actor: bool = False
    live_console: bool = True
    safety_threshold_h1: float = 0.10
    safety_threshold_h4: float = 0.20
    safety_threshold_h8: float = 0.30
    barrier_threshold_h1: float = 0.15
    barrier_threshold_h4: float = 0.10
    barrier_threshold_h8: float = 0.05
    barrier_margin_floor: float = 0.10
    barrier_sequence_len: int = 8
    lyapunov_sequence_len: int = 8
    sequence_lambda: float = 0.7
    lyapunov_decay: float = 0.9
    imitation_enabled: bool = True
    imitation_weight: float = 1.0
    terminate_on_bad_zone: bool = True
    env_reward_time_penalty: float = 0.0
    env_reward_progress_weight: float = 2.5
    env_reward_goal_closeness_weight: float = 6.0
    env_reward_success_bonus: float = 50.0
    env_reward_bad_zone_penalty: float = 5.0
    env_reward_unsafe_terminal_penalty: float = 40.0
    env_reward_control_penalty: float = 0.02
    env_reward_obstacle_proximity_weight: float = 1.0
    env_reward_obstacle_proximity_radius: float = 0.20
    env_reward_clearance_weight: float = 4.0
    env_reward_clearance_focus_radius: float = 0.75
    env_reward_border_penalty: float = 0.25
    eval_timeout: float = 20.0
    eval_grid_nx: int = 7
    eval_grid_ny: int = 7
    render_style: Literal["default", "simple", "heatmap"] = "simple"
    train_render_style: Literal["default", "simple", "heatmap"] = "heatmap"
    curriculum_stage: Literal["safety_first", "balanced", "goal_seeking"] = "balanced"
    start_below_bad_zone: bool = False
    start_y_margin_below_bad_zone: float = 0.10

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class EvalConfig:
    seed: int = 42
    grid_nx: int = 7
    grid_ny: int = 7
    timeout: float = 20.0
    fallback_controller: Literal["none", "nominal", "mpc"] = "mpc"
    policy_mode: Literal["actor_only", "shielded", "fallback_only"] = "actor_only"
    mpc_use_gpu: bool = False
    visualize_human: bool = False
    headless: bool = True
    capture_video: bool = False
    save_trajectories: bool = True
    make_plot: bool = True
