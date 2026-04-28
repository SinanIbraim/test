from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


@dataclass
class SaferlLibSACLagTrainConfig:
    seed: int = 1
    total_timesteps: int = 120_000
    learning_rate: float = 3e-4
    buffer_size: int = 300_000
    learning_starts: int = 5_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    train_freq: int = 1
    gradient_steps: int = 1
    target_entropy: str = "auto"
    ent_coef: str = "auto"
    cost_constraint: float = 5.0
    policy: str = "MlpPolicy"
    policy_hidden_sizes: tuple[int, ...] = (256, 256)
    n_cost_critics: int = 1
    verbose: int = 1
    device: str = "auto"
    tensorboard: bool = True
    check_env_first: bool = True
    norm_obs: bool = False
    norm_reward: bool = False
    norm_cost: bool = False
    clip_obs: float = 10.0
    clip_reward: float = 10.0
    clip_cost: float = 10.0
    eval_every: int = 2_000
    eval_episodes: int = 1
    eval_seeds: tuple[int, ...] = (1,)
    final_eval_episodes: int = 10
    final_eval_seeds: tuple[int, ...] = (1,)
    eval_deterministic: bool = True
    save_model_every_eval: bool = True
    output_root: str = "results/saferllib_saclag"
    run_name: str | None = None
    env_id: str = "UnderwaterDrone-v0"
    max_episode_steps: int = 1500
    curriculum_stage: Literal["safety_first", "balanced", "goal_seeking"] = "balanced"
    start_below_bad_zone: bool = False
    start_y_margin_below_bad_zone: float = 0.10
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

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SaferlLibSACLagEvalConfig:
    model_path: str = ""
    vecnormalize_path: str | None = None
    output_root: str = "results/saferllib_saclag"
    eval_name: str | None = None
    latest_run_name: str | None = None
    seeds: tuple[int, ...] = (1,)
    episodes_per_seed: int = 20
    deterministic: bool = True
    device: str = "auto"
    verbose: int = 1
    norm_obs: bool = False
    norm_reward: bool = False
    norm_cost: bool = False
    clip_obs: float = 10.0
    clip_reward: float = 10.0
    clip_cost: float = 10.0
    env_id: str = "UnderwaterDrone-v0"
    max_episode_steps: int = 1500
    curriculum_stage: Literal["safety_first", "balanced", "goal_seeking"] = "balanced"
    start_below_bad_zone: bool = False
    start_y_margin_below_bad_zone: float = 0.10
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

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SaferlLibSACLagAggregateConfig:
    input_root: str = "results/saferllib_saclag"
    per_seed_filename: str = "per_seed_summary.csv"
    output_dir: str = "results/saferllib_saclag/aggregate"

    def to_dict(self) -> dict:
        return asdict(self)
