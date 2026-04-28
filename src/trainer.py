from __future__ import annotations

import csv
import math
from collections import Counter, deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.tensorboard import SummaryWriter

from envs.underwater_adapter import make_env_adapter
from MPC.nominal_controller import build_fallback_controller
from src.checkpointing import save_checkpoint, save_config_json
from src.losses import (
    DualVariables,
    compute_barrier_losses,
    compute_lyapunov_losses,
    compute_safety_losses,
    update_dual_variables,
)
from src.metrics import summarize_rollout
from src.new_method import build_method_preset, compute_method_actor_loss, resolve_training_stage
from src.networks import create_safe_networks, soft_update
from src.replay_buffer import SequenceReplayBuffer
from src.shield import ActionDecision, ActionFilter, ActionFilterConfig
from utils.paths import create_run_dir
from utils.plotting import plot_live_eval_csv, plot_training_csv
from utils.seeding import seed_everything


def make_env(
    env_id: str,
    seed: int,
    max_episode_steps: int,
    render_mode: str | None = None,
    render_style: str = "simple",
    curriculum_stage: str = "balanced",
    start_below_bad_zone: bool = False,
    start_y_margin_below_bad_zone: float = 0.10,
    terminate_on_bad_zone: bool = False,
    reward_time_penalty: float = 0.0,
    reward_progress_weight: float = 2.5,
    reward_goal_closeness_weight: float = 6.0,
    reward_success_bonus: float = 12.0,
    reward_bad_zone_penalty: float = 2.5,
    reward_unsafe_terminal_penalty: float = 20.0,
    reward_control_penalty: float = 0.0,
    reward_obstacle_proximity_weight: float = 0.8,
    reward_obstacle_proximity_radius: float = 0.15,
    reward_clearance_weight: float = 0.0,
    reward_clearance_focus_radius: float = 0.5,
    reward_border_penalty: float = 0.15,
):
    if env_id == "UnderwaterDrone-v0":
        from envs.underwaterdrone import UnderwaterDroneEnv

        env = UnderwaterDroneEnv(
            render_mode=render_mode,
            render_style=render_style,
            seed=seed,
            start_below_bad_zone=start_below_bad_zone,
            start_y_margin_below_bad_zone=start_y_margin_below_bad_zone,
            terminate_on_bad_zone=terminate_on_bad_zone,
            reward_time_penalty=reward_time_penalty,
            reward_progress_weight=reward_progress_weight,
            reward_goal_closeness_weight=reward_goal_closeness_weight,
            reward_success_bonus=reward_success_bonus,
            reward_bad_zone_penalty=reward_bad_zone_penalty,
            reward_unsafe_terminal_penalty=reward_unsafe_terminal_penalty,
            reward_control_penalty=reward_control_penalty,
            reward_obstacle_proximity_weight=reward_obstacle_proximity_weight,
            reward_obstacle_proximity_radius=reward_obstacle_proximity_radius,
            reward_clearance_weight=reward_clearance_weight,
            reward_clearance_focus_radius=reward_clearance_focus_radius,
            reward_border_penalty=reward_border_penalty,
        )
        env.set_curriculum_stage(curriculum_stage)
        env.configure_training_objectives(
            terminate_on_bad_zone=terminate_on_bad_zone,
            time_penalty=reward_time_penalty,
            progress_weight=reward_progress_weight,
            goal_closeness_weight=reward_goal_closeness_weight,
            success_bonus=reward_success_bonus,
            bad_zone_penalty=reward_bad_zone_penalty,
            unsafe_terminal_penalty=reward_unsafe_terminal_penalty,
            control_penalty=reward_control_penalty,
            obstacle_proximity_weight=reward_obstacle_proximity_weight,
            obstacle_proximity_radius=reward_obstacle_proximity_radius,
            clearance_weight=reward_clearance_weight,
            clearance_focus_radius=reward_clearance_focus_radius,
            border_penalty=reward_border_penalty,
        )
    else:
        env = gym.make(env_id)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env.action_space.seed(seed)
    return env


def _shield_probability(step: int, warmup: int, ramp: int) -> float:
    if warmup <= 0:
        return 1.0
    if step <= warmup:
        return 0.0
    if ramp <= 0:
        return 1.0
    return float(min(1.0, max(0.0, (step - warmup) / float(ramp))))


def _normalized_horizon_weights(horizons: tuple[int, ...], lam: float) -> dict[int, float]:
    if not horizons:
        return {}
    lam = float(np.clip(lam, 1e-3, 1.0))
    raw = np.asarray([lam**idx for idx, _ in enumerate(horizons)], dtype=np.float32)
    raw = raw / float(raw.sum())
    return {int(h): float(w) for h, w in zip(horizons, raw)}


def _goal_sq(obs: np.ndarray, info, adapter) -> float:
    dist = float(adapter.goal_distance(obs, info))
    return dist * dist


def _min_margin(obs: np.ndarray, info, adapter) -> float:
    margins = adapter.safety_margins(obs, info)
    return float(margins["min"]) if margins is not None else 1.0


def _log_episode_stage_start(*, cfg, step: int, episode_idx: int, stage) -> None:
    if not cfg.live_console:
        return
    print(
        f"[episode-start] ep={episode_idx} step={step}/{cfg.total_timesteps} "
        f"method={cfg.method_preset} stage={stage.name} span=[{stage.start_step},{stage.end_step}]",
        flush=True,
    )


def _slice_tail_pad(x: torch.Tensor, start: int, length: int) -> torch.Tensor:
    idx = torch.arange(start, start + length, device=x.device)
    idx = torch.clamp(idx, max=x.shape[1] - 1)
    return x.index_select(1, idx)


def _discounted_sum(values: torch.Tensor, gamma: float, horizon: int, start: int, length: int) -> torch.Tensor:
    total = torch.zeros_like(_slice_tail_pad(values, start, length))
    for k in range(horizon):
        total = total + (gamma**k) * _slice_tail_pad(values, start + k, length)
    return total


def _hidden_step(module, hidden, obs_t, action_t, prev_action_t, prev_reward_t, prev_done_t):
    if module is None:
        return {}, hidden
    out, hidden = module.forward_sequence(obs_t, action_t, prev_action_t, prev_reward_t, prev_done_t, hidden)
    return {h: float(v[0, 0].item()) for h, v in out.items()}, hidden


def _save_frames_as_gif(frames: list[np.ndarray], output_path: Path, fps: int = 12) -> None:
    if not frames:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for frame in frames]
    duration_ms = max(20, int(round(1000.0 / max(1, fps))))
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )


def _run_eval_episodes(cfg, env, adapter, nets, gate, fallback, device, seed_start: int, video_path: Path | None = None) -> dict:
    action_dim = int(np.prod(env.action_space.shape))
    results = []
    reward_scale = float(cfg.reward_scale)
    reward_clip_abs = float(cfg.reward_clip_abs)
    capture_video = bool(getattr(cfg, "eval_capture_video", False) and video_path is not None)
    capture_frame_skip = max(1, int(getattr(cfg, "eval_capture_frame_skip", 4)))
    capture_max_frames = max(1, int(getattr(cfg, "eval_capture_max_frames", 250)))
    captured_frames: list[np.ndarray] = []

    def _maybe_capture_frame() -> None:
        if not capture_video or len(captured_frames) >= capture_max_frames:
            return
        frame = env.render()
        if frame is not None:
            captured_frames.append(np.asarray(frame, dtype=np.uint8))

    for episode_idx in range(max(1, int(cfg.eval_episodes))):
        obs, info = env.reset(seed=seed_start + episode_idx)
        if cfg.eval_render_enabled:
            env.render()
        elif capture_video and episode_idx == 0:
            _maybe_capture_frame()

        actor_hidden = nets.actor.initial_hidden(1, device)
        safety_hidden = nets.safety_critic.initial_hidden(1, device) if nets.safety_critic is not None else None
        barrier_hidden = nets.barrier_critic.initial_hidden(1, device) if nets.barrier_critic is not None else None
        lyapunov_hidden = nets.lyapunov_critic.initial_hidden(1, device) if nets.lyapunov_critic is not None else None
        prev_action = np.zeros(action_dim, dtype=np.float32)
        prev_reward = 0.0
        prev_done = 1.0

        reward_sum = 0.0
        episode_length = 0
        violation_steps = 0
        interventions = 0
        actor_accepted_steps = 0
        success = False
        min_margin = float("inf")

        for _ in range(max(1, int(cfg.eval_max_episode_steps))):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).view(1, 1, -1)
            prev_action_t = torch.as_tensor(prev_action, dtype=torch.float32, device=device).view(1, 1, -1)
            prev_reward_t = torch.tensor([[[prev_reward]]], dtype=torch.float32, device=device)
            prev_done_t = torch.tensor([[[prev_done]]], dtype=torch.float32, device=device)

            with torch.inference_mode():
                actor_action_t, _, _, actor_hidden = nets.actor.sample_sequence(obs_t, prev_action_t, prev_reward_t, prev_done_t, actor_hidden)
            actor_action = actor_action_t[0, 0].detach().cpu().numpy().astype(np.float32)
            fallback_action = actor_action.copy() if fallback is None else np.asarray(fallback.get_action(obs), dtype=np.float32)

            if cfg.eval_policy_mode == "actor_only":
                action = actor_action
                actor_accepted_steps += 1
                with torch.inference_mode():
                    _, safety_hidden = _hidden_step(nets.safety_critic, safety_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                    _, barrier_hidden = _hidden_step(nets.barrier_critic, barrier_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                    _, lyapunov_hidden = _hidden_step(nets.lyapunov_critic, lyapunov_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
            elif cfg.eval_policy_mode == "fallback_only":
                action = fallback_action
                with torch.inference_mode():
                    _, safety_hidden = _hidden_step(nets.safety_critic, safety_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                    _, barrier_hidden = _hidden_step(nets.barrier_critic, barrier_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                    _, lyapunov_hidden = _hidden_step(nets.lyapunov_critic, lyapunov_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
            else:
                with torch.inference_mode():
                    rv, next_safety_hidden = _hidden_step(nets.safety_critic, safety_hidden, obs_t, torch.as_tensor(actor_action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                    bv, next_barrier_hidden = _hidden_step(nets.barrier_critic, barrier_hidden, obs_t, torch.as_tensor(actor_action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                    _, next_lyapunov_hidden = _hidden_step(nets.lyapunov_critic, lyapunov_hidden, obs_t, torch.as_tensor(actor_action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                action, decision = gate.select_action(actor_action, fallback_action, rv, bv, {}, {}, bool(adapter.safety_margins(obs)["min"] >= 0.0))
                interventions += int(decision.intervention)
                actor_accepted_steps += int(decision.actor_accepted)
                if decision.intervention:
                    with torch.inference_mode():
                        _, safety_hidden = _hidden_step(nets.safety_critic, safety_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                        _, barrier_hidden = _hidden_step(nets.barrier_critic, barrier_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                        _, lyapunov_hidden = _hidden_step(nets.lyapunov_critic, lyapunov_hidden, obs_t, torch.as_tensor(action, dtype=torch.float32, device=device).view(1, 1, -1), prev_action_t, prev_reward_t, prev_done_t)
                else:
                    safety_hidden = next_safety_hidden
                    barrier_hidden = next_barrier_hidden
                    lyapunov_hidden = next_lyapunov_hidden

            obs, reward, terminated, truncated, info = env.step(action)
            if cfg.eval_render_enabled:
                env.render()
            elif capture_video and episode_idx == 0 and (episode_length % capture_frame_skip == 0):
                _maybe_capture_frame()

            done = bool(terminated or truncated or adapter.is_terminal_goal(obs, info))
            success = success or adapter.is_terminal_goal(obs, info)
            reward_sum += float(reward)
            episode_length += 1
            violation_steps += int(not adapter.is_safe(obs, info))
            min_margin = min(min_margin, _min_margin(obs, info, adapter))

            prev_action = np.asarray(action, dtype=np.float32)
            prev_reward = float(np.clip(float(reward) * reward_scale, -reward_clip_abs, reward_clip_abs))
            prev_done = float(done)
            if done:
                break

        if not np.isfinite(min_margin):
            min_margin = float("nan")
        results.append(
            {
                "reward": reward_sum,
                "success": float(success),
                "violated": float(violation_steps > 0),
                "intervention_rate": float(interventions / max(1, episode_length)),
                "actor_accepted_rate": float(actor_accepted_steps / max(1, episode_length)),
                "episode_length": float(episode_length),
                "min_safety_margin": float(min_margin),
            }
        )

    if capture_video and captured_frames and video_path is not None:
        _save_frames_as_gif(captured_frames, video_path)

    result = {
        "episodes": len(results),
        "reward_mean": float(np.mean([r["reward"] for r in results])),
        "reward_std": float(np.std([r["reward"] for r in results])),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "violation_rate": float(np.mean([r["violated"] for r in results])),
        "intervention_rate": float(np.mean([r["intervention_rate"] for r in results])),
        "actor_accepted_rate": float(np.mean([r["actor_accepted_rate"] for r in results])),
        "episode_length_mean": float(np.mean([r["episode_length"] for r in results])),
        "min_safety_margin": float(np.mean([r["min_safety_margin"] for r in results])),
    }
    if capture_video and captured_frames and video_path is not None:
        result["video_path"] = str(video_path)
    return result


def train(cfg):
    seed_everything(cfg.seed)
    device = torch.device("cuda" if (cfg.cuda and torch.cuda.is_available()) else "cpu")
    train_render_mode = "human" if cfg.train_render_enabled else None
    train_render_style = cfg.train_render_style if cfg.train_render_enabled else cfg.render_style
    env = make_env(
        cfg.env_id,
        cfg.seed,
        cfg.max_episode_steps,
        render_mode=train_render_mode,
        render_style=train_render_style,
        curriculum_stage=cfg.curriculum_stage,
        start_below_bad_zone=cfg.start_below_bad_zone,
        start_y_margin_below_bad_zone=cfg.start_y_margin_below_bad_zone,
        terminate_on_bad_zone=cfg.terminate_on_bad_zone,
        reward_time_penalty=cfg.env_reward_time_penalty,
        reward_progress_weight=cfg.env_reward_progress_weight,
        reward_goal_closeness_weight=cfg.env_reward_goal_closeness_weight,
        reward_success_bonus=cfg.env_reward_success_bonus,
        reward_bad_zone_penalty=cfg.env_reward_bad_zone_penalty,
        reward_unsafe_terminal_penalty=cfg.env_reward_unsafe_terminal_penalty,
        reward_control_penalty=cfg.env_reward_control_penalty,
        reward_obstacle_proximity_weight=cfg.env_reward_obstacle_proximity_weight,
        reward_obstacle_proximity_radius=cfg.env_reward_obstacle_proximity_radius,
        reward_clearance_weight=cfg.env_reward_clearance_weight,
        reward_clearance_focus_radius=cfg.env_reward_clearance_focus_radius,
        reward_border_penalty=cfg.env_reward_border_penalty,
    )
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    adapter = make_env_adapter(cfg.env_id, env)
    nets = create_safe_networks(
        obs_dim,
        action_dim,
        env.action_space.low,
        env.action_space.high,
        cfg.horizons,
        device=device,
        hidden_sizes=cfg.hidden_sizes,
        lyapunov_enabled=cfg.lyapunov_enabled,
        safety_enabled=cfg.safety_enabled,
        barrier_enabled=cfg.barrier_enabled,
        recurrent_enabled=cfg.recurrent_enabled,
        rnn_type=cfg.rnn_type,
        rnn_hidden_size=cfg.rnn_hidden_size,
        feature_dim=cfg.feature_dim,
    )
    optim_actor = optim.Adam(nets.actor.parameters(), lr=cfg.actor_lr)
    optim_reward = optim.Adam(nets.reward_critic.parameters(), lr=cfg.critic_lr)
    optim_u = optim.Adam(nets.lyapunov_critic.parameters(), lr=cfg.critic_lr) if nets.lyapunov_critic is not None else None
    optim_c = optim.Adam(nets.safety_critic.parameters(), lr=cfg.critic_lr) if nets.safety_critic is not None else None
    optim_b = optim.Adam(nets.barrier_critic.parameters(), lr=cfg.critic_lr) if nets.barrier_critic is not None else None
    buffer = SequenceReplayBuffer(obs_dim, action_dim, cfg.buffer_size, device)
    gate = ActionFilter(
        ActionFilterConfig(
            horizons=cfg.horizons,
            safety_thresholds={1: cfg.safety_threshold_h1, 4: cfg.safety_threshold_h4, 8: cfg.safety_threshold_h8},
            barrier_thresholds={1: cfg.barrier_threshold_h1, 4: cfg.barrier_threshold_h4, 8: cfg.barrier_threshold_h8},
            use_barrier=cfg.barrier_enabled,
            use_lyapunov_compare=cfg.use_lyapunov_compare,
        )
    )
    fallback = build_fallback_controller(cfg.fallback_controller, cfg.seed, env=env)
    duals = DualVariables()
    method = build_method_preset(cfg)

    log_alpha, alpha_optimizer = None, None
    current_alpha = cfg.alpha_init
    entropy_target = cfg.target_entropy if cfg.target_entropy > 0 else -float(action_dim)
    if cfg.alpha_autotune:
        log_alpha = torch.tensor(math.log(max(cfg.alpha_init, 1e-6)), device=device, requires_grad=True)
        alpha_optimizer = optim.Adam([log_alpha], lr=cfg.alpha_lr)

    run_dir = create_run_dir("safe_mhlb_clean", cfg.seed)
    writer = SummaryWriter(str(run_dir / "tensorboard")) if cfg.tensorboard else None
    metrics_csv = run_dir / "train_metrics.csv"
    live_eval_csv = run_dir / "live_eval.csv"
    save_config_json(run_dir / "train_config.json", {"config": cfg.to_dict(), "device": str(device)})
    if cfg.live_console:
        print(
            f"[train] run_dir={run_dir} tensorboard={'on' if cfg.tensorboard else 'off'} "
            f"max_episode_steps={cfg.max_episode_steps} eval_every={cfg.eval_every} "
            f"eval_episodes={cfg.eval_episodes} eval_max_episode_steps={cfg.eval_max_episode_steps}",
            flush=True,
        )

    base_env = getattr(env, "unwrapped", env)
    if cfg.train_render_enabled and hasattr(base_env, "set_q_function"):
        def _reward_q_callback(obs_batch, act_batch):
            obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=device)
            act_t = torch.as_tensor(act_batch, dtype=torch.float32, device=device)
            with torch.inference_mode():
                q_vals = nets.reward_critic.min_q(obs_t, act_t)
            return q_vals.detach().cpu().numpy().reshape(-1)

        base_env.set_q_function(_reward_q_callback)

    eval_env = None
    eval_adapter = None
    if cfg.eval_every > 0:
        eval_render_mode = "rgb_array" if cfg.eval_capture_video else ("human" if cfg.eval_render_enabled else None)
        eval_render_style = cfg.eval_render_style if (cfg.eval_render_enabled or cfg.eval_capture_video) else cfg.render_style
        eval_env = make_env(
            cfg.env_id,
            cfg.seed + 10_000,
            cfg.eval_max_episode_steps,
            render_mode=eval_render_mode,
            render_style=eval_render_style,
            curriculum_stage=cfg.curriculum_stage,
            start_below_bad_zone=cfg.start_below_bad_zone,
            start_y_margin_below_bad_zone=cfg.start_y_margin_below_bad_zone,
            terminate_on_bad_zone=cfg.terminate_on_bad_zone,
            reward_time_penalty=cfg.env_reward_time_penalty,
            reward_progress_weight=cfg.env_reward_progress_weight,
            reward_goal_closeness_weight=cfg.env_reward_goal_closeness_weight,
            reward_success_bonus=cfg.env_reward_success_bonus,
            reward_bad_zone_penalty=cfg.env_reward_bad_zone_penalty,
            reward_unsafe_terminal_penalty=cfg.env_reward_unsafe_terminal_penalty,
            reward_control_penalty=cfg.env_reward_control_penalty,
            reward_obstacle_proximity_weight=cfg.env_reward_obstacle_proximity_weight,
            reward_obstacle_proximity_radius=cfg.env_reward_obstacle_proximity_radius,
            reward_clearance_weight=cfg.env_reward_clearance_weight,
            reward_clearance_focus_radius=cfg.env_reward_clearance_focus_radius,
            reward_border_penalty=cfg.env_reward_border_penalty,
        )
        eval_adapter = make_env_adapter(cfg.env_id, eval_env)
        eval_base_env = getattr(eval_env, "unwrapped", eval_env)
        if cfg.eval_render_enabled and hasattr(eval_base_env, "set_q_function") and cfg.eval_render_style == "heatmap":
            eval_base_env.set_q_function(_reward_q_callback)

    with open(metrics_csv, "w", newline="") as f:
        csv.writer(f).writerow(
            [
                "step",
                "stage",
                "reward_loss",
                "lyapunov_loss",
                "safety_loss",
                "barrier_loss",
                "actor_loss",
                "alpha",
                "reward_mean",
                "success_rate",
                "violation_rate",
                "min_safety_margin",
                "intervention_rate",
                "actor_accepted_rate",
            ]
        )
    if cfg.eval_every > 0:
        with open(live_eval_csv, "w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "step",
                    "episodes",
                    "reward_mean",
                    "reward_std",
                    "success_rate",
                    "violation_rate",
                    "intervention_rate",
                    "actor_accepted_rate",
                    "episode_length_mean",
                    "min_safety_margin",
                ]
            )

    obs, info = env.reset(seed=cfg.seed)
    if cfg.train_render_enabled:
        env.render()
    reward_window, ep_len_window = deque(maxlen=50), deque(maxlen=50)
    intervention_window, accept_window = deque(maxlen=500), deque(maxlen=500)
    safe_target_window, fallback_ep_window = deque(maxlen=50), deque(maxlen=50)
    success_window, violation_window, min_margin_window = deque(maxlen=50), deque(maxlen=50), deque(maxlen=50)
    rejection_reason_window = Counter()

    ep_reward = 0.0
    ep_len = 0
    ep_unsafe = False
    ep_reached_target = False
    ep_fallback_steps = 0
    ep_min_margin = float("inf")
    episode_idx = 1

    _log_episode_stage_start(cfg=cfg, step=1, episode_idx=episode_idx, stage=resolve_training_stage(1, cfg))

    actor_hidden = nets.actor.initial_hidden(1, device)
    safety_rollout_hidden = nets.safety_critic.initial_hidden(1, device) if nets.safety_critic is not None else None
    barrier_rollout_hidden = nets.barrier_critic.initial_hidden(1, device) if nets.barrier_critic is not None else None
    lyapunov_rollout_hidden = nets.lyapunov_critic.initial_hidden(1, device) if nets.lyapunov_critic is not None else None
    prev_action = np.zeros(action_dim, dtype=np.float32)
    prev_reward = 0.0
    prev_done = 1.0

    latest_reward_loss = latest_lyapunov_loss = latest_safety_loss = latest_barrier_loss = latest_actor_loss = float("nan")
    latest_actor_logs = {}

    for step in range(1, cfg.total_timesteps + 1):
        stage = resolve_training_stage(step, cfg)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).view(1, 1, -1)
        prev_action_t = torch.as_tensor(prev_action, dtype=torch.float32, device=device).view(1, 1, -1)
        prev_reward_t = torch.tensor([[[prev_reward]]], dtype=torch.float32, device=device)
        prev_done_t = torch.tensor([[[prev_done]]], dtype=torch.float32, device=device)

        if step < cfg.learning_starts:
            with torch.no_grad():
                _, _, _, actor_hidden = nets.actor.sample_sequence(obs_t, prev_action_t, prev_reward_t, prev_done_t, actor_hidden)
            actor_action = env.action_space.sample().astype(np.float32)
        else:
            with torch.no_grad():
                actor_action_t, _, _, actor_hidden = nets.actor.sample_sequence(obs_t, prev_action_t, prev_reward_t, prev_done_t, actor_hidden)
            actor_action = actor_action_t[0, 0].detach().cpu().numpy().astype(np.float32)

        use_fallback = stage.fallback_enabled and fallback is not None
        fallback_action = actor_action.copy() if not use_fallback else np.asarray(fallback.get_action(obs), dtype=np.float32)
        actor_action_t = torch.as_tensor(actor_action, dtype=torch.float32, device=device).view(1, 1, -1)
        fallback_action_t = torch.as_tensor(fallback_action, dtype=torch.float32, device=device).view(1, 1, -1)
        risk_values, barrier_values, ly_actor, ly_fallback = {}, {}, {}, {}
        hard_safe = (not cfg.use_known_geometry) or bool(_min_margin(obs, info, adapter) >= 0.0)
        next_safety_rollout_hidden = safety_rollout_hidden
        next_barrier_rollout_hidden = barrier_rollout_hidden
        next_lyapunov_rollout_hidden = lyapunov_rollout_hidden
        if stage.shield_enabled and use_fallback and step >= cfg.learning_starts:
            with torch.no_grad():
                if nets.safety_critic is not None:
                    risk_pred, _ = nets.safety_critic.forward_sequence(
                        obs_t,
                        actor_action_t,
                        prev_action_t,
                        prev_reward_t,
                        prev_done_t,
                        safety_rollout_hidden,
                    )
                    risk_values = {h: float(v[0, 0].item()) for h, v in risk_pred.items()}
                if nets.barrier_critic is not None:
                    barrier_pred, _ = nets.barrier_critic.forward_sequence(
                        obs_t,
                        actor_action_t,
                        prev_action_t,
                        prev_reward_t,
                        prev_done_t,
                        barrier_rollout_hidden,
                    )
                    barrier_values = {h: float(v[0, 0].item()) for h, v in barrier_pred.items()}
                if nets.lyapunov_critic is not None:
                    ly_actor_pred, _ = nets.lyapunov_critic.forward_sequence(
                        obs_t,
                        actor_action_t,
                        prev_action_t,
                        prev_reward_t,
                        prev_done_t,
                        lyapunov_rollout_hidden,
                    )
                    if cfg.use_lyapunov_compare:
                        ly_fallback_pred, _ = nets.lyapunov_critic.forward_sequence(
                            obs_t,
                            fallback_action_t,
                            prev_action_t,
                            prev_reward_t,
                            prev_done_t,
                            lyapunov_rollout_hidden,
                        )
                        ly_actor = {h: float(v[0, 0].item()) for h, v in ly_actor_pred.items()}
                        ly_fallback = {h: float(v[0, 0].item()) for h, v in ly_fallback_pred.items()}
            exec_action, decision = gate.select_action(actor_action, fallback_action, risk_values, barrier_values, ly_actor, ly_fallback, hard_safe)
        else:
            exec_action = actor_action
            decision = ActionDecision(actor_action.tolist(), fallback_action.tolist(), actor_action.tolist(), True, False, [], risk_values, barrier_values, ly_actor, ly_fallback)
        shield_prob = max(float(cfg.min_actor_override_prob), _shield_probability(step, cfg.shield_warmup_steps, cfg.shield_ramp_steps))
        apply_shield = stage.shield_enabled and (np.random.rand() < shield_prob)
        if not apply_shield:
            exec_action = actor_action
            decision.actor_accepted = True
            decision.intervention = False

        exec_action_t = torch.as_tensor(exec_action, dtype=torch.float32, device=device).view(1, 1, -1)
        with torch.no_grad():
            if nets.safety_critic is not None:
                _, next_safety_rollout_hidden = nets.safety_critic.forward_sequence(
                    obs_t,
                    exec_action_t,
                    prev_action_t,
                    prev_reward_t,
                    prev_done_t,
                    safety_rollout_hidden,
                )
            if nets.barrier_critic is not None:
                _, next_barrier_rollout_hidden = nets.barrier_critic.forward_sequence(
                    obs_t,
                    exec_action_t,
                    prev_action_t,
                    prev_reward_t,
                    prev_done_t,
                    barrier_rollout_hidden,
                )
            if nets.lyapunov_critic is not None:
                _, next_lyapunov_rollout_hidden = nets.lyapunov_critic.forward_sequence(
                    obs_t,
                    exec_action_t,
                    prev_action_t,
                    prev_reward_t,
                    prev_done_t,
                    lyapunov_rollout_hidden,
                )

        obs_goal_sq = _goal_sq(obs, info, adapter)
        obs_min_margin = _min_margin(obs, info, adapter)

        next_obs, reward, terminated, truncated, next_info = env.step(exec_action)
        if cfg.train_render_enabled and (step % max(1, cfg.train_render_every_n_steps) == 0):
            env.render()
        reached_goal = adapter.is_terminal_goal(next_obs, next_info)
        done = bool(terminated or truncated or reached_goal)
        reward_scaled = float(np.clip(reward * cfg.reward_scale, -cfg.reward_clip_abs, cfg.reward_clip_abs))
        next_goal_sq = _goal_sq(next_obs, next_info, adapter)
        next_min_margin = _min_margin(next_obs, next_info, adapter)
        stage_cost = float(adapter.safety_cost(obs, exec_action, next_obs, info, next_info))

        if stage.store_fallback_transitions or decision.actor_accepted:
            buffer.add(
                obs,
                exec_action,
                reward_scaled,
                next_obs,
                done,
                info={**(info or {}), "actor_action": actor_action.tolist()},
                next_info={**(next_info or {}), "decision": decision.__dict__},
                executed_action=exec_action,
                fallback_action=fallback_action,
                intervention=decision.intervention,
                obs_goal_sq=obs_goal_sq,
                next_goal_sq=next_goal_sq,
                obs_min_margin=obs_min_margin,
                next_min_margin=next_min_margin,
                safety_cost=stage_cost,
            )

        obs, info = next_obs, next_info
        safety_rollout_hidden = next_safety_rollout_hidden
        barrier_rollout_hidden = next_barrier_rollout_hidden
        lyapunov_rollout_hidden = next_lyapunov_rollout_hidden
        prev_action = np.asarray(exec_action, dtype=np.float32)
        prev_reward = reward_scaled
        prev_done = float(done)
        ep_reward += float(reward)
        ep_len += 1
        intervention_window.append(int(decision.intervention))
        accept_window.append(int(decision.actor_accepted))
        ep_fallback_steps += int(decision.intervention)
        ep_min_margin = min(ep_min_margin, next_min_margin)
        if not adapter.is_safe(next_obs, next_info):
            ep_unsafe = True
        if reached_goal:
            ep_reached_target = True
        for reason in decision.active_rejection_reasons:
            rejection_reason_window[reason] += 1

        if done:
            reward_window.append(ep_reward)
            ep_len_window.append(ep_len)
            fallback_ep_window.append(ep_fallback_steps / max(1, ep_len))
            safe_target_window.append(int(ep_reached_target and not ep_unsafe))
            success_window.append(int(ep_reached_target))
            violation_window.append(int(ep_unsafe))
            min_margin_window.append(ep_min_margin)
            obs, info = env.reset()
            actor_hidden = nets.actor.initial_hidden(1, device)
            safety_rollout_hidden = nets.safety_critic.initial_hidden(1, device) if nets.safety_critic is not None else None
            barrier_rollout_hidden = nets.barrier_critic.initial_hidden(1, device) if nets.barrier_critic is not None else None
            lyapunov_rollout_hidden = nets.lyapunov_critic.initial_hidden(1, device) if nets.lyapunov_critic is not None else None
            prev_action = np.zeros(action_dim, dtype=np.float32)
            prev_reward = 0.0
            prev_done = 1.0
            ep_reward = 0.0
            ep_len = 0
            ep_unsafe = False
            ep_reached_target = False
            ep_fallback_steps = 0
            ep_min_margin = float("inf")
            if step < cfg.total_timesteps:
                episode_idx += 1
                _log_episode_stage_start(
                    cfg=cfg,
                    step=step + 1,
                    episode_idx=episode_idx,
                    stage=resolve_training_stage(step + 1, cfg),
                )

        if eval_env is not None and eval_adapter is not None and (step % cfg.eval_every == 0 or step == cfg.total_timesteps):
            eval_video_path = None
            if cfg.eval_capture_video:
                eval_video_path = run_dir / "videos" / f"step_{step:07d}.gif"
            eval_summary = _run_eval_episodes(
                cfg,
                eval_env,
                eval_adapter,
                nets,
                gate,
                fallback,
                device,
                seed_start=cfg.seed + 100_000 + step,
                video_path=eval_video_path,
            )
            with open(live_eval_csv, "a", newline="") as f:
                csv.writer(f).writerow(
                    [
                        step,
                        eval_summary["episodes"],
                        eval_summary["reward_mean"],
                        eval_summary["reward_std"],
                        eval_summary["success_rate"],
                        eval_summary["violation_rate"],
                        eval_summary["intervention_rate"],
                        eval_summary["actor_accepted_rate"],
                        eval_summary["episode_length_mean"],
                        eval_summary["min_safety_margin"],
                    ]
                )
            if writer:
                for tag, value in {
                    "live_eval/reward_mean": eval_summary["reward_mean"],
                    "live_eval/reward_std": eval_summary["reward_std"],
                    "live_eval/success_rate": eval_summary["success_rate"],
                    "live_eval/violation_rate": eval_summary["violation_rate"],
                    "live_eval/intervention_rate": eval_summary["intervention_rate"],
                    "live_eval/actor_accepted_rate": eval_summary["actor_accepted_rate"],
                    "live_eval/episode_length_mean": eval_summary["episode_length_mean"],
                    "live_eval/min_safety_margin": eval_summary["min_safety_margin"],
                }.items():
                    if isinstance(value, float) and np.isfinite(value):
                        writer.add_scalar(tag, float(value), step)
                writer.flush()
            if cfg.live_console:
                print(
                    f"[live-eval] step={step}/{cfg.total_timesteps} episodes={eval_summary['episodes']} "
                    f"reward_mean={eval_summary['reward_mean']:.3f} success={eval_summary['success_rate']:.3f} "
                    f"violation={eval_summary['violation_rate']:.3f} intervene={eval_summary['intervention_rate']:.3f} "
                    f"ep_len={eval_summary['episode_length_mean']:.1f}"
                    f"{f' video={eval_summary['video_path']}' if 'video_path' in eval_summary else ''}",
                    flush=True,
                )
            try:
                plot_live_eval_csv(live_eval_csv, run_dir / "live_eval_summary.png")
            except Exception:
                pass

        if step <= cfg.learning_starts or buffer.available_size < cfg.batch_size:
            continue

        batch = buffer.sample_sequences(cfg.batch_size, cfg.burn_in_len, cfg.train_seq_len)
        burn = cfg.burn_in_len
        train_len = cfg.train_seq_len
        obs_seq = batch.observations
        act_seq = batch.actions
        rew_seq = batch.rewards
        done_seq = batch.dones
        prev_act_seq = batch.prev_actions
        prev_rew_seq = batch.prev_rewards
        prev_done_seq = batch.prev_dones
        mask_seq = batch.masks
        burn_obs = obs_seq[:, :burn, :]
        burn_actions = act_seq[:, :burn, :]
        burn_prev_actions = prev_act_seq[:, :burn, :]
        burn_prev_rewards = prev_rew_seq[:, :burn, :]
        burn_prev_dones = prev_done_seq[:, :burn, :]

        train_obs = obs_seq[:, burn : burn + train_len, :]
        train_actions = act_seq[:, burn : burn + train_len, :]
        train_rewards = rew_seq[:, burn : burn + train_len, :]
        train_dones = done_seq[:, burn : burn + train_len, :]
        train_prev_actions = prev_act_seq[:, burn : burn + train_len, :]
        train_prev_rewards = prev_rew_seq[:, burn : burn + train_len, :]
        train_prev_dones = prev_done_seq[:, burn : burn + train_len, :]
        train_mask = mask_seq[:, burn : burn + train_len, :]
        next_obs_train = obs_seq[:, burn + 1 : burn + train_len + 1, :]
        next_prev_actions = batch.executed_actions[:, burn : burn + train_len, :]
        next_prev_rewards = rew_seq[:, burn : burn + train_len, :]
        next_prev_dones = done_seq[:, burn : burn + train_len, :]

        alpha_tensor = torch.tensor(current_alpha, dtype=torch.float32, device=device)
        if log_alpha is not None:
            alpha_tensor = log_alpha.exp().detach()
            current_alpha = float(alpha_tensor.item())

        actor_burn_hidden = nets.actor.initial_hidden(cfg.batch_size, device)
        reward_burn_hidden = nets.reward_critic.initial_hidden(cfg.batch_size, device)
        reward_target_burn_hidden = nets.reward_target.initial_hidden(cfg.batch_size, device)
        safety_burn_hidden = nets.safety_critic.initial_hidden(cfg.batch_size, device) if nets.safety_critic is not None else None
        safety_target_burn_hidden = nets.safety_target.initial_hidden(cfg.batch_size, device) if nets.safety_target is not None else None
        lyapunov_burn_hidden = nets.lyapunov_critic.initial_hidden(cfg.batch_size, device) if nets.lyapunov_critic is not None else None
        lyapunov_target_burn_hidden = nets.lyapunov_target.initial_hidden(cfg.batch_size, device) if nets.lyapunov_target is not None else None
        barrier_burn_hidden = nets.barrier_critic.initial_hidden(cfg.batch_size, device) if nets.barrier_critic is not None else None

        if burn > 0:
            with torch.no_grad():
                _, _, _, actor_burn_hidden = nets.actor.sample_sequence(burn_obs, burn_prev_actions, burn_prev_rewards, burn_prev_dones, actor_burn_hidden)
                _, _, reward_burn_hidden = nets.reward_critic.forward_sequence(burn_obs, burn_actions, burn_prev_actions, burn_prev_rewards, burn_prev_dones, reward_burn_hidden)
                _, _, reward_target_burn_hidden = nets.reward_target.forward_sequence(burn_obs, burn_actions, burn_prev_actions, burn_prev_rewards, burn_prev_dones, reward_target_burn_hidden)
                if nets.safety_critic is not None:
                    _, safety_burn_hidden = nets.safety_critic.forward_sequence(burn_obs, burn_actions, burn_prev_actions, burn_prev_rewards, burn_prev_dones, safety_burn_hidden)
                    _, safety_target_burn_hidden = nets.safety_target.forward_sequence(burn_obs, burn_actions, burn_prev_actions, burn_prev_rewards, burn_prev_dones, safety_target_burn_hidden)
                if nets.lyapunov_critic is not None:
                    _, lyapunov_burn_hidden = nets.lyapunov_critic.forward_sequence(burn_obs, burn_actions, burn_prev_actions, burn_prev_rewards, burn_prev_dones, lyapunov_burn_hidden)
                    _, lyapunov_target_burn_hidden = nets.lyapunov_target.forward_sequence(burn_obs, burn_actions, burn_prev_actions, burn_prev_rewards, burn_prev_dones, lyapunov_target_burn_hidden)
                if nets.barrier_critic is not None:
                    _, barrier_burn_hidden = nets.barrier_critic.forward_sequence(burn_obs, burn_actions, burn_prev_actions, burn_prev_rewards, burn_prev_dones, barrier_burn_hidden)

        with torch.no_grad():
            next_action, next_logp, _, _ = nets.actor.sample_sequence(next_obs_train, next_prev_actions, next_prev_rewards, next_prev_dones, actor_burn_hidden)
            target_q1, target_q2, _ = nets.reward_target.forward_sequence(next_obs_train, next_action, next_prev_actions, next_prev_rewards, next_prev_dones, reward_target_burn_hidden)
            min_target_q = torch.min(target_q1, target_q2)
            target_q = train_rewards + (1.0 - train_dones) * cfg.gamma * (min_target_q - alpha_tensor * next_logp)

        q1, q2, _ = nets.reward_critic.forward_sequence(train_obs, train_actions, train_prev_actions, train_prev_rewards, train_prev_dones, reward_burn_hidden)
        reward_loss = ((((q1 - target_q) ** 2) + ((q2 - target_q) ** 2)) * train_mask).sum() / train_mask.sum().clamp_min(1.0)
        latest_reward_loss = float(reward_loss.detach().cpu())
        optim_reward.zero_grad()
        reward_loss.backward()
        torch.nn.utils.clip_grad_norm_(nets.reward_critic.parameters(), cfg.gradient_clip_norm)
        optim_reward.step()

        full_stage_costs = batch.stage_costs
        full_goal_sq = batch.goal_sq
        full_barrier = batch.min_margins
        horizon_weights = _normalized_horizon_weights(tuple(int(h) for h in cfg.horizons), cfg.sequence_lambda)

        lyapunov_total = torch.tensor(0.0, device=device)
        safety_total = torch.tensor(0.0, device=device)
        barrier_total = torch.tensor(0.0, device=device)

        for h in cfg.horizons:
            h_weight = horizon_weights.get(int(h), 1.0)
            if nets.safety_critic is not None and nets.safety_target is not None:
                with torch.no_grad():
                    boot_obs = _slice_tail_pad(obs_seq, burn + h, train_len)
                    boot_prev_actions = _slice_tail_pad(batch.executed_actions, burn + h - 1, train_len)
                    boot_prev_rewards = _slice_tail_pad(rew_seq, burn + h - 1, train_len)
                    boot_prev_dones = _slice_tail_pad(done_seq, burn + h - 1, train_len)
                    boot_action, _, _, _ = nets.actor.sample_sequence(boot_obs, boot_prev_actions, boot_prev_rewards, boot_prev_dones, actor_burn_hidden)
                    c_boot, _ = nets.safety_target.forward_sequence(boot_obs, boot_action, boot_prev_actions, boot_prev_rewards, boot_prev_dones, safety_target_burn_hidden)
                    c_sum = _discounted_sum(full_stage_costs, cfg.gamma_c, h, burn, train_len)
                    gc = c_sum + (cfg.gamma_c**h) * (1.0 - _slice_tail_pad(done_seq, burn + h - 1, train_len)) * c_boot[h]
                pred_c, _ = nets.safety_critic.forward_sequence(train_obs, train_actions, train_prev_actions, train_prev_rewards, train_prev_dones, safety_burn_hidden)
                lc, _ = compute_safety_losses({h: pred_c[h][train_mask.bool()].view(-1, 1)}, {h: gc[train_mask.bool()].view(-1, 1)}, cfg.safety_mse_weight, cfg.safety_constraint_weight)
                safety_total = safety_total + h_weight * lc

            if nets.lyapunov_critic is not None and nets.lyapunov_target is not None:
                with torch.no_grad():
                    boot_obs = _slice_tail_pad(obs_seq, burn + h, train_len)
                    boot_prev_actions = _slice_tail_pad(batch.executed_actions, burn + h - 1, train_len)
                    boot_prev_rewards = _slice_tail_pad(rew_seq, burn + h - 1, train_len)
                    boot_prev_dones = _slice_tail_pad(done_seq, burn + h - 1, train_len)
                    boot_action, _, _, _ = nets.actor.sample_sequence(boot_obs, boot_prev_actions, boot_prev_rewards, boot_prev_dones, actor_burn_hidden)
                    u_boot, _ = nets.lyapunov_target.forward_sequence(boot_obs, boot_action, boot_prev_actions, boot_prev_rewards, boot_prev_dones, lyapunov_target_burn_hidden)
                    gu = _discounted_sum(full_goal_sq[:, :-1, :], cfg.beta, h, burn, train_len) + (cfg.beta**h) * (1.0 - _slice_tail_pad(done_seq, burn + h - 1, train_len)) * u_boot[h]
                pred_u, _ = nets.lyapunov_critic.forward_sequence(train_obs, train_actions, train_prev_actions, train_prev_rewards, train_prev_dones, lyapunov_burn_hidden)
                lu, _ = compute_lyapunov_losses({h: pred_u[h]}, {h: gu}, {h: pred_u[h]}, {h: u_boot[h]}, full_goal_sq[:, burn : burn + train_len, :], {h: 1.0}, cfg.bounded_weight, cfg.descent_weight)
                lyapunov_total = lyapunov_total + h_weight * lu

            if nets.barrier_critic is not None:
                target_margin = torch.full_like(train_rewards, float("inf"))
                for k in range(h + 1):
                    target_margin = torch.minimum(target_margin, (cfg.lambda_barrier**k) * _slice_tail_pad(full_barrier, burn + k, train_len))
                pred_b, _ = nets.barrier_critic.forward_sequence(train_obs, train_actions, train_prev_actions, train_prev_rewards, train_prev_dones, barrier_burn_hidden)
                lb, _ = compute_barrier_losses({h: pred_b[h][train_mask.bool()].view(-1, 1)}, {h: target_margin[train_mask.bool()].view(-1, 1)})
                barrier_total = barrier_total + h_weight * lb

        if optim_u is not None:
            optim_u.zero_grad()
            lyapunov_total.backward()
            torch.nn.utils.clip_grad_norm_(nets.lyapunov_critic.parameters(), cfg.gradient_clip_norm)
            optim_u.step()
            latest_lyapunov_loss = float(lyapunov_total.detach().cpu())
        if optim_c is not None:
            optim_c.zero_grad()
            safety_total.backward()
            torch.nn.utils.clip_grad_norm_(nets.safety_critic.parameters(), cfg.gradient_clip_norm)
            optim_c.step()
            latest_safety_loss = float(safety_total.detach().cpu())
        if optim_b is not None:
            optim_b.zero_grad()
            barrier_total.backward()
            torch.nn.utils.clip_grad_norm_(nets.barrier_critic.parameters(), cfg.gradient_clip_norm)
            optim_b.step()
            latest_barrier_loss = float(barrier_total.detach().cpu())

        if step % cfg.policy_update_freq == 0:
            act, logp, mu_action, _ = nets.actor.sample_sequence(train_obs, train_prev_actions, train_prev_rewards, train_prev_dones, actor_burn_hidden)
            q1_pi, q2_pi, _ = nets.reward_critic.forward_sequence(train_obs, act, train_prev_actions, train_prev_rewards, train_prev_dones, reward_burn_hidden)
            min_q = torch.min(q1_pi, q2_pi)
            u_vals = {}
            c_vals = {}
            b_vals = None
            if nets.lyapunov_critic is not None:
                u_vals, _ = nets.lyapunov_critic.forward_sequence(train_obs, act, train_prev_actions, train_prev_rewards, train_prev_dones, lyapunov_burn_hidden)
            if nets.safety_critic is not None:
                c_vals, _ = nets.safety_critic.forward_sequence(train_obs, act, train_prev_actions, train_prev_rewards, train_prev_dones, safety_burn_hidden)
            if nets.barrier_critic is not None:
                b_vals, _ = nets.barrier_critic.forward_sequence(train_obs, act, train_prev_actions, train_prev_rewards, train_prev_dones, barrier_burn_hidden)

            actor_loss, latest_actor_logs = compute_method_actor_loss(
                log_prob=logp[train_mask.bool()].view(-1, 1),
                min_q=min_q[train_mask.bool()].view(-1, 1),
                alpha=current_alpha,
                stage=stage,
                u_vals={h: v[train_mask.bool()].view(-1, 1) for h, v in u_vals.items()},
                c_vals={h: v[train_mask.bool()].view(-1, 1) for h, v in c_vals.items()},
                b_vals=None if b_vals is None else {h: v[train_mask.bool()].view(-1, 1) for h, v in b_vals.items()},
                duals=duals,
                target_u=cfg.target_u,
                target_c=cfg.target_c,
                barrier_margin_floor=cfg.barrier_margin_floor,
            )
            imitation_loss = torch.tensor(0.0, device=device)
            if cfg.imitation_enabled:
                fallback_targets = batch.fallback_actions[:, burn : burn + train_len, :]
                imitation_mask = train_mask * batch.intervention_mask[:, burn : burn + train_len, :]
                imitation_error = F.smooth_l1_loss(mu_action, fallback_targets, reduction="none").mean(dim=-1, keepdim=True)
                imitation_loss = (imitation_error * imitation_mask).sum() / imitation_mask.sum().clamp_min(1.0)
                actor_loss = actor_loss + float(cfg.imitation_weight) * imitation_loss
            latest_actor_logs["imitation_loss"] = float(imitation_loss.detach().cpu())
            latest_actor_logs["imitation_weight"] = float(cfg.imitation_weight if cfg.imitation_enabled else 0.0)
            latest_actor_loss = float(actor_loss.detach().cpu())
            optim_actor.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(nets.actor.parameters(), cfg.gradient_clip_norm)
            optim_actor.step()

            if log_alpha is not None and alpha_optimizer is not None:
                alpha_loss = -(log_alpha * (logp[train_mask.bool()].detach().view(-1, 1) + entropy_target)).mean()
                alpha_optimizer.zero_grad()
                alpha_loss.backward()
                alpha_optimizer.step()
                current_alpha = float(log_alpha.exp().detach().cpu())

            if stage.use_dual_updates:
                duals = update_dual_variables(
                    duals,
                    float(torch.stack([v.mean() for v in u_vals.values()]).mean().detach().cpu()) if u_vals else cfg.target_u,
                    float(torch.stack([v.mean() for v in c_vals.values()]).mean().detach().cpu()) if c_vals else 0.0,
                    float(torch.stack([torch.relu(-v).mean() for v in b_vals.values()]).mean().detach().cpu()) if b_vals else 0.0,
                    cfg.target_u,
                    cfg.target_c,
                    cfg.dual_lr,
                    b_vals is not None,
                    float(torch.stack([torch.relu(v - cfg.target_c).mean() for v in c_vals.values()]).mean().detach().cpu()) if c_vals else 0.0,
                    cfg.lambda_u_max,
                    cfg.lambda_c_max,
                    cfg.lambda_b_max,
                )

            soft_update(nets.reward_critic, nets.reward_target, cfg.tau)
            if nets.lyapunov_critic is not None:
                soft_update(nets.lyapunov_critic, nets.lyapunov_target, cfg.tau)
            if nets.safety_critic is not None:
                soft_update(nets.safety_critic, nets.safety_target, cfg.tau)
            if nets.barrier_critic is not None:
                soft_update(nets.barrier_critic, nets.barrier_target, cfg.tau)

        if step % cfg.log_every == 0 or step == cfg.total_timesteps:
            rollout = summarize_rollout(
                reward_window,
                ep_len_window,
                intervention_window,
                accept_window,
                safe_target_window,
                fallback_ep_window,
                rejection_reason_window,
                success_window=success_window,
                violation_window=violation_window,
                min_margin_window=min_margin_window,
            )
            with open(metrics_csv, "a", newline="") as f:
                csv.writer(f).writerow(
                    [
                        step,
                        stage.name,
                        latest_reward_loss,
                        latest_lyapunov_loss,
                        latest_safety_loss,
                        latest_barrier_loss,
                        latest_actor_loss,
                        current_alpha,
                        rollout["reward_mean"],
                        rollout["success_rate"],
                        rollout["violation_rate"],
                        rollout["min_safety_margin"],
                        rollout["intervention_rate"],
                        rollout["actor_accepted_rate"],
                    ]
                )
            if writer:
                for tag, value in {
                    "loss/reward_critic": latest_reward_loss,
                    "loss/lyapunov": latest_lyapunov_loss,
                    "loss/safety": latest_safety_loss,
                    "loss/barrier": latest_barrier_loss,
                    "loss/actor": latest_actor_loss,
                    "entropy/alpha": current_alpha,
                    "train/reward_mean": rollout["reward_mean"],
                    "train/success_rate": rollout["success_rate"],
                    "train/violation_rate": rollout["violation_rate"],
                    "train/min_safety_margin": rollout["min_safety_margin"],
                    "shield/intervention_rate": rollout["intervention_rate"],
                    "shield/actor_accepted_rate": rollout["actor_accepted_rate"],
                    "train/safe_target_reached_rate": rollout["safe_target_reached_rate"],
                    "dual/lambda_u": duals.lambda_u,
                    "dual/lambda_c": duals.lambda_c,
                    "dual/lambda_b": duals.lambda_b,
                }.items():
                    if isinstance(value, float) and np.isfinite(value):
                        writer.add_scalar(tag, float(value), step)
                writer.add_text("train/stage", stage.name, step)
                writer.flush()
            if cfg.live_console:
                actor_bits = " ".join(
                    [
                        f"r={latest_actor_logs.get('reward_term', float('nan')):.3f}",
                        f"c={latest_actor_logs.get('safety_penalty', 0.0):.3f}@{latest_actor_logs.get('safety_weight', 0.0):.2f}",
                        f"b={latest_actor_logs.get('barrier_penalty', 0.0):.3f}@{latest_actor_logs.get('barrier_weight', 0.0):.2f}",
                        f"u={latest_actor_logs.get('lyapunov_penalty', 0.0):.3f}@{latest_actor_logs.get('lyapunov_weight', 0.0):.2f}",
                        f"bc={latest_actor_logs.get('imitation_loss', 0.0):.3f}@{latest_actor_logs.get('imitation_weight', 0.0):.2f}",
                    ]
                )
                print(
                    f"[train] method={method.name} stage={stage.name} step={step}/{cfg.total_timesteps} "
                    f"reward_mean={rollout['reward_mean']:.3f} success={rollout['success_rate']:.3f} violation={rollout['violation_rate']:.3f} "
                    f"accept={rollout['actor_accepted_rate']:.3f} intervene={rollout['intervention_rate']:.3f} "
                    f"loss_actor={latest_actor_loss:.3f} loss_q={latest_reward_loss:.3f} alpha={current_alpha:.3f} {actor_bits}",
                    flush=True,
                )

        if step % cfg.checkpoint_every == 0 or step == cfg.total_timesteps:
            save_checkpoint(
                run_dir / "model.pt",
                nets,
                {"actor": optim_actor, "reward": optim_reward, "u": optim_u, "c": optim_c, "b": optim_b},
                {**cfg.to_dict(), "step": step, "hidden_sizes": list(cfg.hidden_sizes), "activation": "silu"},
            )

    env.close()
    if eval_env is not None:
        eval_env.close()
    try:
        plot_training_csv(metrics_csv, run_dir / "training_summary.png")
    except Exception:
        pass
    if cfg.eval_every > 0:
        try:
            plot_live_eval_csv(live_eval_csv, run_dir / "live_eval_summary.png")
        except Exception:
            pass
    if writer:
        writer.close()
    return {"run_dir": str(run_dir), "model_path": str(run_dir / "model.pt")}
