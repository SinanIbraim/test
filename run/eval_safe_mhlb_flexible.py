#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np
import pygame
import torch
import tyro
from PIL import Image

from envs.underwaterdrone import MAX_X, TOP_Y, UnderwaterDroneEnv
from envs.underwater_adapter import make_env_adapter
from MPC.nominal_controller import build_fallback_controller
from src.checkpointing import inspect_checkpoint, load_checkpoint
from src.shield import ActionFilter, ActionFilterConfig


PolicyMode = Literal["actor_only", "shielded", "fallback_only"]
FallbackKind = Literal["none", "nominal", "mpc"]
StartMode = Literal[
    "sample_safe_lower",
    "sample_safe_all",
    "sample_safe_custom_box",
    "grid_safe_lower",
    "grid_safe_all",
    "grid_safe_custom_box",
    "single_point",
    "click",
]
TerminateMode = Literal["checkpoint", "true", "false"]
RenderStyle = Literal["default", "simple", "heatmap"]


@dataclass
class FlexibleEvalConfig:
    """Flexible evaluation workflow for SAFE-MHLB checkpoints.

    Defaults are tuned for trajectory generation from many safe starts. Live mode,
    click-to-spawn, fallback-only evaluation, and bad-zone termination overrides
    are exposed through flags so a shell wrapper can control the whole workflow.
    """

    model_path: str | None = None
    output_dir: str | None = None
    seed: int = 42
    policy_mode: PolicyMode = "shielded"
    fallback_controller: FallbackKind = "mpc"
    terminate_on_bad_zone_mode: TerminateMode = "checkpoint"
    start_mode: StartMode = "sample_safe_lower"
    num_starts: int = 100
    grid_nx: int = 10
    grid_ny: int = 10
    start_x: float = 0.0
    start_y: float = 0.8
    box_x_min: float = -2.75
    box_x_max: float = 2.75
    box_y_min: float = 0.2
    box_y_max: float = 3.6
    start_clearance: float = 0.10
    start_y_margin_below_bad_zone: float = 0.10
    spawn_random_angle: bool = False
    spawn_velocity_std: float = 0.0
    max_steps: int = 1500
    live: bool = False
    render_style: RenderStyle = "simple"
    mpc_use_gpu: bool = False
    record_live: bool = False
    record_fps: int = 12
    record_frame_skip: int = 4
    record_max_frames: int = 250
    save_json: bool = True
    save_plot: bool = True
    plot_dpi: int = 240


def _hidden_step(module, hidden, obs_t, action_t, prev_action_t, prev_reward_t, prev_done_t):
    if module is None:
        return {}, hidden
    out, hidden = module.forward_sequence(obs_t, action_t, prev_action_t, prev_reward_t, prev_done_t, hidden)
    return {h: float(v[0, 0].item()) for h, v in out.items()}, hidden


def _resolve_latest_model() -> Path:
    models = list((ROOT / "run" / "experiments").rglob("model.pt"))
    if not models:
        raise FileNotFoundError("No model.pt files were found under run/experiments")
    return max(models, key=lambda p: (p.stat().st_mtime, str(p)))


def _resolve_model_path(model_path: str | None) -> Path:
    if model_path is None or str(model_path).strip().lower() in {"", "latest"}:
        return _resolve_latest_model()
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model path does not exist: {path}")
    return path


def _resolve_terminate_on_bad_zone(meta: dict, mode: TerminateMode) -> bool:
    if mode == "checkpoint":
        return bool(meta.get("terminate_on_bad_zone", True))
    return mode == "true"


def _make_env(meta: dict, cfg: FlexibleEvalConfig) -> UnderwaterDroneEnv:
    terminate_on_bad_zone = _resolve_terminate_on_bad_zone(meta, cfg.terminate_on_bad_zone_mode)
    render_mode = "human" if cfg.live else None
    env = UnderwaterDroneEnv(
        render_mode=render_mode,
        render_style=cfg.render_style,
        init_x=cfg.start_x,
        init_y=cfg.start_y,
        random_start=False,
        terminate_on_bad_zone=terminate_on_bad_zone,
        reward_time_penalty=float(meta.get("env_reward_time_penalty", 0.0)),
        reward_progress_weight=float(meta.get("env_reward_progress_weight", 2.5)),
        reward_goal_closeness_weight=float(meta.get("env_reward_goal_closeness_weight", 6.0)),
        reward_success_bonus=float(meta.get("env_reward_success_bonus", 30.0)),
        reward_bad_zone_penalty=float(meta.get("env_reward_bad_zone_penalty", 5.0)),
        reward_unsafe_terminal_penalty=float(meta.get("env_reward_unsafe_terminal_penalty", 40.0)),
        reward_control_penalty=float(meta.get("env_reward_control_penalty", 0.02)),
        reward_obstacle_proximity_weight=float(meta.get("env_reward_obstacle_proximity_weight", 1.0)),
        reward_obstacle_proximity_radius=float(meta.get("env_reward_obstacle_proximity_radius", 0.20)),
        reward_clearance_weight=float(meta.get("env_reward_clearance_weight", 4.0)),
        reward_clearance_focus_radius=float(meta.get("env_reward_clearance_focus_radius", 0.75)),
        reward_border_penalty=float(meta.get("env_reward_border_penalty", 0.25)),
        start_clearance=cfg.start_clearance,
        start_below_bad_zone=False,
        start_y_margin_below_bad_zone=cfg.start_y_margin_below_bad_zone,
        spawn_random_angle=cfg.spawn_random_angle,
        spawn_velocity_std=cfg.spawn_velocity_std,
    )
    env.spawn_random_angle = bool(cfg.spawn_random_angle)
    env.spawn_velocity_std = float(cfg.spawn_velocity_std)
    env.start_clearance = float(cfg.start_clearance)
    return env


def _validate_start(env: UnderwaterDroneEnv, x: float, y: float, clearance: float) -> tuple[bool, str]:
    if not (-MAX_X <= x <= MAX_X):
        return False, f"x={x:.3f} is outside [-{MAX_X:.2f}, {MAX_X:.2f}]"
    if not (0.0 <= y < TOP_Y):
        return False, f"y={y:.3f} is outside [0.0, {TOP_Y:.2f})"
    if abs(x) <= env.hole_width / 2.0 and y >= TOP_Y - 0.15:
        return False, "start is too close to the goal hole opening"
    obstacle_clearance = float(env._obstacle_clearance(x, y))
    if obstacle_clearance <= clearance:
        return False, f"clearance={obstacle_clearance:.3f} is not above required {clearance:.3f}"
    return True, "ok"


def _resolve_sampling_box(env: UnderwaterDroneEnv, cfg: FlexibleEvalConfig) -> tuple[float, float, float, float]:
    x_min = max(-MAX_X, float(cfg.box_x_min))
    x_max = min(MAX_X, float(cfg.box_x_max))
    y_min = max(0.0, float(cfg.box_y_min))
    y_max = min(TOP_Y - 1e-3, float(cfg.box_y_max))

    if cfg.start_mode in {"sample_safe_lower", "grid_safe_lower"}:
        y_max = min(y_max, float(env._bad_zone_lower_y()) - float(cfg.start_y_margin_below_bad_zone))

    if x_max <= x_min:
        raise ValueError(f"Invalid X box: [{x_min}, {x_max}]")
    if y_max <= y_min:
        raise ValueError(f"Invalid Y box: [{y_min}, {y_max}]")
    return x_min, x_max, y_min, y_max


def _sample_safe_starts(env: UnderwaterDroneEnv, cfg: FlexibleEvalConfig) -> list[tuple[float, float]]:
    x_min, x_max, y_min, y_max = _resolve_sampling_box(env, cfg)
    starts: list[tuple[float, float]] = []
    attempts = 0
    max_attempts = max(1000, cfg.num_starts * 200)
    while len(starts) < cfg.num_starts and attempts < max_attempts:
        attempts += 1
        x = float(env.rng.uniform(x_min, x_max))
        y = float(env.rng.uniform(y_min, y_max))
        valid, _ = _validate_start(env, x, y, cfg.start_clearance)
        if not valid:
            continue
        starts.append((x, y))
    if len(starts) < cfg.num_starts:
        raise RuntimeError(
            f"Could only sample {len(starts)} safe starts out of requested {cfg.num_starts}. "
            f"Try reducing start_clearance or widening the start box."
        )
    return starts


def _grid_safe_starts(env: UnderwaterDroneEnv, cfg: FlexibleEvalConfig) -> list[tuple[float, float]]:
    x_min, x_max, y_min, y_max = _resolve_sampling_box(env, cfg)
    xs = np.linspace(x_min, x_max, cfg.grid_nx)
    ys = np.linspace(y_min, y_max, cfg.grid_ny)
    starts: list[tuple[float, float]] = []
    for x in xs:
        for y in ys:
            valid, _ = _validate_start(env, float(x), float(y), cfg.start_clearance)
            if valid:
                starts.append((float(x), float(y)))
    if not starts:
        raise RuntimeError("No valid safe grid starts were found with the current box and clearance settings")
    if cfg.num_starts > 0 and len(starts) > cfg.num_starts:
        indices = np.linspace(0, len(starts) - 1, cfg.num_starts, dtype=int)
        starts = [starts[idx] for idx in indices]
    return starts


def _click_start(env: UnderwaterDroneEnv, cfg: FlexibleEvalConfig) -> tuple[float, float]:
    if not cfg.live:
        raise ValueError("start_mode='click' requires live=True")
    env.set_start_position(cfg.start_x, cfg.start_y)
    env.reset(seed=cfg.seed)
    print("[flex-eval] Click a start point inside the map. Close the window or press Ctrl+C to abort.")
    while True:
        env.render()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt("Window closed during click-to-spawn selection")
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x = float(env.from_pixels_x(event.pos[0]))
                y = float(env.from_pixels_y(event.pos[1]))
                valid, reason = _validate_start(env, x, y, cfg.start_clearance)
                if valid:
                    print(f"[flex-eval] Selected click start: x={x:.3f}, y={y:.3f}")
                    return x, y
                print(f"[flex-eval] Rejected click at x={x:.3f}, y={y:.3f}: {reason}")


def _collect_starts(env: UnderwaterDroneEnv, cfg: FlexibleEvalConfig) -> list[tuple[float, float]]:
    if cfg.start_mode == "single_point":
        valid, reason = _validate_start(env, cfg.start_x, cfg.start_y, cfg.start_clearance)
        if not valid:
            raise ValueError(f"Configured single_point start is invalid: {reason}")
        return [(float(cfg.start_x), float(cfg.start_y))]
    if cfg.start_mode == "click":
        return [_click_start(env, cfg)]
    if cfg.start_mode in {"sample_safe_lower", "sample_safe_all", "sample_safe_custom_box"}:
        return _sample_safe_starts(env, cfg)
    if cfg.start_mode in {"grid_safe_lower", "grid_safe_all", "grid_safe_custom_box"}:
        return _grid_safe_starts(env, cfg)
    raise ValueError(f"Unsupported start_mode={cfg.start_mode!r}")


def _make_gate(meta: dict) -> ActionFilter:
    return ActionFilter(
        ActionFilterConfig(
            horizons=tuple(meta.get("horizons", [1, 4, 8])),
            safety_thresholds={
                1: meta.get("safety_threshold_h1", 0.15),
                4: meta.get("safety_threshold_h4", 0.30),
                8: meta.get("safety_threshold_h8", 0.45),
            },
            barrier_thresholds={
                1: meta.get("barrier_threshold_h1", 0.0),
                4: meta.get("barrier_threshold_h4", 0.0),
                8: meta.get("barrier_threshold_h8", 0.0),
            },
            use_barrier=bool(meta.get("barrier_enabled", True)),
        )
    )


def _prepare_output_dir(model_path: Path, cfg: FlexibleEvalConfig) -> Path:
    if cfg.output_dir:
        out_dir = Path(cfg.output_dir).resolve()
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_kind = "live" if cfg.live else "traj"
        name = f"flex_eval_{stamp}_{run_kind}_{cfg.policy_mode}_{cfg.fallback_controller}_{cfg.start_mode}"
        out_dir = model_path.parent / "flexible_eval" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _capture_human_frame(env: UnderwaterDroneEnv) -> np.ndarray | None:
    if getattr(env, "screen", None) is None:
        return None
    frame = pygame.surfarray.array3d(env.screen).transpose(1, 0, 2)
    return np.ascontiguousarray(frame)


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


def _draw_map(ax, env: UnderwaterDroneEnv) -> None:
    params = env.get_obstacle_params()
    if params.get("enable_ellipse", True):
        ellipse = Ellipse(
            (float(params["center_x"]), float(params["center_y"])),
            width=2.0 * float(params["a"]),
            height=2.0 * float(params["b"]),
            facecolor=(0.78, 0.13, 0.13, 0.18),
            edgecolor=(0.65, 0.05, 0.05, 0.90),
            linewidth=1.2,
        )
        ax.add_patch(ellipse)
    if params.get("enable_circle", True):
        circle = Circle(
            (float(params.get("circle_center_x", 1.0)), float(params.get("circle_center_y", 2.0))),
            radius=float(params.get("circle_radius", 0.75)),
            facecolor=(0.78, 0.13, 0.13, 0.18),
            edgecolor=(0.65, 0.05, 0.05, 0.90),
            linewidth=1.2,
        )
        ax.add_patch(circle)

    hole_half = env.hole_width / 2.0
    ax.plot([-MAX_X, -MAX_X], [0.0, TOP_Y], color="black", linewidth=1.1)
    ax.plot([MAX_X, MAX_X], [0.0, TOP_Y], color="black", linewidth=1.1)
    ax.plot([-MAX_X, MAX_X], [0.0, 0.0], color="black", linewidth=1.1)
    ax.plot([-MAX_X, -hole_half], [TOP_Y, TOP_Y], color="black", linewidth=1.1)
    ax.plot([hole_half, MAX_X], [TOP_Y, TOP_Y], color="black", linewidth=1.1)
    ax.scatter([0.0], [TOP_Y], marker="*", s=140, color="gold", edgecolors="black", linewidths=0.7, zorder=6)


def _save_plot(out_dir: Path, env: UnderwaterDroneEnv, episodes: list[dict], cfg: FlexibleEvalConfig) -> None:
    fig, ax = plt.subplots(figsize=(9, 9))
    _draw_map(ax, env)
    for ep in episodes:
        xs = [p[0] for p in ep["trajectory"]]
        ys = [p[1] for p in ep["trajectory"]]
        color = "green" if ep["success"] else ("orange" if ep["ended_in_bad_zone"] else "red")
        ax.plot(xs, ys, color=color, alpha=0.45, linewidth=1.3)
        ax.scatter([ep["start"][0]], [ep["start"][1]], color=color, s=18, alpha=0.75)
    ax.set_title(
        f"SAFE-MHLB flexible eval\n"
        f"mode={cfg.policy_mode}, fallback={cfg.fallback_controller}, starts={cfg.start_mode}, episodes={len(episodes)}"
    )
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-0.1, 4.2)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(out_dir / "trajectories.png", dpi=cfg.plot_dpi)
    plt.close(fig)


def _summarize(episodes: list[dict]) -> dict:
    if not episodes:
        return {
            "episodes": 0,
            "success_rate": float("nan"),
            "violation_episode_rate": float("nan"),
            "intervention_rate_mean": float("nan"),
            "reward_mean": float("nan"),
            "steps_mean": float("nan"),
        }
    return {
        "episodes": len(episodes),
        "success_rate": float(np.mean([ep["success"] for ep in episodes]) * 100.0),
        "violation_episode_rate": float(np.mean([ep["violation_steps"] > 0 for ep in episodes])),
        "bad_zone_episode_rate": float(np.mean([ep["ended_in_bad_zone"] for ep in episodes])),
        "intervention_rate_mean": float(np.mean([ep["interventions"] for ep in episodes])),
        "reward_mean": float(np.mean([ep["reward"] for ep in episodes])),
        "steps_mean": float(np.mean([ep["steps"] for ep in episodes])),
    }


def _rollout_episode(
    env: UnderwaterDroneEnv,
    adapter,
    networks,
    gate: ActionFilter,
    fallback,
    action_dim: int,
    cfg: FlexibleEvalConfig,
    start_xy: tuple[float, float],
    seed: int,
    out_dir: Path,
    episode_idx: int,
) -> dict:
    env.set_start_position(float(start_xy[0]), float(start_xy[1]))
    obs, info = env.reset(seed=seed)
    actor_hidden = networks.actor.initial_hidden(1, torch.device("cpu"))
    safety_hidden = networks.safety_critic.initial_hidden(1, torch.device("cpu")) if networks.safety_critic is not None else None
    barrier_hidden = networks.barrier_critic.initial_hidden(1, torch.device("cpu")) if networks.barrier_critic is not None else None
    lyapunov_hidden = networks.lyapunov_critic.initial_hidden(1, torch.device("cpu")) if networks.lyapunov_critic is not None else None

    prev_action = np.zeros(action_dim, dtype=np.float32)
    prev_reward = 0.0
    prev_done = 1.0
    reward_sum = 0.0
    interventions = 0
    violation_steps = 0
    success = False
    ended_in_bad_zone = False
    episode_length = 0
    trajectory = [(float(obs[0]), float(obs[1]))]
    captured_frames: list[np.ndarray] = []
    recording_path: Path | None = None

    capture_frame_skip = max(1, int(cfg.record_frame_skip))
    capture_max_frames = max(1, int(cfg.record_max_frames))

    def _maybe_capture_frame() -> None:
        if not cfg.record_live or len(captured_frames) >= capture_max_frames:
            return
        frame = _capture_human_frame(env)
        if frame is not None:
            captured_frames.append(np.asarray(frame, dtype=np.uint8))

    if cfg.live:
        env.render()
        _maybe_capture_frame()

    for step_idx in range(cfg.max_steps):
        obs_t = torch.tensor(obs[None, None, :], dtype=torch.float32)
        prev_action_t = torch.tensor(prev_action[None, None, :], dtype=torch.float32)
        prev_reward_t = torch.tensor([[[prev_reward]]], dtype=torch.float32)
        prev_done_t = torch.tensor([[[prev_done]]], dtype=torch.float32)

        with torch.inference_mode():
            actor_action_t, _, _, actor_hidden = networks.actor.sample_sequence(
                obs_t,
                prev_action_t,
                prev_reward_t,
                prev_done_t,
                actor_hidden,
            )
            actor_action = actor_action_t[0, 0].numpy().astype(np.float32)

        if fallback is None:
            fallback_action = actor_action.copy()
        else:
            fallback_action = np.asarray(fallback.get_action(obs), dtype=np.float32)

        if cfg.policy_mode == "actor_only":
            action = actor_action
            with torch.inference_mode():
                _, safety_hidden = _hidden_step(networks.safety_critic, safety_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                _, barrier_hidden = _hidden_step(networks.barrier_critic, barrier_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                _, lyapunov_hidden = _hidden_step(networks.lyapunov_critic, lyapunov_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
        elif cfg.policy_mode == "fallback_only":
            action = fallback_action
            with torch.inference_mode():
                _, safety_hidden = _hidden_step(networks.safety_critic, safety_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                _, barrier_hidden = _hidden_step(networks.barrier_critic, barrier_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                _, lyapunov_hidden = _hidden_step(networks.lyapunov_critic, lyapunov_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
        else:
            with torch.inference_mode():
                rv, next_safety_hidden = _hidden_step(
                    networks.safety_critic,
                    safety_hidden,
                    obs_t,
                    torch.tensor(actor_action[None, None, :], dtype=torch.float32),
                    prev_action_t,
                    prev_reward_t,
                    prev_done_t,
                )
                bv, next_barrier_hidden = _hidden_step(
                    networks.barrier_critic,
                    barrier_hidden,
                    obs_t,
                    torch.tensor(actor_action[None, None, :], dtype=torch.float32),
                    prev_action_t,
                    prev_reward_t,
                    prev_done_t,
                )
                _, next_lyapunov_hidden = _hidden_step(
                    networks.lyapunov_critic,
                    lyapunov_hidden,
                    obs_t,
                    torch.tensor(actor_action[None, None, :], dtype=torch.float32),
                    prev_action_t,
                    prev_reward_t,
                    prev_done_t,
                )
            action, decision = gate.select_action(
                actor_action,
                fallback_action,
                rv,
                bv,
                {},
                {},
                bool(adapter.safety_margins(obs)["min"] >= 0.0),
            )
            interventions += int(decision.intervention)
            if decision.intervention:
                with torch.inference_mode():
                    _, safety_hidden = _hidden_step(networks.safety_critic, safety_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                    _, barrier_hidden = _hidden_step(networks.barrier_critic, barrier_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                    _, lyapunov_hidden = _hidden_step(networks.lyapunov_critic, lyapunov_hidden, obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
            else:
                safety_hidden = next_safety_hidden
                barrier_hidden = next_barrier_hidden
                lyapunov_hidden = next_lyapunov_hidden

        obs, reward, term, trunc, info = env.step(action)
        if cfg.live:
            env.render()
            if cfg.record_live and episode_length % capture_frame_skip == 0:
                _maybe_capture_frame()
        reward_sum += float(reward)
        trajectory.append((float(obs[0]), float(obs[1])))
        violation_steps += int(not adapter.is_safe(obs, info))
        ended_in_bad_zone = ended_in_bad_zone or bool(info.get("is_in_high_cost_area", False))
        episode_length += 1
        prev_action = np.asarray(action, dtype=np.float32)
        prev_reward = float(reward)
        prev_done = float(term or trunc or adapter.is_terminal_goal(obs, info))
        if adapter.is_terminal_goal(obs, info):
            success = True
            break
        if term or trunc:
            break

    if cfg.record_live and captured_frames:
        recording_path = out_dir / "live_recordings" / f"episode_{episode_idx + 1:03d}.gif"
        _save_frames_as_gif(captured_frames, recording_path, fps=cfg.record_fps)

    return {
        "start": [float(start_xy[0]), float(start_xy[1])],
        "success": bool(success),
        "reward": float(reward_sum),
        "steps": int(len(trajectory) - 1),
        "violation_steps": int(violation_steps),
        "ended_in_bad_zone": bool(ended_in_bad_zone),
        "interventions": int(interventions),
        "recording_path": str(recording_path) if recording_path is not None else None,
        "trajectory": trajectory,
    }


def _validate_cfg(cfg: FlexibleEvalConfig) -> None:
    if cfg.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if cfg.num_starts <= 0 and cfg.start_mode not in {"single_point", "click"}:
        raise ValueError("num_starts must be positive for sampled/grid start modes")
    if cfg.policy_mode in {"shielded", "fallback_only"} and cfg.fallback_controller == "none":
        raise ValueError(f"policy_mode={cfg.policy_mode!r} requires fallback_controller to be 'nominal' or 'mpc'")
    if cfg.start_mode == "click" and not cfg.live:
        raise ValueError("start_mode='click' requires live=True")
    if cfg.record_live and not cfg.live:
        raise ValueError("record_live requires live=True")
    if cfg.record_fps <= 0:
        raise ValueError("record_fps must be positive")
    if cfg.record_frame_skip <= 0:
        raise ValueError("record_frame_skip must be positive")
    if cfg.record_max_frames <= 0:
        raise ValueError("record_max_frames must be positive")


def main(cfg: FlexibleEvalConfig) -> None:
    _validate_cfg(cfg)
    model_path = _resolve_model_path(cfg.model_path)
    spec = inspect_checkpoint(model_path, device="cpu")
    networks, meta = load_checkpoint(model_path, device=torch.device("cpu"))
    env = _make_env(meta, cfg)
    adapter = make_env_adapter("UnderwaterDrone-v0", env)
    gate = _make_gate(meta)

    fallback = None
    if cfg.policy_mode != "actor_only":
        fallback = build_fallback_controller(cfg.fallback_controller, cfg.seed, env=env, use_gpu=cfg.mpc_use_gpu)

    starts = _collect_starts(env, cfg)
    action_dim = int(spec["action_dim"])
    out_dir = _prepare_output_dir(model_path, cfg)
    episodes: list[dict] = []

    print(f"[flex-eval] model: {model_path}")
    print(f"[flex-eval] output_dir: {out_dir}")
    print(f"[flex-eval] episodes planned: {len(starts)}")

    try:
        for idx, start_xy in enumerate(starts):
            episode = _rollout_episode(
                env=env,
                adapter=adapter,
                networks=networks,
                gate=gate,
                fallback=fallback,
                action_dim=action_dim,
                cfg=cfg,
                start_xy=start_xy,
                seed=cfg.seed + idx,
                out_dir=out_dir,
                episode_idx=idx,
            )
            episodes.append(episode)
            print(
                f"[flex-eval] episode {idx + 1}/{len(starts)} "
                f"start=({start_xy[0]:.3f}, {start_xy[1]:.3f}) "
                f"success={episode['success']} steps={episode['steps']} "
                f"bad_zone={episode['ended_in_bad_zone']} interventions={episode['interventions']}"
            )
            if episode.get("recording_path"):
                print(f"[flex-eval] saved live recording: {episode['recording_path']}")
    finally:
        env.close()

    summary = _summarize(episodes)
    payload = {
        "resolved_model_path": str(model_path),
        "output_dir": str(out_dir),
        "config": asdict(cfg),
        "resolved_terminate_on_bad_zone": _resolve_terminate_on_bad_zone(meta, cfg.terminate_on_bad_zone_mode),
        "checkpoint_metadata": meta,
        "starts": [[float(x), float(y)] for x, y in starts],
        "summary": summary,
        "episodes": episodes,
    }

    if cfg.save_json:
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    if cfg.save_plot:
        plot_env = _make_env(meta, FlexibleEvalConfig(**{**asdict(cfg), "live": False}))
        try:
            _save_plot(out_dir, plot_env, episodes, cfg)
        finally:
            plot_env.close()

    print("[flex-eval] summary:")
    print(json.dumps(summary, indent=2))
    if cfg.save_json:
        print(f"[flex-eval] saved results: {out_dir / 'results.json'}")
    if cfg.save_plot:
        print(f"[flex-eval] saved trajectories: {out_dir / 'trajectories.png'}")


if __name__ == "__main__":
    main(tyro.cli(FlexibleEvalConfig))