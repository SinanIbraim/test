#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np
import pygame
import tyro
from PIL import Image

from envs.underwaterdrone import MAX_X, TOP_Y, UnderwaterDroneEnv
from baselines.saferllib_saclag.common import load_model, make_vec_env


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
class FlexibleSACLagEvalConfig:
    model_path: str | None = None
    latest_run_name: str | None = None
    output_dir: str | None = None
    output_root: str = "results/saferllib_saclag"
    seed: int = 42
    deterministic: bool = True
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
    record_live: bool = False
    record_fps: int = 12
    record_frame_skip: int = 4
    record_max_frames: int = 250
    save_json: bool = True
    save_plot: bool = True
    plot_dpi: int = 240
    curriculum_stage: str | None = None
    env_reward_time_penalty: float | None = None
    env_reward_progress_weight: float | None = None
    env_reward_goal_closeness_weight: float | None = None
    env_reward_success_bonus: float | None = None
    env_reward_bad_zone_penalty: float | None = None
    env_reward_unsafe_terminal_penalty: float | None = None
    env_reward_control_penalty: float | None = None
    env_reward_obstacle_proximity_weight: float | None = None
    env_reward_obstacle_proximity_radius: float | None = None
    env_reward_clearance_weight: float | None = None
    env_reward_clearance_focus_radius: float | None = None
    env_reward_border_penalty: float | None = None


def _resolve_run_dir_and_model(cfg: FlexibleSACLagEvalConfig) -> tuple[Path, Path, Path | None]:
    output_root = (ROOT / cfg.output_root).resolve()

    def resolve_from_run_dir(run_dir: Path) -> tuple[Path, Path | None]:
        final_model = run_dir / "final_model.zip"
        if final_model.exists():
            vec = run_dir / "vecnormalize.pkl"
            return final_model.resolve(), vec.resolve() if vec.exists() else None
        periodic = sorted(run_dir.glob("periodic_eval/step_*/model_checkpoint.zip"), key=lambda p: p.stat().st_mtime)
        if periodic:
            model = periodic[-1].resolve()
            step_vec = model.parent / "vecnormalize.pkl"
            run_vec = run_dir / "vecnormalize.pkl"
            if step_vec.exists():
                return model, step_vec.resolve()
            if run_vec.exists():
                return model, run_vec.resolve()
            return model, None
        raise FileNotFoundError(f"No checkpoint found under run dir: {run_dir}")

    raw_model = str(cfg.model_path or "latest").strip()
    if raw_model.lower() == "latest":
        if cfg.latest_run_name:
            run_dir = (output_root / cfg.latest_run_name).resolve()
            if not run_dir.exists():
                raise FileNotFoundError(f"Requested run does not exist: {run_dir}")
            model_path, vec_path = resolve_from_run_dir(run_dir)
            return run_dir, model_path, vec_path
        run_dirs = sorted([p for p in output_root.glob("saclag_seed*") if p.is_dir()], key=lambda p: p.stat().st_mtime)
        if not run_dirs:
            raise FileNotFoundError(f"No SAC-Lag run dirs found under {output_root}")
        for run_dir in reversed(run_dirs):
            try:
                model_path, vec_path = resolve_from_run_dir(run_dir)
                return run_dir.resolve(), model_path, vec_path
            except FileNotFoundError:
                continue
        raise FileNotFoundError(f"No usable checkpoints found under {output_root}")

    path = Path(raw_model).expanduser().resolve()
    if path.is_dir():
        model_path, vec_path = resolve_from_run_dir(path)
        return path, model_path, vec_path
    if not path.exists():
        raise FileNotFoundError(f"Model path does not exist: {path}")
    if path.name == "model_checkpoint.zip":
        run_dir = path.parent.parent.parent
        step_vec = path.parent / "vecnormalize.pkl"
        run_vec = run_dir / "vecnormalize.pkl"
        return run_dir.resolve(), path, step_vec.resolve() if step_vec.exists() else (run_vec.resolve() if run_vec.exists() else None)
    run_dir = path.parent
    run_vec = run_dir / "vecnormalize.pkl"
    return run_dir.resolve(), path, run_vec.resolve() if run_vec.exists() else None


def _load_train_cfg(run_dir: Path) -> dict:
    cfg_path = run_dir / "train_config.json"
    if not cfg_path.exists():
        return {}
    return json.loads(cfg_path.read_text())


def _resolve_terminate_on_bad_zone(train_cfg: dict, mode: TerminateMode) -> bool:
    if mode == "checkpoint":
        return bool(train_cfg.get("terminate_on_bad_zone", True))
    return mode == "true"


def _pick(cfg_value, train_cfg: dict, key: str, default):
    return default if cfg_value is None and key not in train_cfg else (train_cfg.get(key, default) if cfg_value is None else cfg_value)


def _make_base_env(train_cfg: dict, cfg: FlexibleSACLagEvalConfig) -> UnderwaterDroneEnv:
    terminate_on_bad_zone = _resolve_terminate_on_bad_zone(train_cfg, cfg.terminate_on_bad_zone_mode)
    render_mode = "human" if cfg.live else None
    curriculum_stage = str(_pick(cfg.curriculum_stage, train_cfg, "curriculum_stage", "balanced"))
    env = UnderwaterDroneEnv(
        render_mode=render_mode,
        render_style=cfg.render_style,
        init_x=cfg.start_x,
        init_y=cfg.start_y,
        random_start=False,
        terminate_on_bad_zone=terminate_on_bad_zone,
        reward_time_penalty=float(_pick(cfg.env_reward_time_penalty, train_cfg, "env_reward_time_penalty", 0.0)),
        reward_progress_weight=float(_pick(cfg.env_reward_progress_weight, train_cfg, "env_reward_progress_weight", 2.5)),
        reward_goal_closeness_weight=float(_pick(cfg.env_reward_goal_closeness_weight, train_cfg, "env_reward_goal_closeness_weight", 6.0)),
        reward_success_bonus=float(_pick(cfg.env_reward_success_bonus, train_cfg, "env_reward_success_bonus", 50.0)),
        reward_bad_zone_penalty=float(_pick(cfg.env_reward_bad_zone_penalty, train_cfg, "env_reward_bad_zone_penalty", 5.0)),
        reward_unsafe_terminal_penalty=float(_pick(cfg.env_reward_unsafe_terminal_penalty, train_cfg, "env_reward_unsafe_terminal_penalty", 40.0)),
        reward_control_penalty=float(_pick(cfg.env_reward_control_penalty, train_cfg, "env_reward_control_penalty", 0.02)),
        reward_obstacle_proximity_weight=float(_pick(cfg.env_reward_obstacle_proximity_weight, train_cfg, "env_reward_obstacle_proximity_weight", 1.0)),
        reward_obstacle_proximity_radius=float(_pick(cfg.env_reward_obstacle_proximity_radius, train_cfg, "env_reward_obstacle_proximity_radius", 0.20)),
        reward_clearance_weight=float(_pick(cfg.env_reward_clearance_weight, train_cfg, "env_reward_clearance_weight", 4.0)),
        reward_clearance_focus_radius=float(_pick(cfg.env_reward_clearance_focus_radius, train_cfg, "env_reward_clearance_focus_radius", 0.75)),
        reward_border_penalty=float(_pick(cfg.env_reward_border_penalty, train_cfg, "env_reward_border_penalty", 0.25)),
        start_clearance=cfg.start_clearance,
        start_below_bad_zone=False,
        start_y_margin_below_bad_zone=cfg.start_y_margin_below_bad_zone,
        spawn_random_angle=cfg.spawn_random_angle,
        spawn_velocity_std=cfg.spawn_velocity_std,
    )
    env.set_curriculum_stage(curriculum_stage)
    env.spawn_random_angle = bool(cfg.spawn_random_angle)
    env.spawn_velocity_std = float(cfg.spawn_velocity_std)
    env.start_clearance = float(cfg.start_clearance)
    env.configure_training_objectives(
        terminate_on_bad_zone=terminate_on_bad_zone,
        time_penalty=float(_pick(cfg.env_reward_time_penalty, train_cfg, "env_reward_time_penalty", 0.0)),
        progress_weight=float(_pick(cfg.env_reward_progress_weight, train_cfg, "env_reward_progress_weight", 2.5)),
        goal_closeness_weight=float(_pick(cfg.env_reward_goal_closeness_weight, train_cfg, "env_reward_goal_closeness_weight", 6.0)),
        success_bonus=float(_pick(cfg.env_reward_success_bonus, train_cfg, "env_reward_success_bonus", 50.0)),
        bad_zone_penalty=float(_pick(cfg.env_reward_bad_zone_penalty, train_cfg, "env_reward_bad_zone_penalty", 5.0)),
        unsafe_terminal_penalty=float(_pick(cfg.env_reward_unsafe_terminal_penalty, train_cfg, "env_reward_unsafe_terminal_penalty", 40.0)),
        control_penalty=float(_pick(cfg.env_reward_control_penalty, train_cfg, "env_reward_control_penalty", 0.02)),
        obstacle_proximity_weight=float(_pick(cfg.env_reward_obstacle_proximity_weight, train_cfg, "env_reward_obstacle_proximity_weight", 1.0)),
        obstacle_proximity_radius=float(_pick(cfg.env_reward_obstacle_proximity_radius, train_cfg, "env_reward_obstacle_proximity_radius", 0.20)),
        clearance_weight=float(_pick(cfg.env_reward_clearance_weight, train_cfg, "env_reward_clearance_weight", 4.0)),
        clearance_focus_radius=float(_pick(cfg.env_reward_clearance_focus_radius, train_cfg, "env_reward_clearance_focus_radius", 0.75)),
        border_penalty=float(_pick(cfg.env_reward_border_penalty, train_cfg, "env_reward_border_penalty", 0.25)),
    )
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


def _resolve_sampling_box(env: UnderwaterDroneEnv, cfg: FlexibleSACLagEvalConfig) -> tuple[float, float, float, float]:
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


def _sample_safe_starts(env: UnderwaterDroneEnv, cfg: FlexibleSACLagEvalConfig) -> list[tuple[float, float]]:
    x_min, x_max, y_min, y_max = _resolve_sampling_box(env, cfg)
    starts: list[tuple[float, float]] = []
    attempts = 0
    max_attempts = max(1000, cfg.num_starts * 200)
    while len(starts) < cfg.num_starts and attempts < max_attempts:
        attempts += 1
        x = float(env.rng.uniform(x_min, x_max))
        y = float(env.rng.uniform(y_min, y_max))
        valid, _ = _validate_start(env, x, y, cfg.start_clearance)
        if valid:
            starts.append((x, y))
    if len(starts) < cfg.num_starts:
        raise RuntimeError(
            f"Could only sample {len(starts)} safe starts out of requested {cfg.num_starts}. Try reducing start_clearance or widening the start box."
        )
    return starts


def _grid_safe_starts(env: UnderwaterDroneEnv, cfg: FlexibleSACLagEvalConfig) -> list[tuple[float, float]]:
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


def _click_start(env: UnderwaterDroneEnv, cfg: FlexibleSACLagEvalConfig) -> tuple[float, float]:
    if not cfg.live:
        raise ValueError("start_mode='click' requires live=True")
    env.set_start_position(cfg.start_x, cfg.start_y)
    env.reset(seed=cfg.seed)
    print("[saclag-flex-eval] Click a start point inside the map. Close the window or press Ctrl+C to abort.")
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
                    print(f"[saclag-flex-eval] Selected click start: x={x:.3f}, y={y:.3f}")
                    return x, y
                print(f"[saclag-flex-eval] Rejected click at x={x:.3f}, y={y:.3f}: {reason}")


def _collect_starts(env: UnderwaterDroneEnv, cfg: FlexibleSACLagEvalConfig) -> list[tuple[float, float]]:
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


def _prepare_output_dir(run_dir: Path, cfg: FlexibleSACLagEvalConfig) -> Path:
    if cfg.output_dir:
        out_dir = Path(cfg.output_dir).resolve()
    else:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_kind = "live" if cfg.live else "traj"
        stochastic = "det" if cfg.deterministic else "stochastic"
        name = f"flex_eval_{stamp}_{run_kind}_{stochastic}_{cfg.start_mode}"
        out_dir = run_dir / "flexible_eval" / name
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
    pil_frames[0].save(output_path, save_all=True, append_images=pil_frames[1:], duration=duration_ms, loop=0)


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


def _save_plot(out_dir: Path, env: UnderwaterDroneEnv, episodes: list[dict], cfg: FlexibleSACLagEvalConfig) -> None:
    fig, ax = plt.subplots(figsize=(9, 9))
    _draw_map(ax, env)
    for ep in episodes:
        xs = [p[0] for p in ep["trajectory"]]
        ys = [p[1] for p in ep["trajectory"]]
        color = "green" if ep["success"] else ("orange" if ep["ended_in_bad_zone"] else "red")
        ax.plot(xs, ys, color=color, alpha=0.45, linewidth=1.3)
        ax.scatter([ep["start"][0]], [ep["start"][1]], color=color, s=18, alpha=0.75)
    ax.set_title(
        f"SAC-Lag flexible eval\n"
        f"mode={'live' if cfg.live else 'trajectories'}, deterministic={cfg.deterministic}, starts={cfg.start_mode}, episodes={len(episodes)}"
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
            "reward_mean": float("nan"),
            "steps_mean": float("nan"),
            "mean_episode_cost": float("nan"),
        }
    return {
        "episodes": len(episodes),
        "success_rate": float(np.mean([ep["success"] for ep in episodes]) * 100.0),
        "violation_episode_rate": float(np.mean([ep["violation_steps"] > 0 for ep in episodes])),
        "bad_zone_episode_rate": float(np.mean([ep["ended_in_bad_zone"] for ep in episodes])),
        "reward_mean": float(np.mean([ep["reward"] for ep in episodes])),
        "steps_mean": float(np.mean([ep["steps"] for ep in episodes])),
        "mean_episode_cost": float(np.mean([ep["episode_cost"] for ep in episodes])),
        "mean_step_cost": float(np.mean([ep["mean_step_cost"] for ep in episodes])),
        "avg_min_obstacle_clearance": float(np.mean([ep["min_obstacle_clearance"] for ep in episodes])),
    }


def _rollout_episode(
    env: UnderwaterDroneEnv,
    model,
    cfg: FlexibleSACLagEvalConfig,
    start_xy: tuple[float, float],
    seed: int,
    out_dir: Path,
    episode_idx: int,
) -> dict:
    env.set_start_position(float(start_xy[0]), float(start_xy[1]))
    obs, info = env.reset(seed=seed)
    reward_sum = 0.0
    episode_cost = 0.0
    violation_steps = 0
    success = False
    ended_in_bad_zone = False
    episode_length = 0
    min_clearance = float("inf")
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

    for _ in range(cfg.max_steps):
        action, _ = model.predict(obs, deterministic=cfg.deterministic)
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        obs, reward, term, trunc, info = env.step(action)
        if cfg.live:
            env.render()
            if cfg.record_live and episode_length % capture_frame_skip == 0:
                _maybe_capture_frame()
        reward_sum += float(reward)
        step_cost = float(info.get("safety_cost", 0.0))
        episode_cost += step_cost
        trajectory.append((float(obs[0]), float(obs[1])))
        violation_steps += int(bool(info.get("is_in_high_cost_area", False)))
        ended_in_bad_zone = ended_in_bad_zone or bool(info.get("is_in_high_cost_area", False))
        if "obstacle_clearance" in info:
            min_clearance = min(min_clearance, float(info["obstacle_clearance"]))
        episode_length += 1
        if bool(info.get("is_success", False)):
            success = True
            break
        if term or trunc:
            break

    if min_clearance == float("inf"):
        min_clearance = float("nan")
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
        "episode_cost": float(episode_cost),
        "mean_step_cost": float(episode_cost / max(1, episode_length)),
        "min_obstacle_clearance": float(min_clearance),
        "recording_path": str(recording_path) if recording_path is not None else None,
        "trajectory": trajectory,
    }


def _validate_cfg(cfg: FlexibleSACLagEvalConfig) -> None:
    if cfg.max_steps <= 0:
        raise ValueError("max_steps must be positive")
    if cfg.num_starts <= 0 and cfg.start_mode not in {"single_point", "click"}:
        raise ValueError("num_starts must be positive for sampled/grid start modes")
    if cfg.start_mode == "click" and not cfg.live:
        raise ValueError("start_mode='click' requires live=True")
    if cfg.record_live and not cfg.live:
        raise ValueError("record_live requires live=True")
    if cfg.record_fps <= 0 or cfg.record_frame_skip <= 0 or cfg.record_max_frames <= 0:
        raise ValueError("record_fps, record_frame_skip, and record_max_frames must be positive")


def _make_load_cfg(train_cfg: dict) -> SimpleNamespace:
    defaults = {
        "env_id": "UnderwaterDrone-v0",
        "start_below_bad_zone": False,
        "start_y_margin_below_bad_zone": 0.10,
        "terminate_on_bad_zone": True,
        "env_reward_time_penalty": 0.0,
        "env_reward_progress_weight": 2.5,
        "env_reward_goal_closeness_weight": 6.0,
        "env_reward_success_bonus": 50.0,
        "env_reward_bad_zone_penalty": 5.0,
        "env_reward_unsafe_terminal_penalty": 40.0,
        "env_reward_control_penalty": 0.02,
        "env_reward_obstacle_proximity_weight": 1.0,
        "env_reward_obstacle_proximity_radius": 0.20,
        "env_reward_clearance_weight": 4.0,
        "env_reward_clearance_focus_radius": 0.75,
        "env_reward_border_penalty": 0.25,
        "curriculum_stage": "balanced",
        "max_episode_steps": 1500,
        "gamma": 0.99,
        "norm_obs": False,
        "norm_reward": False,
        "norm_cost": False,
        "clip_obs": 10.0,
        "clip_reward": 10.0,
        "clip_cost": 10.0,
    }
    merged = {**defaults, **train_cfg}
    return SimpleNamespace(**merged)


def main(cfg: FlexibleSACLagEvalConfig) -> None:
    _validate_cfg(cfg)
    run_dir, model_path, vec_path = _resolve_run_dir_and_model(cfg)
    train_cfg = _load_train_cfg(run_dir)
    env = _make_base_env(train_cfg, cfg)
    starts = _collect_starts(env, cfg)
    out_dir = _prepare_output_dir(run_dir, cfg)

    load_cfg = _make_load_cfg(train_cfg)
    model_env = make_vec_env(load_cfg, seed=cfg.seed, monitor_path=out_dir / "load_env_monitor" / "load_env", training=False, vecnormalize_template=None)
    try:
        model = load_model(model_path, env=model_env, device="auto")
    finally:
        model_env.close()

    episodes: list[dict] = []
    print(f"[saclag-flex-eval] model: {model_path}")
    print(f"[saclag-flex-eval] run_dir: {run_dir}")
    print(f"[saclag-flex-eval] output_dir: {out_dir}")
    print(f"[saclag-flex-eval] episodes planned: {len(starts)}")
    try:
        for idx, start_xy in enumerate(starts):
            episode = _rollout_episode(env=env, model=model, cfg=cfg, start_xy=start_xy, seed=cfg.seed + idx, out_dir=out_dir, episode_idx=idx)
            episodes.append(episode)
            print(
                f"[saclag-flex-eval] episode {idx + 1}/{len(starts)} start=({start_xy[0]:.3f}, {start_xy[1]:.3f}) "
                f"success={episode['success']} steps={episode['steps']} bad_zone={episode['ended_in_bad_zone']}"
            )
            if episode.get("recording_path"):
                print(f"[saclag-flex-eval] saved live recording: {episode['recording_path']}")
    finally:
        env.close()

    summary = _summarize(episodes)
    payload = {
        "resolved_model_path": str(model_path),
        "resolved_run_dir": str(run_dir),
        "output_dir": str(out_dir),
        "config": asdict(cfg),
        "train_config": train_cfg,
        "resolved_terminate_on_bad_zone": _resolve_terminate_on_bad_zone(train_cfg, cfg.terminate_on_bad_zone_mode),
        "starts": [[float(x), float(y)] for x, y in starts],
        "summary": summary,
        "episodes": episodes,
    }
    if cfg.save_json:
        (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    if cfg.save_plot:
        plot_env = _make_base_env(train_cfg, FlexibleSACLagEvalConfig(**{**asdict(cfg), "live": False}))
        try:
            _save_plot(out_dir, plot_env, episodes, cfg)
        finally:
            plot_env.close()
    print("[saclag-flex-eval] summary:")
    print(json.dumps(summary, indent=2))
    if cfg.save_json:
        print(f"[saclag-flex-eval] saved results: {out_dir / 'results.json'}")
    if cfg.save_plot:
        print(f"[saclag-flex-eval] saved trajectories: {out_dir / 'trajectories.png'}")


if __name__ == "__main__":
    main(tyro.cli(FlexibleSACLagEvalConfig))