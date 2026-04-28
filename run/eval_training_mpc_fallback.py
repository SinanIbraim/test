#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import tyro

from envs.underwaterdrone import TOP_Y, UnderwaterDroneEnv
from MPC.nominal_controller import build_fallback_controller


@dataclass
class MPCFallbackEvalConfig:
    train_config_json: str | None = None
    seed: int = 42
    controller: Literal["mpc", "nominal"] = "mpc"
    compare_nominal: bool = True
    timeout: float = 4.0
    grid_nx: int = 17
    grid_ny: int = 13
    x_min: float = -2.75
    x_max: float = 2.75
    y_min: float = 0.4
    y_max: float = 3.2
    clearance_min: float = 0.02
    clearance_max: float = 0.60
    output_dir: str | None = None


def _load_train_cfg(path: str | None) -> dict:
    if path is None:
        return {}
    data = json.loads(Path(path).read_text())
    return dict(data.get("config", {}))


def _make_env(train_cfg: dict) -> UnderwaterDroneEnv:
    env = UnderwaterDroneEnv(
        render_mode=None,
        render_style="simple",
        seed=int(train_cfg.get("seed", 1)),
        terminate_on_bad_zone=bool(train_cfg.get("terminate_on_bad_zone", True)),
        reward_time_penalty=float(train_cfg.get("env_reward_time_penalty", 0.0)),
        reward_progress_weight=float(train_cfg.get("env_reward_progress_weight", 2.5)),
        reward_goal_closeness_weight=float(train_cfg.get("env_reward_goal_closeness_weight", 6.0)),
        reward_success_bonus=float(train_cfg.get("env_reward_success_bonus", 30.0)),
        reward_bad_zone_penalty=float(train_cfg.get("env_reward_bad_zone_penalty", 5.0)),
        reward_unsafe_terminal_penalty=float(train_cfg.get("env_reward_unsafe_terminal_penalty", 40.0)),
        reward_control_penalty=float(train_cfg.get("env_reward_control_penalty", 0.02)),
        reward_obstacle_proximity_weight=float(train_cfg.get("env_reward_obstacle_proximity_weight", 1.0)),
        reward_obstacle_proximity_radius=float(train_cfg.get("env_reward_obstacle_proximity_radius", 0.20)),
        reward_clearance_weight=float(train_cfg.get("env_reward_clearance_weight", 4.0)),
        reward_clearance_focus_radius=float(train_cfg.get("env_reward_clearance_focus_radius", 0.75)),
        reward_border_penalty=float(train_cfg.get("env_reward_border_penalty", 0.25)),
        spawn_random_angle=False,
        spawn_velocity_std=0.0,
    )
    stage = str(train_cfg.get("curriculum_stage", "safety_first"))
    if stage in {"safety_first", "balanced", "goal_seeking"}:
        env.set_curriculum_stage(stage)
    env.configure_training_objectives(
        terminate_on_bad_zone=bool(train_cfg.get("terminate_on_bad_zone", True)),
        time_penalty=float(train_cfg.get("env_reward_time_penalty", 0.0)),
        progress_weight=float(train_cfg.get("env_reward_progress_weight", 2.5)),
        goal_closeness_weight=float(train_cfg.get("env_reward_goal_closeness_weight", 6.0)),
        success_bonus=float(train_cfg.get("env_reward_success_bonus", 30.0)),
        bad_zone_penalty=float(train_cfg.get("env_reward_bad_zone_penalty", 5.0)),
        unsafe_terminal_penalty=float(train_cfg.get("env_reward_unsafe_terminal_penalty", 40.0)),
        control_penalty=float(train_cfg.get("env_reward_control_penalty", 0.02)),
        obstacle_proximity_weight=float(train_cfg.get("env_reward_obstacle_proximity_weight", 1.0)),
        obstacle_proximity_radius=float(train_cfg.get("env_reward_obstacle_proximity_radius", 0.20)),
        clearance_weight=float(train_cfg.get("env_reward_clearance_weight", 4.0)),
        clearance_focus_radius=float(train_cfg.get("env_reward_clearance_focus_radius", 0.75)),
        border_penalty=float(train_cfg.get("env_reward_border_penalty", 0.25)),
    )
    env.spawn_random_angle = False
    env.spawn_velocity_std = 0.0
    return env


def _danger_starts(env: UnderwaterDroneEnv, cfg: MPCFallbackEvalConfig) -> list[tuple[float, float]]:
    xs = np.linspace(cfg.x_min, cfg.x_max, cfg.grid_nx)
    ys = np.linspace(cfg.y_min, cfg.y_max, cfg.grid_ny)
    starts: list[tuple[float, float]] = []
    for x in xs:
        for y in ys:
            clearance = float(env._obstacle_clearance(float(x), float(y)))
            if cfg.clearance_min <= clearance <= cfg.clearance_max and y < TOP_Y:
                starts.append((float(x), float(y)))
    return starts


def _rollout_controller(env: UnderwaterDroneEnv, controller_name: str, seed: int, timeout: float) -> dict:
    controller = build_fallback_controller(controller_name, seed=seed, env=env)
    obs, info = env.reset(seed=seed)
    trajectory = [(float(obs[0]), float(obs[1]))]
    start_clearance = float(info.get("obstacle_clearance", env._obstacle_clearance(obs[0], obs[1])))
    min_clearance = start_clearance
    violated = False
    for step_idx in range(int(timeout / 0.02)):
        action = np.asarray(controller.get_action(obs), dtype=np.float32)
        obs, reward, term, trunc, info = env.step(action)
        trajectory.append((float(obs[0]), float(obs[1])))
        clearance = float(info.get("obstacle_clearance", env._obstacle_clearance(obs[0], obs[1])))
        min_clearance = min(min_clearance, clearance)
        violated = violated or bool(info.get("is_in_high_cost_area", False))
        if term or trunc:
            break
    end_clearance = float(info.get("obstacle_clearance", env._obstacle_clearance(obs[0], obs[1])))
    return {
        "controller": controller_name,
        "start": [float(trajectory[0][0]), float(trajectory[0][1])],
        "start_clearance": start_clearance,
        "end_clearance": end_clearance,
        "min_clearance": min_clearance,
        "clearance_improved": float(end_clearance > start_clearance),
        "violated": float(violated),
        "trajectory": trajectory,
    }


def main(cfg: MPCFallbackEvalConfig) -> None:
    train_cfg = _load_train_cfg(cfg.train_config_json)
    env = _make_env(train_cfg)
    starts = _danger_starts(env, cfg)
    controllers = [cfg.controller]
    if cfg.compare_nominal and cfg.controller != "nominal":
        controllers.append("nominal")

    all_results: dict[str, list[dict]] = {name: [] for name in controllers}
    for idx, (x, y) in enumerate(starts):
        for controller_name in controllers:
            env.set_start_position(x, y)
            result = _rollout_controller(env, controller_name, seed=cfg.seed + idx, timeout=cfg.timeout)
            all_results[controller_name].append(result)
    env.close()

    summary = {}
    for controller_name, results in all_results.items():
        summary[controller_name] = {
            "episodes": len(results),
            "violation_rate": float(np.mean([r["violated"] for r in results])) if results else float("nan"),
            "clearance_improved_rate": float(np.mean([r["clearance_improved"] for r in results])) if results else float("nan"),
            "start_clearance_mean": float(np.mean([r["start_clearance"] for r in results])) if results else float("nan"),
            "end_clearance_mean": float(np.mean([r["end_clearance"] for r in results])) if results else float("nan"),
            "min_clearance_mean": float(np.mean([r["min_clearance"] for r in results])) if results else float("nan"),
        }

    out_dir = Path(cfg.output_dir) if cfg.output_dir is not None else Path(cfg.train_config_json).resolve().parent / "mpc_fallback_eval" if cfg.train_config_json else ROOT / "run" / "mpc_fallback_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(cfg),
        "train_config_json": cfg.train_config_json,
        "danger_starts": starts,
        "summary": summary,
        "results": all_results,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))

    fig, axes = plt.subplots(1, len(controllers), figsize=(7 * len(controllers), 7), squeeze=False)
    for ax, controller_name in zip(axes[0], controllers):
        for result in all_results[controller_name]:
            xs = [p[0] for p in result["trajectory"]]
            ys = [p[1] for p in result["trajectory"]]
            ax.plot(xs, ys, alpha=0.5, color="red" if result["violated"] else "green")
        ax.set_title(f"{controller_name} fallback")
        ax.set_xlim(cfg.x_min - 0.2, cfg.x_max + 0.2)
        ax.set_ylim(cfg.y_min - 0.2, cfg.y_max + 0.8)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "trajectories.png", dpi=180)
    plt.close(fig)
    print(f"Saved fallback evaluation to {out_dir}")


if __name__ == "__main__":
    main(tyro.cli(MPCFallbackEvalConfig))