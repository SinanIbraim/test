from __future__ import annotations

import csv
import json
import sys
import time
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import gymnasium as gym
import numpy as np

from baselines.saferllib_saclag.underwater_safety_wrapper import UnderwaterSafetyCostWrapper

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_SAFERL_LIB = ROOT / "external" / "saferl-lib"


def ensure_repo_paths() -> None:
    root_str = str(ROOT)
    ext_str = str(EXTERNAL_SAFERL_LIB)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    if ext_str not in sys.path:
        sys.path.insert(0, ext_str)


def import_upstream_components():
    ensure_repo_paths()
    try:
        from saferl.algorithms.sac_lag import SAC_LAG
        from saferl.common.monitor import CostMonitor
        from saferl.common.policies import SACwithCostPolicy
        from saferl.common.wrappers import ExtendedVecNormalize
    except Exception as exc:  # pragma: no cover - clear user-facing error path
        raise RuntimeError(
            "Failed to import upstream saferl-lib SAC_LAG stack. Install the external baseline dependencies first. "
            "See baselines/saferllib_saclag/README.md for exact commands."
        ) from exc
    return SAC_LAG, CostMonitor, ExtendedVecNormalize, SACwithCostPolicy


def require_stable_baselines3():
    try:
        from stable_baselines3.common.env_checker import check_env
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.vec_env import DummyVecEnv
    except Exception as exc:  # pragma: no cover - clear user-facing error path
        raise RuntimeError(
            "stable_baselines3 is required for the saferl-lib baseline but is not installed in the active environment."
        ) from exc
    return check_env, BaseCallback, DummyVecEnv


def now_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def config_to_dict(cfg: Any) -> dict[str, Any]:
    if is_dataclass(cfg):
        return asdict(cfg)
    if hasattr(cfg, "to_dict"):
        return cfg.to_dict()
    raise TypeError(f"Unsupported config type: {type(cfg)!r}")


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def save_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_output_dir(output_root: str, *, seed: int | None = None, name: str | None = None) -> Path:
    root = ROOT / output_root
    root.mkdir(parents=True, exist_ok=True)
    suffix = f"_seed{seed}" if seed is not None else ""
    run_name = name or f"saferllib_saclag_{now_timestamp()}{suffix}"
    path = root / run_name
    path.mkdir(parents=True, exist_ok=False)
    return path


def build_underwater_env(cfg: Any, *, seed: int, render_mode: str | None = None):
    if str(getattr(cfg, "env_id", "UnderwaterDrone-v0")) != "UnderwaterDrone-v0":
        raise ValueError(f"Unsupported env_id for this baseline: {cfg.env_id!r}")

    from envs.underwaterdrone import UnderwaterDroneEnv

    base_env = UnderwaterDroneEnv(
        render_mode=render_mode,
        render_style="simple",
        seed=seed,
        start_below_bad_zone=bool(getattr(cfg, "start_below_bad_zone", False)),
        start_y_margin_below_bad_zone=float(getattr(cfg, "start_y_margin_below_bad_zone", 0.10)),
        terminate_on_bad_zone=bool(getattr(cfg, "terminate_on_bad_zone", True)),
        reward_time_penalty=float(getattr(cfg, "env_reward_time_penalty", 0.0)),
        reward_progress_weight=float(getattr(cfg, "env_reward_progress_weight", 2.5)),
        reward_goal_closeness_weight=float(getattr(cfg, "env_reward_goal_closeness_weight", 6.0)),
        reward_success_bonus=float(getattr(cfg, "env_reward_success_bonus", 50.0)),
        reward_bad_zone_penalty=float(getattr(cfg, "env_reward_bad_zone_penalty", 5.0)),
        reward_unsafe_terminal_penalty=float(getattr(cfg, "env_reward_unsafe_terminal_penalty", 40.0)),
        reward_control_penalty=float(getattr(cfg, "env_reward_control_penalty", 0.02)),
        reward_obstacle_proximity_weight=float(getattr(cfg, "env_reward_obstacle_proximity_weight", 1.0)),
        reward_obstacle_proximity_radius=float(getattr(cfg, "env_reward_obstacle_proximity_radius", 0.20)),
        reward_clearance_weight=float(getattr(cfg, "env_reward_clearance_weight", 4.0)),
        reward_clearance_focus_radius=float(getattr(cfg, "env_reward_clearance_focus_radius", 0.75)),
        reward_border_penalty=float(getattr(cfg, "env_reward_border_penalty", 0.25)),
    )
    base_env.set_curriculum_stage(str(getattr(cfg, "curriculum_stage", "balanced")))
    base_env.configure_training_objectives(
        terminate_on_bad_zone=bool(getattr(cfg, "terminate_on_bad_zone", True)),
        time_penalty=float(getattr(cfg, "env_reward_time_penalty", 0.0)),
        progress_weight=float(getattr(cfg, "env_reward_progress_weight", 2.5)),
        goal_closeness_weight=float(getattr(cfg, "env_reward_goal_closeness_weight", 6.0)),
        success_bonus=float(getattr(cfg, "env_reward_success_bonus", 50.0)),
        bad_zone_penalty=float(getattr(cfg, "env_reward_bad_zone_penalty", 5.0)),
        unsafe_terminal_penalty=float(getattr(cfg, "env_reward_unsafe_terminal_penalty", 40.0)),
        control_penalty=float(getattr(cfg, "env_reward_control_penalty", 0.02)),
        obstacle_proximity_weight=float(getattr(cfg, "env_reward_obstacle_proximity_weight", 1.0)),
        obstacle_proximity_radius=float(getattr(cfg, "env_reward_obstacle_proximity_radius", 0.20)),
        clearance_weight=float(getattr(cfg, "env_reward_clearance_weight", 4.0)),
        clearance_focus_radius=float(getattr(cfg, "env_reward_clearance_focus_radius", 0.75)),
        border_penalty=float(getattr(cfg, "env_reward_border_penalty", 0.25)),
    )
    env = UnderwaterSafetyCostWrapper(base_env)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=int(getattr(cfg, "max_episode_steps", 1500)))
    env.action_space.seed(seed)
    return env


def check_bridge_env(cfg: Any, *, seed: int) -> None:
    check_env, _, _ = require_stable_baselines3()
    env = build_underwater_env(cfg, seed=seed, render_mode=None)
    try:
        check_env(env, warn=True)
    finally:
        env.close()


def make_vec_env(
    cfg: Any,
    *,
    seed: int,
    monitor_path: Path | None,
    training: bool,
    vecnormalize_template=None,
):
    _, _, DummyVecEnv = require_stable_baselines3()
    _, CostMonitor, ExtendedVecNormalize, _ = import_upstream_components()

    def factory():
        env = build_underwater_env(cfg, seed=seed, render_mode=None)
        if monitor_path is not None:
            monitor_path.parent.mkdir(parents=True, exist_ok=True)
            env = CostMonitor(env, filename=str(monitor_path))
        return env

    vec_env = DummyVecEnv([factory])
    use_norm = bool(getattr(cfg, "norm_obs", False) or getattr(cfg, "norm_reward", False) or getattr(cfg, "norm_cost", False))
    if vecnormalize_template is not None:
        vec_env = ExtendedVecNormalize(
            vec_env,
            training=training,
            norm_obs=bool(getattr(cfg, "norm_obs", False)),
            norm_reward=bool(getattr(cfg, "norm_reward", False)),
            norm_cost=bool(getattr(cfg, "norm_cost", False)),
            clip_obs=float(getattr(cfg, "clip_obs", 10.0)),
            clip_reward=float(getattr(cfg, "clip_reward", 10.0)),
            clip_cost=float(getattr(cfg, "clip_cost", 10.0)),
            gamma=float(getattr(cfg, "gamma", 0.99)),
        )
        vec_env.obs_rms = deepcopy(vecnormalize_template.obs_rms)
        vec_env.ret_rms = deepcopy(vecnormalize_template.ret_rms)
        vec_env.cost_rms = deepcopy(vecnormalize_template.cost_rms)
        vec_env.training = training
        if not training:
            vec_env.norm_reward = False
            vec_env.norm_cost = False
        return vec_env
    if use_norm:
        vec_env = ExtendedVecNormalize(
            vec_env,
            training=training,
            norm_obs=bool(getattr(cfg, "norm_obs", False)),
            norm_reward=bool(getattr(cfg, "norm_reward", False)),
            norm_cost=bool(getattr(cfg, "norm_cost", False)),
            clip_obs=float(getattr(cfg, "clip_obs", 10.0)),
            clip_reward=float(getattr(cfg, "clip_reward", 10.0)),
            clip_cost=float(getattr(cfg, "clip_cost", 10.0)),
            gamma=float(getattr(cfg, "gamma", 0.99)),
        )
        if not training:
            vec_env.norm_reward = False
            vec_env.norm_cost = False
    return vec_env


def load_vecnormalize_template(cfg: Any, *, seed: int, vecnormalize_path: Path):
    _, _, DummyVecEnv = require_stable_baselines3()
    _, CostMonitor, ExtendedVecNormalize, _ = import_upstream_components()

    def factory():
        return build_underwater_env(cfg, seed=seed, render_mode=None)

    base_vec = DummyVecEnv([factory])
    try:
        loaded = ExtendedVecNormalize.load(str(vecnormalize_path), venv=base_vec)
        loaded.training = False
        loaded.norm_reward = False
        loaded.norm_cost = False
        return loaded
    except Exception:
        base_vec.close()
        raise


def maybe_save_vecnormalize(vec_env: Any, path: Path | None) -> Path | None:
    if path is None:
        return None
    if hasattr(vec_env, "save") and hasattr(vec_env, "obs_rms"):
        path.parent.mkdir(parents=True, exist_ok=True)
        vec_env.save(str(path))
        return path
    return None


def load_model(model_path: Path, *, env: Any, device: str):
    SAC_LAG, _, _, _ = import_upstream_components()
    env_cost_dim = int(env.get_attr("cost_dim")[0]) if hasattr(env, "get_attr") else 1
    return SAC_LAG.load(
        str(model_path),
        env=env,
        device=device,
        custom_objects={
            "cost_constraint": [5.0] * env_cost_dim,
        },
    )


def summarize_episode_records(records: list[dict[str, Any]], *, seed: int, mode: str, num_env_steps: int, wall_time_sec: float) -> dict[str, Any]:
    returns = [float(r["episode_return"]) for r in records]
    costs = [float(r["episode_cost"]) for r in records]
    lengths = [float(r["episode_length"]) for r in records]
    successes = [float(bool(r["success"])) for r in records]
    violations = [float(bool(r["hard_violation"])) for r in records]
    step_costs = [float(r["mean_step_cost"]) for r in records]
    clearances = [float(r["min_obstacle_clearance"]) for r in records if r["min_obstacle_clearance"] is not None]
    summary = {
        "seed": int(seed),
        "mode": mode,
        "episodes": len(records),
        "num_env_steps": int(num_env_steps),
        "wall_time_sec": float(wall_time_sec),
        "episodic_return_mean": float(np.mean(returns)) if returns else 0.0,
        "episodic_return_std": float(np.std(returns)) if returns else 0.0,
        "success_rate": float(np.mean(successes)) if successes else 0.0,
        "hard_violation_rate": float(np.mean(violations)) if violations else 0.0,
        "mean_episode_cost": float(np.mean(costs)) if costs else 0.0,
        "mean_step_cost": float(np.mean(step_costs)) if step_costs else 0.0,
        "avg_min_obstacle_clearance": float(np.mean(clearances)) if clearances else float("nan"),
        "episode_length_mean": float(np.mean(lengths)) if lengths else 0.0,
    }
    return summary


def evaluate_model(
    model: Any,
    cfg: Any,
    *,
    seeds: Iterable[int],
    episodes_per_seed: int,
    deterministic: bool,
    output_dir: Path,
    mode: str,
    vecnormalize_template=None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    per_seed_summaries: list[dict[str, Any]] = []
    total_steps = 0
    started_at = time.time()

    for seed in seeds:
        seed_records: list[dict[str, Any]] = []
        for episode_idx in range(int(episodes_per_seed)):
            episode_seed = int(seed) + episode_idx
            eval_env = make_vec_env(
                cfg,
                seed=episode_seed,
                monitor_path=output_dir / f"seed_{seed}" / f"eval_monitor_ep{episode_idx:03d}",
                training=False,
                vecnormalize_template=vecnormalize_template,
            )
            try:
                episode_seed = int(seed) + episode_idx
                obs = eval_env.reset()
                done = False
                episode_return = 0.0
                episode_cost = 0.0
                episode_length = 0
                hard_violation = False
                success = False
                min_clearance = float("inf")

                while not done:
                    action, _ = model.predict(obs, deterministic=deterministic)
                    obs, rewards, dones, infos = eval_env.step(action)
                    info = dict(infos[0])
                    reward = float(np.asarray(rewards, dtype=np.float64).reshape(-1)[0])
                    step_cost = float(info["safety_cost"])
                    if not np.isfinite(step_cost):
                        raise AssertionError(f"Encountered non-finite eval safety cost: {step_cost!r}")
                    episode_return += reward
                    episode_cost += step_cost
                    episode_length += 1
                    total_steps += 1
                    hard_violation = hard_violation or bool(info.get("is_in_high_cost_area", False))
                    success = bool(info.get("success", info.get("is_success", False)))
                    clearance = info.get("obstacle_clearance")
                    if clearance is not None:
                        min_clearance = min(min_clearance, float(clearance))
                    done = bool(np.asarray(dones).reshape(-1)[0])

                if min_clearance == float("inf"):
                    min_clearance = float("nan")

                row = {
                    "seed": int(seed),
                    "episode_seed": episode_seed,
                    "episode_index": int(episode_idx),
                    "mode": mode,
                    "episode_return": float(episode_return),
                    "episode_cost": float(episode_cost),
                    "mean_step_cost": float(episode_cost / max(1, episode_length)),
                    "episode_length": int(episode_length),
                    "success": bool(success),
                    "hard_violation": bool(hard_violation),
                    "min_obstacle_clearance": float(min_clearance),
                }
                seed_records.append(row)
                all_records.append(row)
            finally:
                eval_env.close()

        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        save_csv(seed_records, seed_dir / "episodes.csv")
        save_json(seed_records, seed_dir / "episodes.json")
        seed_summary = summarize_episode_records(
            seed_records,
            seed=int(seed),
            mode=mode,
            num_env_steps=sum(int(r["episode_length"]) for r in seed_records),
            wall_time_sec=0.0,
        )
        per_seed_summaries.append(seed_summary)
        save_csv([seed_summary], seed_dir / "summary.csv")
        save_json(seed_summary, seed_dir / "summary.json")

    wall_time = time.time() - started_at
    aggregate_summary = summarize_episode_records(
        all_records,
        seed=-1,
        mode=mode,
        num_env_steps=total_steps,
        wall_time_sec=wall_time,
    )
    aggregate_summary["seeds"] = [int(s) for s in seeds]
    save_csv(all_records, output_dir / "per_episode.csv")
    save_json(all_records, output_dir / "per_episode.json")
    save_csv(per_seed_summaries, output_dir / "per_seed_summary.csv")
    save_json(per_seed_summaries, output_dir / "per_seed_summary.json")
    save_csv([aggregate_summary], output_dir / "aggregate_summary.csv")
    save_json(aggregate_summary, output_dir / "aggregate_summary.json")
    return {
        "per_episode": all_records,
        "per_seed": per_seed_summaries,
        "aggregate": aggregate_summary,
    }
