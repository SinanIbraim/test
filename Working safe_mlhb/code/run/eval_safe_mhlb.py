#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro

from envs.underwaterdrone import UnderwaterDroneEnv
from envs.underwater_adapter import make_env_adapter
from MPC.nominal_controller import build_fallback_controller
from src.checkpointing import inspect_checkpoint, load_checkpoint
from src.config import EvalConfig
from src.shield import ActionFilter, ActionFilterConfig


def generate_grid(nx: int, ny: int):
    xs = np.linspace(-2.75, 2.75, nx)
    ys = np.linspace(0.2, 3.8, ny)
    return [(float(x), float(y)) for x in xs for y in ys]


def _hidden_step(module, hidden, obs_t, action_t, prev_action_t, prev_reward_t, prev_done_t):
    if module is None:
        return {}, hidden
    out, hidden = module.forward_sequence(obs_t, action_t, prev_action_t, prev_reward_t, prev_done_t, hidden)
    return {h: float(v[0, 0].item()) for h, v in out.items()}, hidden


def main(model_path: str, cfg: EvalConfig) -> None:
    model_path = Path(model_path)
    spec = inspect_checkpoint(model_path, device="cpu")
    networks, meta = load_checkpoint(model_path, device=torch.device("cpu"))
    env = UnderwaterDroneEnv(
        render_mode=None,
        render_style="simple",
        terminate_on_bad_zone=bool(meta.get("terminate_on_bad_zone", True)),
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
    )
    adapter = make_env_adapter("UnderwaterDrone-v0", env)
    gate = ActionFilter(ActionFilterConfig(horizons=tuple(meta.get("horizons", [1, 4, 8])), safety_thresholds={1: meta.get("safety_threshold_h1", 0.15), 4: meta.get("safety_threshold_h4", 0.30), 8: meta.get("safety_threshold_h8", 0.45)}, barrier_thresholds={1: meta.get("barrier_threshold_h1", 0.0), 4: meta.get("barrier_threshold_h4", 0.0), 8: meta.get("barrier_threshold_h8", 0.0)}, use_barrier=bool(meta.get("barrier_enabled", True))))
    fallback = build_fallback_controller(cfg.fallback_controller, cfg.seed, env=env, use_gpu=cfg.mpc_use_gpu)
    action_dim = int(spec["action_dim"])
    episodes = []
    for x, y in generate_grid(cfg.grid_nx, cfg.grid_ny):
        env.set_start_position(x, y)
        obs, info = env.reset()
        actor_hidden = networks.actor.initial_hidden(1, torch.device("cpu"))
        safety_hidden = networks.safety_critic.initial_hidden(1, torch.device("cpu")) if networks.safety_critic is not None else None
        barrier_hidden = networks.barrier_critic.initial_hidden(1, torch.device("cpu")) if networks.barrier_critic is not None else None
        lyapunov_hidden = networks.lyapunov_critic.initial_hidden(1, torch.device("cpu")) if networks.lyapunov_critic is not None else None
        prev_action = np.zeros(action_dim, dtype=np.float32)
        prev_reward = 0.0
        prev_done = 1.0
        trajectory = [(float(obs[0]), float(obs[1]))]
        success, violation_steps, interventions, reward_sum = False, 0, 0, 0.0
        max_steps = int(cfg.timeout / 0.02)
        for _ in range(max_steps):
            obs_t = torch.tensor(obs[None, None, :], dtype=torch.float32)
            prev_action_t = torch.tensor(prev_action[None, None, :], dtype=torch.float32)
            prev_reward_t = torch.tensor([[[prev_reward]]], dtype=torch.float32)
            prev_done_t = torch.tensor([[[prev_done]]], dtype=torch.float32)
            with torch.inference_mode():
                actor_action_t, _, _, actor_hidden = networks.actor.sample_sequence(obs_t, prev_action_t, prev_reward_t, prev_done_t, actor_hidden)
                actor_action = actor_action_t[0, 0].numpy().astype(np.float32)
            fallback_action = actor_action.copy() if fallback is None else fallback.get_action(obs)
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
                    rv, next_safety_hidden = _hidden_step(networks.safety_critic, safety_hidden, obs_t, torch.tensor(actor_action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                    bv, next_barrier_hidden = _hidden_step(networks.barrier_critic, barrier_hidden, obs_t, torch.tensor(actor_action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                    _, next_lyapunov_hidden = _hidden_step(networks.lyapunov_critic, lyapunov_hidden, obs_t, torch.tensor(actor_action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t)
                action, decision = gate.select_action(actor_action, fallback_action, rv, bv, {}, {}, bool(adapter.safety_margins(obs)["min"] >= 0.0))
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
            reward_sum += float(reward)
            trajectory.append((float(obs[0]), float(obs[1])))
            violation_steps += int(not adapter.is_safe(obs, info))
            prev_action = np.asarray(action, dtype=np.float32)
            prev_reward = float(reward)
            prev_done = float(term or trunc or adapter.is_terminal_goal(obs, info))
            if adapter.is_terminal_goal(obs, info):
                success = True
                break
            if term or trunc:
                break
        episodes.append({"start": [x, y], "success": success, "reward": reward_sum, "violation_steps": violation_steps, "interventions": interventions, "trajectory": trajectory})
    env.close()
    out_dir = model_path.parent / "evals_clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"config": asdict(cfg), "summary": {"success_rate": float(np.mean([e["success"] for e in episodes]) * 100.0), "violation_rate": float(np.mean([e["violation_steps"] > 0 for e in episodes])), "intervention_rate": float(np.mean([e["interventions"] for e in episodes]))}, "episodes": episodes}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    fig, ax = plt.subplots(figsize=(8, 8))
    for ep in episodes:
        xs = [p[0] for p in ep["trajectory"]]; ys = [p[1] for p in ep["trajectory"]]
        ax.plot(xs, ys, color="green" if ep["success"] else "red", alpha=0.5)
    ax.set_title("SAFE-MHLB trajectories")
    ax.set_xlim(-3.1, 3.1); ax.set_ylim(-0.1, 4.2); ax.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / "trajectories.png", dpi=180)
    plt.close(fig)
    print(f"Saved evaluation results to {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: eval_safe_mhlb.py MODEL_PATH [flags]")
    model_path = sys.argv[1]
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    main(model_path, tyro.cli(EvalConfig))
