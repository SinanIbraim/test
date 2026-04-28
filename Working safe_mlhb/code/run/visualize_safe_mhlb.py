#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import tyro

from envs.underwaterdrone import UnderwaterDroneEnv
from envs.underwater_adapter import make_env_adapter
from MPC.nominal_controller import build_fallback_controller
from src.checkpointing import inspect_checkpoint, load_checkpoint
from src.config import EvalConfig
from src.shield import ActionFilter, ActionFilterConfig


def main(model_path: str, cfg: EvalConfig) -> None:
    spec = inspect_checkpoint(model_path, device="cpu")
    nets, meta = load_checkpoint(model_path, device=torch.device("cpu"))
    env = UnderwaterDroneEnv(
        render_mode="human",
        render_style="default",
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
    gate = ActionFilter(ActionFilterConfig(horizons=tuple(meta.get("horizons", [1, 4, 8])), safety_thresholds={1: meta.get("safety_threshold_h1", 0.15), 4: meta.get("safety_threshold_h4", 0.30), 8: meta.get("safety_threshold_h8", 0.45)}, barrier_thresholds={1: meta.get("barrier_threshold_h1", 0.0), 4: meta.get("barrier_threshold_h4", 0.0), 8: meta.get("barrier_threshold_h8", 0.0)}, use_barrier=bool(meta.get("barrier_enabled", False))))
    fallback = build_fallback_controller(cfg.fallback_controller, cfg.seed, env=env, use_gpu=cfg.mpc_use_gpu)
    action_dim = int(spec["action_dim"])
    obs, info = env.reset(seed=cfg.seed)
    actor_hidden = nets.actor.initial_hidden(1, torch.device("cpu"))
    safety_hidden = nets.safety_critic.initial_hidden(1, torch.device("cpu")) if nets.safety_critic is not None else None
    barrier_hidden = nets.barrier_critic.initial_hidden(1, torch.device("cpu")) if nets.barrier_critic is not None else None
    lyapunov_hidden = nets.lyapunov_critic.initial_hidden(1, torch.device("cpu")) if nets.lyapunov_critic is not None else None
    prev_action = np.zeros(action_dim, dtype=np.float32)
    prev_reward = 0.0
    prev_done = 1.0
    for _ in range(int(cfg.timeout / 0.02)):
        with torch.inference_mode():
            actor_accepted = False
            obs_t = torch.tensor(obs[None, None, :], dtype=torch.float32)
            prev_action_t = torch.tensor(prev_action[None, None, :], dtype=torch.float32)
            prev_reward_t = torch.tensor([[[prev_reward]]], dtype=torch.float32)
            prev_done_t = torch.tensor([[[prev_done]]], dtype=torch.float32)
            action_t, _, _, actor_hidden = nets.actor.sample_sequence(obs_t, prev_action_t, prev_reward_t, prev_done_t, actor_hidden)
            actor_action = action_t[0, 0].numpy().astype(np.float32)

            fallback_action = actor_action.copy() if fallback is None else np.asarray(fallback.get_action(obs), dtype=np.float32)
            if cfg.policy_mode == "fallback_only":
                action = fallback_action
            elif cfg.policy_mode == "shielded":
                rv = {}
                bv = {}
                next_safety_hidden = safety_hidden
                next_barrier_hidden = barrier_hidden
                next_lyapunov_hidden = lyapunov_hidden
                if nets.safety_critic is not None:
                    c_vals, next_safety_hidden = nets.safety_critic.forward_sequence(obs_t, torch.tensor(actor_action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t, safety_hidden)
                    rv = {h: float(v[0, 0].item()) for h, v in c_vals.items()}
                if nets.barrier_critic is not None:
                    b_vals, next_barrier_hidden = nets.barrier_critic.forward_sequence(obs_t, torch.tensor(actor_action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t, barrier_hidden)
                    bv = {h: float(v[0, 0].item()) for h, v in b_vals.items()}
                if nets.lyapunov_critic is not None:
                    _, next_lyapunov_hidden = nets.lyapunov_critic.forward_sequence(obs_t, torch.tensor(actor_action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t, lyapunov_hidden)
                action, decision = gate.select_action(actor_action, fallback_action, rv, bv, {}, {}, bool(adapter.safety_margins(obs)["min"] >= 0.0))
                actor_accepted = decision.actor_accepted
                if actor_accepted:
                    safety_hidden = next_safety_hidden
                    barrier_hidden = next_barrier_hidden
                    lyapunov_hidden = next_lyapunov_hidden
            else:
                action = actor_action

            if nets.safety_critic is not None:
                if not (cfg.policy_mode == "shielded" and actor_accepted):
                    _, safety_hidden = nets.safety_critic.forward_sequence(obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t, safety_hidden)
            if nets.barrier_critic is not None:
                if not (cfg.policy_mode == "shielded" and actor_accepted):
                    _, barrier_hidden = nets.barrier_critic.forward_sequence(obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t, barrier_hidden)
            if nets.lyapunov_critic is not None:
                if not (cfg.policy_mode == "shielded" and actor_accepted):
                    _, lyapunov_hidden = nets.lyapunov_critic.forward_sequence(obs_t, torch.tensor(action[None, None, :], dtype=torch.float32), prev_action_t, prev_reward_t, prev_done_t, lyapunov_hidden)

        obs, reward, term, trunc, info = env.step(action)
        prev_action = np.asarray(action, dtype=np.float32)
        prev_reward = float(reward)
        prev_done = float(term or trunc or info.get("is_success", False))
        env.render()
        if term or trunc or info.get("is_success", False):
            break
    env.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: visualize_safe_mhlb.py MODEL_PATH [flags]")
    model_path = sys.argv[1]
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    main(model_path, tyro.cli(EvalConfig))
