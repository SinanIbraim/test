from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .networks import create_safe_networks


def save_checkpoint(path, networks, optimizers, metadata):
    metadata = {
        **dict(metadata),
        "obs_dim": int(networks.actor.obs_dim),
        "action_dim": int(networks.actor.action_dim),
        "action_low": (networks.actor.action_bias - networks.actor.action_scale).detach().cpu().numpy().tolist(),
        "action_high": (networks.actor.action_bias + networks.actor.action_scale).detach().cpu().numpy().tolist(),
    }
    ckpt = {
        "metadata": metadata,
        "actor": networks.actor.state_dict(),
        "reward_critic": networks.reward_critic.state_dict(),
        "reward_target": networks.reward_target.state_dict(),
        "optimizers": {k: v.state_dict() for k, v in optimizers.items() if v is not None},
        "action_scale": networks.actor.action_scale.detach().cpu().numpy(),
        "action_bias": networks.actor.action_bias.detach().cpu().numpy(),
    }
    for name in ["lyapunov_critic", "lyapunov_target", "safety_critic", "safety_target", "barrier_critic", "barrier_target"]:
        module = getattr(networks, name)
        if module is not None:
            ckpt[name] = module.state_dict()
    torch.save(ckpt, str(path))


def inspect_checkpoint(path, device: torch.device | str = "cpu") -> dict[str, Any]:
    device = torch.device(device)
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    meta = dict(ckpt.get("metadata", {}))
    actor_sd = ckpt["actor"]
    action_scale = np.asarray(ckpt["action_scale"], dtype=np.float32)
    action_bias = np.asarray(ckpt["action_bias"], dtype=np.float32)

    action_dim = int(meta.get("action_dim", action_scale.shape[0] if action_scale.ndim > 0 else actor_sd["mu.weight"].shape[0]))
    obs_dim = meta.get("obs_dim")
    if obs_dim is None:
        if "obs_encoder.0.weight" in actor_sd:
            obs_dim = int(actor_sd["obs_encoder.0.weight"].shape[1])
        elif "backbone.0.weight" in actor_sd:
            obs_dim = int(actor_sd["backbone.0.weight"].shape[1])
        elif "input_encoder.0.weight" in actor_sd:
            obs_dim = int(actor_sd["input_encoder.0.weight"].shape[1] - action_dim - 2)
        else:
            raise KeyError("Unable to infer obs_dim from checkpoint actor state_dict")

    action_low = np.asarray(meta.get("action_low", action_bias - action_scale), dtype=np.float32)
    action_high = np.asarray(meta.get("action_high", action_bias + action_scale), dtype=np.float32)
    return {
        "checkpoint": ckpt,
        "metadata": meta,
        "obs_dim": int(obs_dim),
        "action_dim": int(action_dim),
        "action_low": action_low,
        "action_high": action_high,
        "action_scale": action_scale,
        "action_bias": action_bias,
    }


def load_checkpoint(path, obs_dim=None, action_dim=None, action_low=None, action_high=None, device=None):
    device = torch.device("cpu" if device is None else device)
    spec = inspect_checkpoint(path, device=device)
    ckpt = spec["checkpoint"]
    meta = dict(ckpt.get("metadata", {}))
    obs_dim = spec["obs_dim"] if obs_dim is None else int(obs_dim)
    action_dim = spec["action_dim"] if action_dim is None else int(action_dim)
    action_low = spec["action_low"] if action_low is None else np.asarray(action_low, dtype=np.float32)
    action_high = spec["action_high"] if action_high is None else np.asarray(action_high, dtype=np.float32)
    nets = create_safe_networks(
        obs_dim,
        action_dim,
        action_low,
        action_high,
        meta.get("horizons", [1, 4, 8]),
        device=device,
        hidden_sizes=meta.get("hidden_sizes", [512, 512, 256]),
        activation=meta.get("activation", "silu"),
        lyapunov_enabled=meta.get("lyapunov_enabled", True),
        safety_enabled=meta.get("safety_enabled", True),
        barrier_enabled=meta.get("barrier_enabled", True),
        recurrent_enabled=meta.get("recurrent_enabled", True),
        rnn_type=meta.get("rnn_type", "gru"),
        rnn_hidden_size=meta.get("rnn_hidden_size", 256),
        feature_dim=meta.get("feature_dim", 256),
    )
    for name in ["actor", "reward_critic", "reward_target", "lyapunov_critic", "lyapunov_target", "safety_critic", "safety_target", "barrier_critic", "barrier_target"]:
        module = getattr(nets, name, None)
        if module is not None and name in ckpt:
            module.load_state_dict(ckpt[name])
    return nets, meta


def save_config_json(path, cfg):
    Path(path).write_text(json.dumps(cfg, indent=2, default=str))
