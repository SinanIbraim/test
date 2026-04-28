from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


def _activation_module(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation {name}")


def _mlp(sizes: Sequence[int], activation: str = "silu") -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(_activation_module(activation))
    return nn.Sequential(*layers)


def _build_rnn(rnn_type: str, input_size: int, hidden_size: int) -> nn.Module:
    if rnn_type == "gru":
        return nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
    if rnn_type == "lstm":
        return nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
    raise ValueError(f"Unsupported rnn_type={rnn_type!r}")


class RecurrentGaussianActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        hidden_sizes: Sequence[int] = (512, 512, 256),
        activation: str = "silu",
        rnn_type: str = "gru",
        rnn_hidden_size: int = 256,
        feature_dim: int = 256,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_sizes = tuple(hidden_sizes)
        self.activation_name = activation
        self.rnn_type = rnn_type
        self.rnn_hidden_size = int(rnn_hidden_size)
        self.feature_dim = int(feature_dim)

        step_input_dim = self.obs_dim + self.action_dim + 2
        self.input_encoder = _mlp([step_input_dim, feature_dim, feature_dim], activation=activation)
        self.obs_encoder = _mlp([self.obs_dim, feature_dim], activation=activation)
        self.rnn = _build_rnn(rnn_type, feature_dim, rnn_hidden_size)
        self.policy_head = _mlp([rnn_hidden_size + feature_dim, *hidden_sizes], activation=activation)
        self.mu = nn.Linear(hidden_sizes[-1], action_dim)
        self.log_std = nn.Linear(hidden_sizes[-1], action_dim)
        self.register_buffer("action_scale", torch.tensor((action_high - action_low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor((action_high + action_low) / 2.0, dtype=torch.float32))

    def initial_hidden(self, batch_size: int, device: torch.device):
        shape = (1, batch_size, self.rnn_hidden_size)
        if self.rnn_type == "lstm":
            return (torch.zeros(shape, device=device), torch.zeros(shape, device=device))
        return torch.zeros(shape, device=device)

    def encode_sequence(self, obs, prev_actions, prev_rewards, prev_dones, hidden=None):
        step_input = torch.cat([obs, prev_actions, prev_rewards, prev_dones], dim=-1)
        encoded = self.input_encoder(step_input)
        return self.rnn(encoded, hidden)

    def forward_sequence(self, obs, prev_actions, prev_rewards, prev_dones, hidden=None):
        context, hidden_out = self.encode_sequence(obs, prev_actions, prev_rewards, prev_dones, hidden)
        obs_embed = self.obs_encoder(obs)
        trunk = self.policy_head(torch.cat([context, obs_embed], dim=-1))
        mu = self.mu(trunk)
        log_std = torch.clamp(self.log_std(trunk), -5.0, 2.0)
        return mu, log_std, hidden_out

    def sample_sequence(self, obs, prev_actions, prev_rewards, prev_dones, hidden=None):
        mu, log_std, hidden_out = self.forward_sequence(obs, prev_actions, prev_rewards, prev_dones, hidden)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        a_tanh = torch.tanh(z)
        action = a_tanh * self.action_scale + self.action_bias
        log_prob = dist.log_prob(z) - torch.log(1 - a_tanh.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        mu_action = torch.tanh(mu) * self.action_scale + self.action_bias
        return action, log_prob, mu_action, hidden_out

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if obs.ndim != 2:
            raise ValueError(f"Expected obs shape (B, obs_dim), got {tuple(obs.shape)}")
        batch = obs.shape[0]
        prev_actions = torch.zeros(batch, 1, self.action_dim, device=obs.device)
        prev_rewards = torch.zeros(batch, 1, 1, device=obs.device)
        prev_dones = torch.ones(batch, 1, 1, device=obs.device)
        action, log_prob, mu_action, _ = self.sample_sequence(obs[:, None, :], prev_actions, prev_rewards, prev_dones)
        return action[:, 0], log_prob[:, 0], mu_action[:, 0]


class RecurrentTwinRewardCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (512, 512, 256),
        activation: str = "silu",
        rnn_type: str = "gru",
        rnn_hidden_size: int = 256,
        feature_dim: int = 256,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.rnn_type = rnn_type
        self.rnn_hidden_size = int(rnn_hidden_size)
        step_input_dim = self.obs_dim + self.action_dim + 2
        self.input_encoder = _mlp([step_input_dim, feature_dim, feature_dim], activation=activation)
        self.obs_action_encoder = _mlp([self.obs_dim + self.action_dim, feature_dim], activation=activation)
        self.rnn = _build_rnn(rnn_type, feature_dim, rnn_hidden_size)
        self.q1 = _mlp([rnn_hidden_size + feature_dim, *hidden_sizes, 1], activation=activation)
        self.q2 = _mlp([rnn_hidden_size + feature_dim, *hidden_sizes, 1], activation=activation)

    def initial_hidden(self, batch_size: int, device: torch.device):
        shape = (1, batch_size, self.rnn_hidden_size)
        if self.rnn_type == "lstm":
            return (torch.zeros(shape, device=device), torch.zeros(shape, device=device))
        return torch.zeros(shape, device=device)

    def forward_sequence(self, obs, actions, prev_actions, prev_rewards, prev_dones, hidden=None):
        step_input = torch.cat([obs, prev_actions, prev_rewards, prev_dones], dim=-1)
        context, hidden_out = self.rnn(self.input_encoder(step_input), hidden)
        obs_act = self.obs_action_encoder(torch.cat([obs, actions], dim=-1))
        feats = torch.cat([context, obs_act], dim=-1)
        return self.q1(feats), self.q2(feats), hidden_out

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if obs.ndim != 2:
            raise ValueError(f"Expected obs shape (B, obs_dim), got {tuple(obs.shape)}")
        batch = obs.shape[0]
        prev_actions = torch.zeros(batch, 1, self.action_dim, device=obs.device)
        prev_rewards = torch.zeros(batch, 1, 1, device=obs.device)
        prev_dones = torch.ones(batch, 1, 1, device=obs.device)
        q1, q2, _ = self.forward_sequence(obs[:, None, :], action[:, None, :], prev_actions, prev_rewards, prev_dones)
        return q1[:, 0], q2[:, 0]

    def min_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self(obs, action)
        return torch.min(q1, q2)


class RecurrentMultiHorizonCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizons: Iterable[int],
        hidden_sizes: Sequence[int] = (512, 512, 256),
        activation: str = "silu",
        rnn_type: str = "gru",
        rnn_hidden_size: int = 256,
        feature_dim: int = 256,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.horizons = tuple(int(h) for h in horizons)
        self.rnn_type = rnn_type
        self.rnn_hidden_size = int(rnn_hidden_size)
        step_input_dim = self.obs_dim + self.action_dim + 2
        self.input_encoder = _mlp([step_input_dim, feature_dim, feature_dim], activation=activation)
        self.obs_action_encoder = _mlp([self.obs_dim + self.action_dim, feature_dim], activation=activation)
        self.rnn = _build_rnn(rnn_type, feature_dim, rnn_hidden_size)
        self.trunk = _mlp([rnn_hidden_size + feature_dim, *hidden_sizes], activation=activation)
        self.heads = nn.ModuleDict({str(h): nn.Linear(hidden_sizes[-1], 1) for h in self.horizons})

    def initial_hidden(self, batch_size: int, device: torch.device):
        shape = (1, batch_size, self.rnn_hidden_size)
        if self.rnn_type == "lstm":
            return (torch.zeros(shape, device=device), torch.zeros(shape, device=device))
        return torch.zeros(shape, device=device)

    def forward_sequence(self, obs, actions, prev_actions, prev_rewards, prev_dones, hidden=None):
        step_input = torch.cat([obs, prev_actions, prev_rewards, prev_dones], dim=-1)
        context, hidden_out = self.rnn(self.input_encoder(step_input), hidden)
        obs_act = self.obs_action_encoder(torch.cat([obs, actions], dim=-1))
        trunk = self.trunk(torch.cat([context, obs_act], dim=-1))
        return {int(k): self.heads[k](trunk) for k in self.heads}, hidden_out

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Dict[int, torch.Tensor]:
        if obs.ndim != 2:
            raise ValueError(f"Expected obs shape (B, obs_dim), got {tuple(obs.shape)}")
        batch = obs.shape[0]
        prev_actions = torch.zeros(batch, 1, self.action_dim, device=obs.device)
        prev_rewards = torch.zeros(batch, 1, 1, device=obs.device)
        prev_dones = torch.ones(batch, 1, 1, device=obs.device)
        out, _ = self.forward_sequence(obs[:, None, :], action[:, None, :], prev_actions, prev_rewards, prev_dones)
        return {h: v[:, 0] for h, v in out.items()}


@dataclass
class SafeNetworks:
    actor: RecurrentGaussianActor
    reward_critic: RecurrentTwinRewardCritic
    reward_target: RecurrentTwinRewardCritic
    lyapunov_critic: RecurrentMultiHorizonCritic | None
    lyapunov_target: RecurrentMultiHorizonCritic | None
    safety_critic: RecurrentMultiHorizonCritic | None
    safety_target: RecurrentMultiHorizonCritic | None
    barrier_critic: RecurrentMultiHorizonCritic | None
    barrier_target: RecurrentMultiHorizonCritic | None


def create_safe_networks(
    obs_dim: int,
    action_dim: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    horizons: Sequence[int],
    device: torch.device,
    hidden_sizes: Sequence[int] = (512, 512, 256),
    activation: str = "silu",
    lyapunov_enabled: bool = True,
    safety_enabled: bool = True,
    barrier_enabled: bool = True,
    recurrent_enabled: bool = True,
    rnn_type: str = "gru",
    rnn_hidden_size: int = 256,
    feature_dim: int = 256,
) -> SafeNetworks:
    if not recurrent_enabled:
        raise ValueError("This migration path expects recurrent_enabled=True")

    actor = RecurrentGaussianActor(obs_dim, action_dim, action_low, action_high, hidden_sizes, activation, rnn_type, rnn_hidden_size, feature_dim).to(device)
    reward_critic = RecurrentTwinRewardCritic(obs_dim, action_dim, hidden_sizes, activation, rnn_type, rnn_hidden_size, feature_dim).to(device)
    reward_target = RecurrentTwinRewardCritic(obs_dim, action_dim, hidden_sizes, activation, rnn_type, rnn_hidden_size, feature_dim).to(device)
    reward_target.load_state_dict(reward_critic.state_dict())

    def maybe_make(enabled: bool):
        if not enabled:
            return None, None
        critic = RecurrentMultiHorizonCritic(obs_dim, action_dim, horizons, hidden_sizes, activation, rnn_type, rnn_hidden_size, feature_dim).to(device)
        target = RecurrentMultiHorizonCritic(obs_dim, action_dim, horizons, hidden_sizes, activation, rnn_type, rnn_hidden_size, feature_dim).to(device)
        target.load_state_dict(critic.state_dict())
        return critic, target

    lyapunov_critic, lyapunov_target = maybe_make(lyapunov_enabled)
    safety_critic, safety_target = maybe_make(safety_enabled)
    barrier_critic, barrier_target = maybe_make(barrier_enabled)
    return SafeNetworks(actor, reward_critic, reward_target, lyapunov_critic, lyapunov_target, safety_critic, safety_target, barrier_critic, barrier_target)


def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    for p, tp in zip(source.parameters(), target.parameters()):
        tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)
