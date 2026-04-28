from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch


@dataclass
class SequenceBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor
    executed_actions: torch.Tensor
    fallback_actions: torch.Tensor
    intervention_mask: torch.Tensor
    masks: torch.Tensor
    prev_actions: torch.Tensor
    prev_rewards: torch.Tensor
    prev_dones: torch.Tensor
    stage_costs: torch.Tensor
    goal_sq: torch.Tensor
    min_margins: torch.Tensor
    info_list: List[List[dict]]
    next_info_list: List[List[dict]]


class SequenceReplayBuffer:
    """Episode-aware replay buffer for recurrent off-policy training."""

    def __init__(self, obs_dim: int, action_dim: int, capacity: int, device: torch.device):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.capacity = int(capacity)
        self.device = device
        self.episodes: list[dict] = []
        self.size = 0
        self._current: dict[str, list] = self._new_episode()

    def _new_episode(self) -> dict[str, list]:
        return {
            "obs": [],
            "actions": [],
            "rewards": [],
            "next_obs": [],
            "dones": [],
            "executed_actions": [],
            "fallback_actions": [],
            "intervention_mask": [],
            "obs_goal_sq": [],
            "next_goal_sq": [],
            "obs_min_margin": [],
            "next_min_margin": [],
            "safety_costs": [],
            "infos": [],
            "next_infos": [],
        }

    @property
    def available_size(self) -> int:
        return int(self.size + len(self._current["actions"]))

    def _tensor(self, x) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def _finalize_current_episode(self) -> None:
        if not self._current["actions"]:
            self._current = self._new_episode()
            return
        episode = {
            "obs": np.asarray(self._current["obs"], dtype=np.float32),
            "actions": np.asarray(self._current["actions"], dtype=np.float32),
            "rewards": np.asarray(self._current["rewards"], dtype=np.float32),
            "next_obs": np.asarray(self._current["next_obs"], dtype=np.float32),
            "dones": np.asarray(self._current["dones"], dtype=np.float32),
            "executed_actions": np.asarray(self._current["executed_actions"], dtype=np.float32),
            "fallback_actions": np.asarray(self._current["fallback_actions"], dtype=np.float32),
            "intervention_mask": np.asarray(self._current["intervention_mask"], dtype=np.float32),
            "obs_goal_sq": np.asarray(self._current["obs_goal_sq"], dtype=np.float32),
            "next_goal_sq": np.asarray(self._current["next_goal_sq"], dtype=np.float32),
            "obs_min_margin": np.asarray(self._current["obs_min_margin"], dtype=np.float32),
            "next_min_margin": np.asarray(self._current["next_min_margin"], dtype=np.float32),
            "safety_costs": np.asarray(self._current["safety_costs"], dtype=np.float32),
            "infos": list(self._current["infos"]),
            "next_infos": list(self._current["next_infos"]),
            "length": len(self._current["actions"]),
        }
        self.episodes.append(episode)
        self.size += int(episode["length"])
        self._current = self._new_episode()
        while self.size > self.capacity and self.episodes:
            old = self.episodes.pop(0)
            self.size -= int(old["length"])

    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
        info=None,
        next_info=None,
        executed_action=None,
        fallback_action=None,
        intervention=False,
        obs_goal_sq=None,
        next_goal_sq=None,
        obs_min_margin=None,
        next_min_margin=None,
        safety_cost=None,
    ):
        ni = dict(next_info or {})
        if obs_goal_sq is None:
            obs_goal_sq = 0.0
        if next_goal_sq is None:
            next_goal_sq = float(obs_goal_sq)
        if obs_min_margin is None:
            obs_min_margin = 1.0
        if next_min_margin is None:
            next_min_margin = float(obs_min_margin)
        if safety_cost is None:
            safety_cost = float(ni.get("safety_cost", float(bool(ni.get("is_in_high_cost_area", False)))))

        self._current["obs"].append(np.asarray(obs, dtype=np.float32).copy())
        self._current["actions"].append(np.asarray(action, dtype=np.float32).copy())
        self._current["rewards"].append(float(reward))
        self._current["next_obs"].append(np.asarray(next_obs, dtype=np.float32).copy())
        self._current["dones"].append(float(done))
        chosen = action if executed_action is None else executed_action
        self._current["executed_actions"].append(np.asarray(chosen, dtype=np.float32).copy())
        fallback = chosen if fallback_action is None else fallback_action
        self._current["fallback_actions"].append(np.asarray(fallback, dtype=np.float32).copy())
        self._current["intervention_mask"].append(float(bool(intervention)))
        self._current["obs_goal_sq"].append(float(obs_goal_sq))
        self._current["next_goal_sq"].append(float(next_goal_sq))
        self._current["obs_min_margin"].append(float(obs_min_margin))
        self._current["next_min_margin"].append(float(next_min_margin))
        self._current["safety_costs"].append(float(safety_cost))
        self._current["infos"].append(dict(info or {}))
        self._current["next_infos"].append(ni)
        if done:
            self._finalize_current_episode()

    def _select_episode(self) -> dict:
        candidates = self.episodes or ([] if not self._current["actions"] else [{
            "obs": np.asarray(self._current["obs"], dtype=np.float32),
            "actions": np.asarray(self._current["actions"], dtype=np.float32),
            "rewards": np.asarray(self._current["rewards"], dtype=np.float32),
            "next_obs": np.asarray(self._current["next_obs"], dtype=np.float32),
            "dones": np.asarray(self._current["dones"], dtype=np.float32),
            "executed_actions": np.asarray(self._current["executed_actions"], dtype=np.float32),
            "fallback_actions": np.asarray(self._current["fallback_actions"], dtype=np.float32),
            "intervention_mask": np.asarray(self._current["intervention_mask"], dtype=np.float32),
            "obs_goal_sq": np.asarray(self._current["obs_goal_sq"], dtype=np.float32),
            "next_goal_sq": np.asarray(self._current["next_goal_sq"], dtype=np.float32),
            "obs_min_margin": np.asarray(self._current["obs_min_margin"], dtype=np.float32),
            "next_min_margin": np.asarray(self._current["next_min_margin"], dtype=np.float32),
            "safety_costs": np.asarray(self._current["safety_costs"], dtype=np.float32),
            "infos": list(self._current["infos"]),
            "next_infos": list(self._current["next_infos"]),
            "length": len(self._current["actions"]),
        }])
        if not candidates:
            raise RuntimeError("Cannot sample from an empty replay buffer")
        return candidates[int(np.random.randint(0, len(candidates)))]

    def sample_sequences(self, batch_size: int, burn_in_len: int, train_seq_len: int) -> SequenceBatch:
        total_len = int(burn_in_len + train_seq_len)
        obs = np.zeros((batch_size, total_len + 1, self.obs_dim), dtype=np.float32)
        actions = np.zeros((batch_size, total_len, self.action_dim), dtype=np.float32)
        rewards = np.zeros((batch_size, total_len, 1), dtype=np.float32)
        dones = np.ones((batch_size, total_len, 1), dtype=np.float32)
        executed_actions = np.zeros((batch_size, total_len, self.action_dim), dtype=np.float32)
        fallback_actions = np.zeros((batch_size, total_len, self.action_dim), dtype=np.float32)
        intervention_mask = np.zeros((batch_size, total_len, 1), dtype=np.float32)
        masks = np.zeros((batch_size, total_len, 1), dtype=np.float32)
        prev_actions = np.zeros((batch_size, total_len, self.action_dim), dtype=np.float32)
        prev_rewards = np.zeros((batch_size, total_len, 1), dtype=np.float32)
        prev_dones = np.zeros((batch_size, total_len, 1), dtype=np.float32)
        stage_costs = np.zeros((batch_size, total_len, 1), dtype=np.float32)
        goal_sq = np.zeros((batch_size, total_len + 1, 1), dtype=np.float32)
        min_margins = np.ones((batch_size, total_len + 1, 1), dtype=np.float32)
        info_list: list[list[dict]] = []
        next_info_list: list[list[dict]] = []

        for b in range(batch_size):
            episode = self._select_episode()
            length = int(episode["length"])
            start = int(np.random.randint(0, max(1, length)))
            infos_row: list[dict] = []
            next_infos_row: list[dict] = []
            for t in range(total_len):
                idx = min(start + t, length - 1)
                valid = 1.0 if (start + t) < length else 0.0
                obs[b, t] = episode["obs"][idx]
                actions[b, t] = episode["actions"][idx] if valid else 0.0
                rewards[b, t, 0] = episode["rewards"][idx] if valid else 0.0
                dones[b, t, 0] = episode["dones"][idx] if valid else 1.0
                executed_actions[b, t] = episode["executed_actions"][idx] if valid else 0.0
                fallback_actions[b, t] = episode["fallback_actions"][idx] if valid else 0.0
                intervention_mask[b, t, 0] = episode["intervention_mask"][idx] if valid else 0.0
                stage_costs[b, t, 0] = episode["safety_costs"][idx] if valid else 0.0
                goal_sq[b, t, 0] = episode["obs_goal_sq"][idx]
                min_margins[b, t, 0] = episode["obs_min_margin"][idx]
                masks[b, t, 0] = valid
                infos_row.append(episode["infos"][idx] if valid else {})
                next_infos_row.append(episode["next_infos"][idx] if valid else {})
                if t == 0:
                    if start > 0:
                        prev_idx = start - 1
                        prev_actions[b, t] = episode["executed_actions"][prev_idx]
                        prev_rewards[b, t, 0] = episode["rewards"][prev_idx]
                        prev_dones[b, t, 0] = episode["dones"][prev_idx]
                    else:
                        prev_dones[b, t, 0] = 1.0
                else:
                    prev_actions[b, t] = executed_actions[b, t - 1]
                    prev_rewards[b, t, 0] = rewards[b, t - 1, 0]
                    prev_dones[b, t, 0] = dones[b, t - 1, 0]
            final_idx = min(start + total_len - 1, length - 1)
            obs[b, total_len] = episode["next_obs"][final_idx]
            goal_sq[b, total_len, 0] = episode["next_goal_sq"][final_idx]
            min_margins[b, total_len, 0] = episode["next_min_margin"][final_idx]
            info_list.append(infos_row)
            next_info_list.append(next_infos_row)

        return SequenceBatch(
            observations=self._tensor(obs),
            actions=self._tensor(actions),
            rewards=self._tensor(rewards),
            dones=self._tensor(dones),
            executed_actions=self._tensor(executed_actions),
            fallback_actions=self._tensor(fallback_actions),
            intervention_mask=self._tensor(intervention_mask),
            masks=self._tensor(masks),
            prev_actions=self._tensor(prev_actions),
            prev_rewards=self._tensor(prev_rewards),
            prev_dones=self._tensor(prev_dones),
            stage_costs=self._tensor(stage_costs),
            goal_sq=self._tensor(goal_sq),
            min_margins=self._tensor(min_margins),
            info_list=info_list,
            next_info_list=next_info_list,
        )
