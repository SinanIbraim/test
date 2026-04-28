from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np


class UnderwaterSafetyCostWrapper(gym.Wrapper):
    """Thin compatibility wrapper exposing saferl-lib cost semantics.

    It preserves the underlying reward, dynamics, action bounds, and timeout logic.
    The wrapper only validates the interface and mirrors existing environment info into
    the keys expected by upstream saferl-lib:

    - ``cost_dim = 1``
    - ``info["cost"] = [info["safety_cost"]]``
    - ``info["success"] = info["is_success"]``
    - ``info["state_safe"] = info["safety_cost"] <= 0``
    """

    cost_dim = 1

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = env.observation_space
        self.action_space = env.action_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self._assert_observation(obs, context="reset")
        normalized_info = self._normalize_info(info)
        return obs, normalized_info

    def step(self, action: np.ndarray):
        action_arr = np.asarray(action, dtype=np.float32)
        self._assert_action(action_arr)
        obs, reward, terminated, truncated, info = self.env.step(action_arr)
        self._assert_observation(obs, context="step")
        if not np.isfinite(reward):
            raise AssertionError(f"Reward must be finite, got {reward!r}")
        normalized_info = self._normalize_info(info)
        return obs, float(reward), bool(terminated), bool(truncated), normalized_info

    def _assert_observation(self, obs: np.ndarray, *, context: str) -> None:
        obs_arr = np.asarray(obs)
        if obs_arr.shape != self.observation_space.shape:
            raise AssertionError(
                f"{context}: observation shape mismatch, expected {self.observation_space.shape}, got {obs_arr.shape}"
            )
        expected_dtype = np.dtype(self.observation_space.dtype)
        if obs_arr.dtype != expected_dtype:
            raise AssertionError(
                f"{context}: observation dtype mismatch, expected {expected_dtype}, got {obs_arr.dtype}"
            )
        if not np.all(np.isfinite(obs_arr)):
            raise AssertionError(f"{context}: observation contains non-finite values: {obs_arr!r}")

    def _assert_action(self, action: np.ndarray) -> None:
        if action.shape != self.action_space.shape:
            raise AssertionError(
                f"Action shape mismatch, expected {self.action_space.shape}, got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise AssertionError(f"Action contains non-finite values: {action!r}")
        low = np.asarray(self.action_space.low, dtype=np.float32)
        high = np.asarray(self.action_space.high, dtype=np.float32)
        tol = 1e-6
        if np.any(action < low - tol) or np.any(action > high + tol):
            raise AssertionError(
                f"Action out of bounds. low={low.tolist()} high={high.tolist()} action={action.tolist()}"
            )

    def _normalize_info(self, info: dict[str, Any] | None) -> dict[str, Any]:
        normalized = dict(info or {})
        if "safety_cost" not in normalized:
            raise KeyError("Wrapped env info must include 'safety_cost'")
        safety_cost = float(normalized["safety_cost"])
        if not np.isfinite(safety_cost):
            raise AssertionError(f"info['safety_cost'] must be finite, got {normalized['safety_cost']!r}")

        if "is_in_high_cost_area" not in normalized:
            raise KeyError("Wrapped env info must include 'is_in_high_cost_area'")
        hard_violation = normalized["is_in_high_cost_area"]
        if isinstance(hard_violation, np.bool_):
            hard_violation = bool(hard_violation)
        if not isinstance(hard_violation, bool):
            raise AssertionError(
                f"info['is_in_high_cost_area'] must be boolean, got {type(normalized['is_in_high_cost_area']).__name__}"
            )

        success = bool(normalized.get("is_success", False))
        normalized["is_in_high_cost_area"] = hard_violation
        normalized["safety_cost"] = safety_cost
        normalized["cost"] = [safety_cost]
        normalized["success"] = success
        normalized["state_safe"] = bool(safety_cost <= 0.0)
        normalized["hard_violation"] = hard_violation
        return normalized


def extract_episode_metrics(info: dict[str, Any]) -> dict[str, float | bool | None]:
    """Convenience helper for evaluation summaries."""

    clearance = info.get("obstacle_clearance")
    return {
        "success": bool(info.get("success", info.get("is_success", False))),
        "hard_violation": bool(info.get("is_in_high_cost_area", False)),
        "safety_cost": float(info["safety_cost"]),
        "obstacle_clearance": None if clearance is None else float(clearance),
        "goal_distance": float(info["goal_distance"]) if "goal_distance" in info else None,
    }
