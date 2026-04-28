from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import numpy as np

from envs.underwaterdrone import (
    DRAG_COEFF,
    DRONE_INERTIA,
    DRONE_MASS,
    GRAVITY,
    HOLE_WIDTH,
    MAX_F_LAT,
    MAX_F_LONG,
    MAX_X,
    OFFSET_LAT,
    TIME_STEP_SIZE,
    TOP_Y,
)


def _wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass
class _ObstacleSpec:
    enable_ellipse: bool = True
    center_x: float = -3.0
    center_y: float = 2.0
    a: float = 4.0
    b: float = 1.0
    enable_circle: bool = True
    circle_center_x: float = 1.0
    circle_center_y: float = 2.0
    circle_radius: float = 0.75


class UnderwaterDroneNominalController:
    """Simple goal-seeking fallback controller.

    This controller is intentionally lightweight: it mainly stabilizes the drone
    and points it toward the hole. Safety is handled by the MPC fallback or the
    learned barrier/shield logic.
    """

    def __init__(self, seed: int = 1, use_gpu: bool = False):
        self.rng = np.random.default_rng(seed)
        self.use_gpu = bool(use_gpu)

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        x, y, cos_t, sin_t, vx, vy, omega = np.asarray(obs, dtype=np.float32)
        theta = float(np.arctan2(sin_t, cos_t))
        target_vec = np.array([-x, TOP_Y - y], dtype=np.float32)
        desired_heading = float(np.arctan2(target_vec[1], target_vec[0] + 1e-6))
        heading_error = float(_wrap_angle(desired_heading - theta))

        forward = 0.85 * np.tanh(1.2 * (TOP_Y - y)) - 0.20 * vy
        lateral = 0.40 * heading_error - 0.12 * omega - 0.10 * vx - 0.08 * x
        action = np.array(
            [
                np.clip(forward, -MAX_F_LONG, MAX_F_LONG),
                np.clip(lateral, -MAX_F_LAT, MAX_F_LAT),
            ],
            dtype=np.float32,
        )
        return action


class UnderwaterDroneSimpleMPCController(UnderwaterDroneNominalController):
    """Safety-oriented random-shooting MPC fallback.

    The controller uses a short random-shooting horizon and penalizes obstacle
    penetration, low clearances, border proximity, and control effort while still
    keeping a weak incentive toward the goal.
    """

    def __init__(
        self,
        seed: int = 1,
        env: Any | None = None,
        use_gpu: bool = False,
        horizon: int = 12,
        n_samples: int = 1000,
        dt: float = TIME_STEP_SIZE,
        plan_step_multiplier: int = 6,
    ):
        super().__init__(seed=seed, use_gpu=use_gpu)
        self.env = env
        self.horizon = int(os.environ.get("MPC_HORIZON", horizon))
        self.n_samples = int(os.environ.get("MPC_N_SAMPLES", n_samples))
        self.dt = float(dt)
        self.plan_step_multiplier = max(1, int(os.environ.get("MPC_PLAN_STEP_MULTIPLIER", plan_step_multiplier)))
        self.obstacle = self._extract_obstacle_params(env)
        self.goal = np.array([0.0, TOP_Y], dtype=np.float32)
        self.target_theta = float(np.pi / 2.0)
        self.safe_margin = float(os.environ.get("MPC_SAFE_MARGIN", 0.18))
        self.high_cost_penalty = float(os.environ.get("MPC_HIGH_COST_PENALTY", 100000.0))
        self.border_hit_penalty = float(os.environ.get("MPC_BORDER_HIT_PENALTY", 400.0))
        self.border_soft_penalty = float(os.environ.get("MPC_BORDER_SOFT_PENALTY", 80.0))
        self.control_weight = float(os.environ.get("MPC_CONTROL_WEIGHT", 0.04))
        self.goal_weight = float(os.environ.get("MPC_GOAL_WEIGHT", 1.0))
        self.vel_weight = float(os.environ.get("MPC_VEL_WEIGHT", 0.9))
        self.angle_weight = float(os.environ.get("MPC_ANGLE_WEIGHT", 0.5))
        self.omega_weight = float(os.environ.get("MPC_OMEGA_WEIGHT", 0.1))

    def _extract_obstacle_params(self, env: Any | None) -> _ObstacleSpec:
        if env is None:
            return _ObstacleSpec()
        base = getattr(env, "unwrapped", env)
        if hasattr(base, "get_obstacle_params"):
            params = base.get_obstacle_params()
            return _ObstacleSpec(**{k: params.get(k, getattr(_ObstacleSpec(), k)) for k in _ObstacleSpec().__dict__.keys()})
        return _ObstacleSpec()

    def sample_actions(self, obs: np.ndarray) -> np.ndarray:
        nominal = super().get_action(obs)
        plans = self.rng.uniform(
            low=np.array([-MAX_F_LONG, -MAX_F_LAT], dtype=np.float32),
            high=np.array([MAX_F_LONG, MAX_F_LAT], dtype=np.float32),
            size=(self.n_samples, self.horizon, 2),
        ).astype(np.float32)
        plans[0] = np.tile(nominal.reshape(1, 2), (self.horizon, 1))
        if self.n_samples > 1:
            local_count = max(1, self.n_samples // 8)
            local_noise = self.rng.normal(
                loc=0.0,
                scale=np.array([0.35, 0.18], dtype=np.float32),
                size=(local_count, self.horizon, 2),
            ).astype(np.float32)
            local_noise *= np.linspace(1.0, 0.35, self.horizon, dtype=np.float32).reshape(1, self.horizon, 1)
            local_plans = np.tile(nominal.reshape(1, 1, 2), (local_count, self.horizon, 1)) + local_noise
            plans[1 : 1 + local_count] = local_plans
        plans[..., 0] = np.clip(plans[..., 0], -MAX_F_LONG, MAX_F_LONG)
        plans[..., 1] = np.clip(plans[..., 1], -MAX_F_LAT, MAX_F_LAT)
        return plans.astype(np.float32)

    def _ellipse_clearance_batch(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if not self.obstacle.enable_ellipse:
            return np.full_like(x, np.inf, dtype=np.float32)
        dx = x - self.obstacle.center_x
        dy = y - self.obstacle.center_y
        rho = np.sqrt((dx / max(self.obstacle.a, 1e-6)) ** 2 + (dy / max(self.obstacle.b, 1e-6)) ** 2)
        out = np.empty_like(rho, dtype=np.float32)
        center_mask = rho < 1e-9
        out[center_mask] = -min(self.obstacle.a, self.obstacle.b)
        nz = ~center_mask
        if np.any(nz):
            rho_nz = rho[nz]
            cos_t = dx[nz] / (self.obstacle.a * rho_nz)
            sin_t = dy[nz] / (self.obstacle.b * rho_nz)
            local_radius = np.sqrt((self.obstacle.a * cos_t) ** 2 + (self.obstacle.b * sin_t) ** 2)
            out[nz] = (rho_nz - 1.0) * local_radius
        return out.astype(np.float32)

    def _circle_clearance_batch(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if not self.obstacle.enable_circle:
            return np.full_like(x, np.inf, dtype=np.float32)
        return (
            np.hypot(x - self.obstacle.circle_center_x, y - self.obstacle.circle_center_y)
            - self.obstacle.circle_radius
        ).astype(np.float32)

    def _obstacle_clearance_batch(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.minimum(self._ellipse_clearance_batch(x, y), self._circle_clearance_batch(x, y))

    def _border_clearance_batch(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        hole_half = HOLE_WIDTH / 2.0
        top_clear = np.where(np.abs(x) <= hole_half, TOP_Y - y, np.minimum(TOP_Y - y, np.abs(x) - hole_half))
        return np.minimum.reduce(
            [
                x + MAX_X,
                MAX_X - x,
                y,
                top_clear,
            ]
        ).astype(np.float32)

    def _simulate_cost_batch(self, obs: np.ndarray, actions_batch: np.ndarray) -> np.ndarray:
        n, h, _ = actions_batch.shape
        dt_plan = self.dt * self.plan_step_multiplier
        x = np.full((n,), float(obs[0]), dtype=np.float32)
        y = np.full((n,), float(obs[1]), dtype=np.float32)
        theta = np.full((n,), float(np.arctan2(obs[3], obs[2])), dtype=np.float32)
        v_x = np.full((n,), float(obs[4]), dtype=np.float32)
        v_y = np.full((n,), float(obs[5]), dtype=np.float32)
        omega = np.full((n,), float(obs[6]), dtype=np.float32)
        cost = np.zeros((n,), dtype=np.float32)
        frozen = np.zeros((n,), dtype=bool)
        goal_x, goal_y = self.goal
        hole_half = HOLE_WIDTH / 2.0

        for t in range(h):
            actions = actions_batch[:, t]
            f_long = np.clip(actions[:, 0], -MAX_F_LONG, MAX_F_LONG)
            f_lat = np.clip(actions[:, 1], -MAX_F_LAT, MAX_F_LAT)
            c = np.cos(theta)
            s = np.sin(theta)

            thrust_x = c * f_long - s * f_lat
            thrust_y = s * f_long + c * f_lat

            speed = np.sqrt(v_x * v_x + v_y * v_y)
            drag_x = np.where(speed > 1e-6, -DRAG_COEFF * speed * v_x, 0.0)
            drag_y = np.where(speed > 1e-6, -DRAG_COEFF * speed * v_y, 0.0)

            a_x = (thrust_x + drag_x) / DRONE_MASS
            a_y = (thrust_y + drag_y - GRAVITY) / DRONE_MASS
            alpha = (OFFSET_LAT * f_lat) / DRONE_INERTIA

            v_x = np.where(frozen, 0.0, v_x + a_x * dt_plan)
            v_y = np.where(frozen, 0.0, v_y + a_y * dt_plan)
            omega = np.where(frozen, 0.0, omega + alpha * dt_plan)
            x = np.clip(x + v_x * dt_plan, -MAX_X - 0.01, MAX_X + 0.01)
            y = np.clip(y + v_y * dt_plan, -0.01, TOP_Y + 0.01)
            theta = theta + omega * dt_plan

            in_hole = (y >= TOP_Y) & (np.abs(x) <= hole_half)
            frozen = frozen | in_hole

            goal_dist = np.hypot(x - goal_x, goal_y - y)
            angle_error = _wrap_angle(self.target_theta - theta)
            obstacle_clearance = self._obstacle_clearance_batch(x, y)
            border_clearance = self._border_clearance_batch(x, y)
            obstacle_penalty = np.square(np.maximum(0.0, self.safe_margin - obstacle_clearance))
            border_penalty = np.square(np.maximum(0.0, 0.08 - border_clearance))
            unsafe_penalty = (obstacle_clearance < 0.0).astype(np.float32) * self.high_cost_penalty
            border_hit_penalty = (border_clearance < 0.0).astype(np.float32) * self.border_hit_penalty
            control_penalty = self.control_weight * (f_long * f_long + 0.6 * f_lat * f_lat)
            pos_cost = self.goal_weight * ((x - goal_x) ** 2 + (y - goal_y) ** 2)
            vel_cost = self.vel_weight * (v_x * v_x + v_y * v_y)
            angle_cost = self.angle_weight * (angle_error * angle_error)
            omega_cost = self.omega_weight * (omega * omega)

            step_cost = pos_cost + vel_cost + angle_cost + omega_cost + control_penalty
            step_cost = step_cost + 120.0 * obstacle_penalty + self.border_soft_penalty * border_penalty + unsafe_penalty + border_hit_penalty
            step_cost = step_cost - in_hole.astype(np.float32) * 250.0
            cost = cost + step_cost * dt_plan

        return cost.astype(np.float32)

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        batch_actions = self.sample_actions(obs)
        costs = self._simulate_cost_batch(obs, batch_actions)
        best_idx = int(np.argmin(costs))
        return batch_actions[best_idx, 0].astype(np.float32)


def build_fallback_controller(kind: str, seed: int = 1, env: Any | None = None, use_gpu: bool = False):
    kind = str(kind).lower()
    if kind == "none":
        return None
    if kind == "nominal":
        return UnderwaterDroneNominalController(seed=seed, use_gpu=use_gpu)
    if kind == "mpc":
        return UnderwaterDroneSimpleMPCController(seed=seed, env=env, use_gpu=use_gpu)
    raise ValueError(f"Unsupported fallback controller kind={kind!r}")