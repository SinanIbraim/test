from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from envs.underwaterdrone import HOLE_WIDTH, TOP_Y

from .env_interface import SafeEnvAdapter


@dataclass
class UnderwaterDroneAdapter(SafeEnvAdapter):
    """Adapter exposing goal/safety abstractions for UnderwaterDrone.* envs."""

    top_y: float = float(TOP_Y)
    hole_width: float = float(HOLE_WIDTH)
    obstacle_params: Dict[str, float] = field(
        default_factory=lambda: {
            "center_x": -3.0,
            "center_y": 2.0,
            "a": 4.0,
            "b": 1.0,
            "circle_center_x": 1.0,
            "circle_center_y": 2.0,
            "circle_radius": 0.75,
            "enable_ellipse": True,
            "enable_circle": True,
        }
    )

    def goal_distance(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> float:
        if info is not None and "goal_distance" in info:
            return float(info["goal_distance"])
        x = float(obs[0])
        y = float(obs[1])
        return float(np.hypot(x, self.top_y - y))

    def goal_distance_batch(self, obs_batch: np.ndarray, infos: Optional[list[Optional[Dict[str, Any]]]] = None) -> np.ndarray:
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        out = np.hypot(obs_arr[:, 0], self.top_y - obs_arr[:, 1]).astype(np.float32)
        if infos is not None:
            for i, info in enumerate(infos):
                if info is not None and "goal_distance" in info:
                    out[i] = float(info["goal_distance"])
        return out

    def _ellipse_clearance(self, x: float, y: float) -> float:
        cx = float(self.obstacle_params.get("center_x", -3.0))
        cy = float(self.obstacle_params.get("center_y", 2.0))
        a = float(self.obstacle_params.get("a", 4.0))
        b = float(self.obstacle_params.get("b", 1.0))
        dx = x - cx
        dy = y - cy
        rho = float(np.sqrt((dx / a) ** 2 + (dy / b) ** 2))
        if rho < 1e-9:
            return -min(a, b)
        cos_t = dx / (a * rho)
        sin_t = dy / (b * rho)
        local_radius = float(np.sqrt((a * cos_t) ** 2 + (b * sin_t) ** 2))
        return float((rho - 1.0) * local_radius)

    def _ellipse_clearance_batch(self, xy: np.ndarray) -> np.ndarray:
        pts = np.asarray(xy, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 2:
            raise ValueError(f"Expected shape (N, >=2) for batch points, got {pts.shape}")
        cx = float(self.obstacle_params.get("center_x", -3.0))
        cy = float(self.obstacle_params.get("center_y", 2.0))
        a = max(float(self.obstacle_params.get("a", 4.0)), 1e-6)
        b = max(float(self.obstacle_params.get("b", 1.0)), 1e-6)
        dx = pts[:, 0].astype(np.float64) - cx
        dy = pts[:, 1].astype(np.float64) - cy
        rho = np.sqrt((dx / a) ** 2 + (dy / b) ** 2)
        out = np.empty_like(rho, dtype=np.float64)
        center_mask = rho < 1e-9
        out[center_mask] = -min(a, b)
        nz = ~center_mask
        if np.any(nz):
            rho_nz = rho[nz]
            cos_t = dx[nz] / (a * rho_nz)
            sin_t = dy[nz] / (b * rho_nz)
            local_radius = np.sqrt((a * cos_t) ** 2 + (b * sin_t) ** 2)
            out[nz] = (rho_nz - 1.0) * local_radius
        return out.astype(np.float32)

    def safety_margins_batch(
        self,
        obs_batch: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        obs_arr = np.asarray(obs_batch, dtype=np.float32)
        if obs_arr.ndim != 2 or obs_arr.shape[1] < 2:
            raise ValueError(f"Expected obs batch shape (N, >=2), got {obs_arr.shape}")

        margins: Dict[str, np.ndarray] = {}
        if bool(self.obstacle_params.get("enable_ellipse", True)):
            margins["ellipse"] = self._ellipse_clearance_batch(obs_arr[:, :2])
        if bool(self.obstacle_params.get("enable_circle", True)):
            cx_c = float(self.obstacle_params.get("circle_center_x", 1.0))
            cy_c = float(self.obstacle_params.get("circle_center_y", 2.0))
            r = float(self.obstacle_params.get("circle_radius", 0.75))
            margins["circle"] = (np.hypot(obs_arr[:, 0] - cx_c, obs_arr[:, 1] - cy_c) - r).astype(np.float32)
        if not margins:
            n = obs_arr.shape[0]
            margins["min"] = np.ones((n,), dtype=np.float32)
            return margins
        stacked = np.stack(list(margins.values()), axis=0)
        margins["min"] = np.min(stacked, axis=0).astype(np.float32)
        return margins

    def obstacle_clearance(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> float:
        if info is not None and "obstacle_clearance" in info:
            return float(info["obstacle_clearance"])
        x = float(obs[0])
        y = float(obs[1])
        clearances: list[float] = []
        if bool(self.obstacle_params.get("enable_ellipse", True)):
            clearances.append(self._ellipse_clearance(x, y))
        if bool(self.obstacle_params.get("enable_circle", True)):
            cx_c = float(self.obstacle_params.get("circle_center_x", 1.0))
            cy_c = float(self.obstacle_params.get("circle_center_y", 2.0))
            r = float(self.obstacle_params.get("circle_radius", 0.75))
            clearances.append(float(np.hypot(x - cx_c, y - cy_c) - r))
        return float(min(clearances)) if clearances else float("inf")

    def safety_cost(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        next_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        next_info: Optional[Dict[str, Any]] = None,
    ) -> float:
        ni = next_info or {}
        if "safety_cost" in ni:
            return float(ni["safety_cost"])
        if bool(ni.get("is_in_high_cost_area", False)):
            return 1.0
        return 0.0

    def safety_cost_sequence(
        self,
        obs_seq: np.ndarray,
        action_seq: np.ndarray,
        next_obs_seq: np.ndarray,
        infos_seq: list[list[Dict[str, Any]]],
        next_infos_seq: list[list[Dict[str, Any]]],
    ) -> np.ndarray:
        batch = len(next_infos_seq)
        horizon = len(next_infos_seq[0]) if batch > 0 else 0
        out = np.zeros((batch, horizon), dtype=np.float32)
        for b in range(batch):
            for t in range(horizon):
                ni = next_infos_seq[b][t] or {}
                if "safety_cost" in ni:
                    out[b, t] = float(ni["safety_cost"])
                else:
                    out[b, t] = float(bool(ni.get("is_in_high_cost_area", False)))
        return out

    def safety_margins(
        self,
        obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, float]]:
        x = float(obs[0])
        y = float(obs[1])
        margins: Dict[str, float] = {}
        if bool(self.obstacle_params.get("enable_ellipse", True)):
            margins["ellipse"] = float(self._ellipse_clearance(x, y))
        if bool(self.obstacle_params.get("enable_circle", True)):
            cx_c = float(self.obstacle_params.get("circle_center_x", 1.0))
            cy_c = float(self.obstacle_params.get("circle_center_y", 2.0))
            r = float(self.obstacle_params.get("circle_radius", 0.75))
            margins["circle"] = float(np.hypot(x - cx_c, y - cy_c) - r)
        margins["min"] = float(min(margins.values())) if margins else 1.0
        return margins

    def is_terminal_goal(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> bool:
        if info is not None and (
            bool(info.get("is_success", False))
            or bool(info.get("is_frozen", False))
            or bool(info.get("is_in_hole", False))
        ):
            return True
        x = float(obs[0])
        y = float(obs[1])
        return bool(y >= self.top_y and abs(x) <= self.hole_width / 2.0)

    def is_safe(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> bool:
        if info is not None and "is_in_high_cost_area" in info:
            return not bool(info["is_in_high_cost_area"])
        margins = self.safety_margins(obs)
        return bool(margins is not None and margins["min"] >= 0.0)


def make_env_adapter(env_id: str, env: Any | None = None) -> SafeEnvAdapter:
    if env_id.startswith("UnderwaterDrone"):
        params = None
        if env is not None:
            base = getattr(env, "unwrapped", env)
            if hasattr(base, "get_obstacle_params"):
                try:
                    params = dict(base.get_obstacle_params())
                except Exception:
                    params = None
        if params is not None:
            return UnderwaterDroneAdapter(obstacle_params=params)
        return UnderwaterDroneAdapter()
    raise ValueError(f"No safe-RL adapter registered for env_id={env_id!r}")
