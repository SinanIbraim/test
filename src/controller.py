import numpy as np
from src.envs.underwaterdrone import (
    TOP_Y,
    DRONE_MASS,
    GRAVITY,
    MAX_F_LONG,
    MAX_F_LAT,
)
from typing import Optional, Tuple
import sys
from pathlib import Path

# Добавляем путь к my_src
sys.path.append(str(Path(__file__).parent.parent))
from my_src import SimpleMPC
from my_src.my_drone import FastUnderwaterDrone


# Используем OptimizedMPC из my_src как SimpleMPC для совместимости
# SimpleMPC = OptimizedMPC


# Оригинальный PD контроллер (закомментирован)
class Controller:
    def __init__(
        self,
        kp_theta: float = 20.0,
        kd_theta: float = 6.0,
        kvx: float = 4.0,
        kvy: float = 2.0,
        mass: float = 1.0,
        gravity: float = 1,
        offset: float = 0.2,
        max_f_long: float = 3.0,
        max_f_lat: float = 3.0,
        dt: float = 0.02,
    ) -> None:
        self.kp_theta = kp_theta
        self.kd_theta = kd_theta
        self.kvx = kvx
        self.kvy = kvy
        self.mass = mass
        self.gravity = gravity
        self.offset = offset
        self.max_f_long = max_f_long
        self.max_f_lat = max_f_lat
        self.dt = dt

    def reset(self) -> None:
        pass

    def get_action_lyapunov(self, obs):
        x, y, cos_theta, sin_theta, v_x, v_y, omega = obs
        alpha = 0.5
        theta = np.arctan2(sin_theta, cos_theta)

        norm_r = np.sqrt(x**2 + (TOP_Y - y) ** 2)
        norm_v = np.sqrt(v_x**2 + v_y**2)
        n_x = -x / norm_r
        n_y = (TOP_Y - y) / norm_r
        norm_r_dot = (x * v_x - (TOP_Y - y) * v_y) / norm_r
        n_x_dot = (-v_x - n_x * norm_r_dot) / norm_r
        n_y_dot = (-v_y - n_y * norm_r_dot) / norm_r

        v_x_diff = v_x - alpha * n_x
        v_y_diff = v_y - alpha * n_y
        a_long = v_x_diff * cos_theta + v_y_diff * sin_theta
        a_lat = -v_x_diff * sin_theta + v_y_diff * cos_theta + 0.2 * omega

        neg_b = (
            0.05 * norm_v * (v_x_diff * cos_theta + v_y_diff * sin_theta)
            - DRONE_MASS * GRAVITY * v_y_diff
            - alpha * DRONE_MASS * (v_x_diff * n_x_dot - v_y_diff * n_y_dot)
        )

        target_luapunov = 10 * (v_x_diff**2 + v_y_diff**2) + 10 * omega**2

        eps = 1e-6
        F_long = a_long * (neg_b - target_luapunov) / (eps + a_long**2 + a_lat**2)
        F_lat = a_lat * (neg_b - target_luapunov) / (eps + a_long**2 + a_lat**2)

        return np.array([F_long, F_lat], dtype=np.float32)

    def get_action(self, state):
        self.kp_y = 2.0
        self.kd_y = 1.2
        self.kp_x = 1.5
        self.kd_x = 0.8
        self.target_y = TOP_Y
        self.hole_half = 0.5 * 0.8  # HOLE_WIDTH

        x, y, cos_theta, sin_theta, v_x, v_y, _ = state

        y_err = self.target_y - y
        Fy = GRAVITY * DRONE_MASS + self.kp_y * y_err - self.kd_y * v_y

        x_ref = 0.0
        x_err = x_ref - x
        Fx = self.kp_x * x_err - self.kd_x * v_x

        F_long = cos_theta * Fx + sin_theta * Fy
        F_lat = -sin_theta * Fx + cos_theta * Fy

        F_long = np.clip(F_long, -MAX_F_LONG, MAX_F_LONG)
        F_lat = np.clip(F_lat, -MAX_F_LAT, MAX_F_LAT)

        return np.array([F_long, F_lat], dtype=np.float32)


class UnderwaterDroneNominalController(SimpleMPC):
    def __init__(self, use_gpu: bool = False, *args, **kwargs):
        # Создаем FastUnderwaterDrone для MPC
        if 'drone_env' not in kwargs:
            drone_env = FastUnderwaterDrone()
            kwargs['drone_env'] = drone_env

        # Дефолтные параметры для ускорения (если не переопределены)
        # n_samples=50 (CPU), horizon=5
        # Для GPU рекомендуется n_samples >= 500
        if 'n_samples' not in kwargs:
            kwargs['n_samples'] = 50
        if 'horizon' not in kwargs:
            kwargs['horizon'] = 5

        # use_gpu - включить GPU-ускорение (если доступно)
        super().__init__(use_gpu=use_gpu, *args, **kwargs)