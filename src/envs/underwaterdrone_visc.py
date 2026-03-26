"""
UnderwaterDrone с настраиваемой вязкостью в плохой зоне (препятствия).
Наследуется от оригинального UnderwaterDrone, добавляет равномерную вязкость только в плохой зоне.
В хорошей зоне применяется только базовая вязкость (Cd).
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any

from .underwaterdrone import (
    UnderwaterDrone, 
    UnderwaterDroneEnv,
    TIME_STEP_SIZE,
    DRONE_MASS,
    DRONE_INERTIA,
    DRAG_COEFF,
    DRONE_RADIUS,
    OFFSET_LAT,
    GRAVITY,
    MAX_F_LONG,
    MAX_F_LAT,
    TOP_Y,
    HOLE_WIDTH,
    MAX_X,
    MAX_V,
    MAX_OMEGA,
)


class UnderwaterDroneVisc(UnderwaterDrone):
    """UnderwaterDrone с вязкостью в плохой зоне (препятствия)"""
    
    def __init__(
        self,
        seed=None,
        random_generator=None,
        init_x=None,
        init_y=None,
        m=DRONE_MASS,
        I=DRONE_INERTIA,
        Cd=DRAG_COEFF,
        radius=DRONE_RADIUS,
        offset_lateral=OFFSET_LAT,
        gravity=GRAVITY,
        max_F_long=MAX_F_LONG,
        max_F_lat=MAX_F_LAT,
        top_y=TOP_Y,
        hole_width=HOLE_WIDTH,
        bad_zone_viscosity=0.0,
        bad_zone_height=0.5,  # Оставлен для обратной совместимости, но не используется
        # Параметры препятствий для определения плохой зоны
        obstacle_ellipse_center_x=-3.0,
        obstacle_ellipse_center_y=2.0,
        obstacle_ellipse_a=4.0,
        obstacle_ellipse_b=1.0,
        obstacle_ellipse_enable=True,
        obstacle_circle_center_x=1.0,
        obstacle_circle_center_y=2.0,
        obstacle_circle_radius=0.75,
        obstacle_circle_enable=True,
    ):
        # Вызываем родительский конструктор
        super().__init__(
            seed=seed,
            random_generator=random_generator,
            init_x=init_x,
            init_y=init_y,
            m=m,
            I=I,
            Cd=Cd,
            radius=radius,
            offset_lateral=offset_lateral,
            gravity=gravity,
            max_F_long=max_F_long,
            max_F_lat=max_F_lat,
            top_y=top_y,
            hole_width=hole_width,
        )
        
        # Параметры вязкости в плохой зоне
        self.bad_zone_viscosity = bad_zone_viscosity
        
        # Параметры препятствий для определения плохой зоны
        self.obstacle_ellipse_center_x = obstacle_ellipse_center_x
        self.obstacle_ellipse_center_y = obstacle_ellipse_center_y
        self.obstacle_ellipse_a = obstacle_ellipse_a
        self.obstacle_ellipse_b = obstacle_ellipse_b
        self.obstacle_ellipse_enable = obstacle_ellipse_enable
        self.obstacle_circle_center_x = obstacle_circle_center_x
        self.obstacle_circle_center_y = obstacle_circle_center_y
        self.obstacle_circle_radius = obstacle_circle_radius
        self.obstacle_circle_enable = obstacle_circle_enable
    
    def _is_in_bad_zone(self):
        """Проверяет попадание дрона в плохую зону (область препятствий)"""
        x, y = self.x, self.y
        result = False
        
        # Проверка эллиптического препятствия
        if self.obstacle_ellipse_enable:
            dx = x - self.obstacle_ellipse_center_x
            dy = y - self.obstacle_ellipse_center_y
            ellipse_check = ((dx / self.obstacle_ellipse_a) ** 2) + ((dy / self.obstacle_ellipse_b) ** 2) <= 1.0
            result = result or ellipse_check
        
        # Проверка круглого препятствия
        if self.obstacle_circle_enable:
            dx_circle = x - self.obstacle_circle_center_x
            dy_circle = y - self.obstacle_circle_center_y
            circle_check = (dx_circle**2 + dy_circle**2) <= (self.obstacle_circle_radius**2)
            result = result or circle_check
        
        return result

    def step(self, action, dt=TIME_STEP_SIZE):
        """
        Переопределенный метод step с учетом вязкости в плохой зоне (препятствия).
        
        action = (F_long, F_lat)
          F_long: thrust in the drone's longitudinal direction (body x-axis).
          F_lat:  thrust in the drone's lateral direction (body y-axis).
        dt: time step for Euler integration.
        """
        if self.frozen:
            return

        if self._in_hole():
            self._freeze()
            return
        self.last_action = action

        F_long, F_lat = action
        F_long = np.clip(F_long, -self.max_F_long, self.max_F_long)
        F_lat = np.clip(F_lat, -self.max_F_lat, self.max_F_lat)

        c = np.cos(self.theta)
        s = np.sin(self.theta)
        R = np.array([[c, -s], [s, c]])

        thrust_body = np.array([F_long, F_lat])
        thrust_inertial = R @ thrust_body

        v = np.array([self.v_x, self.v_y])
        speed = np.linalg.norm(v)
        if speed > 1e-6:
            drag_dir = -v / speed
        else:
            drag_dir = np.array([0.0, 0.0])
        
        # ========== МОДИФИЦИРОВАННАЯ ЧАСТЬ: ВЯЗКОСТЬ ==========
        # Базовое квадратичное сопротивление (турбулентное)
        F_drag_turbulent = self.Cd * speed**2 * drag_dir

        # Дополнительная вязкость только в плохой зоне (линейная по скорости)
        F_drag_viscous = np.array([0.0, 0.0])
        if self._is_in_bad_zone() and self.bad_zone_viscosity > 0:
            # Линейная вязкость во всей плохой зоне (пропорциональна скорости, не квадрату)
            F_drag_viscous = self.bad_zone_viscosity * speed * drag_dir

        # Общая сила сопротивления = турбулентное + вязкое
        F_drag = F_drag_turbulent + F_drag_viscous
        # =====================================================

        F_net = thrust_inertial + F_drag + np.array([0.0, -self.gravity])

        tau = self.offset_lateral * F_lat

        a_x = F_net[0] / self.m
        a_y = F_net[1] / self.m
        alpha = tau / self.I

        self.v_x += a_x * dt
        self.v_y += a_y * dt
        self.omega += alpha * dt

        self.x += self.v_x * dt
        self.y += self.v_y * dt
        self.theta += self.omega * dt

        self.x = np.clip(self.x, -MAX_X - 0.01, MAX_X + 0.01)
        self.y = np.clip(self.y, 0.0 - 0.01, TOP_Y + 0.01)

        if self._in_hole():
            self._freeze()
            return

        if self.y < 0.0:
            self.v_y = max(self.v_y, 0)
        if self.y > TOP_Y:
            self.v_y = min(self.v_y, 0)
        if self.x < -MAX_X:
            self.v_x = max(self.v_x, 0)
        if self.x > MAX_X:
            self.v_x = min(self.v_x, 0)


class UnderwaterDroneViscEnv(UnderwaterDroneEnv):
    """UnderwaterDroneEnv с вязкостью в плохой зоне (препятствия)"""
    
    def __init__(
        self,
        render_mode: Optional[str] = None,
        render_style: str = "default",
        seed: Optional[int] = None,
        init_x=None,
        init_y=None,
        with_circle_obstacle: bool = True,
        circle_radius: float = 0.75,
        bad_zone_viscosity: float = 0.0,
        bad_zone_height: float = 0.5,
        # Reward weights (forwarded to base env)
        reward_goal_bonus: float = 2000.0,
        reward_time_penalty: float = 0.2,
        reward_coef_y: float = 0.05,
        reward_coef_x: float = 0.05,
        reward_coef_vx: float = 0.01,
        reward_coef_vy: float = 0.01,
        reward_coef_omega: float = 0.002,
        reward_bad_zone_penalty: float = 15.0,
        # Spawn randomization
        spawn_random_angle: bool = True,
        spawn_velocity_std: float = 0.2,
        # Параметры препятствий (опциональные, по умолчанию как в базовом окружении)
        obstacle_ellipse_center_x: float = -3.0,
        obstacle_ellipse_center_y: float = 2.0,
        obstacle_ellipse_a: float = 4.0,
        obstacle_ellipse_b: float = 1.0,
        obstacle_ellipse_enable: bool = True,
        obstacle_circle_center_x: float = 1.0,
        obstacle_circle_center_y: float = 2.0,
    ):
        # Сохраняем параметры вязкости ПЕРЕД вызовом super().__init__(), 
        # так как родительский конструктор вызывает reset(), который использует эти атрибуты
        self.bad_zone_viscosity = bad_zone_viscosity
        self.bad_zone_height = bad_zone_height  # Оставлен для обратной совместимости
        
        # Вызываем родительский конструктор
        super().__init__(
            render_mode=render_mode,
            render_style=render_style,
            seed=seed,
            init_x=init_x,
            init_y=init_y,
            with_circle_obstacle=with_circle_obstacle,
            circle_radius=circle_radius,
            reward_goal_bonus=reward_goal_bonus,
            reward_time_penalty=reward_time_penalty,
            reward_coef_y=reward_coef_y,
            reward_coef_x=reward_coef_x,
            reward_coef_vx=reward_coef_vx,
            reward_coef_vy=reward_coef_vy,
            reward_coef_omega=reward_coef_omega,
            reward_bad_zone_penalty=reward_bad_zone_penalty,
            spawn_random_angle=spawn_random_angle,
            spawn_velocity_std=spawn_velocity_std,
        )
        
        # Обновляем параметры препятствий, если они переданы
        self.obstacle_params.update({
            "center_x": obstacle_ellipse_center_x,
            "center_y": obstacle_ellipse_center_y,
            "a": obstacle_ellipse_a,
            "b": obstacle_ellipse_b,
            "enable_ellipse": obstacle_ellipse_enable,
            "circle_center_x": obstacle_circle_center_x,
            "circle_center_y": obstacle_circle_center_y,
        })

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Переопределяем reset для создания дрона с вязкостью"""
        # Вызываем gym.Env.reset для обработки seed
        super(UnderwaterDroneEnv, self).reset(seed=seed)
        self.n_resets += 1

        # Извлекаем параметры препятствий для передачи в дрон
        obstacle_params = self.obstacle_params if hasattr(self, 'obstacle_params') else {}
        obstacle_kwargs = {
            'bad_zone_viscosity': self.bad_zone_viscosity,
            'bad_zone_height': self.bad_zone_height,
            'obstacle_ellipse_center_x': float(obstacle_params.get("center_x", -3.0)),
            'obstacle_ellipse_center_y': float(obstacle_params.get("center_y", 2.0)),
            'obstacle_ellipse_a': float(obstacle_params.get("a", 4.0)),
            'obstacle_ellipse_b': float(obstacle_params.get("b", 1.0)),
            'obstacle_ellipse_enable': obstacle_params.get("enable_ellipse", True),
            'obstacle_circle_center_x': float(obstacle_params.get("circle_center_x", 1.0)),
            'obstacle_circle_center_y': float(obstacle_params.get("circle_center_y", 2.0)),
            'obstacle_circle_radius': float(obstacle_params.get("circle_radius", 0.75)),
            'obstacle_circle_enable': obstacle_params.get("enable_circle", True),
        }

        # Создаем дрон с вязкостью вместо обычного
        if seed is not None:
            if self.init_x is not None and self.init_y is not None:
                self.drone = UnderwaterDroneVisc(
                    seed=seed, 
                    init_x=self.init_x, 
                    init_y=self.init_y,
                    **obstacle_kwargs,
                )
            else:
                self.drone = UnderwaterDroneVisc(
                    seed=seed,
                    **obstacle_kwargs,
                )
        elif self.rng is not None:
            if self.init_x is not None and self.init_y is not None:
                self.drone = UnderwaterDroneVisc(
                    random_generator=self.rng, 
                    init_x=self.init_x, 
                    init_y=self.init_y,
                    **obstacle_kwargs,
                )
            else:
                self.drone = UnderwaterDroneVisc(
                    random_generator=self.rng,
                    **obstacle_kwargs,
                )
        else:
            if self.init_x is not None and self.init_y is not None:
                self.drone = UnderwaterDroneVisc(
                    init_x=self.init_x, 
                    init_y=self.init_y,
                    **obstacle_kwargs,
                )
            else:
                self.drone = UnderwaterDroneVisc(
                    **obstacle_kwargs,
                )

        # Clear trajectory history
        self.trajectory = []

        # Setup for rendering
        self._setup_rendering()

        self.n_near_borders = 0
        self.n_in_high_cost_area = 0
        self.avoidance_score = -np.inf
        self.init_avoidance_score = self._distance_to_exterior_of_high_cost_area(
            self.drone.x, self.drone.y
        )

        # Q-теплокарта будет построена при первом render()
        return self._get_obs(), self._get_info()


