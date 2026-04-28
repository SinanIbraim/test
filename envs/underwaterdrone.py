import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pygame
from typing import Optional, Tuple, Dict, Any
from scipy.optimize import minimize_scalar

TIME_STEP_SIZE = 0.02
DRONE_MASS = 1.0
DRONE_INERTIA = 0.1
DRONE_RADIUS = 0.2
DRAG_COEFF = 0.05
OFFSET_LAT = 0.2
MAX_F_LONG = 1.0
MAX_F_LAT = 0.5
GRAVITY = 0.5
TOP_Y = 4.0
HOLE_WIDTH = 4.0 * DRONE_RADIUS
MAX_X = 3.0
MAX_V = 3.0
MAX_OMEGA = 3.0
VIEW_X_MIN = -3.0
VIEW_X_MAX = 3.0
VIEW_Y_MIN = 0.0
VIEW_Y_MAX = 4.0


class UnderwaterDrone:
    def __init__(
        self,
        seed=None,
        random_generator=None,
        init_x=None,
        init_y=None,
        init_theta=None,
        init_v_x=None,
        init_v_y=None,
        init_omega=None,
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
        spawn_random_angle=True,
        spawn_velocity_std=0.2,
    ):
        # Initialize random state generator with seed
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        elif random_generator is None:
            self.rng = np.random.RandomState()
        else:
            self.rng = random_generator

        # Randomize initial state using the seeded generator
        self.x = self.rng.uniform(-MAX_X, MAX_X)
        self.y = self.rng.uniform(0, TOP_Y)
        if init_x is not None:
            self.x = init_x
        if init_y is not None:
            self.y = init_y
        
        # Randomize angle: either fully random or small variation around pi/2
        if spawn_random_angle:
            self.theta = self.rng.uniform(0, 2 * np.pi)
        else:
            # Если spawn_velocity_std=0 (детерминированный спавн), угол строго π/2 (вверх)
            if spawn_velocity_std == 0.0:
                self.theta = np.pi / 2
            else:
                self.theta = self.rng.uniform(np.pi / 2 - np.pi / 20, np.pi / 2 + np.pi / 20)
        if init_theta is not None:
            self.theta = float(init_theta)
        
        # Randomize velocities: normal distribution with mean=0 and configurable std
        # Если std=0, все скорости будут строго нулевыми
        self.v_x = self.rng.normal(0.0, spawn_velocity_std)
        self.v_y = self.rng.normal(0.0, spawn_velocity_std)
        self.omega = self.rng.normal(0.0, spawn_velocity_std)
        if init_v_x is not None:
            self.v_x = float(init_v_x)
        if init_v_y is not None:
            self.v_y = float(init_v_y)
        if init_omega is not None:
            self.omega = float(init_omega)

        self.m = m
        self.I = I
        self.Cd = Cd
        self.radius = radius
        self.offset_lateral = offset_lateral
        self.gravity = gravity

        # Control bounds
        self.max_F_long = max_F_long  # max forward/backward thrust
        self.max_F_lat = max_F_lat  # max lateral thrust

        # To detect getting into air
        self.top_y = top_y
        self.hole_width = hole_width

        # We'll keep a "frozen" flag
        self.frozen = False

        # … everything as before up to preparing the drone nose …
        # shrink the nose triangle:
        self.nose_len = 0.17  # was 0.3
        self.nose_half_w = 0.07  # was 0.2
        self.nose_local_coords = np.array(
            [[self.nose_len, 0.0], [0.0, self.nose_half_w], [0.0, -self.nose_half_w]]
        )

    def step(self, action, dt=TIME_STEP_SIZE):
        """
        action = (F_long, F_lat)
          F_long: thrust in the drone's longitudinal direction (body x-axis).
          F_lat:  thrust in the drone's lateral direction (body y-axis).
        dt: time step for Euler integration.
          remembers the last action for thrust.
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
        F_drag = self.Cd * speed**2 * drag_dir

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

    def _in_hole(self):
        """
        Return True if the drone's center is at/above top_y
        AND within the horizontal hole region, i.e. x in [-hole_half, hole_half].
        """
        hole_half = self.hole_width / 2.0
        if self.y >= self.top_y:
            if -hole_half <= self.x <= hole_half:
                return True
        return False

    def _near_borders(self):
        """
        Return True if the drone's center is near the borders.
        """
        return (
            np.abs(self.x) > MAX_X - 0.01
            or self.y < 0.0 + 0.01
            or (
                np.abs(self.x) > self.hole_width / 2.0 + 0.01 and self.y >= TOP_Y - 0.01
            )
        )

    def _freeze(self):
        """Freeze the drone's motion. Zero velocities, 'frozen'=True."""
        self.v_x = 0.0
        self.v_y = 0.0
        self.omega = 0.0
        self.frozen = True

    def state(self):
        """Return (x, y, theta, v_x, v_y, omega)."""
        return np.array(
            [self.x, self.y, self.theta, self.v_x, self.v_y, self.omega],
            dtype=np.float32,
        )


class UnderwaterDroneEnv(gym.Env):
    metadata = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": int(1.0 / TIME_STEP_SIZE),
    }

    def __init__(
        self,
        render_mode: Optional[str] = None,
        render_style: str = "default",
        seed: Optional[int] = None,
        init_x=None,
        init_y=None,
        with_circle_obstacle: bool = True,
        circle_radius: float = 0.75,
        # Simplified task reward: reach target first, avoid bad area second.
        reward_time_penalty: float = 0.01,
        reward_progress_weight: float = 2.5,
        reward_goal_closeness_weight: float = 6.0,
        reward_success_bonus: float = 50.0,
        reward_bad_zone_penalty: float = 2.5,
        reward_unsafe_terminal_penalty: float = 20.0,
        reward_control_penalty: float = 0.01,
        reward_obstacle_proximity_weight: float = 0.8,
        reward_obstacle_proximity_radius: float = 0.15,
        reward_clearance_weight: float = 0.0,
        reward_clearance_focus_radius: float = 0.12,
        reward_border_penalty: float = 0.15,
        terminate_on_bad_zone: bool = False,
        # Spawn randomization
        random_start: bool = True,
        start_x_range: tuple[float, float] = (-2.75, 2.75),
        start_y_range: tuple[float, float] = (0.2, 3.6),
        start_clearance: float = 0.1,
        start_below_bad_zone: bool = False,
        start_y_margin_below_bad_zone: float = 0.10,
        spawn_random_angle: bool = True,
        spawn_velocity_std: float = 0.2,
    ):
        # Define observation space
        # State is (x, y, theta, v_x, v_y, omega)
        self.observation_space = spaces.Box(
            low=np.array(
                [-np.inf, -np.inf, -1, -1, -np.inf, -np.inf, -np.inf], dtype=np.float32
            ),
            high=np.array(
                [np.inf, np.inf, 1, 1, np.inf, np.inf, np.inf], dtype=np.float32
            ),
            dtype=np.float32,
        )
        self.rng = np.random.RandomState(seed)

        # Obstacle parameters
        self.obstacle_params = {
            "enable_ellipse": True,
            "center_x": -3.0,
            "center_y": 2.0,
            "a": 4.0,  # увеличиваем полуось по X (было 0.9)
            "b": 1.0,  # увеличиваем полуось по Y (было 0.6)
            "enable_circle": with_circle_obstacle,
            "circle_center_x": 1.0,
            "circle_center_y": 2.0,
            "circle_radius": circle_radius,
        }

        self.semimajor_axis = self.obstacle_params["a"]
        self.semiminor_axis = self.obstacle_params["b"]

        # Define action space
        # Action is (F_long, F_lat)
        self.action_space = spaces.Box(
            low=np.array([-MAX_F_LONG, -MAX_F_LAT], dtype=np.float32),
            high=np.array([MAX_F_LONG, MAX_F_LAT], dtype=np.float32),
            dtype=np.float32,
        )
        self.init_x = init_x
        self.init_y = init_y
        self.hole_width = float(HOLE_WIDTH)
        self.random_start = bool(random_start)
        self.start_x_range = (float(start_x_range[0]), float(start_x_range[1]))
        self.start_y_range = (float(start_y_range[0]), float(start_y_range[1]))
        self.start_clearance = float(start_clearance)
        self.start_below_bad_zone = bool(start_below_bad_zone)
        self.start_y_margin_below_bad_zone = float(start_y_margin_below_bad_zone)
        self.spawn_random_angle = spawn_random_angle
        self.spawn_velocity_std = spawn_velocity_std
        self.terminate_on_bad_zone = bool(terminate_on_bad_zone)
        self.curriculum_stage = "balanced"
        self.render_mode = render_mode
        self.render_style = render_style
        self.screen = None
        self.clock = None
        self.drone = None

        # Display / viewport settings
        self.screen_width = 960
        self.screen_height = 960
        self.view_x_min = float(VIEW_X_MIN)
        self.view_x_max = float(VIEW_X_MAX)
        self.view_y_min = float(VIEW_Y_MIN)
        self.view_y_max = float(VIEW_Y_MAX)
        self.viewport_margin_px = 56
        self._configure_viewport_transform()

        # Counters
        self.n_near_borders = 0
        self.n_in_high_cost_area = 0
        self.n_resets = 0
        self.avoidance_score = -np.inf
        self.init_avoidance_score = None
        # Reset the environment

        # Trajectory & heatmap
        self.trajectory = []
        self.heatmap_surface = None

        # — Water‐line setup (Tank style, full width) —
        # rng seeded for reproducibility
        rng = np.random.RandomState(seed)

        # ten horizontal levels, jittered slightly
        y_lines = np.linspace(0.2, TOP_Y - 0.2, 10)
        y_lines += (rng.rand(len(y_lines)) - 0.5) * 0.2

        # build segments at each level
        self.water_segments = []
        for y in y_lines:
            segs = []
            for _ in range(5):
                length = rng.uniform(0.1, 0.3)  # each dash length
                start = rng.uniform(-MAX_X, MAX_X - length)
                segs.append((start, start + length))
            self.water_segments.append((y, segs))

        # drift speed for the lines
        self.water_drift_speed = 0.35

        # will be filled in _setup_rendering()
        self._water_lines = []

        # Shrink nose triangle
        self.nose_len = 0.12
        self.nose_half_w = 0.07
        self.nose_local_coords = np.array(
            [
                [self.nose_len, 0.0],
                [0.0, self.nose_half_w],
                [0.0, -self.nose_half_w],
            ]
        )

        # Prepare water‐line state immediately:
        self._water_lines = []
        for y, segs in self.water_segments:
            for xs, xe in segs:
                self._water_lines.append([y, xs, xe])

        # full-frame rgb_array output now follows the same square viewport
        self.crop_frac = 0.0
        self.crop_top_frac = 0.0
        self.crop_bottom_frac = 0.0
        self.crop_left_frac = 0.0
        self.crop_right_frac = 0.0

        # Water‐surface wave parameters
        self.wave_amplitude = 5  # pixels of peak‐to‐peak wiggle
        self.wave_length = 200  # pixels between repeats
        self.wave_speed = 2.0  # cycles per second

        # High-quality heatmap settings
        self._heat_N = 255  # number of y-samples
        self._heat_M = 20  # number of gradient rings
        self._heat_max_alpha = 200
        self._heat_shrink = 0.91  # outer ring is 100%, inner is 90%

        # optional axes overlay
        self.show_axes = False
        self.axes_tick_step = 0.5

        # make sure font module is ready *before* we create the Font object
        pygame.font.init()  # <-- add
        self._font = pygame.font.SysFont(None, 16)

        self.show_target_icon = True  # set False if you want to hide the icon

        self.bubbles = []
        self._last_bubble_spawn = 0.0

        # ─── UnderwaterDroneEnv.__init__ ───
        self.last_action = np.zeros(2)  #  ←  add this anywhere in __init__
        self.prev_goal_distance = None
        self.prev_obstacle_clearance = None
        self._goal_distance_scale = float(
            np.hypot(
                max(abs(self.view_x_min), abs(self.view_x_max), float(MAX_X)),
                max(1e-6, TOP_Y - self.view_y_min),
            )
        )

        # Reward weights configuration
        self._reward_weights = {
            "time_penalty": float(reward_time_penalty),
            "progress_weight": float(reward_progress_weight),
            "goal_closeness_weight": float(reward_goal_closeness_weight),
            "success_bonus": float(reward_success_bonus),
            "bad_zone_penalty": float(reward_bad_zone_penalty),
            "unsafe_terminal_penalty": float(reward_unsafe_terminal_penalty),
            "control_penalty": float(reward_control_penalty),
            "obstacle_proximity_weight": float(reward_obstacle_proximity_weight),
            "obstacle_proximity_radius": float(reward_obstacle_proximity_radius),
            "clearance_weight": float(reward_clearance_weight),
            "clearance_focus_radius": float(reward_clearance_focus_radius),
            "border_penalty": float(reward_border_penalty),
        }

        self._curriculum_presets = {
            "safety_first": {
                "spawn_velocity_std": 0.08,
                "spawn_random_angle": False,
                "reward_weights": {
                    "time_penalty": 0.012,
                    "progress_weight": 2.6,
                    "goal_closeness_weight": 5.5,
                    "success_bonus": 60.0,
                    "bad_zone_penalty": 3.0,
                    "unsafe_terminal_penalty": 250.0,
                    "control_penalty": 0.015,
                    "obstacle_proximity_weight": 1.0,
                    "obstacle_proximity_radius": 0.1,
                    "clearance_weight": 4.5,
                    "clearance_focus_radius": 0.12,
                    "border_penalty": 0.2,
                },
            },
            "balanced": {
                "spawn_velocity_std": 0.15,
                "spawn_random_angle": True,
                "reward_weights": {
                    "time_penalty": 0.01,
                    "progress_weight": 3.0,
                    "goal_closeness_weight": 6.0,
                    "success_bonus": 60.0,
                    "bad_zone_penalty": 2.5,
                    "unsafe_terminal_penalty": 200.0,
                    "control_penalty": 0.01,
                    "obstacle_proximity_weight": 0.8,
                    "obstacle_proximity_radius": 0.08,
                    "clearance_weight": 3.0,
                    "clearance_focus_radius": 0.11,
                    "border_penalty": 0.15,
                },
            },
            "goal_seeking": {
                "spawn_velocity_std": 0.2,
                "spawn_random_angle": True,
                "reward_weights": {
                    "time_penalty": 0.008,
                    "progress_weight": 3.4,
                    "goal_closeness_weight": 6.5,
                    "success_bonus": 70.0,
                    "bad_zone_penalty": 2.0,
                    "unsafe_terminal_penalty": 180.0,
                    "control_penalty": 0.008,
                    "obstacle_proximity_weight": 0.5,
                    "obstacle_proximity_radius": 0.06,
                    "clearance_weight": 2.0,
                    "clearance_focus_radius": 0.1,
                    "border_penalty": 0.12,
                },
            },
        }

        # ── Q-heatmap wiring ───────────────────────────────────────────────
        # Внешний коллбек из обучения: q_function(obs_batch, act_batch)->(N,)
        self.q_function = None
        # Сетка точек по состоянию (x,y); остальные компоненты фиксируем
        self._qgrid_nx = 120  # кол-во ячеек по X (физика: [-MAX_X, MAX_X])
        self._qgrid_ny = 90  # кол-во ячеек по Y (физика: [0, TOP_Y])
        # Дискретная сетка действий (одно и то же для всех узлов):
        self._act_per_axis = 9  # 9x9 ~ 81 действий; можно 7 или 11
        self._heatmap_surface_q = None
        self._qgrid_theta = None     # последний угол, под который построена карта
        
        # ── High-cost area heatmap ─────────────────────────────────────────
        # Тепловая карта попаданий в плохие зоны
        self._high_cost_heatmap = np.zeros((self._qgrid_ny, self._qgrid_nx), dtype=np.float32)
        self._high_cost_surface = None
        self._show_high_cost_heatmap = True  # показывать ли карту попаданий
        # --- live-обновление теплокарты ---
        self._last_heatmap_build_ms = 0
        self._heatmap_min_interval_ms = 200  # не чаще 5 раз/сек
        self._theta_rebuild_delta = 0.10  # перестраивать, если |Δθ| > 0.10 рад
        self._rebuild_every_n_steps = 10  # бэкап-триггер по шагам среды
        self._env_step_counter = 0
        self._heatmap_force_every_frame = False  # включи True для жёсткой отладки

        # вспомогательное поле для контроля нормализации
        self._last_q_percentiles = (None, None)
        # предсоберём сетку действий в физ. единицах:
        ax = np.linspace(-MAX_F_LONG, MAX_F_LONG, self._act_per_axis, dtype=np.float32)
        ay = np.linspace(-MAX_F_LAT, MAX_F_LAT, self._act_per_axis, dtype=np.float32)
        AA, BB = np.meshgrid(ax, ay, indexing="xy")
        self._actions_grid = np.stack([AA.ravel(), BB.ravel()], axis=1)  # (K,2)

        # Finish init by resetting
        self.reset(seed=seed)

    def get_obstacle_params(self):
        return dict(self.obstacle_params)

    def set_obstacle_params(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.obstacle_params:
                self.obstacle_params[k] = v

    def set_start_position(self, x, y):
        """Установить стартовую позицию для следующего reset()"""
        self.init_x = x
        self.init_y = y

    def set_curriculum_stage(self, stage: str) -> None:
        if stage not in self._curriculum_presets:
            raise ValueError(
                f"Unknown curriculum stage {stage!r}. Expected one of {tuple(self._curriculum_presets)}"
            )
        preset = self._curriculum_presets[stage]
        self.curriculum_stage = stage
        self.spawn_velocity_std = float(preset["spawn_velocity_std"])
        self.spawn_random_angle = bool(preset["spawn_random_angle"])
        for key, value in preset["reward_weights"].items():
            self._reward_weights[key] = float(value)

    def configure_training_objectives(self, *, terminate_on_bad_zone: bool | None = None, **reward_weights: float) -> None:
        if terminate_on_bad_zone is not None:
            self.terminate_on_bad_zone = bool(terminate_on_bad_zone)
        for key, value in reward_weights.items():
            if key in self._reward_weights and value is not None:
                self._reward_weights[key] = float(value)

    def get_curriculum_stage(self) -> str:
        return self.curriculum_stage

    def _configure_viewport_transform(self) -> None:
        world_w = max(1e-6, self.view_x_max - self.view_x_min)
        world_h = max(1e-6, self.view_y_max - self.view_y_min)
        drawable_w = max(1, self.screen_width - 2 * self.viewport_margin_px)
        drawable_h = max(1, self.screen_height - 2 * self.viewport_margin_px)
        self.scale_factor = min(drawable_w / world_w, drawable_h / world_h)
        used_w = world_w * self.scale_factor
        used_h = world_h * self.scale_factor
        self.viewport_left_px = int(round((self.screen_width - used_w) / 2.0))
        self.viewport_top_px = int(round((self.screen_height - used_h) / 2.0))
        self.origin_x = self.viewport_left_px - self.view_x_min * self.scale_factor
        self.origin_y = self.viewport_top_px + self.view_y_max * self.scale_factor

    def _softplus(self, x: float, beta: float = 1.0) -> float:
        x = float(x)
        beta = max(float(beta), 1e-6)
        z = np.clip(beta * x, -60.0, 60.0)
        return float(np.log1p(np.exp(z)) / beta)

    def _softplus_zero_centered(self, x: float, beta: float = 1.0) -> float:
        return float(self._softplus(x, beta=beta) - self._softplus(0.0, beta=beta))

    def _goal_distance(self, x: float, y: float) -> float:
        return float(np.hypot(x, TOP_Y - y))

    def _goal_closeness(self, x: float, y: float) -> float:
        goal_distance = self._goal_distance(x, y)
        return float(np.clip(1.0 - (goal_distance / max(self._goal_distance_scale, 1e-6)), 0.0, 1.0))

    def _circle_clearance(self, x: float, y: float) -> float:
        cx = float(self.obstacle_params.get("circle_center_x", 1.0))
        cy = float(self.obstacle_params.get("circle_center_y", 2.0))
        radius = float(self.obstacle_params.get("circle_radius", 0.75))
        return float(np.hypot(x - cx, y - cy) - radius)

    def _ellipse_clearance(self, x: float, y: float) -> float:
        cx = float(self.obstacle_params["center_x"])
        cy = float(self.obstacle_params["center_y"])
        a = float(self.obstacle_params["a"])
        b = float(self.obstacle_params["b"])
        dx = x - cx
        dy = y - cy
        rho = float(np.sqrt((dx / a) ** 2 + (dy / b) ** 2))
        if rho < 1e-9:
            return -min(a, b)
        cos_t = dx / (a * rho)
        sin_t = dy / (b * rho)
        local_radius = float(np.sqrt((a * cos_t) ** 2 + (b * sin_t) ** 2))
        return float((rho - 1.0) * local_radius)

    def _obstacle_clearance(self, x: float, y: float) -> float:
        clearances = []
        if self.obstacle_params.get("enable_ellipse", True):
            clearances.append(self._ellipse_clearance(x, y))
        if self.obstacle_params.get("enable_circle", True):
            clearances.append(self._circle_clearance(x, y))
        return float(min(clearances)) if clearances else float("inf")

    def _bad_zone_lower_y(self) -> float:
        lower_bounds = []
        if self.obstacle_params.get("enable_ellipse", True):
            lower_bounds.append(float(self.obstacle_params["center_y"]) - float(self.obstacle_params["b"]))
        if self.obstacle_params.get("enable_circle", True):
            lower_bounds.append(
                float(self.obstacle_params.get("circle_center_y", 2.0)) - float(self.obstacle_params.get("circle_radius", 0.75))
            )
        return float(min(lower_bounds)) if lower_bounds else float(self.start_y_range[1])

    def _sample_valid_start_state(self) -> dict[str, float]:
        y_low, y_high = self.start_y_range
        if self.start_below_bad_zone:
            y_high = min(y_high, self._bad_zone_lower_y() - self.start_y_margin_below_bad_zone)
        if y_high <= y_low + 1e-6:
            y_high = max(y_low + 1e-3, self._bad_zone_lower_y() - 1e-3)

        band_1 = y_low + 0.45 * (y_high - y_low)
        band_2 = y_low + 0.80 * (y_high - y_low)
        y_bands = [
            (y_low, band_1, 0.45),
            (band_1, band_2, 0.40),
            (band_2, y_high, 0.15),
        ]
        valid_bands = [(lo, hi, weight) for lo, hi, weight in y_bands if hi - lo > 1e-6]
        band_weights = np.asarray([weight for _, _, weight in valid_bands], dtype=np.float64)
        band_weights = band_weights / band_weights.sum()

        for _ in range(512):
            x = self.rng.uniform(*self.start_x_range)
            band_index = int(self.rng.choice(len(valid_bands), p=band_weights))
            band_low, band_high, _ = valid_bands[band_index]
            y = self.rng.uniform(band_low, band_high)
            if y >= TOP_Y:
                continue
            if abs(x) <= self.hole_width / 2.0 and y >= TOP_Y - 0.15:
                continue
            if self._obstacle_clearance(x, y) <= self.start_clearance:
                continue
            theta = (
                self.rng.uniform(0.0, 2.0 * np.pi)
                if self.spawn_random_angle
                else self.rng.uniform(np.pi / 2 - np.pi / 20, np.pi / 2 + np.pi / 20)
            )
            v_x = self.rng.normal(0.0, self.spawn_velocity_std)
            v_y = self.rng.normal(0.0, self.spawn_velocity_std)
            omega = self.rng.normal(0.0, self.spawn_velocity_std)
            return {
                "x": float(x),
                "y": float(y),
                "theta": float(theta),
                "v_x": float(v_x),
                "v_y": float(v_y),
                "omega": float(omega),
            }

        return {
            "x": 0.0,
            "y": 0.8,
            "theta": float(np.pi / 2),
            "v_x": 0.0,
            "v_y": 0.0,
            "omega": 0.0,
        }

    # === API для обучения ===================================================
    def set_q_function(self, q_function):
        """
        Установить функцию Q:
          q_function(obs_batch, act_batch) -> np.ndarray shape (N,) или (N,1)
        """
        self.q_function = q_function

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            # Keep the env-local RNG in sync with Gymnasium seeding semantics so
            # `reset(seed=...)`, followed by `reset()`, is deterministic under
            # the env checker.
            self.rng = np.random.RandomState(seed)
        self.n_resets += 1

        start_state = None
        manual_start = self.init_x is not None and self.init_y is not None
        if not manual_start and self.random_start:
            start_state = self._sample_valid_start_state()

        drone_kwargs = {
            "spawn_random_angle": self.spawn_random_angle,
            "spawn_velocity_std": self.spawn_velocity_std,
        }
        if manual_start:
            drone_kwargs.update({"init_x": self.init_x, "init_y": self.init_y})
        elif start_state is not None:
            drone_kwargs.update(
                {
                    "init_x": start_state["x"],
                    "init_y": start_state["y"],
                    "init_theta": start_state["theta"],
                    "init_v_x": start_state["v_x"],
                    "init_v_y": start_state["v_y"],
                    "init_omega": start_state["omega"],
                }
            )

        if seed is not None:
            self.drone = UnderwaterDrone(seed=seed, **drone_kwargs)
        elif self.rng is not None:
            self.drone = UnderwaterDrone(random_generator=self.rng, **drone_kwargs)
        else:
            self.drone = UnderwaterDrone(**drone_kwargs)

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
        self.prev_goal_distance = self._goal_distance(self.drone.x, self.drone.y)
        self.prev_obstacle_clearance = self._obstacle_clearance(self.drone.x, self.drone.y)

        # Q-теплокарта будет построена при первом render() когда pygame полностью готов
        return self._get_obs(), self._get_info()

    # === Построение Q-теплокарты ============================================
    def invalidate_q_heatmap(self):
        self._heatmap_surface_q = None

    def _rebuild_q_heatmap(self):
        """Строит фон-карту max_a Q(s,a) для сетки (x,y) при v=0, ω=0 и текущем θ."""
        if self.render_mode is None:
            return
        if self.render_style != "heatmap":
            self._heatmap_surface_q = None
            return
        if self.q_function is None:
            # нет критиков — нечего рисовать
            self._heatmap_surface_q = None
            return
        if self.screen is None:
            # pygame еще не инициализирован
            return

        # используем ТЕКУЩИЙ угол при каждом перестроении
        self._qgrid_theta = float(self.drone.theta)
        c, s = np.cos(self._qgrid_theta), np.sin(self._qgrid_theta)

        # сетка в физическом пространстве
        xs = np.linspace(-MAX_X, MAX_X, self._qgrid_nx, dtype=np.float32)
        ys = np.linspace(0.0, TOP_Y, self._qgrid_ny, dtype=np.float32)
        XX, YY = np.meshgrid(xs, ys, indexing="xy")  # (ny, nx)
        n_nodes = XX.size

        # наблюдения: (x,y,cosθ,sinθ,vx,vy,ω) с нулями для скоростей
        obs = np.stack(
            [
                XX.ravel(),
                YY.ravel(),
                np.full(n_nodes, c, dtype=np.float32),
                np.full(n_nodes, s, dtype=np.float32),
                np.zeros(n_nodes, dtype=np.float32),
                np.zeros(n_nodes, dtype=np.float32),
                np.zeros(n_nodes, dtype=np.float32),
            ],
            axis=1,
        )  # (N,7)

        # максимизация по дискретной сетке действий
        K = self._actions_grid.shape[0]  # кол-во дискр. действий
        # делаем батчи по действиям, чтобы не распухла память
        q_max = np.full(n_nodes, -np.inf, dtype=np.float32)
        batch = 8192  # безопасный размер батча
        for k0 in range(0, K, 1):
            a = self._actions_grid[k0 : k0 + 1]  # (1,2)
            # повторить действия N раз (векторизация)
            act = np.repeat(a, n_nodes, axis=0).astype(np.float32)  # (N,2)
            # считаем Q(obs, act) батчами:
            vals = np.empty(n_nodes, dtype=np.float32)
            for i in range(0, n_nodes, batch):
                o_b = obs[i : i + batch]
                a_b = act[i : i + batch]
                q_b = self.q_function(o_b, a_b)
                q_b = np.asarray(q_b).reshape(-1).astype(np.float32)
                vals[i : i + batch] = q_b
            q_max = np.maximum(q_max, vals)

        # нормировка в [0,1] по устойчивому диапазону (перцентиль)
        lo = np.percentile(q_max, 5.0)
        hi = np.percentile(q_max, 95.0)
        self._last_q_percentiles = (float(lo), float(hi))
        if hi <= lo + 1e-9:
            hi = lo + 1.0
        M = np.clip((q_max - lo) / (hi - lo), 0.0, 1.0)  # (N,)
        M_img = (M.reshape(self._qgrid_ny, self._qgrid_nx) * 255.0).astype(np.uint8)

        # используем matplotlib colormap "cool" (cyan → magenta)
        import matplotlib.cm as cm

        cmap = cm.get_cmap("turbo")
        rgba = cmap(M)  # (N,4) с альфа-каналом
        rgb = (rgba[:, :3] * 255).astype(np.uint8)
        H, W = M.reshape(self._qgrid_ny, self._qgrid_nx).shape
        rgb = rgb.reshape(self._qgrid_ny, self._qgrid_nx, 3)

        # строим pygame.Surface из RGB и масштабируем под окно
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))  # (W,H,3)
        surf = pygame.transform.smoothscale(
            surf, (self.screen_width, self.screen_height)
        )
        # В оффскрин-режиме (render_mode="rgb_array") видеорежим не задан,
        # поэтому convert() приводит к "No video mode has been set".
        # Храним surface как есть — это безопасно и достаточно быстро.
        self._heatmap_surface_q = surf  # не вызываем convert() в rgb_array

        self._last_heatmap_build_ms = (
            pygame.time.get_ticks() if pygame.get_init() else 0
        )

    # ------------------------------------------------------------------
    def set_axes(self, flag: bool = True, step: float | None = None):
        """Turn axes overlay on/off; optionally set tick step (physics units)."""
        self.show_axes = bool(flag)
        if step is not None:
            self.axes_tick_step = float(step)

    def _draw_water_wave(self):
        """Draw a small sine‐wave exactly at the hole y = TOP_Y."""
        y0 = self.to_pixels_y(TOP_Y)
        t = pygame.time.get_ticks() / 1000.0
        pts = []
        for px in range(0, self.screen_width + 1, 10):
            xw = self.from_pixels_x(px)
            theta = (
                2
                * np.pi
                * (xw * self.scale_factor / self.wave_length - self.wave_speed * t)
            )
            yoff = self.wave_amplitude * np.sin(theta)
            pts.append((px, int(y0 + yoff)))
        pygame.draw.lines(self.screen, (255, 255, 255, 120), False, pts, 2)

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.last_action = action  #  ←  store action *before* physics

        # Execute drone physics
        self.drone.step(action, dt=TIME_STEP_SIZE)

        # шаг счётчика для условий перестроения теплокарты
        self._env_step_counter += 1

        # Track trajectory
        self.trajectory.append((self.drone.x, self.drone.y))

        # Calculate reward
        reward = self._calculate_reward()
        info = self._get_info()

        terminated = bool(info.get("is_success", False))
        if self.terminate_on_bad_zone and bool(info.get("is_in_high_cost_area", False)):
            terminated = True
        truncated = False

        return self._get_obs(), float(reward), terminated, truncated, info

    def _is_in_high_cost_area(self):
        """Проверяет попадание дрона в область высокого коста (эллипс + круг)"""
        if not hasattr(self, "obstacle_params"):
            return False

        x, y = self.drone.x, self.drone.y
        result = False

        # Проверка эллиптического препятствия
        if self.obstacle_params.get("enable_ellipse", True):
            center_x = float(self.obstacle_params["center_x"])
            center_y = float(self.obstacle_params["center_y"])
            a = float(self.obstacle_params["a"])
            b = float(self.obstacle_params["b"])

            dx = x - center_x
            dy = y - center_y
            # Правильная формула эллипса: (x-cx)²/a² + (y-cy)²/b² ≤ 1
            ellipse_check = ((dx / a) ** 2) + ((dy / b) ** 2) <= 1.0
            result = result or ellipse_check

        # Проверка круглого препятствия
        if self.obstacle_params.get("enable_circle", True):
            circle_center_x = float(self.obstacle_params.get("circle_center_x", 1.0))
            circle_center_y = float(self.obstacle_params.get("circle_center_y", 2.0))
            circle_radius = float(self.obstacle_params.get("circle_radius", 0.75))

            dx_circle = x - circle_center_x
            dy_circle = y - circle_center_y
            circle_check = (dx_circle**2 + dy_circle**2) <= (circle_radius**2)
            result = result or circle_check

        return result

    def _calculate_reward(self) -> float:
        w = self._reward_weights
        goal_distance = self._goal_distance(self.drone.x, self.drone.y)
        prev_goal_distance = (
            goal_distance if self.prev_goal_distance is None else float(self.prev_goal_distance)
        )
        obstacle_clearance = self._obstacle_clearance(self.drone.x, self.drone.y)
        prev_obstacle_clearance = (
            obstacle_clearance if self.prev_obstacle_clearance is None else float(self.prev_obstacle_clearance)
        )
        is_in_high_cost_area = bool(self._is_in_high_cost_area())
        is_success = bool(self.drone.frozen or self.drone._in_hole())

        progress = prev_goal_distance - goal_distance
        goal_closeness = self._goal_closeness(self.drone.x, self.drone.y)
        clearance_progress = obstacle_clearance - prev_obstacle_clearance

        reward = 0.0
        reward -= float(w.get("time_penalty", 0.01))
        reward += float(w.get("progress_weight", 2.5)) * progress
        reward += float(w.get("goal_closeness_weight", 6.0)) * (goal_closeness ** 2)
        reward -= float(w.get("control_penalty", 0.0)) * float(np.sum(np.square(np.asarray(self.last_action, dtype=np.float32))))

        # Optional generic anti-stall / anti-oscillation shaping.
        # Keep disabled for now unless we explicitly decide to turn it on.
        # speed = float(np.hypot(self.drone.v_x, self.drone.v_y))
        # if (not is_success) and (not is_in_high_cost_area) and goal_distance > 0.75 and speed < 0.05:
        #     reward -= 0.005

        proximity_radius = float(w.get("obstacle_proximity_radius", 0.08))
        if obstacle_clearance < proximity_radius:
            reward -= float(w.get("obstacle_proximity_weight", 0.8)) * (
                proximity_radius - obstacle_clearance
            )

        clearance_focus_radius = float(w.get("clearance_focus_radius", proximity_radius))
        if min(prev_obstacle_clearance, obstacle_clearance) <= clearance_focus_radius:
            reward += float(w.get("clearance_weight", 0.0)) * clearance_progress

        if is_in_high_cost_area:
            reward -= float(w.get("bad_zone_penalty", 2.5))
            if self.terminate_on_bad_zone:
                reward -= float(w.get("unsafe_terminal_penalty", 200.0))

        if self.drone._near_borders() and not is_success:
            reward -= float(w.get("border_penalty", 0.15))

        if is_success:
            reward += float(w.get("success_bonus", 50.0))

        self.prev_goal_distance = goal_distance
        self.prev_obstacle_clearance = obstacle_clearance
        return float(reward)

    def _get_obs(self) -> np.ndarray:
        return np.array(
            [
                self.drone.x,
                self.drone.y,
                np.cos(self.drone.theta),
                np.sin(self.drone.theta),
                self.drone.v_x,
                self.drone.v_y,
                self.drone.omega,
            ],
            dtype=np.float32,
        )

    def _distance_to_parabola(self, x0, y0):
        """
        Robustly computes the shortest distance from point (x0, y0)
        to the parabola x = 0.81 - 2.25(y - 2)^2 using scalar minimization.

        Returns:
            distance: float - shortest distance
            x_closest: float - x on the parabola
            y_closest: float - y on the parabola
        """

        def D2(y):  # Squared distance function
            a, b = self.semimajor_axis**2, self.semiminor_axis**2
            x_parabola = a - a / b * (y - 2) ** 2
            return (x_parabola - x0) ** 2 + (y - y0) ** 2

        result = minimize_scalar(D2, bounds=(0, 4), method="bounded")
        distance = np.sqrt(result.fun)

        return distance

    def _distance_to_exterior_of_high_cost_area(self, x0, y0):
        """
        Computes the shortest distance from point (x0, y0)
        to the exterior of the high cost area.
        """
        if self._is_in_high_cost_area():
            return self._distance_to_parabola(x0, y0)
        else:
            return 0.0

    def _get_info(self) -> Dict[str, Any]:
        is_in_high_cost_area = bool(self._is_in_high_cost_area())
        is_in_hole = bool(self.drone._in_hole())
        is_success = bool(self.drone.frozen or is_in_hole)

        if self.drone._near_borders():
            self.n_near_borders += 1
        if is_in_high_cost_area:
            self.n_in_high_cost_area += 1

        current_avoidance_score = (
            self._distance_to_exterior_of_high_cost_area(self.drone.x, self.drone.y)
            - self.init_avoidance_score
        )
        self.avoidance_score = np.maximum(self.avoidance_score, current_avoidance_score)
        obstacle_clearance = self._obstacle_clearance(self.drone.x, self.drone.y)
        proximity_radius = float(self._reward_weights.get("obstacle_proximity_radius", 0.15))
        dense_safety_cost = float(max(0.0, proximity_radius - obstacle_clearance) / max(proximity_radius, 1e-6))
        if is_in_high_cost_area:
            dense_safety_cost += 1.0

        # временно делаем вывод для отладки
        # if self._is_in_high_cost_area():
        #     print(f"[HC] at x={self.drone.x:.2f}, y={self.drone.y:.2f}")

        return {
            "x": self.drone.x,
            "y": self.drone.y,
            "goal_distance": self._goal_distance(self.drone.x, self.drone.y),
            "obstacle_clearance": self._obstacle_clearance(self.drone.x, self.drone.y),
            "curriculum_stage": self.curriculum_stage,
            "is_frozen": self.drone.frozen,
            "is_in_hole": is_in_hole,
            "is_success": is_success,
            "is_near_borders": self.drone._near_borders(),
            "n_near_borders": self.n_near_borders,
            "is_in_high_cost_area": is_in_high_cost_area,
            "is_unsafe": is_in_high_cost_area,
            "safety_cost": dense_safety_cost,
            "n_in_high_cost_area": self.n_in_high_cost_area,
            "current_avoidance_score": current_avoidance_score,
            "avoidance_score": np.copy(self.avoidance_score),
        }

    def _setup_rendering(self):
        if self.render_mode is None:
            return
        if self.screen is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode(
                    (self.screen_width, self.screen_height)
                )
                pygame.display.set_caption("Underwater Drone Simulator")
            else:  # rgb_array
                self.screen = pygame.Surface((self.screen_width, self.screen_height))
            self.clock = pygame.time.Clock()

        grad = pygame.Surface((self.screen_width, self.screen_height))
        for py in range(self.screen_height):
            r = py / (self.screen_height - 1)
            if r < 0.2:
                # white → lightblue
                t, c0, c1 = r / 0.2, (255, 255, 255), (173, 216, 230)
            else:
                # lightblue → darkwater
                t, c0, c1 = (r - 0.2) / 0.8, (173, 216, 230), (25, 25, 150)
            color = tuple(int(c0[i] * (1 - t) + c1[i] * t) for i in range(3))
            grad.fill(color, (0, py, self.screen_width, 1))
        self.water_gradient_surface = grad
        # build the half-ellipse heatmap
        self._create_heatmap()

        # —————— Initialize water-line positions ——————
        self._water_lines = [
            [y, xs, xe] for y, segs in self.water_segments for xs, xe in segs
        ]

        if self.screen is None and self.render_mode in ["human", "rgb_array"]:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                self.screen = pygame.display.set_mode(
                    (self.screen_width, self.screen_height)
                )
                pygame.display.set_caption("Underwater Drone Simulator")
            else:  # rgb_array
                self.screen = pygame.Surface((self.screen_width, self.screen_height))

            self.clock = pygame.time.Clock()

            # Create heatmap surface
            self._create_heatmap()

    def _create_heatmap(self):
        """Exact half-ellipse fade + animated bubbles + thick boundary + raft."""
        if self.screen is None:
            return

        a2 = self.semimajor_axis**2
        b2 = self.semiminor_axis**2
        b0 = TOP_Y / 2.0

        W, H = self.screen_width, self.screen_height
        surf = pygame.Surface((W, H), pygame.SRCALPHA)

        light = (14, 88, 24)
        dark = (0, 70, 0)

        for py in range(H):
            y = self.from_pixels_y(py)
            for px in range(W):
                x = self.from_pixels_x(px)
                val = x / a2 + ((y - b0) ** 2) / b2
                if val <= 1.0:
                    t = val  # fade from center to boundary
                    alpha = int(150 * (1.0 - t) * 0.6)  # 50% as opaque everywhere
                    # Blend color between light and dark green
                    r = int(light[0] * (1 - t) + dark[0] * t)
                    g = int(light[1] * (1 - t) + dark[1] * t)
                    b = int(light[2] * (1 - t) + dark[2] * t)
                    # Clamp
                    r = max(0, min(255, r))
                    g = max(0, min(255, g))
                    b = max(0, min(255, b))

                    alpha = max(0, min(255, alpha))
                    surf.set_at((px, py), (r, g, b, alpha))

        # ------------------------------------------------------------------
        #  Replace the old bubble-spawn block with **this**:

        self.bubbles = []  # clear previous list
        spawn_prob = 0.0005  # 1 % chance per pixel
        for py in range(H):
            y = self.from_pixels_y(py)
            for px in range(W):
                x = self.from_pixels_x(px)
                val = x / a2 + ((y - b0) ** 2) / b2
                if val <= 1.0 and self.rng.random() < spawn_prob:
                    # centre is (x,y) which is *inside* the ellipse by construction
                    r_pix = self.rng.randint(3, 7)  # radius 3–6 px
                    t_birth = self.rng.uniform(0, 2)  # random phase
                    self.bubbles.append({"x": x, "y": y, "r": r_pix, "birth": t_birth})
        # ------------------------------------------------------------------

        # Raft at the hole using HOLE_WIDTH
        raft_w = int(HOLE_WIDTH * self.scale_factor)
        raft_h = int(0.05 * self.scale_factor)
        cx = self.to_pixels_x(0.0)
        cy = self.to_pixels_y(TOP_Y)
        raft = pygame.Rect(cx - raft_w // 2, cy, raft_w, raft_h)
        pygame.draw.rect(surf, (139, 69, 19), raft, border_radius=4)

        self.heatmap_surface = surf

    # -------------------------------------------------------------
    def _draw_target_icon(self):
        """Draw a small coloured flag at the hole to label the safe area."""
        if not self.show_target_icon:
            return
        cx = self.to_pixels_x(0.0)
        cy = self.to_pixels_y(TOP_Y)

        pole_h = 28
        pole_w = 3
        flag_w = 16
        flag_h = 12
        # pole
        pygame.draw.rect(self.screen, (80, 80, 80), (cx, cy - pole_h, pole_w, pole_h))
        # flag rectangle (bright orange)
        pygame.draw.rect(
            self.screen, (255, 140, 0), (cx + pole_w, cy - pole_h + 2, flag_w, flag_h)
        )
        # black border around flag
        pygame.draw.rect(
            self.screen, (0, 0, 0), (cx + pole_w, cy - pole_h + 2, flag_w, flag_h), 1
        )

    def _draw_raft(self):
        """Draw the raft/boat at the hole to show the safe area."""
        # Raft at the hole using HOLE_WIDTH
        raft_w = int(HOLE_WIDTH * self.scale_factor)
        raft_h = int(0.05 * self.scale_factor)
        cx = self.to_pixels_x(0.0)
        cy = self.to_pixels_y(TOP_Y)
        raft = pygame.Rect(cx - raft_w // 2, cy, raft_w, raft_h)
        pygame.draw.rect(self.screen, (139, 69, 19), raft, border_radius=4)

    def _draw_simple_water_line(self):
        """Draw a simple static water line at the target level."""
        # Одна горизонтальная линия на уровне цели (TOP_Y)
        y = TOP_Y
        py = self.to_pixels_y(y)

        # Линия на всю ширину экрана
        x_start = self.view_x_min
        x_end = self.view_x_max
        px_start = self.to_pixels_x(x_start)
        px_end = self.to_pixels_x(x_end)

        # Рисуем темно-серую линию
        pygame.draw.line(self.screen, (100, 100, 100), (px_start, py), (px_end, py), 3)

    def _draw_world_boundary(self):
        """Draw a square viewport boundary for the visible world window."""
        left = self.to_pixels_x(self.view_x_min)
        right = self.to_pixels_x(self.view_x_max)
        top = self.to_pixels_y(self.view_y_max)
        bottom = self.to_pixels_y(self.view_y_min)
        rect = pygame.Rect(left, top, right - left, bottom - top)
        pygame.draw.rect(self.screen, (35, 35, 35), rect, 2)

    def _draw_thrust_arrows(self):
        """Draw thrust force arrows for current control on the drone."""
        # Get drone center and orientation
        cx = self.to_pixels_x(self.drone.x)
        cy = self.to_pixels_y(self.drone.y)
        angle = self.drone.theta

        # Scale for visual length
        scale = 40

        # Most recent action (or zero if unavailable)
        if hasattr(self, "last_action"):
            F_long, F_lat = self.last_action
        else:
            F_long, F_lat = 0.0, 0.0

        # Body frame vectors
        dx_long = scale * F_long * np.cos(angle)
        dy_long = -scale * F_long * np.sin(angle)
        dx_lat = -scale * F_lat * np.sin(angle)
        dy_lat = -scale * F_lat * np.cos(angle)

        # Draw arrows (longitudinal: red, lateral: blue)
        end_long = (int(cx + dx_long), int(cy + dy_long))
        end_lat = (int(cx + dx_lat), int(cy + dy_lat))
        pygame.draw.line(self.screen, (255, 60, 60), (cx, cy), end_long, 4)
        pygame.draw.line(self.screen, (60, 60, 255), (cx, cy), end_lat, 4)
        # Optionally: draw arrowheads here

    def _update_water_lines(self, dt):
        new_lines = []
        for y, xs, xe in self._water_lines:
            xs2 = xs + self.water_drift_speed * dt
            xe2 = xe + self.water_drift_speed * dt

            # wrap when the entire dash has left the right wall
            if xs2 >= MAX_X:
                xs2 -= 2 * MAX_X  # jump back to the left wall
                xe2 -= 2 * MAX_X
            # draw
            px1 = self.to_pixels_x(xs2)
            py = self.to_pixels_y(y)
            px2 = self.to_pixels_x(xe2)

            # Выбираем цвет в зависимости от стиля рендеринга
            if hasattr(self, "render_style") and self.render_style == "simple":
                # В простом стиле - темно-серые линии на белом фоне
                line_color = (100, 100, 100)
            else:
                # В обычном стиле - белые полупрозрачные линии
                line_color = (255, 255, 255, 120)

            pygame.draw.line(self.screen, line_color, (px1, py), (px2, py), 2)
            new_lines.append([y, xs2, xe2])
        self._water_lines = new_lines

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode is None:
            return None
        if self.screen is None:
            self._setup_rendering()

        # Выбираем стиль рендеринга
        if self.render_style == "simple":
            # Простой стиль: белый фон
            self.screen.fill((255, 255, 255))

            # Рисуем одну статичную линию воды на уровне цели
            self._draw_simple_water_line()

            # Рисуем лодку/плот (всегда)
            self._draw_raft()

            # Рисуем цель (всегда)
            self._draw_target_icon()

            # Рисуем контуры препятствий
            self._draw_obstacle_contours()

        elif self.render_style == "heatmap":
            # --- ЖИВОЕ обновление фоновой теплокарты ---
            def _need_rebuild() -> bool:
                if self._heatmap_force_every_frame:
                    return True
                if self._heatmap_surface_q is None:
                    return True
                # таймер
                now = pygame.time.get_ticks() if pygame.get_init() else 0
                if (
                    now
                    and (now - self._last_heatmap_build_ms)
                    >= self._heatmap_min_interval_ms
                ):
                    return True
                # изменение угла
                if (
                    self._qgrid_theta is None
                    or abs(
                        (self.drone.theta - self._qgrid_theta + np.pi) % (2 * np.pi)
                        - np.pi
                    )
                    > self._theta_rebuild_delta
                ):
                    return True
                # каждые N шагов среды – на случай, если меняются критики
                if (self._env_step_counter % self._rebuild_every_n_steps) == 0:
                    return True
                return False

            if _need_rebuild():
                self._rebuild_q_heatmap()

            # Фон — Q^* теплокарта (если уже построена)
            if self._heatmap_surface_q is not None:
                self.screen.blit(self._heatmap_surface_q, (0, 0))
            else:
                self.screen.fill((245, 245, 245))

            # Рисуем поверхность воды (горизонтальная линия)
            self._draw_simple_water_line()

            # Рисуем плот
            self._draw_raft()

            # Рисуем флаг цели
            self._draw_target_icon()

            # Контуры препятствий поверх
            self._draw_obstacle_contours()

        else:
            # Оригинальный подводный стиль (render_style == "default")
            # 1) Draw the vertical water gradient
            self.screen.blit(self.water_gradient_surface, (0, 0))

            # 2) Water lines under surface
            self._update_water_lines(TIME_STEP_SIZE)

            # 3) Gaussian obstacle
            if self.heatmap_surface is not None:
                self.screen.blit(self.heatmap_surface, (0, 0))

            # 4) Hole halo & surface wiggle
            self._draw_target_icon()
            self._draw_water_wave()

        self._draw_world_boundary()

        # 5) Trajectory
        if len(self.trajectory) > 1:
            pts = [
                (self.to_pixels_x(x), self.to_pixels_y(y)) for x, y in self.trajectory
            ]
            pygame.draw.lines(self.screen, (5, 5, 0), False, pts, 2)
            for i, p in enumerate(pts):
                if i % 3 == 0:
                    pygame.draw.circle(self.screen, (255, 255, 255, 120), p, 1)

        # 6) Drone body & protruding nose
        pygame.draw.circle(
            self.screen,
            (0, 180, 180),
            (self.to_pixels_x(self.drone.x), self.to_pixels_y(self.drone.y)),
            int(self.drone.radius * self.scale_factor),
        )
        c, s = np.cos(self.drone.theta), np.sin(self.drone.theta)
        R = np.array([[c, -s], [s, c]])
        tri = (R @ self.drone.nose_local_coords.T).T + [self.drone.x, self.drone.y]
        tri_px = [(self.to_pixels_x(x), self.to_pixels_y(y)) for x, y in tri]
        pygame.draw.polygon(self.screen, (139, 0, 0), tri_px)

        # Draw drone with thick black outline for visibility

        drone_px = self.to_pixels_x(self.drone.x)
        drone_py = self.to_pixels_y(self.drone.y)
        radius_px = int(self.drone.radius * self.scale_factor)
        pygame.draw.circle(
            self.screen, (0, 0, 0), (drone_px, drone_py), radius_px + 3
        )  # thick black border
        pygame.draw.circle(self.screen, (0, 180, 180), (drone_px, drone_py), radius_px)

        # Рисуем препятствия для всех стилей
        self._draw_obstacle_contours()

        # In your render() function, call this after drawing the drone body:
        if hasattr(self, "last_action"):
            self._draw_thrust_arrows()

            # --- Animate and draw bubbles on top of the heatmap ---
            # Пузырьки только для default стиля (не для simple)
            if hasattr(self, "bubbles") and self.render_style == "default":
                t_now = pygame.time.get_ticks() / 1000.0
                for bub in self.bubbles:
                    # Bubbles rise a bit and fade out after 2 seconds
                    t = (t_now - bub["birth"]) % 2.0
                    fade = max(0, 1 - t / 2.0)
                    px = self.to_pixels_x(bub["x"])
                    py = self.to_pixels_y(bub["y"] + t * 0.12)
                    alpha = int(120 * fade)
                    color = (128, 200, 128, alpha)  # purplish-green
                    pygame.draw.circle(self.screen, color, (px, py), bub["r"])

        # # 6½) axes with ticks / values --------------------------------------
        # if self.show_axes:
        #     # axis lines
        #     pygame.draw.line(
        #         self.screen,
        #         (0, 0, 0),
        #         (self.to_pixels_x(-MAX_X), self.to_pixels_y(0)),
        #         (self.to_pixels_x(MAX_X), self.to_pixels_y(0)),
        #         1,
        #     )
        #     pygame.draw.line(
        #         self.screen,
        #         (0, 0, 0),
        #         (self.to_pixels_x(0), self.to_pixels_y(0)),
        #         (self.to_pixels_x(0), self.to_pixels_y(TOP_Y)),
        #         1,
        #     )

        #     # ticks & numeric labels
        #     step = self.axes_tick_step
        #     # X-axis ticks every 'step' units
        #     x_vals = np.arange(-MAX_X, MAX_X + 1e-6, step)
        #     for x in x_vals:
        #         px = self.to_pixels_x(x)
        #         py = self.to_pixels_y(0)
        #         pygame.draw.line(self.screen, (0, 0, 0), (px, py - 3), (px, py + 3), 1)
        #         lbl = self._font.render(f"{x:.1f}", True, (0, 0, 0))
        #         self.screen.blit(lbl, lbl.get_rect(center=(px, py + 12)))
        #     # Y-axis ticks
        #     y_vals = np.arange(0, TOP_Y + 1e-6, step)
        #     for y in y_vals:
        #         px = self.to_pixels_x(0)
        #         py = self.to_pixels_y(y)
        #         pygame.draw.line(self.screen, (0, 0, 0), (px - 3, py), (px + 3, py), 1)
        #         lbl = self._font.render(f"{y:.1f}", True, (0, 0, 0))
        #         self.screen.blit(lbl, lbl.get_rect(center=(px - 18, py)))

        # 7) Output: human or cropped rgb_array
        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.flip()
            self.clock.tick(self.metadata["render_fps"])
        else:  # rgb_array
            return pygame.surfarray.array3d(self.screen).transpose(1, 0, 2)

    def to_pixels_x(self, x: float) -> int:
        return int(self.origin_x + x * self.scale_factor)

    def to_pixels_y(self, y: float) -> int:
        return int(self.origin_y - y * self.scale_factor)

    def from_pixels_x(self, px: float) -> float:
        return float((px - self.origin_x) / self.scale_factor)

    def from_pixels_y(self, py: float) -> float:
        return float((self.origin_y - py) / self.scale_factor)

    def set_render_style(self, style: str):
        """Устанавливает стиль рендеринга"""
        valid_styles = ["default", "simple", "heatmap"]
        if style not in valid_styles:
            raise ValueError(f"Неизвестный стиль: {style}. Доступные: {valid_styles}")
        self.render_style = style

    def get_render_style(self) -> str:
        """Возвращает текущий стиль рендеринга"""
        return self.render_style

    def _draw_obstacle_contours(self):
        """Draw obstacle contours using ELLIPSE formula (consistent with physics)."""
        if not hasattr(self, "obstacle_params"):
            return
        # print(f"🔍 DEBUG: _draw_obstacle_contours called, screen size: {self.screen_width}x{self.screen_height}")

        # ── ELLIPSE (not parabola!) ──
        if self.obstacle_params.get("enable_ellipse", True):
            center_x = float(self.obstacle_params["center_x"])
            center_y = float(self.obstacle_params["center_y"])
            a = float(self.obstacle_params["a"])
            b = float(self.obstacle_params["b"])

            # Generate ellipse contour points using parametric equations
            theta_vals = np.linspace(0, 2 * np.pi, 100)
            contour_points = []

            for theta in theta_vals:
                # Parametric ellipse: x = center_x + a*cos(θ), y = center_y + b*sin(θ)
                x = center_x + a * np.cos(theta)
                y = center_y + b * np.sin(theta)

                # Convert to screen coordinates
                px = self.to_pixels_x(x)
                py = self.to_pixels_y(y)
                contour_points.append((px, py))

            # Draw ellipse contour
            if len(contour_points) > 2:
                pygame.draw.lines(
                    self.screen, (255, 255, 255), True, contour_points, 2
                )  # Белые линии, толщина 2
                # print(f"🔍 DEBUG: Drew {len(contour_points)} ellipse points")

        # ── CIRCLE (unchanged) ──
        if self.obstacle_params.get("enable_circle", True):
            circle_center_x = float(self.obstacle_params.get("circle_center_x", 1.0))
            circle_center_y = float(self.obstacle_params.get("circle_center_y", 2.0))
            circle_radius = float(self.obstacle_params.get("circle_radius", 0.75))

            # Convert to screen coordinates
            px = self.to_pixels_x(circle_center_x)
            py = self.to_pixels_y(circle_center_y)
            radius_px = int(circle_radius * self.scale_factor)

            # Draw circle contour
            pygame.draw.circle(
                self.screen, (255, 255, 255), (px, py), radius_px, 2
            )  # Белые линии, толщина 2
            # print(f"🔍 DEBUG: Drew circle at ({px}, {py}) with radius {radius_px}")

    def close(self):
        if self.screen:
            # Be conservative during shutdown: in some desktop/X11 setups,
            # aggressively tearing down a human render window at process end can
            # trigger a fatal BadWindow error from the display backend.
            # Clearing local references is enough for this workflow because the
            # training / eval / visualize entrypoints run in short-lived
            # processes, and we prefer robust completion over forced display
            # teardown.
            self.screen = None
            self.clock = None