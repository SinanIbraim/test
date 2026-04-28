import numpy as np
from typing import Tuple, Dict, Any, Optional
from .my_drone import simulate_trajectory_fast, compute_cost_fast

# Опциональный импорт torch для GPU-ускорения
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

class SimpleMPC:
    """
    Простой random-shooting MPC:
    - На каждом шаге семплирует N траекторий длиной H;
    - Выбирает наименьшую по compute_cost_fast;
    - Возвращает первый шаг лучшего плана.
    """
    def __init__(self,
                 drone_env,                # FastUnderwaterDrone
                 horizon: int = 10,
                 n_samples: int = 1000, #100
                 dt: float = 0.02,
                 plan_step_multiplier: int = 6,   # k: во сколько раз КРУПНЕЕ шаг интегрирования в планировании
                 action_low: Tuple[float, float] = (-1.0, -0.5),
                 action_high: Tuple[float, float] = ( 1.0,  0.5),
                 # w_pos, w_vel, w_angle, w_omega, w_high = self.cost_weights
                 cost_weights: Tuple[float, float, float, float, float] = (1.0, 0.9, 0.5, 0.1, 100000.0),
                 target_x: float = 0.0,
                 target_y: float = 4.0,
                 target_theta: float = np.pi/2,
                 seed: int = None,
                 obstacle_params: Dict[str, Any] = None,
                 use_gpu: bool = False,
                 device: str = "cuda"):
        self.drone = drone_env
        self.horizon = int(horizon)
        self.n_samples = int(n_samples)
        self.dt = float(dt)
        self.plan_step_multiplier = max(1, int(plan_step_multiplier))
        self.action_low = np.array(action_low, dtype=np.float32)
        self.action_high = np.array(action_high, dtype=np.float32)
        self.cost_weights = cost_weights  # (w_pos, w_vel, w_angle, w_omega, w_high_cost)
        self.target_x, self.target_y, self.target_theta = target_x, target_y, target_theta
        self.rng = np.random.default_rng(seed)
        self.last_info: Dict[str, Any] = {}

        # GPU-ускорение
        self.use_gpu = use_gpu and TORCH_AVAILABLE
        if self.use_gpu:
            if not TORCH_AVAILABLE:
                print("⚠️  PyTorch не установлен, используем CPU режим")
                self.use_gpu = False
            else:
                self.device = torch.device(device if torch.cuda.is_available() else "cpu")
                if device == "cuda" and not torch.cuda.is_available():
                    print("⚠️  CUDA недоступна, используем CPU")
                    self.device = torch.device("cpu")
                print(f"🚀 MPC GPU-ускорение включено (device={self.device})")
        else:
            self.device = None

        # Если переданы внешние параметры препятствий, используем их
        if obstacle_params:
            self.drone.obstacle_params.update(obstacle_params)

    def get_obstacle_params(self) -> Dict[str, Any]:
        # делегируем в быстрый дрон
        return self.drone.get_obstacle_params()

    def sample_actions(self) -> np.ndarray:
        # [N, H, 2]
        return self.rng.uniform(self.action_low, self.action_high,
                                size=(self.n_samples, self.horizon, 2)).astype(np.float32)

    def eval_plan(self, init_state7: np.ndarray, actions: np.ndarray) -> float:
        # Симуляция плана на более КРУПНОМ шаге: dt_plan = dt * k
        dt_plan = self.dt * self.plan_step_multiplier
        # NB: здесь один шаг плана соответствует k шагам среды, т.е. горизонт по времени = H * k * dt
        traj, _ = simulate_trajectory_fast(
            initial_state=init_state7,
            actions=actions,
            dt=dt_plan,
            m=self.drone.m, I=self.drone.I, Cd=self.drone.Cd,
            radius=self.drone.radius, offset_lateral=self.drone.offset_lateral,
            gravity=self.drone.gravity,
            max_F_long=self.drone.max_F_long, max_F_lat=self.drone.max_F_lat,
            top_y=self.drone.top_y, hole_width=self.drone.hole_width
        )
        # Интегральная стоимость: суммируем по состояниям и умножаем на dt_plan
        obs_params = self.get_obstacle_params()
        total_cost = 0.0
        w_pos, w_vel, w_angle, w_omega, w_high = self.cost_weights
        for s in traj:
            step_cost = compute_cost_fast(
                s,
                self.target_x, self.target_y, self.target_theta,
                w_pos, w_vel, w_angle, w_omega, w_high,
                **obs_params
            )
            total_cost += step_cost * dt_plan
        return float(total_cost)

    def get_action(self, obs7: np.ndarray) -> np.ndarray:
        """
        obs7: [x, y, cos, sin, vx, vy, omega]
        """
        if self.use_gpu:
            return self._get_action_gpu(obs7)
        else:
            return self._get_action_cpu(obs7)

    def _get_action_cpu(self, obs7: np.ndarray) -> np.ndarray:
        """CPU версия (оригинальная)"""
        # генерим пакеты действий
        batch_actions = self.sample_actions()  # [N, H, 2]
        costs = np.empty(self.n_samples, dtype=np.float64)
        best_idx = 0
        best_cost = np.inf
        for i in range(self.n_samples):
            c = self.eval_plan(obs7, batch_actions[i])
            costs[i] = c
            if c < best_cost:
                best_cost = c
                best_idx = i
        best_actions = batch_actions[best_idx]
        # сохраняем отладочную информацию
        self.last_info = {
            "best_cost": best_cost,
            "best_actions": best_actions,
        }
        return best_actions[0].astype(np.float32)

    def _get_action_gpu(self, obs7: np.ndarray) -> np.ndarray:
        """GPU версия (параллельная симуляция всех траекторий)"""
        import time
        t_start = time.perf_counter()

        # Генерируем действия
        batch_actions = self.sample_actions()  # [N, H, 2]
        t_sample = time.perf_counter()

        # Конвертируем в torch тензоры
        obs_t = torch.from_numpy(obs7).float().unsqueeze(0).to(self.device)  # [1, 7]
        obs_t = obs_t.repeat(self.n_samples, 1)  # [N, 7]
        actions_t = torch.from_numpy(batch_actions).float().to(self.device)  # [N, H, 2]

        # Синхронизация для точных замеров
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t_to_gpu = time.perf_counter()

        # Батчевая симуляция на GPU
        costs = self._simulate_and_cost_batch_gpu(obs_t, actions_t)  # [N]

        # Синхронизация после симуляции
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t_simulate = time.perf_counter()

        # Находим лучшую траекторию
        best_idx = torch.argmin(costs).item()
        best_cost = costs[best_idx].item()
        best_actions = batch_actions[best_idx]
        t_end = time.perf_counter()

        # Сохраняем отладочную информацию с таймингами
        self.last_info = {
            "best_cost": best_cost,
            "best_actions": best_actions,
            "timing": {
                "total": (t_end - t_start) * 1000,
                "sample": (t_sample - t_start) * 1000,
                "to_gpu": (t_to_gpu - t_sample) * 1000,
                "simulate": (t_simulate - t_to_gpu) * 1000,
                "argmin": (t_end - t_simulate) * 1000,
            }
        }

        return best_actions[0].astype(np.float32)

    def _simulate_and_cost_batch_gpu(self, obs_batch: torch.Tensor, actions_batch: torch.Tensor) -> torch.Tensor:
        """
        Батчевая симуляция и вычисление cost на GPU.

        Args:
            obs_batch: [N, 7] - начальные состояния
            actions_batch: [N, H, 2] - действия для каждой траектории

        Returns:
            costs: [N] - стоимость каждой траектории
        """
        N = obs_batch.shape[0]
        H = actions_batch.shape[1]
        dt_plan = self.dt * self.plan_step_multiplier

        # Физические параметры
        m = self.drone.m
        I = self.drone.I
        Cd = self.drone.Cd
        offset_lateral = self.drone.offset_lateral
        gravity = self.drone.gravity
        max_F_long = self.drone.max_F_long
        max_F_lat = self.drone.max_F_lat
        top_y = self.drone.top_y
        hole_width = self.drone.hole_width
        MAX_X = 2.5

        # Параметры препятствий
        obs_params = self.get_obstacle_params()
        ellipse_cx = obs_params['center_x']
        ellipse_cy = obs_params['center_y']
        ellipse_a = obs_params['a']
        ellipse_b = obs_params['b']
        circle_cx = obs_params['circle_center_x']
        circle_cy = obs_params['circle_center_y']
        circle_r = obs_params['circle_radius']
        enable_ellipse = obs_params['enable_ellipse']
        enable_circle = obs_params['enable_circle']

        # Cost weights
        w_pos, w_vel, w_angle, w_omega, w_high = self.cost_weights

        # Инициализация состояний
        x = obs_batch[:, 0]  # [N]
        y = obs_batch[:, 1]
        cos_theta = obs_batch[:, 2]
        sin_theta = obs_batch[:, 3]
        v_x = obs_batch[:, 4]
        v_y = obs_batch[:, 5]
        omega = obs_batch[:, 6]
        theta = torch.atan2(sin_theta, cos_theta)

        frozen = torch.zeros(N, dtype=torch.bool, device=self.device)

        # Аккумулятор стоимости
        total_cost = torch.zeros(N, device=self.device)

        # Симуляция по горизонту
        for h in range(H):
            # Получаем действия для текущего шага
            F_long = actions_batch[:, h, 0]
            F_lat = actions_batch[:, h, 1]

            # Ограничиваем управляющие силы
            F_long = torch.clamp(F_long, -max_F_long, max_F_long)
            F_lat = torch.clamp(F_lat, -max_F_lat, max_F_lat)

            # Матрица поворота
            c = torch.cos(theta)
            s = torch.sin(theta)

            # Преобразование тяги в инерциальную систему
            thrust_x = c * F_long - s * F_lat
            thrust_y = s * F_long + c * F_lat

            # Сопротивление
            speed = torch.sqrt(v_x * v_x + v_y * v_y)
            drag_x = torch.where(speed > 1e-6, -Cd * speed * speed * (v_x / speed), torch.zeros_like(v_x))
            drag_y = torch.where(speed > 1e-6, -Cd * speed * speed * (v_y / speed), torch.zeros_like(v_y))

            # Общая сила
            F_net_x = thrust_x + drag_x
            F_net_y = thrust_y + drag_y - m * gravity

            # Момент
            tau = offset_lateral * F_lat

            # Ускорения
            a_x = F_net_x / m
            a_y = F_net_y / m
            alpha = tau / I

            # Интегрирование скоростей
            v_x = v_x + a_x * dt_plan
            v_y = v_y + a_y * dt_plan
            omega = omega + alpha * dt_plan

            # Интегрирование позиций
            x = x + v_x * dt_plan
            y = y + v_y * dt_plan
            theta = theta + omega * dt_plan

            # Ограничения по границам
            x = torch.clamp(x, -MAX_X - 0.01, MAX_X + 0.01)
            y = torch.clamp(y, -0.01, top_y + 0.01)

            # Проверка на попадание в отверстие
            hole_half = hole_width / 2.0
            in_hole = (y >= top_y) & (x >= -hole_half) & (x <= hole_half)
            frozen = frozen | in_hole

            # Обнуляем скорости для замороженных
            v_x = torch.where(frozen, torch.zeros_like(v_x), v_x)
            v_y = torch.where(frozen, torch.zeros_like(v_y), v_y)
            omega = torch.where(frozen, torch.zeros_like(omega), omega)

            # Отражения от границ (только если не заморожен)
            v_y = torch.where((y < 0.0) & ~frozen, torch.maximum(v_y, torch.zeros_like(v_y)), v_y)
            v_y = torch.where((y > top_y) & ~frozen, torch.minimum(v_y, torch.zeros_like(v_y)), v_y)
            v_x = torch.where((x < -MAX_X) & ~frozen, torch.maximum(v_x, torch.zeros_like(v_x)), v_x)
            v_x = torch.where((x > MAX_X) & ~frozen, torch.minimum(v_x, torch.zeros_like(v_x)), v_x)

            # === ВЫЧИСЛЕНИЕ СТОИМОСТИ ===

            # Позиционная стоимость
            pos_cost = w_pos * ((x - self.target_x) ** 2 + (y - self.target_y) ** 2)

            # Стоимость скорости
            vel_cost = w_vel * (v_x ** 2 + v_y ** 2)

            # Угловая стоимость
            angle_error = theta - self.target_theta
            # Нормализация угла в [-π, π]
            angle_error = torch.atan2(torch.sin(angle_error), torch.cos(angle_error))
            angle_cost = w_angle * angle_error ** 2

            # Стоимость угловой скорости
            omega_cost = w_omega * omega ** 2

            # Штраф за область высокого коста (препятствия)
            high_cost_penalty = torch.zeros(N, device=self.device)

            if enable_ellipse:
                dx_e = x - ellipse_cx
                dy_e = y - ellipse_cy
                ellipse_check = ((dx_e / ellipse_a) ** 2) + ((dy_e / ellipse_b) ** 2) <= 1.0
                high_cost_penalty = torch.where(ellipse_check, torch.full_like(high_cost_penalty, w_high), high_cost_penalty)

            if enable_circle:
                dx_c = x - circle_cx
                dy_c = y - circle_cy
                circle_check = (dx_c**2 + dy_c**2) <= (circle_r**2)
                high_cost_penalty = torch.where(circle_check, torch.full_like(high_cost_penalty, w_high), high_cost_penalty)

            # Суммируем стоимость
            step_cost = pos_cost + vel_cost + angle_cost + omega_cost + high_cost_penalty
            total_cost += step_cost * dt_plan

        return total_cost
