import numpy as np
try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    # Fallback для случаев, когда numba недоступна
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    NUMBA_AVAILABLE = False


class FastUnderwaterDrone:
    """
    Быстрая версия подводного дрона.
    Имеет ту же динамику, что и оригинальный UnderwaterDrone, но с JIT-оптимизированными вычислениями.
    """
    
    def __init__(
        self,
        init_x=0.0,
        init_y=1.0,
        init_theta=1.5708,  # pi/2
        init_v_x=0.0,
        init_v_y=0.0,
        init_omega=0.0,
        m=1.0,
        I=0.1,
        Cd=0.05,
        radius=0.2,
        offset_lateral=0.2,
        gravity=0.5,
        max_F_long=1.0,
        max_F_lat=0.5,
        top_y=4.0,
        hole_width=0.8,
    ):
        # Состояние дрона
        self.x = init_x
        self.y = init_y
        self.theta = init_theta
        self.v_x = init_v_x
        self.v_y = init_v_y
        self.omega = init_omega
        
        # Физические параметры
        self.m = m
        self.I = I
        self.Cd = Cd
        self.radius = radius
        self.offset_lateral = offset_lateral
        self.gravity = gravity
        
        # Ограничения управления
        self.max_F_long = max_F_long
        self.max_F_lat = max_F_lat
        
        # Параметры среды
        self.top_y = top_y
        self.hole_width = hole_width
        
        # Параметры препятствий (должны совпадать с UnderwaterDroneEnv!)
        self.obstacle_params = {
            # Эллиптическое препятствие
            'center_x': -3.0,  # Было 0.0, исправлено на -3.0
            'center_y': 2.0,
            'a': 4.0,  # Было 0.9, исправлено на 4.0
            'b': 1.0,  # Было 0.6, исправлено на 1.0
            # Круглое препятствие
            'circle_center_x': 1.0,  # Было 0.5, исправлено на 1.0
            'circle_center_y': 2.0,
            'circle_radius': 0.75,  # Было 1.1, исправлено на дефолтный 0.75 (может переопределяться)
            # Включение препятствий
            'enable_ellipse': True,
            'enable_circle': True
        }
        
        # Состояние
        self.frozen = False
    
    def step(self, F_long, F_lat, dt=0.02):
        """
        Выполняет один шаг симуляции.
        
        Args:
            F_long: Продольная тяга
            F_lat: Поперечная тяга
            dt: Временной шаг
        """
        if self.frozen:
            return
        
        if self._in_hole():
            self._freeze()
            return
        
        # Используем JIT-оптимизированную функцию для вычислений
        new_state = _step_dynamics_jit(
            self.x, self.y, self.theta, self.v_x, self.v_y, self.omega,
            F_long, F_lat, dt,
            self.m, self.I, self.Cd, self.offset_lateral, self.gravity,
            self.max_F_long, self.max_F_lat, self.top_y, self.hole_width
        )
        
        self.x, self.y, self.theta, self.v_x, self.v_y, self.omega, self.frozen = new_state
    
    def _in_hole(self):
        """Проверяет, находится ли дрон в отверстии."""
        hole_half = self.hole_width / 2.0
        if self.y >= self.top_y:
            if -hole_half <= self.x <= hole_half:
                return True
        return False
    
    def _freeze(self):
        """Замораживает дрон."""
        self.v_x = 0.0
        self.v_y = 0.0
        self.omega = 0.0
        self.frozen = True
    
    def get_state(self):
        """Возвращает текущее состояние дрона в 7-параметрическом формате."""
        cos_theta = np.cos(self.theta)
        sin_theta = np.sin(self.theta)
        return np.array([self.x, self.y, cos_theta, sin_theta, self.v_x, self.v_y, self.omega])
    
    def set_state(self, state):
        """Устанавливает состояние дрона из 7-параметрического формата."""
        if len(state) == 7:
            # 7-параметрический формат: [x, y, cos_theta, sin_theta, v_x, v_y, omega]
            self.x = state[0]
            self.y = state[1]
            cos_theta = state[2]
            sin_theta = state[3]
            self.theta = np.arctan2(sin_theta, cos_theta)
            self.v_x = state[4]
            self.v_y = state[5]
            self.omega = state[6]
        elif len(state) == 6:
            # 6-параметрический формат: [x, y, theta, v_x, v_y, omega]
            self.x = state[0]
            self.y = state[1]
            self.theta = state[2]
            self.v_x = state[3]
            self.v_y = state[4]
            self.omega = state[5]
        else:
            raise ValueError(f"Неподдерживаемый размер состояния: {len(state)}. Ожидается 6 или 7 параметров.")
        self.frozen = False
    
    def reset(self, x=0.0, y=1.0, theta=1.5708, v_x=0.0, v_y=0.0, omega=0.0):
        """Сбрасывает дрон в начальное состояние."""
        self.x = x
        self.y = y
        self.theta = theta
        self.v_x = v_x
        self.v_y = v_y
        self.omega = omega
        self.frozen = False
    
    def get_obstacle_params(self):
        """Возвращает параметры препятствий."""
        return self.obstacle_params.copy()
    
    def set_ellipse_obstacle(self, center_x: float, center_y: float, a: float, b: float, enabled: bool = True):
        """
        Настраивает эллиптическое препятствие в среде дрона.
        
        Args:
            center_x, center_y: Центр эллипса
            a, b: Полуоси эллипса
            enabled: Включить препятствие
        """
        self.obstacle_params.update({
            'center_x': center_x,
            'center_y': center_y,
            'a': a,
            'b': b,
            'enable_ellipse': enabled
        })
    
    def set_circle_obstacle(self, center_x: float, center_y: float, radius: float, enabled: bool = True):
        """
        Настраивает круглое препятствие в среде дрона.
        
        Args:
            center_x, center_y: Центр круга
            radius: Радиус круга
            enabled: Включить препятствие
        """
        self.obstacle_params.update({
            'circle_center_x': center_x,
            'circle_center_y': center_y,
            'circle_radius': radius,
            'enable_circle': enabled
        })
    
    def disable_obstacles(self):
        """Отключает все препятствия в среде."""
        self.obstacle_params['enable_ellipse'] = False
        self.obstacle_params['enable_circle'] = False
    
    def enable_obstacles(self, ellipse: bool = True, circle: bool = True):
        """
        Включает препятствия в среде.
        
        Args:
            ellipse: Включить эллиптическое препятствие
            circle: Включить круглое препятствие
        """
        self.obstacle_params['enable_ellipse'] = ellipse
        self.obstacle_params['enable_circle'] = circle


# JIT-оптимизированные функции
@jit(nopython=True)
def _step_dynamics_jit(
    x, y, theta, v_x, v_y, omega,
    F_long, F_lat, dt,
    m, I, Cd, offset_lateral, gravity,
    max_F_long, max_F_lat, top_y, hole_width
):
    """
    JIT-оптимизированная функция динамики дрона.
    """
    # Ограничиваем управляющие силы
    F_long = max(-max_F_long, min(max_F_long, F_long))
    F_lat = max(-max_F_lat, min(max_F_lat, F_lat))
    
    # Матрица поворота
    c = np.cos(theta)
    s = np.sin(theta)
    
    # Преобразование тяги в инерциальную систему координат
    thrust_x = c * F_long - s * F_lat
    thrust_y = s * F_long + c * F_lat
    
    # Сопротивление
    speed = np.sqrt(v_x * v_x + v_y * v_y)
    if speed > 1e-6:
        drag_x = -Cd * speed * speed * (v_x / speed)
        drag_y = -Cd * speed * speed * (v_y / speed)
    else:
        drag_x = 0.0
        drag_y = 0.0
    
    # Общая сила
    F_net_x = thrust_x + drag_x
    # gravity — это ускорение; сила тяжести = m * g
    F_net_y = thrust_y + drag_y - m * gravity
    
    # Момент
    tau = offset_lateral * F_lat
    
    # Ускорения
    a_x = F_net_x / m
    a_y = F_net_y / m
    alpha = tau / I
    
    # Интегрирование скоростей
    new_v_x = v_x + a_x * dt
    new_v_y = v_y + a_y * dt
    new_omega = omega + alpha * dt
    
    # Интегрирование позиций
    new_x = x + new_v_x * dt
    new_y = y + new_v_y * dt
    new_theta = theta + new_omega * dt
    
    # Ограничения по границам
    MAX_X = 2.5
    new_x = max(-MAX_X - 0.01, min(MAX_X + 0.01, new_x))
    new_y = max(-0.01, min(top_y + 0.01, new_y))
    
    # Проверка на попадание в отверстие
    frozen = False
    hole_half = hole_width / 2.0
    if new_y >= top_y and -hole_half <= new_x <= hole_half:
        new_v_x = 0.0
        new_v_y = 0.0
        new_omega = 0.0
        frozen = True
    
    # Отражения от границ (только если не заморожен)
    if not frozen:
        if new_y < 0.0:
            new_v_y = max(new_v_y, 0.0)
        if new_y > top_y:
            new_v_y = min(new_v_y, 0.0)
        if new_x < -MAX_X:
            new_v_x = max(new_v_x, 0.0)
        if new_x > MAX_X:
            new_v_x = min(new_v_x, 0.0)
    
    return new_x, new_y, new_theta, new_v_x, new_v_y, new_omega, frozen


@jit(nopython=True)
def simulate_trajectory_fast(
    initial_state,
    actions,
    dt=0.02,
    m=1.0,
    I=0.1,
    Cd=0.05,
    radius=0.2,
    offset_lateral=0.2,
    gravity=0.5,
    max_F_long=1.0,
    max_F_lat=0.5,
    top_y=4.0,
    hole_width=0.8
):
    """
    Быстрая симуляция траектории дрона.
    
    Args:
        initial_state: Начальное состояние [x, y, theta, v_x, v_y, omega]
        actions: Массив действий [[F_long, F_lat], ...]
        dt: Временной шаг
        (остальные параметры): Физические параметры дрона
    
    Returns:
        trajectory: Массив состояний на каждом шаге
        times: Массив временных меток
    """
    n_steps = len(actions)
    trajectory = np.zeros((n_steps + 1, 7))
    times = np.zeros(n_steps + 1)
    
    # Инициализация
    trajectory[0] = initial_state
    times[0] = 0.0
    
    # Текущее состояние - если входные данные в 6-параметрическом формате, конвертируем
    if len(initial_state) == 6:
        x, y, theta, v_x, v_y, omega = initial_state
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta) 
        trajectory[0] = np.array([x, y, cos_theta, sin_theta, v_x, v_y, omega])
    else:
        x, y, cos_theta, sin_theta, v_x, v_y, omega = initial_state
        theta = np.arctan2(sin_theta, cos_theta)
    frozen = False
    
    # Симуляция
    for i in range(n_steps):
        if frozen:
            # Если заморожен, остаемся на месте
            trajectory[i + 1] = trajectory[i]
            times[i + 1] = (i + 1) * dt
            continue
        
        F_long = actions[i, 0]
        F_lat = actions[i, 1]
        
        # Шаг динамики
        x, y, theta, v_x, v_y, omega, frozen = _step_dynamics_jit(
            x, y, theta, v_x, v_y, omega,
            F_long, F_lat, dt,
            m, I, Cd, offset_lateral, gravity,
            max_F_long, max_F_lat, top_y, hole_width
        )
        
        # Преобразуем в 7-параметрический формат
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        trajectory[i + 1] = np.array([x, y, cos_theta, sin_theta, v_x, v_y, omega])
        times[i + 1] = (i + 1) * dt
    
    return trajectory, times


@jit(nopython=True)
def is_in_high_cost_area_fast(
    x, y,
    center_x=-3.0, center_y=2.0, a=4.0, b=1.0,
    circle_center_x=1.0, circle_center_y=2.0, circle_radius=0.75,
    enable_ellipse=True, enable_circle=True
):
    """
    Быстрая проверка попадания в область высокого коста.
    Проверяет попадание в эллиптическое препятствие и круглое препятствие.
    
    Args:
        x, y: Координаты точки
        center_x, center_y: Центр эллипса
        a, b: Полуоси эллипса
        circle_center_x, circle_center_y: Центр круга
        circle_radius: Радиус круга
        enable_ellipse: Включить проверку эллипса
        enable_circle: Включить проверку круга
    
    Returns:
        True если точка в области высокого коста
    """
    ###
    # Эллипс (при включении)
    dx = x - center_x
    dy = y - center_y
    ellipse_check = False
    if enable_ellipse:
        # (x-cx)²/a² + (y-cy)²/b² ≤ 1
        ellipse_check = ((dx / a) ** 2) + ((dy / b) ** 2) <= 1.0
    
    # Круг (при включении)
    circle_check = False
    if enable_circle:
        dx_circle = x - circle_center_x
        dy_circle = y - circle_center_y
        circle_check = (dx_circle**2 + dy_circle**2) <= (circle_radius**2)
    
    return ellipse_check or circle_check


@jit(nopython=True)
def compute_cost_fast(
    state,
    target_x=0.0,
    target_y=4.0,
    target_theta=1.5708,  # pi/2
    w_pos=1.0,
    w_vel=0.1,
    w_angle=0.5,
    w_omega=0.1,
    w_high_cost=10.0,
    # Параметры препятствий (по умолчанию — как в FastUnderwaterDrone)
    center_x=-3.0, center_y=2.0, a=4.0, b=1.0,
    circle_center_x=1.0, circle_center_y=2.0, circle_radius=0.75,
    enable_ellipse=True, enable_circle=True
):
    """
    Быстрое вычисление квадратичной функции стоимости.
    
    Args:
        state: Состояние дрона [x, y, cos_theta, sin_theta, v_x, v_y, omega]
        target_x, target_y, target_theta: Целевые значения
        w_pos, w_vel, w_angle, w_omega, w_high_cost: Веса
    
    Returns:
        Значение функции стоимости
    """
    x, y, cos_theta, sin_theta, v_x, v_y, omega = state
    
    # Восстанавливаем угол из cos/sin
    theta = np.arctan2(sin_theta, cos_theta)
    
    # Позиционная стоимость
    pos_cost = w_pos * ((x - target_x) ** 2 + (y - target_y) ** 2)
    
    # Стоимость скорости
    vel_cost = w_vel * (v_x ** 2 + v_y ** 2)
    
    # Угловая стоимость
    angle_error = theta - target_theta
    # Нормализация угла в [-π, π]
    while angle_error > np.pi:
        angle_error -= 2 * np.pi
    while angle_error < -np.pi:
        angle_error += 2 * np.pi
    angle_cost = w_angle * angle_error ** 2
    
    # Стоимость угловой скорости
    omega_cost = w_omega * omega ** 2
    
    # Штраф за область высокого коста
    high_cost_penalty = 0.0
    if is_in_high_cost_area_fast(
        x, y,
        center_x, center_y, a, b,
        circle_center_x, circle_center_y, circle_radius,
        enable_ellipse, enable_circle
    ):
        high_cost_penalty = w_high_cost
    
    return pos_cost + vel_cost + angle_cost + omega_cost + high_cost_penalty


@jit(nopython=True)
def compute_trajectory_cost_fast(trajectory, weights):
    """
    Быстрое вычисление стоимости для всей траектории.
    
    Args:
        trajectory: Массив состояний [N, 7] в формате [x, y, cos_theta, sin_theta, v_x, v_y, omega]
        weights: [w_pos, w_vel, w_angle, w_omega, w_high_cost]
    
    Returns:
        Общая стоимость траектории
    """
    total_cost = 0.0
    w_pos, w_vel, w_angle, w_omega, w_high_cost = weights
    
    for i in range(len(trajectory)):
        state = trajectory[i]
        cost = compute_cost_fast(
            state, 0.0, 4.0, 1.5708,
            w_pos, w_vel, w_angle, w_omega, w_high_cost
        )
        total_cost += cost
    
    return total_cost


# Вспомогательные функции для создания дронов
def create_fast_drone(x=0.0, y=1.0, theta=np.pi/2):
    """
    Создает быстрый дрон с параметрами по умолчанию.
    
    Args:
        x, y: Начальная позиция
        theta: Начальный угол
    
    Returns:
        Экземпляр FastUnderwaterDrone
    """
    return FastUnderwaterDrone(init_x=x, init_y=y, init_theta=theta)


def create_random_drone(rng_seed=None):
    """
    Создает дрон со случайным начальным состоянием.
    
    Args:
        rng_seed: Seed для генератора случайных чисел
    
    Returns:
        Экземпляр FastUnderwaterDrone со случайным состоянием
    """
    if rng_seed is not None:
        np.random.seed(rng_seed)
    
    # Случайные начальные условия (как в оригинале)
    x = np.random.uniform(-1.25, 1.25)  # MAX_X/2
    y = np.random.uniform(0, 4.0/3.0)    # TOP_Y/3
    theta = np.random.uniform(np.pi/2 - np.pi/20, np.pi/2 + np.pi/20)
    v_x = np.random.uniform(-0.2, 0.2)
    v_y = np.random.uniform(-0.2, 0.2)
    omega = np.random.uniform(-0.2, 0.2)
    
    return FastUnderwaterDrone(
        init_x=x, init_y=y, init_theta=theta,
        init_v_x=v_x, init_v_y=v_y, init_omega=omega
    )