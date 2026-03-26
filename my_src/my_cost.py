import numpy as np
from typing import Union, List


class QuadraticCost:
    """
    Квадратичная функция стоимости для дрона.
    
    Вычисляет стоимость на основе:
    - Отклонения от целевой позиции
    - Скоростей (линейной и угловой)
    - Отклонения от целевого угла
    - Попадания в область высокого коста
    """
    
    def __init__(
        self,
        # Веса для различных компонентов стоимости
        position_weight: float = 1.0,
        velocity_weight: float = 0.1,
        angle_weight: float = 0.5,
        angular_velocity_weight: float = 0.1,
        high_cost_area_weight: float = 10.0,
        
        # Целевые значения
        target_x: float = 0.0,
        target_y: float = 4.0,
        target_theta: float = np.pi/2,  # вертикально вверх
        
        # Параметры области высокого коста (эллипс)
        ellipse_center_x: float = 0.0,
        ellipse_center_y: float = 2.0,
        ellipse_semimajor_axis: float = 0.9,
        ellipse_semiminor_axis: float = 0.6
    ):
        """
        Инициализация функции стоимости.
        
        Args:
            position_weight: Вес штрафа за отклонение от целевой позиции
            velocity_weight: Вес штрафа за скорость
            angle_weight: Вес штрафа за отклонение от целевого угла
            angular_velocity_weight: Вес штрафа за угловую скорость
            high_cost_area_weight: Вес штрафа за попадание в область высокого коста
            target_x: Целевая позиция по X
            target_y: Целевая позиция по Y
            target_theta: Целевой угол ориентации
            ellipse_center_x: Центр эллипса высокого коста по X
            ellipse_center_y: Центр эллипса высокого коста по Y
            ellipse_semimajor_axis: Большая полуось эллипса
            ellipse_semiminor_axis: Малая полуось эллипса
        """
        # Веса
        self.w_pos = position_weight
        self.w_vel = velocity_weight
        self.w_angle = angle_weight
        self.w_omega = angular_velocity_weight
        self.w_high_cost = high_cost_area_weight
        
        # Целевые значения
        self.target_pos = np.array([target_x, target_y])
        self.target_theta = target_theta
        
        # Параметры эллипса высокого коста
        self.ellipse_center = np.array([ellipse_center_x, ellipse_center_y])
        self.ellipse_a = ellipse_semimajor_axis
        self.ellipse_b = ellipse_semiminor_axis
    
    def _is_in_high_cost_area(self, x: float, y: float) -> bool:
        """
        Проверяет, находится ли точка (x, y) в области высокого коста.
        
        Args:
            x: Координата X
            y: Координата Y
            
        Returns:
            True если точка в области высокого коста
        """
        dx = x - self.ellipse_center[0]
        dy = y - self.ellipse_center[1]
        
        ellipse_value = (dx / self.ellipse_a) ** 2 + (dy / self.ellipse_b) ** 2
        return ellipse_value <= 1.0
    
    def _normalize_angle(self, angle: float) -> float:
        """
        Нормализует угол в диапазон [-π, π].
        
        Args:
            angle: Угол в радианах
            
        Returns:
            Нормализованный угол
        """
        return np.arctan2(np.sin(angle), np.cos(angle))
    
    def compute_cost(self, state: np.ndarray) -> float:
        """
        Вычисляет стоимость для одного состояния.
        
        Args:
            state: Состояние дрона [x, y, theta, v_x, v_y, omega]
            
        Returns:
            Значение функции стоимости
        """
        x, y, theta, v_x, v_y, omega = state
        
        # 1. Стоимость отклонения от целевой позиции
        pos_error = np.array([x, y]) - self.target_pos
        position_cost = self.w_pos * np.sum(pos_error ** 2)
        
        # 2. Стоимость скорости (штраф за большие скорости)
        velocity_cost = self.w_vel * (v_x ** 2 + v_y ** 2)
        
        # 3. Стоимость отклонения угла от целевого
        angle_error = self._normalize_angle(theta - self.target_theta)
        angle_cost = self.w_angle * angle_error ** 2
        
        # 4. Стоимость угловой скорости
        angular_velocity_cost = self.w_omega * omega ** 2
        
        # 5. Стоимость попадания в область высокого коста
        high_cost_penalty = 0.0
        if self._is_in_high_cost_area(x, y):
            high_cost_penalty = self.w_high_cost
        
        # Суммарная стоимость
        total_cost = (position_cost + velocity_cost + angle_cost + 
                     angular_velocity_cost + high_cost_penalty)
        
        return total_cost
    
    def compute_trajectory_cost(self, states: Union[List[np.ndarray], np.ndarray]) -> float:
        """
        Вычисляет суммарную стоимость для траектории.
        
        Args:
            states: Список состояний или массив состояний
            
        Returns:
            Суммарная стоимость траектории
        """
        if isinstance(states, list):
            states = np.array(states)
        
        total_cost = 0.0
        for state in states:
            total_cost += self.compute_cost(state)
        
        return total_cost
    
    def compute_cost_components(self, state: np.ndarray) -> dict:
        """
        Вычисляет компоненты стоимости для анализа.
        
        Args:
            state: Состояние дрона [x, y, theta, v_x, v_y, omega]
            
        Returns:
            Словарь с компонентами стоимости
        """
        x, y, theta, v_x, v_y, omega = state
        
        # Вычисляем каждый компонент отдельно
        pos_error = np.array([x, y]) - self.target_pos
        position_cost = self.w_pos * np.sum(pos_error ** 2)
        
        velocity_cost = self.w_vel * (v_x ** 2 + v_y ** 2)
        
        angle_error = self._normalize_angle(theta - self.target_theta)
        angle_cost = self.w_angle * angle_error ** 2
        
        angular_velocity_cost = self.w_omega * omega ** 2
        
        high_cost_penalty = 0.0
        in_high_cost_area = self._is_in_high_cost_area(x, y)
        if in_high_cost_area:
            high_cost_penalty = self.w_high_cost
        
        total_cost = (position_cost + velocity_cost + angle_cost + 
                     angular_velocity_cost + high_cost_penalty)
        
        return {
            'total_cost': total_cost,
            'position_cost': position_cost,
            'velocity_cost': velocity_cost,
            'angle_cost': angle_cost,
            'angular_velocity_cost': angular_velocity_cost,
            'high_cost_penalty': high_cost_penalty,
            'in_high_cost_area': in_high_cost_area,
            'position_error_norm': np.linalg.norm(pos_error),
            'angle_error': angle_error
        }
    
    def set_target(self, x: float, y: float, theta: float = None):
        """
        Устанавливает новую целевую точку.
        
        Args:
            x: Целевая координата X
            y: Целевая координата Y
            theta: Целевой угол (если None, остается прежним)
        """
        self.target_pos = np.array([x, y])
        if theta is not None:
            self.target_theta = theta
    
    def set_weights(
        self, 
        position_weight: float = None,
        velocity_weight: float = None,
        angle_weight: float = None,
        angular_velocity_weight: float = None,
        high_cost_area_weight: float = None
    ):
        """
        Обновляет веса функции стоимости.
        
        Args:
            position_weight: Новый вес позиции
            velocity_weight: Новый вес скорости
            angle_weight: Новый вес угла
            angular_velocity_weight: Новый вес угловой скорости
            high_cost_area_weight: Новый вес области высокого коста
        """
        if position_weight is not None:
            self.w_pos = position_weight
        if velocity_weight is not None:
            self.w_vel = velocity_weight
        if angle_weight is not None:
            self.w_angle = angle_weight
        if angular_velocity_weight is not None:
            self.w_omega = angular_velocity_weight
        if high_cost_area_weight is not None:
            self.w_high_cost = high_cost_area_weight
    
    def get_weights(self) -> dict:
        """
        Возвращает текущие веса функции стоимости.
        
        Returns:
            Словарь с весами
        """
        return {
            'position_weight': self.w_pos,
            'velocity_weight': self.w_vel,
            'angle_weight': self.w_angle,
            'angular_velocity_weight': self.w_omega,
            'high_cost_area_weight': self.w_high_cost
        }


# Функции для удобного использования
def create_default_cost() -> QuadraticCost:
    """
    Создает функцию стоимости с параметрами по умолчанию.
    
    Returns:
        Экземпляр QuadraticCost с настройками по умолчанию
    """
    return QuadraticCost()


def create_conservative_cost() -> QuadraticCost:
    """
    Создает консервативную функцию стоимости (большой штраф за область высокого коста).
    
    Returns:
        Экземпляр QuadraticCost с консервативными настройками
    """
    return QuadraticCost(
        position_weight=1.0,
        velocity_weight=0.05,
        angle_weight=0.2,
        angular_velocity_weight=0.05,
        high_cost_area_weight=50.0  # Очень большой штраф
    )


def create_aggressive_cost() -> QuadraticCost:
    """
    Создает агрессивную функцию стоимости (маленький штраф за область высокого коста).
    
    Returns:
        Экземпляр QuadraticCost с агрессивными настройками
    """
    return QuadraticCost(
        position_weight=2.0,  # Больше фокуса на достижении цели
        velocity_weight=0.01,
        angle_weight=0.1,
        angular_velocity_weight=0.01,
        high_cost_area_weight=2.0  # Маленький штраф
    )
