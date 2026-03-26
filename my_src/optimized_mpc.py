import numpy as np
from typing import Optional, Tuple
from scipy.optimize import minimize
from .my_drone import (
    simulate_trajectory_fast, 
    compute_cost_fast, 
    is_in_high_cost_area_fast
)


class OptimizedMPC:
    """
    MPC контроллер с оптимизацией через scipy.optimize.minimize.
    Использует несколько случайных стартовых точек и градиентную оптимизацию.
    """
    
    def __init__(
        self,
        horizon: int = 15,
        n_starts: int = 5,
        dt: float = 0.02,
        # Пределы действий
        action_bounds: Tuple[float, float] = (-1.0, 1.0),
        # Веса функции стоимости
        cost_weights: Optional[np.ndarray] = None,
        # Физические параметры дрона
        drone_params: Optional[dict] = None,
        # Параметры оптимизации
        optimizer_method: str = 'Nelder-Mead',
        max_iter: int = 50,
        # Дополнительные опции
        verbose: bool = False
    ):
        """
        Инициализация оптимизированного MPC контроллера.
        
        Args:
            horizon: Горизонт планирования (количество шагов)
            n_starts: Количество случайных стартовых точек для оптимизации
            dt: Временной шаг симуляции
            action_bounds: Пределы действий (min, max) для обеих осей
            cost_weights: Веса функции стоимости [w_pos, w_vel, w_angle, w_omega, w_high_cost]
            drone_params: Параметры дрона для симуляции
            optimizer_method: Метод оптимизации scipy
            max_iter: Максимальное количество итераций оптимизации
            verbose: Выводить информацию об оптимизации
        """
        self.horizon = horizon
        self.n_starts = n_starts
        self.dt = dt
        self.action_min, self.action_max = action_bounds
        self.optimizer_method = optimizer_method
        self.max_iter = max_iter
        self.verbose = verbose
        
        # Веса функции стоимости по умолчанию
        if cost_weights is None:
            self.cost_weights = np.array([1.0, 0.1, 0.5, 0.1, 20.0])
        else:
            self.cost_weights = np.array(cost_weights)
        
        # Параметры дрона по умолчанию
        self.drone_params = {
            'm': 1.0,
            'I': 0.1,
            'Cd': 0.05,
            'radius': 0.2,
            'offset_lateral': 0.2,
            'gravity': 0.5,
            'max_F_long': 1.0,
            'max_F_lat': 0.5,
            'top_y': 4.0,
            'hole_width': 0.8
        }
        
        if drone_params is not None:
            self.drone_params.update(drone_params)
        
        # Цель по умолчанию
        self.target_x = 0.0
        self.target_y = 4.0
        self.target_theta = np.pi / 2
        
        # История для анализа
        self.last_optimization_results = None
        self.last_best_trajectory = None
        self.last_all_results = []
        self.optimization_stats = []
    
    def set_target(self, x: float, y: float, theta: float = None):
        """Устанавливает целевое состояние."""
        self.target_x = x
        self.target_y = y
        if theta is not None:
            self.target_theta = theta
    
    def set_cost_weights(self, weights: np.ndarray):
        """Обновляет веса функции стоимости."""
        self.cost_weights = np.array(weights)
    
    def _flatten_actions(self, actions: np.ndarray) -> np.ndarray:
        """Преобразует actions [horizon, 2] в плоский вектор."""
        return actions.flatten()
    
    def _unflatten_actions(self, flat_actions: np.ndarray) -> np.ndarray:
        """Преобразует плоский вектор обратно в actions [horizon, 2]."""
        return flat_actions.reshape(self.horizon, 2)
    
    def _generate_initial_guess(self) -> np.ndarray:
        """Генерирует случайную начальную точку для оптимизации."""
        actions = np.random.uniform(
            self.action_min, 
            self.action_max, 
            (self.horizon, 2)
        )
        return self._flatten_actions(actions)
    
    def _objective_function(self, flat_actions: np.ndarray, initial_state: np.ndarray) -> float:
        """
        Целевая функция для оптимизации scipy.
        """
        try:
            # Преобразуем плоский вектор обратно в actions
            actions = self._unflatten_actions(flat_actions)
            
            # Симулируем траекторию
            trajectory, _ = simulate_trajectory_fast(
                initial_state, actions, self.dt, **self.drone_params
            )
            
            # Вычисляем стоимость для каждого состояния
            total_cost = 0.0
            w_pos, w_vel, w_angle, w_omega, w_high_cost = self.cost_weights
            
            # Промежуточная стоимость (без штрафа за скорость и угол)
            for state in trajectory[:-1]:
                cost = compute_cost_fast(
                    state, 
                    self.target_x, self.target_y, self.target_theta,
                    w_pos, 0.0, 0.0, 0.0, w_high_cost # vel_cost, angle_cost и omega_cost = 0
                )
                total_cost += cost
            
            # Терминальная стоимость (полная)
            final_state = trajectory[-1]
            terminal_cost = compute_cost_fast(
                final_state,
                self.target_x, self.target_y, self.target_theta,
                w_pos, w_vel, w_angle, w_omega, w_high_cost
            )
            total_cost += terminal_cost

            return total_cost
        
        except Exception as e:
            if self.verbose:
                print(f"Error in objective function: {e}")
            return 1e6  # Большой штраф при ошибке
    
    def compute_control(self, current_state: np.ndarray) -> Tuple[np.ndarray, dict]:
        """
        Вычисляет оптимальное управление для текущего состояния.
        """
        import time
        start_time = time.time()
        
        # Границы для всех переменных действий [horizon * 2]
        bounds = [(self.action_min, self.action_max)] * (self.horizon * 2)
        
        # Пробуем несколько случайных начальных точек
        best_result = None
        best_cost = float('inf')
        all_results = []
        
        for i in range(self.n_starts):
            # Случайная начальная точка
            x0 = self._generate_initial_guess()
            
            # Оптимизация
            try:
                result = minimize(
                    fun=self._objective_function,
                    x0=x0,
                    args=(current_state,),
                    method=self.optimizer_method,
                    bounds=bounds,
                    options={'maxiter': self.max_iter, 'disp': self.verbose}
                )
                
                all_results.append(result)
                
                if result.success and result.fun < best_cost:
                    best_cost = result.fun
                    best_result = result
                    
            except Exception as e:
                if self.verbose:
                    print(f"Optimization {i} failed: {e}")
                continue
        
        computation_time = time.time() - start_time
        
        # Если ни одна оптимизация не удалась, используем случайное действие
        if best_result is None:
            if self.verbose:
                print("Warning: All optimizations failed, using random action")
            random_actions = np.random.uniform(
                self.action_min, self.action_max, (self.horizon, 2)
            )
            optimal_action = random_actions[0]
            best_trajectory = None
            info = {
                'best_cost': float('inf'),
                'optimization_success': False,
                'n_starts': self.n_starts,
                'computation_time': computation_time,
                'best_trajectory': None
            }
        else:
            # Извлекаем лучшую последовательность действий
            best_flat_actions = best_result.x
            best_actions = self._unflatten_actions(best_flat_actions)
            
            # Симулируем лучшую траекторию для анализа
            best_trajectory, _ = simulate_trajectory_fast(
                current_state, best_actions, self.dt, **self.drone_params
            )
            
            # Первое действие - это то, что мы применяем
            optimal_action = best_actions[0]
            
            # Сохраняем результаты для анализа
            self.last_optimization_results = best_result
            self.last_best_trajectory = best_trajectory
            self.last_all_results = all_results
            
            # Статистика для анализа
            successful_results = [r for r in all_results if r.success]
            n_successful = len(successful_results)
            
            info = {
                'best_cost': best_cost,
                'optimization_success': best_result.success,
                'n_iterations': best_result.nit,
                'n_function_evals': best_result.nfev,
                'n_starts': self.n_starts,
                'n_successful_starts': n_successful,
                'success_rate': n_successful / self.n_starts,
                'computation_time': computation_time,
                'best_trajectory': best_trajectory,
                'optimizer_message': best_result.message,
                'all_costs': [r.fun for r in successful_results] if successful_results else []
            }
            
            # Сохраняем статистику оптимизации
            self.optimization_stats.append({
                'cost': best_cost,
                'time': computation_time,
                'success_rate': n_successful / self.n_starts,
                'n_function_evals': best_result.nfev
            })
        
        return optimal_action, info
    
    def get_optimization_statistics(self) -> dict:
        """
        Возвращает статистику всех оптимизаций.
        """
        if not self.optimization_stats:
            return {}
        
        costs = [s['cost'] for s in self.optimization_stats]
        times = [s['time'] for s in self.optimization_stats]
        success_rates = [s['success_rate'] for s in self.optimization_stats]
        
        return {
            'total_optimizations': len(self.optimization_stats),
            'cost_stats': {
                'mean': np.mean(costs),
                'std': np.std(costs),
                'min': np.min(costs),
                'max': np.max(costs)
            },
            'time_stats': {
                'mean': np.mean(times),
                'std': np.std(times),
                'min': np.min(times),
                'max': np.max(times)
            },
            'success_rate_stats': {
                'mean': np.mean(success_rates),
                'std': np.std(success_rates),
                'min': np.min(success_rates),
                'max': np.max(success_rates)
            }
        }
    
    def simulate_trajectory(self, initial_state: np.ndarray, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Симулирует траекторию для внешнего использования.
        """
        return simulate_trajectory_fast(initial_state, actions, self.dt, **self.drone_params)
    
    def evaluate_trajectory_cost(self, initial_state: np.ndarray, actions: np.ndarray) -> float:
        """
        Оценивает стоимость траектории для внешнего использования.
        """
        return self._objective_function(self._flatten_actions(actions), initial_state)
    
    def get_action(self, obs):
        """
        Совместимость с gym интерфейсом.
        Преобразует observation и возвращает действие.
        """
        # Преобразуем observation из gym формата [x, y, cos_theta, sin_theta, v_x, v_y, omega]
        # в формат [x, y, theta, v_x, v_y, omega] для MPC
        if len(obs) == 7:
            x, y, cos_theta, sin_theta, v_x, v_y, omega = obs
            theta = np.arctan2(sin_theta, cos_theta)
            state = np.array([x, y, theta, v_x, v_y, omega])
        else:
            state = obs
        
        action, info = self.compute_control(state)
        return action


# Удобные функции для создания контроллеров
def create_optimized_mpc(
    horizon=15,
    n_starts=10,
    cost_weights=None,
    verbose=False
) -> OptimizedMPC:
    """
    Создает оптимизированный MPC контроллер с настройками по умолчанию.
    """
    return OptimizedMPC(
        horizon=horizon,
        n_starts=n_starts,
        cost_weights=cost_weights,
        verbose=verbose
    )


def create_fast_mpc(
    horizon=10,
    n_starts=5,
    max_iter=50
) -> OptimizedMPC:
    """
    Создает быстрый MPC для экспериментов.
    """
    return OptimizedMPC(
        horizon=horizon,
        n_starts=n_starts,
        max_iter=max_iter,
        cost_weights=np.array([1.0, 0.05, 0.3, 0.05, 15.0])
    )


def create_precise_mpc(
    horizon=20,
    n_starts=20,
    max_iter=200
) -> OptimizedMPC:
    """
    Создает точный MPC для финальных экспериментов.
    """
    return OptimizedMPC(
        horizon=horizon,
        n_starts=n_starts,
        max_iter=max_iter,
        cost_weights=np.array([2.0, 0.1, 0.8, 0.1, 30.0])
    )
