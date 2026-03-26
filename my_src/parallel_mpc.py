import numpy as np
from typing import Optional, Tuple
from multiprocessing import Pool, cpu_count
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
from .simple_mpc import SimpleMPC
from .my_drone import simulate_trajectory_fast, compute_cost_fast

# Убираем tqdm - он не информативен для параллельных вычислений


def _evaluate_single_trajectory(args):
    """
    Функция для оценки одной траектории в отдельном процессе.
    Нужна как отдельная функция для multiprocessing.
    """
    (initial_state, actions, dt, drone_params, 
     target_x, target_y, target_theta, cost_weights) = args
    
    # Симулируем траекторию
    trajectory, _ = simulate_trajectory_fast(
        initial_state, actions, dt, **drone_params
    )
    
    # Вычисляем стоимость
    total_cost = 0.0
    w_pos, w_vel, w_angle, w_omega, w_high_cost = cost_weights
    
    for state in trajectory:
        cost = compute_cost_fast(
            state, target_x, target_y, target_theta,
            w_pos, w_vel, w_angle, w_omega, w_high_cost
        )
        total_cost += cost
    
    return total_cost


def _evaluate_batch_trajectories(args):
    """
    Функция для оценки батча траекторий в одном процессе.
    Более эффективна чем запуск каждой траектории отдельно.
    """
    (initial_state, actions_batch, dt, drone_params,
     target_x, target_y, target_theta, cost_weights) = args
    
    costs = []
    w_pos, w_vel, w_angle, w_omega, w_high_cost = cost_weights
    
    for actions in actions_batch:
        # Симулируем траекторию
        trajectory, _ = simulate_trajectory_fast(
            initial_state, actions, dt, **drone_params
        )
        
        # Вычисляем стоимость
        total_cost = 0.0
        for state in trajectory:
            cost = compute_cost_fast(
                state, target_x, target_y, target_theta,
                w_pos, w_vel, w_angle, w_omega, w_high_cost
            )
            total_cost += cost
        
        costs.append(total_cost)
    
    return costs


class ParallelMPC(SimpleMPC):
    """
    MPC контроллер с параллелизацией вычислений.
    Использует многопроцессорность для ускорения оценки траекторий.
    """
    
    def __init__(
        self,
        n_processes: Optional[int] = None,
        batch_size: Optional[int] = None,
        use_batching: bool = True,
        **kwargs
    ):
        """
        Инициализация параллельного MPC.
        
        Args:
            n_processes: Количество процессов (None = автоматически)
            batch_size: Размер батча для каждого процесса (None = автоматически)
            use_batching: Использовать батчинг (эффективнее для больших n_samples)
            **kwargs: Параметры базового SimpleMPC
        """
        super().__init__(**kwargs)
        
        self.n_processes = n_processes or min(cpu_count(), 8)  # Ограничиваем 8 процессами
        self.use_batching = use_batching
        
        # Автоматический расчет batch_size
        if batch_size is None:
            self.batch_size = max(1, self.n_samples // (self.n_processes * 4))
        else:
            self.batch_size = batch_size
        
        # Статистика производительности
        self.last_computation_time = 0.0
        self.last_parallel_speedup = 1.0
    
    def _evaluate_trajectories_parallel_single(self, initial_state: np.ndarray, all_actions: np.ndarray) -> np.ndarray:
        """
        Параллельная оценка траекторий - каждая траектория в отдельном процессе.
        Подходит для небольшого количества траекторий.
        """
        # Подготавливаем аргументы для каждого процесса
        args_list = []
        for i in range(self.n_samples):
            args = (
                initial_state,
                all_actions[i],
                self.dt,
                self.drone_params,
                self.target_x,
                self.target_y,
                self.target_theta,
                self.cost_weights
            )
            args_list.append(args)
        
        # Выполняем параллельно
        with ProcessPoolExecutor(max_workers=self.n_processes) as executor:
            costs = list(executor.map(_evaluate_single_trajectory, args_list))
        
        return np.array(costs)
    
    def _evaluate_trajectories_parallel_batch(self, initial_state: np.ndarray, all_actions: np.ndarray) -> np.ndarray:
        """
        Параллельная оценка траекторий - батчами.
        Более эффективна для большого количества траекторий.
        """
        # Разбиваем действия на батчи
        n_batches = max(1, self.n_samples // self.batch_size)
        action_batches = np.array_split(all_actions, n_batches)
        
        # Подготавливаем аргументы для каждого батча
        args_list = []
        for batch in action_batches:
            args = (
                initial_state,
                batch,
                self.dt,
                self.drone_params,
                self.target_x,
                self.target_y,
                self.target_theta,
                self.cost_weights
            )
            args_list.append(args)
        
        # Выполняем параллельно
        all_costs = []
        with ProcessPoolExecutor(max_workers=self.n_processes) as executor:
            for batch_costs in executor.map(_evaluate_batch_trajectories, args_list):
                all_costs.extend(batch_costs)
        
        return np.array(all_costs)
    
    def _evaluate_trajectories_sequential(self, initial_state: np.ndarray, all_actions: np.ndarray) -> np.ndarray:
        """
        Последовательная оценка траекторий для сравнения производительности.
        """
        costs = np.zeros(self.n_samples)
        
        for i in range(self.n_samples):
            costs[i] = self._evaluate_trajectory(initial_state, all_actions[i])
        
        return costs
    
    def compute_control(self, current_state: np.ndarray, benchmark: bool = False) -> Tuple[np.ndarray, dict]:
        """
        Вычисляет оптимальное управление с параллелизацией.
        
        Args:
            current_state: Текущее состояние
            benchmark: Если True, сравнивает с последовательным выполнением
        
        Returns:
            action: Оптимальное действие
            info: Информация об оптимизации
        """
        # Генерируем действия
        all_actions = self._generate_random_actions()
        
        start_time = time.time()
        
        # Выбираем метод оценки
        if self.use_batching and self.n_samples > 100:
            costs = self._evaluate_trajectories_parallel_batch(current_state, all_actions)
        else:
            costs = self._evaluate_trajectories_parallel_single(current_state, all_actions)
        
        parallel_time = time.time() - start_time
        
        # Бенчмарк (опционально)
        speedup = 1.0
        if benchmark:
            start_seq = time.time()
            costs_seq = self._evaluate_trajectories_sequential(current_state, all_actions)
            seq_time = time.time() - start_seq
            speedup = seq_time / parallel_time if parallel_time > 0 else 1.0
            
            print(f"Последовательно: {seq_time:.2f}с, Параллельно: {parallel_time:.2f}с, "
                  f"Ускорение: {speedup:.1f}x")
        
        # Сохраняем статистику
        self.last_computation_time = parallel_time
        self.last_parallel_speedup = speedup
        
        # Находим лучшую траекторию
        best_idx = np.argmin(costs)
        best_actions = all_actions[best_idx]
        best_cost = costs[best_idx]
        
        # Симулируем лучшую траекторию для анализа
        best_trajectory, _ = simulate_trajectory_fast(
            current_state, best_actions, self.dt, **self.drone_params
        )
        
        self.last_costs = costs
        self.last_best_trajectory = best_trajectory
        
        optimal_action = best_actions[0]
        
        info = {
            'best_cost': best_cost,
            'mean_cost': np.mean(costs),
            'std_cost': np.std(costs),
            'best_trajectory': best_trajectory,
            'all_costs': costs,
            'computation_time': parallel_time,
            'speedup': speedup,
            'n_processes': self.n_processes,
            'batch_size': self.batch_size if self.use_batching else None
        }
        
        return optimal_action, info
    
    def set_parallel_params(self, n_processes: int = None, batch_size: int = None):
        """
        Обновляет параметры параллелизации.
        
        Args:
            n_processes: Новое количество процессов
            batch_size: Новый размер батча
        """
        if n_processes is not None:
            self.n_processes = min(n_processes, cpu_count())
        
        if batch_size is not None:
            self.batch_size = batch_size
    
    def get_performance_info(self) -> dict:
        """
        Возвращает информацию о производительности.
        """
        return {
            'n_processes': self.n_processes,
            'batch_size': self.batch_size,
            'use_batching': self.use_batching,
            'last_computation_time': self.last_computation_time,
            'last_speedup': self.last_parallel_speedup,
            'theoretical_max_speedup': self.n_processes
        }


class AdaptiveParallelMPC(ParallelMPC):
    """
    Адаптивная версия параллельного MPC.
    Автоматически подстраивает параметры параллелизации для оптимальной производительности.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.performance_history = []
        self.auto_tune_interval = 5  # Каждые 5 вызовов пересматриваем параметры
        self.call_count = 0
    
    def _auto_tune_parameters(self):
        """
        Автоматически подстраивает параметры для лучшей производительности.
        """
        if len(self.performance_history) < 3:
            return
        
        # Анализируем последние результаты
        recent_times = [p['time'] for p in self.performance_history[-3:]]
        avg_time = np.mean(recent_times)
        
        # Если время растет, уменьшаем batch_size
        if len(self.performance_history) > 1:
            prev_time = self.performance_history[-2]['time']
            if avg_time > prev_time * 1.2:  # Время увеличилось на 20%
                self.batch_size = max(1, int(self.batch_size * 0.8))
        
        # Если очень быстро, можно увеличить batch_size
        if avg_time < 0.1 and self.batch_size < self.n_samples // 4:
            self.batch_size = min(self.n_samples // 2, int(self.batch_size * 1.5))
    
    def compute_control(self, current_state: np.ndarray, **kwargs) -> Tuple[np.ndarray, dict]:
        """
        Вычисляет управление с автоподстройкой параметров.
        """
        self.call_count += 1
        
        start_time = time.time()
        action, info = super().compute_control(current_state, **kwargs)
        end_time = time.time()
        
        # Сохраняем статистику производительности
        self.performance_history.append({
            'time': end_time - start_time,
            'n_processes': self.n_processes,
            'batch_size': self.batch_size,
            'cost': info['best_cost']
        })
        
        # Автоподстройка параметров
        if self.call_count % self.auto_tune_interval == 0:
            self._auto_tune_parameters()
        
        info['auto_tuned'] = True
        info['call_count'] = self.call_count
        
        return action, info


# Вспомогательные функции
def create_parallel_mpc(
    horizon=10,
    n_samples=1000,
    n_processes=None
) -> ParallelMPC:
    """
    Создает параллельный MPC контроллер.
    
    Args:
        horizon: Горизонт планирования
        n_samples: Количество образцов
        n_processes: Количество процессов (None = автоматически)
    
    Returns:
        Экземпляр ParallelMPC
    """
    return ParallelMPC(
        horizon=horizon,
        n_samples=n_samples,
        n_processes=n_processes
    )


def create_adaptive_parallel_mpc(
    horizon=10,
    n_samples=1000
) -> AdaptiveParallelMPC:
    """
    Создает адаптивный параллельный MPC.
    
    Args:
        horizon: Горизонт планирования
        n_samples: Количество образцов
    
    Returns:
        Экземпляр AdaptiveParallelMPC
    """
    return AdaptiveParallelMPC(
        horizon=horizon,
        n_samples=n_samples
    )


def benchmark_mpc_performance(mpc_controller, test_state, n_runs=3):
    """
    Бенчмарк производительности MPC контроллера.
    
    Args:
        mpc_controller: Экземпляр MPC контроллера
        test_state: Тестовое состояние для оценки
        n_runs: Количество прогонов для усреднения
    
    Returns:
        Статистика производительности
    """
    times = []
    costs = []
    
    for i in range(n_runs):
        start = time.time()
        action, info = mpc_controller.compute_control(test_state, benchmark=(i == 0))
        end = time.time()
        
        times.append(end - start)
        costs.append(info['best_cost'])
    
    return {
        'avg_time': np.mean(times),
        'std_time': np.std(times),
        'avg_cost': np.mean(costs),
        'std_cost': np.std(costs),
        'speedup': info.get('speedup', 1.0),
        'n_processes': getattr(mpc_controller, 'n_processes', 1)
    }
