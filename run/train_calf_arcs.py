import os
import random
import time
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
import subprocess
import json
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from stable_baselines3.common.buffers import ReplayBuffer
import mlflow

from src.utils.mlflow import mlflow_monitoring, MlflowConfig
from src import RUN_PATH
from src.controller import UnderwaterDroneNominalController
from src.models import create_td3_networks, save_td3_model

# arcs generator
import sys
sys.path.append(str(Path(__file__).parent.parent))
from my_src.arc_generator import SpawnAreaGenerator, SpawnAreaGeneratorGradualDensity, add_gaussian_noise_to_spawn
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Для сохранения без отображения
import matplotlib.pyplot as plt
import matplotlib.patches as patches


@dataclass
class Args:
    mlflow: MlflowConfig = field(
        default_factory=lambda: MlflowConfig(
            tracking_uri=f"file://{RUN_PATH}/mlruns",
            experiment_name=os.path.basename(__file__)[: -len(".py")],
        )
    )
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    save_model: bool = True
    load_model_path: str = None
    """путь к предварительно обученной модели для дообучения"""

    # Environment / algo
    env_id: str = "UnderwaterDrone-v0"
    total_timesteps: int = 1_000_000
    learning_rate: float = 3e-4
    num_envs: int = 1
    buffer_size: int = int(1e6)
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    policy_noise: float = 0.2
    exploration_noise: float = 0.1
    learning_starts: int = int(25e3)
    policy_frequency: int = 2
    noise_clip: float = 0.5
    rolling_average_window: int = 20
    max_episode_steps: int = 1500

    # CALF-specific
    calfq_critic_improvement_threshold: float = 0.01
    """порог улучшения Q для принятия действия нейросети"""
    calfq_p_relax_init: float = 0.1
    """начальная вероятность принять действие без улучшения Q (низкое = высокий fallback ~90%)
    relax_prob растет от init до 1.0 по функции fadeout_profile_function() → fallback падает до ~0%"""

    # Arcs generation
    ro: float = 5.0
    arc_repeats: int = 13
    spawn_repeats: int = 1
    """повторов каждой точки спавна (с шумом)"""
    full_cycle_repeats: int = 1
    bad_zone_spawn_probability: float = 0.05
    """вероятность использования спавна в плохой зоне (0.0 = никогда, 1.0 = всегда, 0.05 = 5%)"""
    with_circle_obstacle: bool = True
    circle_radius: float = 0.1875
    """радиус круглого препятствия"""
    spawn_noise_p: float = 0.99
    """вероятность попадания в радиус при добавлении шума к точке спавна"""
    density_growth_factor: float = 1.0
    """множитель роста плотности точек при удалении от цели (1.0 = равномерная, >1.0 = растет)"""
    randomize_arc_points: bool = False
    """рандомизировать выбор точек из дуги (без повторов за один arc_repeat)"""

    # Spawn randomization
    spawn_random_angle: bool = True
    """полностью случайный начальный угол дрона"""
    spawn_velocity_std: float = 0.2
    """стандартное отклонение для нормального распределения начальных скоростей (среднее=0)"""
    uniform_spawn_prob: float = 0.3
    """вероятность спавна в случайной точке карты (0.0 = только арки, 0.3 = 30% времени случайный спавн)"""

    # Reward weights
    reward_goal_bonus: float = 2000.0
    reward_time_penalty: float = 0.2
    reward_coef_y: float = 0.05
    reward_coef_x: float = 0.05
    reward_coef_vx: float = 0.01
    reward_coef_vy: float = 0.01
    reward_coef_omega: float = 0.002
    reward_bad_zone_penalty: float = 15.0

    # Auto evaluation
    auto_eval: bool = True
    eval_every: int = 100000
    eval_at_end: bool = True
    eval_grid_size: int = 8
    eval_grid_size_calf: int = 5
    """размер сетки для CALF evaluation (микс NN+MPC, меньше = быстрее)"""
    eval_timeout: float = 20.0
    run_message: str = ""
    """сообщение/описание запуска тренировки"""

    # Resume training
    start_global_step: int = 0
    """начальный global_step (для возобновления обучения)"""
    start_episode_count: int = 0
    """начальный episode_count (для возобновления обучения и расписания fallback)"""
    
    # Визуализация / трекинг
    visit_tracking_frequency: int = 10
    """частота сохранения посещенных состояний для тепловой карты (каждые N шагов, меньше = точнее)"""
    visited_states_tracking_frequency: int = 10
    """частота сохранения для visited_states_latest.png со стрелками (каждые N шагов, меньше = больше стрелок)"""

    def __post_init__(self):
        self.mlflow.experiment_name = (
            os.path.basename(__file__)[: -len(".py")] + "__" + self.env_id
        )
        ts = int(time.time())
        self.date_folder = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        self.mlflow.run_name = (
            self.mlflow.experiment_name + "__" + str(self.seed) + "__" + str(ts)
        )


def is_point_in_bad_zone(
    x: float, 
    y: float, 
    with_circle: bool,
    circle_center_x: float = 1.0,
    circle_center_y: float = 2.0,
    circle_radius: float = 0.75,
    ellipse_center_x: float = -3.0,
    ellipse_center_y: float = 2.0,
    ellipse_a: float = 4.0,
    ellipse_b: float = 1.0,
) -> bool:
    """
    Проверяет, находится ли точка (x, y) в плохой зоне (эллипс или круг).
    
    Args:
        x, y: координаты точки
        with_circle: включено ли круглое препятствие
        остальные параметры: геометрия препятствий
        
    Returns:
        True если точка в плохой зоне, иначе False
    """
    # Проверка эллипса (всегда активен)
    dx_ellipse = x - ellipse_center_x
    dy_ellipse = y - ellipse_center_y
    if ((dx_ellipse / ellipse_a) ** 2) + ((dy_ellipse / ellipse_b) ** 2) <= 1.0:
        return True
    
    # Проверка круга (если включен)
    if with_circle:
        dx_circle = x - circle_center_x
        dy_circle = y - circle_center_y
        if (dx_circle**2 + dy_circle**2) <= (circle_radius**2):
            return True
    
    return False


def fadeout_profile_function(t: float) -> float:
    """
    НАСТРАИВАЕМАЯ ФУНКЦИЯ ФЕЙДИНГА FALLBACK
    
    Определяет, как быстро снижается fallback rate во время обучения.
    
    Args:
        t: прогресс обучения от 0.0 (начало) до 1.0 (конец)
           вычисляется как: episode_count / total_episodes
    
    Returns:
        прогресс фейдинга от 0.0 до 1.0
        - 0.0 = начальный relax_prob (высокий fallback ~90%)
        - 1.0 = финальный relax_prob=1.0 (нулевой fallback ~0%)
    
    Примеры профилей:
        # Линейный (по умолчанию)
        return t
        
        # Быстрый старт - быстро снижаем fallback в начале
        return t ** 0.5
        
        # Медленный старт - долго держим высокий fallback
        return t ** 2.0
        
        # Очень быстрый - достигаем нулевого fallback за 50% обучения
        return min(1.0, t * 2.0)
        
        # Двухфазный - держим 70% fallback до середины, потом быстро снижаем
        if t < 0.5:
            return 0.3  # relax_prob=0.3 → fallback~70%
        else:
            return 0.3 + (t - 0.5) * 1.4
        
        # Сигмоида - плавный переход в середине обучения
        return 1 / (1 + np.exp(-10 * (t - 0.5)))
        
        # Кусочно-линейный - медленно до 30%, быстро до 70%, медленно до конца
        if t < 0.3:
            return t * 0.5  # медленный рост
        elif t < 0.7:
            return 0.15 + (t - 0.3) * 2.0  # быстрый рост
        else:
            return 0.95 + (t - 0.7) * 0.17  # медленный финиш
    """
    # ========== КАСТОМНЫЙ ПРОФИЛЬ ==========
    # Формула: 1 - max(0, cos(3πt)) для t < 0.75, затем 1.0
    # 
    # Поведение fadeout_progress (чем выше, тем ниже fallback):
    #   t=0.00: cos(0)=1 → 1-1=0.0 (низкий fadeout, высокий fallback ~90%)
    #   t=1/6:  cos(π/2)=0 → 1-0=1.0 (высокий fadeout, низкий fallback ~0%)
    #   t=1/3:  cos(π)=-1 → 1-0=1.0 (отрицательный косинус обрезается)
    #   t=0.5:  cos(3π/2)=0 → 1-0=1.0
    #   t=2/3:  cos(2π)=1 → 1-1=0.0 (снова высокий fallback)
    #   t≥0.75: fadeout=1.0 (нулевой fallback)
    
    # if t >= 0.75:
    #     # После 75% обучения - полный fadeout (нулевой fallback)
    #     return 1.0
    # else:
    #     # До 75%: осциллирующий профиль с обрезкой отрицательных значений косинуса
    #     return 1.0 - np.maximum(0.0, np.cos(4 * np.pi * t))
    # if t < 1/2:
    #     return 0
    return 1 - fallback_profile(t)

def fallback_profile(t: float) -> float:
    """
    Профиль fallback rate во время обучения.
    """

    # if t < 1/4:
    #     return 0
    # elif t < 1/2:
    #     return 1
    # elif t < 3/4:
    #     return 1/3
    # else:
    #     return 0

    # return (1 + np.sin(10 * np.pi * t)) / 2 

    # return (1 + np.cos(10 * np.pi * t)) / 2 * 1/2 * (1 + np.tanh(-(5 * t-2)))
    # b = 12

    # return 0.99 * 1/4 * b**2 * t**2 * np.exp(2 - b*t) 

    if t < 1/3:
        return 1
    elif t < 2/3:
        return 2 - 3 * t
    else:
        return 0

def simulate_agent_movement(
    actor, device, x: float, y: float, 
    env_id: str = "UnderwaterDrone-v0",
    simulation_time: float = 0.5,
    time_step: float = 0.02,
    with_circle_obstacle: bool = True,
    circle_radius: float = 0.75,
    reward_params: dict = None
) -> tuple[float, float]:
    """
    Симулирует движение агента из заданной точки на заданное время.
    
    Args:
        actor: actor network
        device: устройство для вычислений
        x, y: начальная позиция
        env_id: ID окружения
        simulation_time: время симуляции в секундах
        time_step: шаг времени среды
        with_circle_obstacle: включить круглое препятствие
        circle_radius: радиус препятствия
        reward_params: параметры reward функции
        
    Returns:
        (dx, dy): вектор смещения
    """
    # Создаем временное окружение
    try:
        env = gym.make(
            env_id,
            seed=42,
            max_episode_steps=int(simulation_time / time_step) + 10,
            with_circle_obstacle=with_circle_obstacle,
            circle_radius=circle_radius,
            **(reward_params or {})
        )
    except TypeError:
        env = gym.make(env_id)
    
    # Устанавливаем начальную позицию
    if hasattr(env, 'set_start_position'):
        env.set_start_position(float(x), float(y))
    
    obs, _ = env.reset(seed=42)
    
    # Начальная позиция
    x_start, y_start = float(x), float(y)
    
    # Симулируем движение
    num_steps = int(simulation_time / time_step)
    for _ in range(num_steps):
        with torch.no_grad():
            action = actor(torch.tensor(obs, device=device, dtype=torch.float32).unsqueeze(0))
            action = action.cpu().numpy()[0]
        
        obs, _, terminated, truncated, _ = env.step(action)
        
        if terminated or truncated:
            break
    
    # Конечная позиция из наблюдения
    x_end = float(obs[0])  # первая координата в obs это x
    y_end = float(obs[1])  # вторая координата это y
    
    env.close()
    
    # Вектор смещения
    dx = x_end - x_start
    dy = y_end - y_start
    
    return dx, dy


def compute_direction_field(
    actor, device,
    grid_resolution: int = 100,
    max_x: float = 2.5,
    top_y: float = 4.0,
    with_circle_obstacle: bool = True,
    circle_radius: float = 0.75,
    reward_params: dict = None,
    simulation_time: float = 0.4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Вычисляет поле направлений движения агента на сетке.
    
    Returns:
        (directions, magnitudes, colors): углы направлений (радианы), величины векторов, RGB цвета
    """
    xs = np.linspace(-max_x, max_x, grid_resolution)
    ys = np.linspace(0, top_y, grid_resolution)
    
    directions = np.zeros((grid_resolution, grid_resolution))
    magnitudes = np.zeros((grid_resolution, grid_resolution))
    
    print(f"🧭 Вычисляем поле направлений ({grid_resolution}x{grid_resolution} точек)...")
    
    for i, y in enumerate(tqdm(ys, desc="Сканируем сетку", leave=False)):
        for j, x in enumerate(xs):
            try:
                dx, dy = simulate_agent_movement(
                    actor, device, x, y,
                    simulation_time=simulation_time,
                    with_circle_obstacle=with_circle_obstacle,
                    circle_radius=circle_radius,
                    reward_params=reward_params
                )
                
                # Вычисляем угол направления (от 0 до 2π)
                angle = np.arctan2(dy, dx)  # возвращает от -π до π
                if angle < 0:
                    angle += 2 * np.pi
                
                # Величина вектора
                magnitude = np.sqrt(dx**2 + dy**2)
                
                directions[i, j] = angle
                magnitudes[i, j] = magnitude
                
            except Exception:
                # Если симуляция не удалась, ставим NaN
                directions[i, j] = np.nan
                magnitudes[i, j] = 0.0
    
    # Преобразуем углы в цвета (HSV -> RGB)
    # Hue: угол (0-360°), Saturation: 1.0, Value: по величине вектора
    import matplotlib.colors as mcolors
    
    colors = np.zeros((grid_resolution, grid_resolution, 3))
    for i in range(grid_resolution):
        for j in range(grid_resolution):
            if not np.isnan(directions[i, j]):
                # Hue: угол направления (0-1 соответствует 0-360°)
                hue = directions[i, j] / (2 * np.pi)
                # Saturation: высокая для насыщенных цветов
                saturation = 1.0
                # Value: кодируем скорость движения (яркий = быстро, бледный = медленно)
                # Нормализуем величину вектора с минимумом 0.6 для хорошей видимости направления
                value = np.clip(magnitudes[i, j] / np.nanmax(magnitudes) if np.nanmax(magnitudes) > 0 else 0, 0.6, 1.0)
                
                # Преобразуем HSV в RGB
                rgb = mcolors.hsv_to_rgb([hue, saturation, value])
                colors[i, j] = rgb
            else:
                colors[i, j] = [0.5, 0.5, 0.5]  # серый для недоступных точек
    
    return directions, magnitudes, colors


def create_spawn_map_visualization(
    spawn_points: list,
    save_path: Path,
    with_circle_obstacle: bool = True,
    circle_radius: float = 0.75,
    max_x: float = 2.5,
    top_y: float = 4.0,
    direction_field: tuple = None,
    title_text: str = None,
) -> None:
    """
    Создает визуализацию карты спавнов со стрелками, показывающими направление и скорость.
    
    Args:
        spawn_points: список точек спавна. Формат:
            - dict: {'x', 'y', 'theta', 'speed', ...} - стрелки с цветом по скорости
            - tuple: (x, y) - точки (для обратной совместимости)
        save_path: путь для сохранения картинки
        with_circle_obstacle: включить/выключить круглое препятствие
        circle_radius: радиус круглого препятствия
        max_x: максимальная координата X
        top_y: максимальная координата Y (цель)
        direction_field: (directions, magnitudes, colors) - поле направлений (опционально)
        title_text: заголовок графика (опционально)
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Если есть поле направлений, рисуем его как фон
    if direction_field is not None:
        directions, magnitudes, colors = direction_field
        ax.imshow(
            colors,
            extent=[-max_x, max_x, 0, top_y],
            origin='lower',
            aspect='auto',
            alpha=0.6,
            zorder=0
        )
    
    # Границы карты
    ax.set_xlim(-max_x - 0.2, max_x + 0.2)
    ax.set_ylim(-0.2, top_y + 0.2)
    
    # Эллипс (только контур)
    ellipse = patches.Ellipse(
        (-3.0, 2.0),
        width=2 * 4.0,
        height=2 * 1.0,
        facecolor="none",
        edgecolor="red",
        linewidth=2.5,
        alpha=0.3,
    )
    ax.add_patch(ellipse)
    
    # Круг (если включен)
    if with_circle_obstacle:
        circle = patches.Circle(
            (1.0, 2.0),
            radius=circle_radius,
            facecolor="none",
            edgecolor="red",
            linewidth=2.5,
            alpha=0.3,
        )
        ax.add_patch(circle)
    
    # Линия воды и отверстие
    ax.axhline(y=top_y, color="blue", linestyle="-", linewidth=3, alpha=0.7)
    hole_half = 0.8 / 2
    ax.plot([-hole_half, hole_half], [top_y, top_y], "green", linewidth=8, label="Цель")
    
    # Границы карты
    ax.axvline(x=-max_x, color="black", linestyle="--", alpha=0.5)
    ax.axvline(x=max_x, color="black", linestyle="--", alpha=0.5)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)
    
    # Точки спавна - рисуем стрелками с цветом по скорости
    if spawn_points:
        # Проверяем формат данных (старый tuple или новый dict)
        if isinstance(spawn_points[0], dict):
            # Новый формат: словари с полной информацией
            
            # Если есть episode_idx, рисуем линии траекторий (соединяем точки одного эпизода)
            if 'episode_idx' in spawn_points[0]:
                trajectories = {}
                for p in spawn_points:
                    ep_idx = p['episode_idx']
                    if ep_idx not in trajectories:
                        trajectories[ep_idx] = {'x': [], 'y': []}
                    trajectories[ep_idx]['x'].append(p['x'])
                    trajectories[ep_idx]['y'].append(p['y'])
                
                # Градиентная отрисовка линий (время внутри эпизода)
                # Используем turbo colormap
                from matplotlib.collections import LineCollection
                from matplotlib.colors import ListedColormap, BoundaryNorm
                
                line_cmap = plt.get_cmap('turbo')
                
                for ep_idx, data in trajectories.items():
                    x_data = np.array(data['x'])
                    y_data = np.array(data['y'])
                    
                    # Рисуем начало траектории большим кругом с прозрачностью 0.3
                    if len(x_data) > 0:
                        ax.scatter(x_data[0], y_data[0], s=200, c='red', alpha=0.3, zorder=2.5, edgecolors='none')

                    if len(x_data) > 1:
                        # Создаем сегменты линии
                        points = np.array([x_data, y_data]).T.reshape(-1, 1, 2)
                        segments = np.concatenate([points[:-1], points[1:]], axis=1)
                        
                        # Нормализуем время (индекс точки) от 0 до 1
                        # Чем позже точка в эпизоде, тем "теплее" цвет
                        norm = plt.Normalize(0, len(x_data) - 1)
                        lc = LineCollection(segments, cmap=line_cmap, norm=norm, alpha=0.6, linewidth=1.5, zorder=2)
                        
                        # Устанавливаем массив значений для colormap (индексы от 0 до N-1)
                        lc.set_array(np.arange(len(x_data) - 1))
                        
                        ax.add_collection(lc)

            xs = [p['x'] for p in spawn_points]
            ys = [p['y'] for p in spawn_points]
            thetas = [p['theta'] for p in spawn_points]
            speeds = [p['speed'] for p in spawn_points]
            
            # Нормализуем скорости для цветовой карты
            if speeds:
                speeds_array = np.array(speeds)
                max_speed = max(speeds_array.max(), 0.01)  # Избегаем деления на 0
                
                # Создаем colormap (от синего через зеленый к красному)
                from matplotlib.cm import viridis
                from matplotlib.colors import Normalize
                
                norm = Normalize(vmin=0, vmax=max_speed)
                cmap = viridis
                
                # Рисуем стрелки
                arrow_length = 0.075  # Длина стрелки в метрах (уменьшена в 2 раза)
                for x, y, theta, speed in zip(xs, ys, thetas, speeds):
                    # Вычисляем конец стрелки
                    dx = arrow_length * np.cos(theta)
                    dy = arrow_length * np.sin(theta)
                    
                    # Цвет в зависимости от скорости
                    color = cmap(norm(speed))
                    
                    # Рисуем стрелку
                    ax.arrow(x, y, dx, dy,
                            head_width=0.04, head_length=0.03,
                            fc=color, ec=color, alpha=0.7, 
                            length_includes_head=True, zorder=3)
                
                # Добавляем colorbar для скорости
                sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
                sm.set_array([])
                cbar = plt.colorbar(sm, ax=ax, orientation='vertical', pad=0.02, shrink=0.6)
                cbar.set_label('Скорость (м/с)', rotation=270, labelpad=20, fontsize=10)
        else:
            # Старый формат: кортежи (x, y)
            xs = [p[0] for p in spawn_points]
            ys = [p[1] for p in spawn_points]
            ax.scatter(xs, ys, c='blue', s=20, alpha=0.5, zorder=3, edgecolors='none')
    
    ax.set_xlabel("X (м)")
    ax.set_ylabel("Y (м)")
    
    # Заголовок с информацией о поле направлений
    if title_text:
        title = title_text
    elif spawn_points and isinstance(spawn_points[0], dict):
        # Новый формат со стрелками
        if direction_field is not None:
            title = f"Карта точек спавна (всего: {len(spawn_points)})\nСтрелки: угол и скорость дрона | Фон: поле направлений агента"
        else:
            title = f"Карта точек спавна (всего: {len(spawn_points)})\nСтрелки показывают угол дрона, цвет — начальную скорость"
    else:
        # Старый формат или пустой список
        if direction_field is not None:
            title = f"Карта точек спавна (всего: {len(spawn_points)})\nФон: поле направлений движения агента (цвет = направление)"
        else:
            title = f"Карта точек спавна (всего: {len(spawn_points)})"
    ax.set_title(title, fontsize=14, fontweight="bold")
    
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", framealpha=0.9)
    
    # Добавляем цветовую легенду для направлений если есть поле
    if direction_field is not None:
        # Создаем небольшую вставку с цветовым кругом направлений
        from matplotlib.patches import Wedge
        import matplotlib.colors as mcolors
        
        # Инсет для легенды направлений (вверху слева)
        axins = ax.inset_axes([0.02, 0.86, 0.12, 0.12])  # [left, bottom, width, height]
        axins.set_xlim(-1, 1)
        axins.set_ylim(-1, 1)
        axins.set_aspect('equal')
        axins.axis('off')
        
        # Рисуем цветовой круг
        n_segments = 36
        for i in range(n_segments):
            angle_start = i * 360 / n_segments
            angle_end = (i + 1) * 360 / n_segments
            angle_mid = (angle_start + angle_end) / 2
            
            # Цвет для этого направления
            hue = (angle_mid / 360.0)
            rgb = mcolors.hsv_to_rgb([hue, 0.9, 0.8])
            
            wedge = Wedge((0, 0), 1, angle_start, angle_end, facecolor=rgb, edgecolor='none')
            axins.add_patch(wedge)
        
        # Добавляем стрелки для основных направлений
        arrow_props = dict(arrowstyle='->', lw=1.5, color='black')
        axins.annotate('', xy=(0.9, 0), xytext=(0, 0), arrowprops=arrow_props)  # Вправо
        axins.annotate('', xy=(0, 0.9), xytext=(0, 0), arrowprops=arrow_props)  # Вверх
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_visit_heatmap(
    visit_grid: np.ndarray,
    save_path: Path,
    with_circle_obstacle: bool = True,
    circle_radius: float = 0.75,
    max_x: float = 2.5,
    top_y: float = 4.0,
    title_text: str = None,
) -> None:
    """
    Создает тепловую карту посещений агента за всю тренировку.
    
    Args:
        visit_grid: 2D массив (100x100) с количеством посещений каждой клетки
        save_path: путь для сохранения картинки
        with_circle_obstacle: включить/выключить круглое препятствие
        circle_radius: радиус круглого препятствия
        max_x: максимальная координата X
        top_y: максимальная координата Y (цель)
        title_text: заголовок графика (опционально)
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Логарифмическая шкала (добавляем 1 чтобы избежать log(0))
    visit_grid_log = np.log10(visit_grid + 1)
    
    # Отображаем тепловую карту
    im = ax.imshow(
        visit_grid_log.T,  # Транспонируем чтобы Y был вертикальным
        extent=[-max_x, max_x, 0, top_y],
        origin='lower',
        aspect='auto',
        cmap='turbo',
        interpolation='nearest'
    )
    
    # Добавляем colorbar с правильными метками
    cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02, shrink=0.8)
    cbar.set_label('Количество посещений', rotation=270, labelpad=20, fontsize=12)
    
    # Преобразуем логарифмические значения обратно в оригинальные для меток
    tick_locs = cbar.get_ticks()
    tick_labels = [f"{int(10**val - 1)}" if val > 0 else "0" for val in tick_locs]
    cbar.set_ticks(tick_locs)  # Явно устанавливаем позиции тиков
    cbar.set_ticklabels(tick_labels)
    
    # Эллипс (только контур)
    ellipse = patches.Ellipse(
        (-3.0, 2.0),
        width=2 * 4.0,
        height=2 * 1.0,
        facecolor="none",
        edgecolor="red",
        linewidth=2.5,
        alpha=0.8,
    )
    ax.add_patch(ellipse)
    
    # Круг (если включен)
    if with_circle_obstacle:
        circle = patches.Circle(
            (1.0, 2.0),
            radius=circle_radius,
            facecolor="none",
            edgecolor="red",
            linewidth=2.5,
            alpha=0.8,
        )
        ax.add_patch(circle)
    
    # Линия воды и отверстие (цель)
    ax.axhline(y=top_y, color="blue", linestyle="-", linewidth=3, alpha=0.9, label="Вода")
    hole_half = 0.8 / 2
    ax.plot([-hole_half, hole_half], [top_y, top_y], "green", linewidth=10, label="Цель", zorder=5)
    
    # Границы карты
    ax.axvline(x=-max_x, color="white", linestyle="--", alpha=0.7, linewidth=2)
    ax.axvline(x=max_x, color="white", linestyle="--", alpha=0.7, linewidth=2)
    ax.axhline(y=0, color="white", linestyle="--", alpha=0.7, linewidth=2)
    
    ax.set_xlim(-max_x - 0.2, max_x + 0.2)
    ax.set_ylim(-0.2, top_y + 0.2)
    ax.set_xlabel("X (м)", fontsize=12)
    ax.set_ylabel("Y (м)", fontsize=12)
    
    # Заголовок
    if title_text:
        title = title_text
    else:
        total_visits = int(visit_grid.sum())
        title = f"Тепловая карта посещений (шаги 0-{total_visits})"
    ax.set_title(title, fontsize=14, fontweight="bold")
    
    ax.grid(True, alpha=0.3, color='white', linewidth=0.5)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_trajectories_visualization(
    trajectories: list,
    save_path: Path,
    with_circle_obstacle: bool = True,
    circle_radius: float = 0.75,
    max_x: float = 2.5,
    top_y: float = 4.0,
) -> None:
    """
    Создает визуализацию траекторий, которые попали в replay buffer.

    Args:
        trajectories: список траекторий. Каждая траектория - список состояний:
            [{x, y, vx, vy, theta, ...}, ...]
        save_path: путь для сохранения картинки
        with_circle_obstacle: включить/выключить круглое препятствие
        circle_radius: радиус круглого препятствия
        max_x: максимальная координата X
        top_y: максимальная координата Y (цель)
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Границы карты
    ax.set_xlim(-max_x - 0.2, max_x + 0.2)
    ax.set_ylim(-0.2, top_y + 0.2)

    # Эллипс (только контур)
    ellipse = patches.Ellipse(
        (-3.0, 2.0),
        width=2 * 4.0,
        height=2 * 1.0,
        facecolor="none",
        edgecolor="red",
        linewidth=2.5,
        alpha=0.3,
    )
    ax.add_patch(ellipse)

    # Круг (если включен)
    if with_circle_obstacle:
        circle = patches.Circle(
            (1.0, 2.0),
            radius=circle_radius,
            facecolor="none",
            edgecolor="red",
            linewidth=2.5,
            alpha=0.3,
        )
        ax.add_patch(circle)

    # Линия воды и отверстие
    ax.axhline(y=top_y, color="blue", linestyle="-", linewidth=3, alpha=0.7)
    hole_half = 0.8 / 2
    ax.plot([-hole_half, hole_half], [top_y, top_y], "green", linewidth=8, label="Цель")

    # Границы карты
    ax.axvline(x=-max_x, color="black", linestyle="--", alpha=0.5)
    ax.axvline(x=max_x, color="black", linestyle="--", alpha=0.5)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

    # Рисуем траектории
    if trajectories:
        # Используем colormap для различения траекторий
        from matplotlib.cm import tab20
        from matplotlib.colors import Normalize

        n_traj = len(trajectories)
        norm = Normalize(vmin=0, vmax=max(n_traj - 1, 1))
        cmap = tab20

        for traj_idx, traj in enumerate(trajectories):
            if len(traj) < 2:
                continue  # Пропускаем слишком короткие траектории

            # Извлекаем координаты
            xs = [state['x'] for state in traj]
            ys = [state['y'] for state in traj]

            # Цвет траектории
            color = cmap(norm(traj_idx % 20))  # tab20 имеет 20 цветов

            # Рисуем траекторию как линию
            ax.plot(xs, ys, color=color, alpha=0.6, linewidth=1.5, zorder=1)

            # Отмечаем начало траектории кружком
            ax.plot(xs[0], ys[0], 'o', color=color, markersize=5, alpha=0.8, zorder=2)

            # Отмечаем конец траектории треугольником
            ax.plot(xs[-1], ys[-1], '^', color=color, markersize=6, alpha=0.8, zorder=2)

    ax.set_xlabel("X (м)", fontsize=12)
    ax.set_ylabel("Y (м)", fontsize=12)

    # Заголовок
    title = f"Траектории в replay buffer (всего: {len(trajectories)})\n○ — начало траектории, △ — конец"
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_env(
    env_id: str,
    seed: int,
    idx: int,
    capture_video: bool,
    run_name: str,
    max_episode_steps: int,
    with_circle_obstacle: bool,
    circle_radius: float,
    reward_goal_bonus: float,
    reward_time_penalty: float,
    reward_coef_y: float,
    reward_coef_x: float,
    reward_coef_vx: float,
    reward_coef_vy: float,
    reward_coef_omega: float,
    reward_bad_zone_penalty: float,
    spawn_random_angle: bool = True,
    spawn_velocity_std: float = 0.2,
    date_folder: str | None = None,
):
    def thunk():
        if capture_video and idx == 0:
            try:
                env = gym.make(
                    env_id,
                    render_mode="rgb_array",
                    render_style="heatmap",
                    seed=seed,
                    max_episode_steps=max_episode_steps,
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
            except TypeError:
                env = gym.make(env_id, render_mode="rgb_array")
            video_root = (
                f"{RUN_PATH}/videos/{date_folder}/{run_name}" if date_folder else f"{RUN_PATH}/videos/{run_name}"
            )
            env = gym.wrappers.RecordVideo(env, video_root, episode_trigger=lambda e: e % 5 == 0)
        else:
            try:
                env = gym.make(
                    env_id,
                    seed=seed,
                    max_episode_steps=max_episode_steps,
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
            except TypeError:
                env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


def run_plot_success(model_dir: Path) -> bool:
    """
    Запускает скрипт построения графика успехов по всем evaluation.
    
    Args:
        model_dir: путь к папке модели (например, run/map_runs/.../calf_arcs_XXX_seedYY)
    
    Returns:
        True если график построен успешно
    """
    try:
        plot_script = Path(__file__).parent.parent / "my_rep" / "plot_eval_success.py"
        if not plot_script.exists():
            return False
        
        # Определяем имя выходного файла в зависимости от типа модели
        model_name = model_dir.name
        if "calf" in model_name.lower():
            output_name = "success_calf.png"
        elif "td3" in model_name.lower():
            output_name = "success_td3.png"
        else:
            output_name = "success.png"
        
        cmd = [
            sys.executable,
            str(plot_script),
            str(model_dir),
            "--output",
            output_name,
        ]
        
        result = subprocess.run(
            cmd,
            cwd=str(Path(__file__).parent.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return result.returncode == 0
    except Exception:
        return False


def run_evaluation(
    model_path: str,
    grid_size: int,
    timeout: float,
    description: str,
    with_circle_obstacle: bool,
    circle_radius: float,
    model_dir: Path = None,
    reward_params: dict = None,
    eval_number: int = None,
) -> bool:
    try:
        eval_script = Path(__file__).parent / "eval_td3_batch.py"
        if not eval_script.exists():
            tqdm.write(f"⚠️  Скрипт evaluation не найден: {eval_script}")
            return False
        
        tqdm.write(f"   🤖 TD3 eval (только нейронка)")
        cmd = [
            sys.executable,
            str(eval_script),
            "--model-path",
            str(model_path),
            "--grid-nx",
            str(grid_size),
            "--grid-ny",
            str(grid_size),
            "--timeout",
            str(timeout),
            "--seed",
            "42",
        ]
        if not with_circle_obstacle:
            cmd.append("--no-with-circle-obstacle")

        # Добавляем параметр circle_radius
        cmd.extend(["--circle-radius", str(circle_radius)])
        
        # Добавляем номер evaluation
        if eval_number is not None:
            cmd.extend(["--eval-number", str(eval_number)])

        # Добавляем reward параметры если переданы
        if reward_params:
            cmd.extend(["--reward-goal-bonus", str(reward_params.get("goal_bonus", 2000.0))])
            cmd.extend(["--reward-time-penalty", str(reward_params.get("time_penalty", 0.2))])
            cmd.extend(["--reward-coef-y", str(reward_params.get("coef_y", 0.05))])
            cmd.extend(["--reward-coef-x", str(reward_params.get("coef_x", 0.05))])
            cmd.extend(["--reward-coef-vx", str(reward_params.get("coef_vx", 0.01))])
            cmd.extend(["--reward-coef-vy", str(reward_params.get("coef_vy", 0.01))])
            cmd.extend(["--reward-coef-omega", str(reward_params.get("coef_omega", 0.002))])
            cmd.extend(["--reward-bad-zone-penalty", str(reward_params.get("bad_zone_penalty", 15.0))])
        
        # Захватываем вывод для вывода через tqdm.write (только ошибки)
        result = subprocess.run(
            cmd,
            cwd=str(Path(__file__).parent.parent),
            capture_output=True,
            text=True,
        )
        
        # Выводим stderr если есть ошибки
        if result.stderr:
            for line in result.stderr.strip().split('\n'):
                if line.strip():
                    tqdm.write(f"  {line}")
        
        # После успешного evaluation строим график успехов (тихо)
        if result.returncode == 0 and model_dir is not None:
            run_plot_success(model_dir)
        else:
            if result.returncode != 0:
                tqdm.write(f"⚠️  Evaluation завершился с кодом {result.returncode}")
        
        return result.returncode == 0
    except Exception as e:
        tqdm.write(f"⚠️  Исключение при запуске evaluation: {e}")
        return False


def run_calf_evaluation(
    model_path: str,
    grid_size: int,
    timeout: float,
    description: str,
    with_circle_obstacle: bool,
    circle_radius: float,
    relax_prob: float,
    threshold: float,
    model_dir: Path = None,
    reward_params: dict = None,
    eval_number: int = None,
) -> bool:
    """
    Запускает CALF evaluation (микс нейронки и MPC) с текущей вероятностью fallback.
    """
    try:
        eval_script = Path(__file__).parent / "eval_calf_batch.py"
        if not eval_script.exists():
            tqdm.write(f"⚠️  Скрипт CALF evaluation не найден: {eval_script}")
            return False
        
        fallback_rate = 1.0 - relax_prob
        tqdm.write(f"   🔀 CALF eval (relax={relax_prob:.3f}, fallback~{fallback_rate*100:.1f}%)")
        
        cmd = [
            sys.executable,
            str(eval_script),
            "--model-path",
            str(model_path),
            "--grid-nx",
            str(grid_size),
            "--grid-ny",
            str(grid_size),
            "--timeout",
            str(timeout),
            "--seed",
            "42",
            "--relax-prob",
            str(relax_prob),
            "--critic-improvement-threshold",
            str(threshold),
        ]
        
        if not with_circle_obstacle:
            cmd.append("--no-with-circle-obstacle")

        # Добавляем параметры
        cmd.extend(["--circle-radius", str(circle_radius)])
        
        if eval_number is not None:
            cmd.extend(["--eval-number", str(eval_number)])

        # Добавляем reward параметры
        if reward_params:
            cmd.extend(["--reward-goal-bonus", str(reward_params.get("goal_bonus", 2000.0))])
            cmd.extend(["--reward-time-penalty", str(reward_params.get("time_penalty", 0.2))])
            cmd.extend(["--reward-coef-y", str(reward_params.get("coef_y", 0.05))])
            cmd.extend(["--reward-coef-x", str(reward_params.get("coef_x", 0.05))])
            cmd.extend(["--reward-coef-vx", str(reward_params.get("coef_vx", 0.01))])
            cmd.extend(["--reward-coef-vy", str(reward_params.get("coef_vy", 0.01))])
            cmd.extend(["--reward-coef-omega", str(reward_params.get("coef_omega", 0.002))])
            cmd.extend(["--reward-bad-zone-penalty", str(reward_params.get("bad_zone_penalty", 15.0))])
        
        # Запускаем
        result = subprocess.run(
            cmd,
            cwd=str(Path(__file__).parent.parent),
            capture_output=True,
            text=True,
        )
        
        # Выводим stderr если есть ошибки
        if result.stderr:
            for line in result.stderr.strip().split('\n'):
                if line.strip():
                    tqdm.write(f"  {line}")
        
        if result.returncode != 0:
            tqdm.write(f"⚠️  CALF Evaluation завершился с кодом {result.returncode}")
        
        return result.returncode == 0
    except Exception as e:
        tqdm.write(f"⚠️  Исключение при запуске CALF evaluation: {e}")
        return False


@mlflow_monitoring()
def main(args: Args):
    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.backends.cudnn.benchmark = False  # КРИТИЧНО для воспроизводимости!

    # Videos path tag
    os.makedirs(f"{RUN_PATH}/videos/{args.date_folder}", exist_ok=True)
    mlflow.set_tag("videos_path", f"{RUN_PATH}/videos/{args.date_folder}/{args.mlflow.run_name}")

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # Env
    envs = gym.vector.SyncVectorEnv(
        [
            make_env(
                args.env_id,
                args.seed + i,
                i,
                args.capture_video,
                args.mlflow.run_name,
                args.max_episode_steps,
                args.with_circle_obstacle,
                args.circle_radius,
                args.reward_goal_bonus,
                args.reward_time_penalty,
                args.reward_coef_y,
                args.reward_coef_x,
                args.reward_coef_vx,
                args.reward_coef_vy,
                args.reward_coef_omega,
                args.reward_bad_zone_penalty,
                args.spawn_random_angle,
                args.spawn_velocity_std,
                args.date_folder,
            )
            for i in range(args.num_envs)
        ]
    )

    # Arcs
    MAX_X = 2.5
    TOP_Y = 4.0
    bad_zone_params = {
        "ellipse": {
            "enabled": True,
            "center_x": -3.0,
            "center_y": 2.0,
            "a": 4.0,
            "b": 1.0,
        },
        "circle": {
            "enabled": args.with_circle_obstacle,
            "center_x": 1.0,
            "center_y": 2.0,
            "radius": args.circle_radius,
        },
    }
    generator = SpawnAreaGeneratorGradualDensity(
        a=2 * MAX_X,
        b=TOP_Y,
        ro=args.ro,
        density_growth_factor=args.density_growth_factor,
        bad_zone_params=bad_zone_params
    )
    # Генерируем все точки (фильтрация плохой зоны будет в цикле тренировки)
    arcs = generator.generate_arcs(exclude_bad_zone=False)

    total_points = sum(len(arc) for arc in arcs)
    total_episodes_one_cycle = total_points * args.arc_repeats * args.spawn_repeats
    total_episodes = total_episodes_one_cycle * args.full_cycle_repeats
    total_steps = total_episodes * args.max_episode_steps
    print(f"Создано {len(arcs)} дуг с {total_points} уникальными точками")
    print(f"Повторов на дугу: {args.arc_repeats}, повторов точки спавна: {args.spawn_repeats}, полных циклов: {args.full_cycle_repeats}")
    print(f"Общее количество эпизодов: {total_episodes}")
    print(f"Максимальные шаги на эпизод: {args.max_episode_steps}")
    print(f"ИТОГО шагов (steps): ~{total_steps:,}")

    # Networks (TD3 backbones)
    actor, qf1, qf2, target_actor, qf1_target, qf2_target = create_td3_networks(envs, device)
    
    # Load pretrained model if specified
    if args.load_model_path:
        print(f"📥 Загрузка модели из: {args.load_model_path}")
        try:
            from src.models import load_td3_model
            # Загружаем чекпоинт
            # Функция load_td3_model возвращает (actor, info), но нам нужно загрузить веса во все сети
            # weights_only=False нужен для загрузки numpy объектов внутри чекпоинта
            checkpoint = torch.load(args.load_model_path, map_location=device, weights_only=False)
            
            # Загружаем веса
            actor.load_state_dict(checkpoint["actor"])
            qf1.load_state_dict(checkpoint["qf1"])
            qf2.load_state_dict(checkpoint["qf2"])
            
            # Обновляем target сети
            target_actor.load_state_dict(actor.state_dict())
            qf1_target.load_state_dict(qf1.state_dict())
            qf2_target.load_state_dict(qf2.state_dict())
            
            print(f"✅ Модель успешно загружена (global_step в чекпоинте: {checkpoint.get('global_step', 'N/A')})")
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            raise e

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.learning_rate)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.learning_rate)

    # Runs structure
    current_date = datetime.now().strftime("%Y-%m-%d")
    map_runs_dir = Path(RUN_PATH) / "map_runs" / current_date
    calf_counter = 1
    while True:
        model_dir = map_runs_dir / f"calf_arcs_{calf_counter:03d}_seed{args.seed}"
        if not model_dir.exists():
            break
        calf_counter += 1
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Создана папка модели: {model_dir}")

    # Сохраняем сообщение о запуске
    if args.run_message:
        run_message_path = model_dir / "RUN_MESSAGE.md"
        with open(run_message_path, "w", encoding="utf-8") as f:
            f.write(f"# Сообщение о запуске тренировки\n\n")
            f.write(f"**Дата и время:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Seed:** {args.seed}\n\n")
            f.write(f"**Эксперимент:** calf_arcs_{calf_counter:03d}\n\n")
            f.write(f"## Описание\n\n")
            f.write(f"{args.run_message}\n")
        print(f"📝 Сообщение сохранено: {run_message_path}")
    else:
        print(f"⚠️  Сообщение о запуске не указано")

    # Сохраняем конфиг тренировки, чтобы папка не была пустой
    config = {
        "experiment_type": "train_calf_arcs",
        "timestamp": datetime.now().isoformat(),
        "run_message": args.run_message,
        "args": {
            "env_id": args.env_id,
            "total_timesteps": args.total_timesteps,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "tau": args.tau,
            "policy_noise": args.policy_noise,
            "exploration_noise": args.exploration_noise,
            "learning_starts": args.learning_starts,
            "policy_frequency": args.policy_frequency,
            "noise_clip": args.noise_clip,
            "max_episode_steps": args.max_episode_steps,
            "seed": args.seed,
            "ro": args.ro,
            "arc_repeats": args.arc_repeats,
            "spawn_repeats": args.spawn_repeats,
            "full_cycle_repeats": args.full_cycle_repeats,
            "with_circle_obstacle": args.with_circle_obstacle,
            "bad_zone_spawn_probability": args.bad_zone_spawn_probability,
            "circle_radius": args.circle_radius,
            "uniform_spawn_prob": args.uniform_spawn_prob,
            # CALF
            "calfq_threshold": args.calfq_critic_improvement_threshold,
            "calfq_p_relax_init": args.calfq_p_relax_init,
        },
        "reward_params": {
            "time_step": 0.02,  # TIME_STEP константа из среды
            "goal_bonus": args.reward_goal_bonus,
            "time_penalty": args.reward_time_penalty,
            "coef_y": args.reward_coef_y,
            "coef_x": args.reward_coef_x,
            "coef_vx": args.reward_coef_vx,
            "coef_vy": args.reward_coef_vy,
            "coef_omega": args.reward_coef_omega,
            "bad_zone_penalty": args.reward_bad_zone_penalty,
            "top_y": TOP_Y,  # Целевая высота (из arc_generation)
        },
        "arc_generation": {
            "total_arcs": len(arcs),
            "max_x": MAX_X,
            "top_y": TOP_Y,
        },
        "device": str(device),
        "model_dir": str(model_dir),
    }

    config_path = model_dir / "train_config.json"
    try:
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, default=str)
        mlflow.set_tag("config_path", str(config_path))
    except Exception as e:
        print(f"⚠️  Не удалось сохранить train_config.json: {e}")

    # Log basic params
    mlflow.log_params(
        {
            "env_id": args.env_id,
            "total_timesteps": args.total_timesteps,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gamma": args.gamma,
            "tau": args.tau,
            "policy_noise": args.policy_noise,
            "exploration_noise": args.exploration_noise,
            "learning_starts": args.learning_starts,
            "policy_frequency": args.policy_frequency,
            "noise_clip": args.noise_clip,
            "max_episode_steps": args.max_episode_steps,
            "seed": args.seed,
            "ro": args.ro,
            "arc_repeats": args.arc_repeats,
            "spawn_repeats": args.spawn_repeats,
            "with_circle_obstacle": args.with_circle_obstacle,
            "circle_radius": args.circle_radius,
            "bad_zone_spawn_probability": args.bad_zone_spawn_probability,
            "uniform_spawn_prob": args.uniform_spawn_prob,
            "calfq_threshold": args.calfq_critic_improvement_threshold,
            "calfq_p_relax_init": args.calfq_p_relax_init,
        }
    )
    mlflow.set_tag("model_dir", str(model_dir))

    # Replay buffer
    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        n_envs=args.num_envs,
        handle_timeout_termination=False,
    )

    # Q-values helper (min of target critics)
    def q_values(obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            act_t = torch.as_tensor(actions, dtype=torch.float32, device=device)
            q1 = qf1_target(obs_t, act_t)
            q2 = qf2_target(obs_t, act_t)
            return torch.min(q1, q2).cpu().numpy()

    # Controller for safe actions
    if args.env_id.startswith("UnderwaterDrone"):
        # Передаем параметры препятствий в контроллер
        obstacle_params = {
            'circle_radius': args.circle_radius,
            'enable_circle': args.with_circle_obstacle,
            'enable_ellipse': True,  # эллипс всегда включен
        }
        controller = UnderwaterDroneNominalController(
            seed=args.seed,
            obstacle_params=obstacle_params,
            use_gpu=True  # GPU-ускорение для MPC
        )
        print(f"🎮 MPC контроллер инициализирован (circle_radius={args.circle_radius}, GPU=enabled, n_samples={controller.n_samples}, horizon={controller.horizon})")
    else:
        raise ValueError(f"Environment {args.env_id} not supported")

    # Training state
    global_step = args.start_global_step
    episode_count = args.start_episode_count
    best_q_values = np.full(shape=(envs.num_envs, 1), fill_value=-np.inf)
    relax_probs = np.full(shape=(envs.num_envs, 1), fill_value=args.calfq_p_relax_init)
    
    if global_step > 0 or episode_count > 0:
        print(f"🔄 Возобновление обучения с шага {global_step} и эпизода {episode_count}")
        print(f"   (Прогресс: {episode_count/total_episodes*100:.1f}%)")
    
    # Трекинг fallback (использование безопасных действий)
    fallback_window = deque(maxlen=100)  # Окно для скользящего среднего
    
    # Трекинг episode rewards для визуализации
    episode_rewards_history = []  # список словарей: {global_step, episode_return, episode_length}
    episode_rewards_window = deque(maxlen=100)  # окно для скользящего среднего
    
    # Трекинг фактических точек спавна (с размытием)
    actual_spawn_points = []  # список словарей: {x, y, theta, v_x, v_y, omega, speed}
    
    # Трекинг посещенных состояний между эвалами
    visited_states_buffer = [] 
    
    # Глобальная тепловая карта посещений (100x100 клеток, не очищается за всю тренировку)
    grid_size = 100
    global_visit_grid = np.zeros((grid_size, grid_size), dtype=np.int64)
    
    # Статистика по пропущенным спавнам в плохой зоне
    skipped_bad_zone_spawns = 0
    total_bad_zone_spawns = 0

    print("🚀 Начинаем обучение CALF с дугами!")
    print(f"📊 Вероятность спавна в плохой зоне: {args.bad_zone_spawn_probability * 100:.1f}%")
    print(f"🎲 Вероятность случайного спавна (Uniform): {args.uniform_spawn_prob * 100:.1f}%")

    # Прогресс-бары
    overall_pbar = tqdm(
        total=total_episodes,
        initial=episode_count,
        desc="🌐 Всего точек",
        position=0,
        leave=True,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
    )
    
    # Прогресс-бар для evaluation (позиция 7, после episode_pbar)
    eval_pbar = tqdm(
        total=args.eval_every,
        initial=global_step % args.eval_every,
        desc="📊 До eval",
        position=7,
        leave=False,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
    )
    
    # Создаем папку для evaluation результатов
    evals_dir = model_dir / "evals"
    evals_dir.mkdir(exist_ok=True)
    
    # === Трекинг evaluation и прогноз времени ===
    eval_history = []  # список словарей: {progress_pct, eval_time, timestamp}
    training_start_time = time.time()

    # Cycles → arcs → repeats → points
    cycle_pbar = tqdm(range(args.full_cycle_repeats), desc="🔄 Полные циклы", position=1, leave=True)
    for cycle in cycle_pbar:
        cycle_pbar.set_description(f"🔄 Полный цикл {cycle + 1}/{args.full_cycle_repeats}")
        # Генерируем все точки (фильтрация плохой зоны будет в цикле тренировки)
        arcs = generator.generate_arcs(exclude_bad_zone=False)

        arc_pbar = tqdm(
            enumerate(arcs),
            total=len(arcs),
            desc="🎯 Дуги",
            position=2,
            leave=False,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
        )
        for arc_idx, arc_points in arc_pbar:
            repeat_pbar = tqdm(
                range(args.arc_repeats), desc="📍 Повторы", position=3, leave=False,
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}"
            )
            for repeat in repeat_pbar:
                repeat_pbar.set_description(f"📍 Повтор {repeat + 1}/{args.arc_repeats}")

                # Рандомизация порядка точек, если включена
                if args.randomize_arc_points:
                    # Создаем список индексов и перемешиваем его
                    point_indices = np.random.permutation(len(arc_points))
                    points_to_iterate = [(idx, arc_points[idx]) for idx in point_indices]
                else:
                    # Последовательный перебор
                    points_to_iterate = list(enumerate(arc_points))

                points_pbar = tqdm(
                    points_to_iterate,
                    total=len(arc_points),
                    desc="🎮 Точки",
                    position=4,
                    leave=False,
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
                )
                for point_idx, (x, y) in points_pbar:
                    # Цикл повторов спавна с шумом
                    spawn_repeat_pbar = tqdm(
                        range(args.spawn_repeats),
                        desc="🔄 Повторы спавна",
                        position=5,
                        leave=False,
                        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
                    )
                    for spawn_repeat_idx in spawn_repeat_pbar:
                        spawn_repeat_pbar.set_description(f"🔄 Повтор спавна {spawn_repeat_idx + 1}/{args.spawn_repeats}")
                        
                        # --- Логика выбора спавна (Арка или Uniform) ---
                        use_uniform_spawn = np.random.random() < args.uniform_spawn_prob
                        
                        x_noisy, y_noisy = 0.0, 0.0
                        
                        if use_uniform_spawn:
                            # Спавним в случайном месте карты
                            # Пытаемся найти валидную точку (не в препятствии)
                            # Но с учетом bad_zone_spawn_probability
                            for _ in range(10): # 10 попыток найти точку
                                rx = np.random.uniform(-MAX_X, MAX_X)
                                ry = np.random.uniform(0, TOP_Y)
                                
                                # Проверка на плохую зону
                                if is_point_in_bad_zone(
                                    rx, ry,
                                    with_circle=args.with_circle_obstacle,
                                    circle_radius=args.circle_radius
                                ):
                                    # Если попали в плохую зону
                                    total_bad_zone_spawns += 1
                                    if np.random.random() > args.bad_zone_spawn_probability:
                                        # Пропускаем, ищем дальше
                                        skipped_bad_zone_spawns += 1
                                        continue
                                    else:
                                        # Принимаем точку в плохой зоне
                                        x_noisy, y_noisy = rx, ry
                                        break
                                else:
                                    # Точка в хорошей зоне - принимаем сразу
                                    x_noisy, y_noisy = rx, ry
                                    break
                            else:
                                # Если не удалось найти точку за 10 попыток (маловероятно), 
                                # фоллбэчимся на текущую точку арки с шумом
                                use_uniform_spawn = False
                        
                        if not use_uniform_spawn:
                            # Используем точку из арки с шумом (стандартная логика)
                            # Применяем гауссовское размытие к точке спавна для увеличения разнообразия
                            x_noisy, y_noisy = add_gaussian_noise_to_spawn(
                                float(x), float(y), 
                                rho=1.0 / args.ro,  # Используем расстояние между точками
                                p=args.spawn_noise_p  # Вероятность попадания в радиус
                            )
                            
                            # Проверяем плохую зону и применяем вероятностный фильтр
                            if is_point_in_bad_zone(
                                x_noisy, y_noisy,
                                with_circle=args.with_circle_obstacle,
                                circle_radius=args.circle_radius
                            ):
                                total_bad_zone_spawns += 1
                                # Точка в плохой зоне - используем с вероятностью bad_zone_spawn_probability
                                if np.random.random() > args.bad_zone_spawn_probability:
                                    # Пропускаем этот спавн
                                    skipped_bad_zone_spawns += 1
                                    continue

                        # Обрезаем по границам карты
                        x_noisy = np.clip(x_noisy, -MAX_X + 0.01, MAX_X - 0.01)
                        y_noisy = np.clip(y_noisy, 0.01, TOP_Y - 0.01)
                        
                        # Set start position and reset
                        envs.envs[0].set_start_position(x_noisy, y_noisy)
                        # ИСПРАВЛЕНИЕ: не передаем seed в reset, чтобы использовать внутренний RNG окружения
                        obs, _ = envs.reset()
                        
                        # Сохраняем фактическую точку спавна с полным состоянием
                        # obs = [x, y, cos(theta), sin(theta), v_x, v_y, omega]
                        obs_single = obs[0] if len(obs.shape) > 1 else obs
                        theta_actual = np.arctan2(obs_single[3], obs_single[2])  # arctan2(sin, cos)
                        v_x_actual = float(obs_single[4])
                        v_y_actual = float(obs_single[5])
                        omega_actual = float(obs_single[6])
                        speed_actual = np.sqrt(v_x_actual**2 + v_y_actual**2)
                        
                        actual_spawn_points.append({
                            'x': float(obs_single[0]),
                            'y': float(obs_single[1]),
                            'theta': float(theta_actual),
                            'v_x': v_x_actual,
                            'v_y': v_y_actual,
                            'omega': omega_actual,
                            'speed': float(speed_actual)
                        })

                        # Episode loop
                        episode_pbar = tqdm(
                            range(args.max_episode_steps),
                            desc="⚡ Шаги",
                            position=6,
                            leave=False,
                            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
                        )
                        for step in episode_pbar:
                            global_step += 1
                            
                            # Обновляем прогресс-бар evaluation
                            eval_pbar.update(1)

                            # Сохраняем посещенное состояние для visited_states_latest.png (со стрелками)
                            if global_step % args.visited_states_tracking_frequency == 0:
                                o_vis = obs[0]
                                visited_states_buffer.append({
                                    'x': float(o_vis[0]),
                                    'y': float(o_vis[1]),
                                    'theta': float(np.arctan2(o_vis[3], o_vis[2])),
                                    'speed': float(np.sqrt(o_vis[4]**2 + o_vis[5]**2)),
                                    'v_x': float(o_vis[4]),
                                    'v_y': float(o_vis[5]),
                                    'omega': float(o_vis[6]),
                                    'episode_idx': episode_count,
                                })
                            
                            # Обновляем глобальную тепловую карту (visit_heatmap.png)
                            if global_step % args.visit_tracking_frequency == 0:
                                o_vis = obs[0]
                                x_pos = float(o_vis[0])
                                y_pos = float(o_vis[1])
                                
                                # Преобразуем координаты в индексы сетки (100x100)
                                # X: от -MAX_X до MAX_X -> индекс от 0 до grid_size-1
                                # Y: от 0 до TOP_Y -> индекс от 0 до grid_size-1
                                grid_x = int((x_pos + MAX_X) / (2 * MAX_X) * grid_size)
                                grid_y = int(y_pos / TOP_Y * grid_size)
                                
                                # Проверяем границы и увеличиваем счетчик
                                if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                                    global_visit_grid[grid_x, grid_y] += 1

                            # Action proposal
                            if global_step < args.learning_starts:
                                actions = np.array(
                                    [envs.single_action_space.sample() for _ in range(envs.num_envs)]
                                )
                            else:
                                with torch.no_grad():
                                    actions = actor(torch.tensor(obs, device=device, dtype=torch.float32))
                                    actions += torch.normal(0, actor.action_scale * args.exploration_noise)
                                    actions = (
                                        actions.cpu()
                                        .numpy()
                                        .clip(envs.single_action_space.low, envs.single_action_space.high)
                                    )

                            # CALF mixing
                            current_q = q_values(obs, actions)
                            is_improved = current_q > best_q_values + args.calfq_critic_improvement_threshold
                            # Контроллер ожидает obs формы (7,), а не (1,7)
                            safe_action = controller.get_action(obs[0])
                            # Приводим безопасное действие к форме батча (num_envs, action_dim)
                            safe_actions = np.broadcast_to(np.asarray(safe_action, dtype=float), actions.shape)
                            
                            # Обновляем relax_prob по настраиваемой функции фейдинга
                            # t идет от 0.0 (начало) до 1.0 (конец обучения)
                            # ИСПРАВЛЕНИЕ: используем episode_count вместо global_step для корректного прогресса
                            t = min(1.0, episode_count / total_episodes)
                            fadeout_progress = fadeout_profile_function(t)
                            target_relax = args.calfq_p_relax_init + (1.0 - args.calfq_p_relax_init) * fadeout_progress
                            relax_probs = np.full_like(relax_probs, target_relax)
                            
                            current_actions = np.where(
                                np.logical_or(is_improved, np.random.rand(*relax_probs.shape) < relax_probs),
                                actions,
                                safe_actions,
                            )
                            safe_actions_mask = ~np.logical_or(
                                is_improved, np.random.rand(*relax_probs.shape) < relax_probs
                            )
                            
                            # Трекинг частоты fallback (использование безопасных действий)
                            fallback_rate = float(np.mean(safe_actions_mask))
                            fallback_window.append(fallback_rate)

                            # Step
                            next_obs, rewards, terminations, truncations, infos = envs.step(
                                np.array(current_actions, dtype=float)
                            )

                            # Update best q
                            best_q_values = np.where(is_improved, current_q, best_q_values)

                            # ИСПРАВЛЕНИЕ КРИТИЧЕСКОЙ ОШИБКИ:
                            # 1. Было: rb.add(..., actions, ...) - добавляли действия актера, а не фактически выполненные
                            #    Стало: rb.add(..., current_actions, ...) - добавляем то, что реально выполнили
                            #    Причина: Нужна правильная пара (state, executed_action, reward, next_state)
                            #
                            # 2. Было: if np.any(~safe_actions_mask) - добавляли только когда не использовали safe action
                            #    Стало: добавляем ВСЕ переходы в буфер
                            #    Причина: Нужно больше данных для обучения. Safe actions тоже дают полезный опыт.
                            #             Оригинальный CALF добавляет все переходы в буфер.
                            real_next_obs = next_obs.copy()
                            for idx, (trunc, term) in enumerate(zip(truncations, terminations)):
                                if trunc:
                                    real_next_obs[idx] = infos["final_observation"][idx]
                                if trunc or term:
                                    best_q_values[idx, 0] = -np.inf
                                    # relax_probs теперь обновляется глобально каждый шаг, 
                                    # не нужно сбрасывать при завершении эпизода

                            # Добавляем ВСЕ переходы в буфер с ФАКТИЧЕСКИ выполненными действиями
                            rb.add(obs, real_next_obs, current_actions, rewards, terminations, infos)

                            obs = next_obs

                            # TD3 updates
                            if global_step > args.learning_starts:
                                data = rb.sample(args.batch_size)
                                with torch.no_grad():
                                    clipped_noise = (
                                        torch.randn_like(data.actions, device=device) * args.policy_noise
                                    ).clamp(-args.noise_clip, args.noise_clip) * target_actor.action_scale

                                    next_state_actions = (
                                        target_actor(data.next_observations) + clipped_noise
                                    ).clamp(
                                        envs.single_action_space.low[0], envs.single_action_space.high[0]
                                    )
                                    qf1_next_target = qf1_target(data.next_observations, next_state_actions)
                                    qf2_next_target = qf2_target(data.next_observations, next_state_actions)
                                    min_qf_next_target = torch.min(qf1_next_target, qf2_next_target)
                                    next_q_value = data.rewards.flatten() + (
                                        1 - data.dones.flatten()
                                    ) * args.gamma * (min_qf_next_target).view(-1)

                                qf1_a_values = qf1(data.observations, data.actions).view(-1)
                                qf2_a_values = qf2(data.observations, data.actions).view(-1)
                                qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
                                qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
                                qf_loss = qf1_loss + qf2_loss

                                q_optimizer.zero_grad()
                                qf_loss.backward()
                                q_optimizer.step()

                                if global_step % args.policy_frequency == 0:
                                    actor_loss = -qf1(data.observations, actor(data.observations)).mean()
                                    actor_optimizer.zero_grad()
                                    actor_loss.backward()
                                    actor_optimizer.step()

                                    # update targets
                                    for param, target_param in zip(actor.parameters(), target_actor.parameters()):
                                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                                    for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                                    for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

                            # Промежуточное сохранение и evaluation
                            # Первая eval сразу после learning_starts, затем каждые eval_every шагов
                            if (
                                args.auto_eval
                                and global_step >= args.learning_starts
                                and (global_step - args.learning_starts) % args.eval_every == 0
                                and args.save_model
                            ):
                                temp_model_path = model_dir / "model.pt"
                                temp_additional_info = {
                                "intermediate_global_step": global_step,
                                "total_episodes_trained": episode_count,
                                "checkpoint_type": "intermediate",
                                "mlflow_run_id": (
                                    mlflow.active_run().info.run_id if mlflow.active_run() else None
                                ),
                                }
                                save_td3_model(
                                actor=actor,
                                qf1=qf1,
                                qf2=qf2,
                                qf1_target=qf1_target,
                                qf2_target=qf2_target,
                                global_step=global_step,
                                save_path=str(temp_model_path),
                                additional_info=temp_additional_info,
                                )

                                # Сохраняем replay buffer (всегда перезаписываем один файл в корне run)
                                try:
                                    buffer_path = model_dir / "replay_buffer.pkl"
                                    # Атомарное сохранение: пишем во временный файл, потом переименовываем
                                    buffer_tmp_path = model_dir / "replay_buffer.tmp.pkl"
                                    with open(buffer_tmp_path, "wb") as f:
                                        pickle.dump(rb, f)
                                    os.replace(buffer_tmp_path, buffer_path)
                                    # tqdm.write(f"💾 Replay buffer updated: {buffer_path.name}")
                                except Exception as e:
                                    tqdm.write(f"⚠️  Ошибка сохранения replay buffer: {e}")
                            
                                # Сбрасываем и перезапускаем прогресс-бар evaluation
                                eval_pbar.reset()
                                eval_pbar.set_description(f"📊 Eval #{global_step // args.eval_every}")
                            
                                # === Трекинг времени evaluation ===
                                eval_start_time = time.time()
                                current_progress_pct = (episode_count / total_episodes) * 100
                            
                                # Собираем reward параметры для передачи в eval
                                eval_reward_params = {
                                "goal_bonus": args.reward_goal_bonus,
                                "time_penalty": args.reward_time_penalty,
                                "coef_y": args.reward_coef_y,
                                "coef_x": args.reward_coef_x,
                                "coef_vx": args.reward_coef_vx,
                                "coef_vy": args.reward_coef_vy,
                                "coef_omega": args.reward_coef_omega,
                                "bad_zone_penalty": args.reward_bad_zone_penalty,
                                }
                                
                                # Вычисляем номер eval'а и текущий relax_prob
                                eval_num = global_step // args.eval_every
                                
                                # Создаем подпапку для текущего евала
                                current_eval_dir = evals_dir / f"eval_{eval_num:03d}"
                                current_eval_dir.mkdir(exist_ok=True)

                                t = min(1.0, episode_count / total_episodes)
                                fadeout_progress = fadeout_profile_function(t)
                                current_relax_prob = args.calfq_p_relax_init + (1.0 - args.calfq_p_relax_init) * fadeout_progress

                                # TD3 evaluation (только нейронка)
                                ok = run_evaluation(
                                model_path=str(temp_model_path),
                                grid_size=args.eval_grid_size,
                                timeout=args.eval_timeout,
                                description=f"промежуточный (шаг {global_step})",
                                with_circle_obstacle=args.with_circle_obstacle,
                                circle_radius=args.circle_radius,
                                model_dir=model_dir,
                                reward_params=eval_reward_params,
                                eval_number=eval_num,
                                )
                            
                                # Сохраняем данные evaluation
                                eval_time = time.time() - eval_start_time
                                avg_fallback_rate = np.mean(fallback_window) if len(fallback_window) > 0 else 0.0
                                eval_history.append({
                                "progress_pct": current_progress_pct,
                                "eval_time": eval_time,
                                "timestamp": time.time(),
                                "global_step": global_step,
                                "fallback_rate": float(avg_fallback_rate),
                                "relax_prob": float(np.mean(relax_probs)),
                                })
                            
                                # Сохраняем историю evaluation в файл после каждого eval
                                eval_history_path = model_dir / "eval_history.json"
                                with open(eval_history_path, "w") as f:
                                    json.dump(eval_history, f, indent=2)
                            
                                if ok:
                                    mlflow.log_metric("evaluation/completed", 1, global_step)
                                    mlflow.log_metric("evaluation/time_seconds", eval_time, global_step)
                            
                                # Логируем fallback rate (скользящее среднее)
                                if len(fallback_window) > 0:
                                    avg_fallback_rate = np.mean(fallback_window)
                                    mlflow.log_metric("calf/fallback_rate", avg_fallback_rate, global_step)
                                    mlflow.log_metric("calf/relax_prob", np.mean(relax_probs), global_step)
                                
                                # Логируем целевой relax_prob (показывает четкие ступеньки)
                                # ИСПРАВЛЕНИЕ: используем episode_count вместо global_step
                                    t = min(1.0, episode_count / total_episodes)
                                    fadeout_progress = fadeout_profile_function(t)
                                    target_relax = args.calfq_p_relax_init + (1.0 - args.calfq_p_relax_init) * fadeout_progress
                                    mlflow.log_metric("calf/target_relax_prob", target_relax, global_step)
                                    mlflow.log_metric("calf/target_fallback_rate", 1.0 - target_relax, global_step)
                            
                            # === Прогноз оставшегося времени ===
                                if len(eval_history) >= 2:
                                    # Считаем среднюю скорость прогресса (% в час)
                                    total_training_time = time.time() - training_start_time
                                    progress_speed = current_progress_pct / (total_training_time / 3600)  # % в час
                                    
                                    # Оставшийся процент
                                    remaining_pct = 100 - current_progress_pct
                                    
                                    # Оценка оставшегося времени
                                    if progress_speed > 0:
                                        remaining_hours = remaining_pct / progress_speed
                                        remaining_mins = remaining_hours * 60
                                    
                                        # Средняя длительность evaluation
                                        avg_eval_time = np.mean([e["eval_time"] for e in eval_history[-5:]])
                                    
                                        # Количество оставшихся evaluations
                                        # Используем фактическое total_steps (из дуг), а не args.total_timesteps
                                        remaining_steps = total_steps - global_step
                                        remaining_evals = max(0, remaining_steps // args.eval_every)
                                        total_eval_time = remaining_evals * avg_eval_time
                                    
                                        # Красивый вывод
                                        tqdm.write("")
                                        tqdm.write("╔═══════════════════════════════════════════════════════╗")
                                        tqdm.write("║          📊 ПРОГНОЗ ВРЕМЕНИ ОБУЧЕНИЯ                  ║")
                                        tqdm.write("╠═══════════════════════════════════════════════════════╣")
                                        tqdm.write(f"║  Прогресс:          {current_progress_pct:5.2f}%                       ║")
                                        tqdm.write(f"║  Скорость:          {progress_speed:5.2f}% / час                ║")
                                        tqdm.write(f"║  Eval времени:      {eval_time:5.1f}с (avg: {avg_eval_time:5.1f}с)      ║")
                                        if remaining_hours < 1:
                                            tqdm.write(f"║  Осталось:          ~{remaining_mins:4.0f} минут                   ║")
                                        else:
                                            tqdm.write(f"║  Осталось:          ~{remaining_hours:4.1f}ч ({remaining_mins:4.0f} мин)    ║")
                                        tqdm.write(f"║  Eval осталось:     {remaining_evals:3d} раз (~{total_eval_time/60:4.0f} мин)       ║")
                                        tqdm.write("╚═══════════════════════════════════════════════════════╝")
                                        tqdm.write("")
                                    
                                        # Логируем в MLflow
                                        mlflow.log_metric("timing/progress_speed_pct_per_hour", progress_speed, global_step)
                                        mlflow.log_metric("timing/estimated_remaining_hours", remaining_hours, global_step)
                                        mlflow.log_metric("timing/avg_eval_time_seconds", avg_eval_time, global_step)
                            
                                # Сохраняем промежуточную карту спавнов (только при evaluation!)
                                try:
                                    spawn_map_temp_path = model_dir / "spawn_map_progress.png"
                                    create_spawn_map_visualization(
                                        spawn_points=actual_spawn_points,
                                        save_path=spawn_map_temp_path,
                                        with_circle_obstacle=args.with_circle_obstacle,
                                        circle_radius=args.circle_radius,
                                        max_x=MAX_X,
                                        top_y=TOP_Y
                                    )
                                    
                                    # Сохраняем карту посещенных состояний (visited states)
                                    if visited_states_buffer:
                                        # Сохраняем в папку евала (уникальный для каждого евала)
                                        vis_path = current_eval_dir / "visited_states.png"
                                        # И обновляем "latest" в корне
                                        vis_path_latest = model_dir / "visited_states_latest.png"
                                        
                                        create_spawn_map_visualization(
                                            spawn_points=visited_states_buffer,
                                            save_path=vis_path,
                                            with_circle_obstacle=args.with_circle_obstacle,
                                            circle_radius=args.circle_radius,
                                            max_x=MAX_X,
                                            top_y=TOP_Y,
                                            title_text=f"Посещенные состояния (шаги {global_step-args.eval_every}-{global_step})\nВсего точек: {len(visited_states_buffer)}"
                                        )
                                        
                                        # Копируем как latest (через сохранение)
                                        create_spawn_map_visualization(
                                            spawn_points=visited_states_buffer,
                                            save_path=vis_path_latest,
                                            with_circle_obstacle=args.with_circle_obstacle,
                                            circle_radius=args.circle_radius,
                                            max_x=MAX_X,
                                            top_y=TOP_Y,
                                            title_text=f"Последние посещенные состояния (шаги {global_step-args.eval_every}-{global_step})\nВсего точек: {len(visited_states_buffer)}"
                                        )
                                        
                                        # Очищаем буфер
                                        visited_states_buffer = []
                                    
                                    # Сохраняем глобальную тепловую карту посещений (не очищаем!)
                                    heatmap_path = model_dir / "visit_heatmap.png"
                                    total_visits = int(global_visit_grid.sum())
                                    create_visit_heatmap(
                                        visit_grid=global_visit_grid,
                                        save_path=heatmap_path,
                                        with_circle_obstacle=args.with_circle_obstacle,
                                        circle_radius=args.circle_radius,
                                        max_x=MAX_X,
                                        top_y=TOP_Y,
                                        title_text=f"Тепловая карта посещений (шаги 0-{global_step})\nВсего точек: {total_visits:,}"
                                    )
                                        
                                except Exception as e:
                                    tqdm.write(f"⚠️  Ошибка при сохранении карт: {e}")
                                    pass  # Тихо пропускаем ошибки во время тренировки
                            
                            # Возвращаем нормальное описание
                            eval_pbar.set_description("📊 До eval")

                            if terminations[0] or truncations[0]:
                                episode_pbar.set_description(f"⚡ Завершен на шаге {step + 1}")
                                
                                # Логируем episode reward (из RecordEpisodeStatistics wrapper)
                                if "episode" in infos:
                                    episode_return = float(infos["episode"]["r"][0])
                                    episode_length = int(infos["episode"]["l"][0])
                                    
                                    # Сохраняем в историю
                                    episode_rewards_history.append({
                                        "global_step": global_step,
                                        "episode_return": episode_return,
                                        "episode_length": episode_length,
                                        "episode_count": episode_count,
                                    })
                                    
                                    # Добавляем в окно для скользящего среднего
                                    episode_rewards_window.append(episode_return)
                                    
                                    # Логируем в MLflow
                                    if len(episode_rewards_window) > 0:
                                        avg_episode_return = np.mean(episode_rewards_window)
                                        mlflow.log_metric("train/episode_return", episode_return, global_step)
                                        mlflow.log_metric("train/episode_return_avg", avg_episode_return, global_step)
                                        mlflow.log_metric("train/episode_length", episode_length, global_step)
                                
                                break

                        episode_pbar.close()
                        episode_count += 1
                        overall_pbar.update(1)
                    spawn_repeat_pbar.close()
                points_pbar.close()
            repeat_pbar.close()
        arc_pbar.close()
    cycle_pbar.close()
    overall_pbar.close()
    eval_pbar.close()

    # === Финальная статистика по evaluation ===
    total_training_time = time.time() - training_start_time
    if eval_history:
        total_eval_time = sum(e["eval_time"] for e in eval_history)
        avg_eval_time = np.mean([e["eval_time"] for e in eval_history])
        eval_overhead_pct = (total_eval_time / total_training_time) * 100
        
        tqdm.write("")
        tqdm.write("╔═══════════════════════════════════════════════════════╗")
        tqdm.write("║        📊 ФИНАЛЬНАЯ СТАТИСТИКА EVALUATION             ║")
        tqdm.write("╠═══════════════════════════════════════════════════════╣")
        tqdm.write(f"║  Всего evaluation: {len(eval_history):3d}                              ║")
        tqdm.write(f"║  Среднее время:    {avg_eval_time:6.1f}с                         ║")
        tqdm.write(f"║  Общее время eval: {total_eval_time/60:6.1f} мин                    ║")
        tqdm.write(f"║  % от обучения:    {eval_overhead_pct:6.2f}%                        ║")
        tqdm.write("╚═══════════════════════════════════════════════════════╝")
        tqdm.write("")
        
        # Сохраняем историю evaluation
        eval_history_path = model_dir / "eval_history.json"
        with open(eval_history_path, "w") as f:
            json.dump(eval_history, f, indent=2)
        tqdm.write(f"💾 История evaluation сохранена: {eval_history_path.name}")
    
    # Сохраняем историю episode rewards
    if episode_rewards_history:
        rewards_history_path = model_dir / "episode_rewards_history.json"
        with open(rewards_history_path, "w") as f:
            json.dump(episode_rewards_history, f, indent=2)
        tqdm.write(f"💾 История episode rewards сохранена: {rewards_history_path.name}")
        
        # Статистика по rewards
        all_returns = [e["episode_return"] for e in episode_rewards_history]
        avg_return = np.mean(all_returns)
        std_return = np.std(all_returns)
        min_return = np.min(all_returns)
        max_return = np.max(all_returns)
        
        tqdm.write("")
        tqdm.write("╔═══════════════════════════════════════════════════════╗")
        tqdm.write("║        🎯 СТАТИСТИКА EPISODE REWARDS                  ║")
        tqdm.write("╠═══════════════════════════════════════════════════════╣")
        tqdm.write(f"║  Всего эпизодов:   {len(episode_rewards_history):5d}                           ║")
        tqdm.write(f"║  Средний reward:   {avg_return:8.2f}                       ║")
        tqdm.write(f"║  Std reward:       {std_return:8.2f}                       ║")
        tqdm.write(f"║  Min reward:       {min_return:8.2f}                       ║")
        tqdm.write(f"║  Max reward:       {max_return:8.2f}                       ║")
        tqdm.write("╚═══════════════════════════════════════════════════════╝")
        tqdm.write("")
    
    # === Статистика по спавнам в плохой зоне ===
    if total_bad_zone_spawns > 0:
        used_bad_zone_spawns = total_bad_zone_spawns - skipped_bad_zone_spawns
        actual_usage_pct = (used_bad_zone_spawns / total_bad_zone_spawns) * 100
        
        tqdm.write("")
        tqdm.write("╔═══════════════════════════════════════════════════════╗")
        tqdm.write("║        🚫 СТАТИСТИКА ПЛОХОЙ ЗОНЫ                     ║")
        tqdm.write("╠═══════════════════════════════════════════════════════╣")
        tqdm.write(f"║  Всего в плохой зоне:  {total_bad_zone_spawns:6d}                      ║")
        tqdm.write(f"║  Использовано:         {used_bad_zone_spawns:6d}                      ║")
        tqdm.write(f"║  Пропущено:            {skipped_bad_zone_spawns:6d}                      ║")
        tqdm.write(f"║  Фактически исп.:      {actual_usage_pct:6.2f}%                      ║")
        tqdm.write(f"║  Целевая вероятность:  {args.bad_zone_spawn_probability*100:6.2f}%                      ║")
        tqdm.write("╚═══════════════════════════════════════════════════════╝")
        tqdm.write("")
        
        # Логируем в MLflow
        mlflow.log_metric("spawn_stats/total_bad_zone_spawns", total_bad_zone_spawns, global_step)
        mlflow.log_metric("spawn_stats/used_bad_zone_spawns", used_bad_zone_spawns, global_step)
        mlflow.log_metric("spawn_stats/skipped_bad_zone_spawns", skipped_bad_zone_spawns, global_step)
        mlflow.log_metric("spawn_stats/actual_usage_pct", actual_usage_pct, global_step)
    
    # Save final model
    final_model_path = model_dir / "model.pt"
    save_td3_model(
        actor=actor,
        qf1=qf1,
        qf2=qf2,
        qf1_target=qf1_target,
        qf2_target=qf2_target,
        global_step=global_step,
        save_path=str(final_model_path),
        additional_info={
            "final_global_step": global_step,
            "total_episodes_trained": episode_count,
            "total_arcs": len(arcs),
            "device": str(device),
            "eval_history": eval_history,
        },
    )
    print(f"✅ Финальная модель сохранена: {final_model_path}")

    # Сохраняем финальный replay buffer
    try:
        buffer_path = model_dir / "replay_buffer.pkl"
        buffer_tmp_path = model_dir / "replay_buffer.tmp.pkl"
        with open(buffer_tmp_path, "wb") as f:
            pickle.dump(rb, f)
        os.replace(buffer_tmp_path, buffer_path)
        print(f"💾 Финальный Replay buffer сохранен: {buffer_path.name}")
    except Exception as e:
        print(f"⚠️  Ошибка сохранения replay buffer: {e}")
    
    # Создаем и сохраняем карту спавнов с полем направлений
    spawn_map_path = model_dir / "spawn_map.png"
    try:
        # Вычисляем поле направлений для финальной карты
        print("🧭 Вычисляем поле направлений движения агента...")
        direction_field = None
        try:
            reward_params_for_sim = {
                "reward_goal_bonus": args.reward_goal_bonus,
                "reward_time_penalty": args.reward_time_penalty,
                "reward_coef_y": args.reward_coef_y,
                "reward_coef_x": args.reward_coef_x,
                "reward_coef_vx": args.reward_coef_vx,
                "reward_coef_vy": args.reward_coef_vy,
                "reward_coef_omega": args.reward_coef_omega,
                "reward_bad_zone_penalty": args.reward_bad_zone_penalty,
            }
            direction_field = compute_direction_field(
                actor=actor,
                device=device,
                grid_resolution=41,  # 41x41 для детальной карты направлений
                max_x=MAX_X,
                top_y=TOP_Y,
                with_circle_obstacle=args.with_circle_obstacle,
                circle_radius=args.circle_radius,
                reward_params=reward_params_for_sim
            )
            print("✅ Поле направлений вычислено!")
        except Exception as e:
            print(f"⚠️  Не удалось вычислить поле направлений: {e}")
            direction_field = None
        
        # Создаем визуализацию
        create_spawn_map_visualization(
            spawn_points=actual_spawn_points,
            save_path=spawn_map_path,
            with_circle_obstacle=args.with_circle_obstacle,
            circle_radius=args.circle_radius,
            max_x=MAX_X,
            top_y=TOP_Y,
            direction_field=direction_field
        )
        print(f"✅ Карта спавнов сохранена: {spawn_map_path.name}")
    except Exception as e:
        print(f"⚠️  Не удалось сохранить карту спавнов: {e}")

    # Final evaluation (optional)
    if args.eval_at_end:
        try:
            import subprocess
            tqdm.write("\n🎯 Запускаем финальный evaluation...")
            final_eval_start = time.time()
            
            # Собираем reward параметры для передачи в final eval
            eval_reward_params = {
                "goal_bonus": args.reward_goal_bonus,
                "time_penalty": args.reward_time_penalty,
                "coef_y": args.reward_coef_y,
                "coef_x": args.reward_coef_x,
                "coef_vx": args.reward_coef_vx,
                "coef_vy": args.reward_coef_vy,
                "coef_omega": args.reward_coef_omega,
                "bad_zone_penalty": args.reward_bad_zone_penalty,
            }
            
            # TD3 evaluation (только нейронка)
            ok = run_evaluation(
                model_path=str(final_model_path),
                grid_size=args.eval_grid_size,
                timeout=args.eval_timeout,
                description="финальный",
                with_circle_obstacle=args.with_circle_obstacle,
                circle_radius=args.circle_radius,
                model_dir=model_dir,
                reward_params=eval_reward_params,
                eval_number=None,  # финальный без номера
            )
            
            final_eval_time = time.time() - final_eval_start
            if ok:
                tqdm.write(f"🎉 Финальный evaluation завершен за {final_eval_time:.1f}с")
                # Добавляем в историю
                avg_fallback_rate = np.mean(fallback_window) if len(fallback_window) > 0 else 0.0
                eval_history.append({
                    "progress_pct": 100.0,
                    "eval_time": final_eval_time,
                    "timestamp": time.time(),
                    "global_step": global_step,
                    "fallback_rate": float(avg_fallback_rate),
                    "relax_prob": float(np.mean(relax_probs)),
                    "is_final": True,
                })
                # Обновляем сохраненную историю
                eval_history_path = model_dir / "eval_history.json"
                with open(eval_history_path, "w") as f:
                    json.dump(eval_history, f, indent=2)
        except Exception as e:
            tqdm.write(f"⚠️  Ошибка финального evaluation: {e}")

    envs.close()


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)



