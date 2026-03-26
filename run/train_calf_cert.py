import os
import random
import time
import pickle
from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime
import subprocess
import json
import inspect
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
from src.replay_buffer_wrapper import RejectionSamplingReplayBuffer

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
    """порог улучшения Q для принятия действия нейросети (НЕ ИСПОЛЬЗУЕТСЯ В SWITCH)"""
    calfq_p_relax_init: float = 0.1
    """начальная вероятность выбрать Actor-эпизод (низкое = много MPC эпизодов)"""

    # Barrier Certificate Loss
    barrier_loss_weight: float = 0.0
    """вес лосса барьерного сертификата (если > 0, включает принудительное изменение Q на границах зон)"""
    barrier_margin: float = 10000.0
    """величина скачка Q, требуемая при пересечении границы опасной зоны (должна быть пропорциональна масштабу Q-функции, для Q~50000 рекомендуется 10000-20000)"""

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
            "calf_cert" + "__" + self.env_id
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


def check_bad_zone_torch(
    states: torch.Tensor,
    circle_radius: float,
    with_circle: bool,
    ellipse_center_x: float = -3.0,
    ellipse_center_y: float = 2.0,
    ellipse_a: float = 4.0,
    ellipse_b: float = 1.0,
    circle_center_x: float = 1.0,
    circle_center_y: float = 2.0,
) -> torch.Tensor:
    """
    Проверяет, находятся ли состояния в плохой зоне (эллипс или круг).
    Возвращает булеву маску [batch_size].
    """
    # states: [batch_size, state_dim]
    # x = states[:, 0], y = states[:, 1]
    x = states[:, 0]
    y = states[:, 1]

    # 1. Эллипс (всегда активен)
    # ((x - cx) / a)^2 + ((y - cy) / b)^2 <= 1
    dx_ellipse = x - ellipse_center_x
    dy_ellipse = y - ellipse_center_y
    ellipse_mask = ((dx_ellipse / ellipse_a) ** 2 + (dy_ellipse / ellipse_b) ** 2) <= 1.0

    # 2. Круг (если включен)
    if with_circle:
        dx_circle = x - circle_center_x
        dy_circle = y - circle_center_y
        circle_mask = (dx_circle**2 + dy_circle**2) <= (circle_radius**2)
        return ellipse_mask | circle_mask
    
    return ellipse_mask


def fadeout_profile_function(t: float) -> float:
    """
    НАСТРАИВАЕМАЯ ФУНКЦИЯ ФЕЙДИНГА FALLBACK
    """
    return 1 - fallback_profile(t)

def fallback_profile(t: float) -> float:
    """
    Профиль fallback rate во время обучения.
    """
    if t < 1/3:
        return 3/5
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
                
                # Градиентная отрисовка линий
                from matplotlib.collections import LineCollection
                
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
                        norm = plt.Normalize(0, len(x_data) - 1)
                        lc = LineCollection(segments, cmap=line_cmap, norm=norm, alpha=0.6, linewidth=1.5, zorder=2)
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
                
                from matplotlib.cm import viridis
                from matplotlib.colors import Normalize
                
                norm = Normalize(vmin=0, vmax=max_speed)
                cmap = viridis
                
                # Рисуем стрелки
                arrow_length = 0.075
                for x, y, theta, speed in zip(xs, ys, thetas, speeds):
                    dx = arrow_length * np.cos(theta)
                    dy = arrow_length * np.sin(theta)
                    color = cmap(norm(speed))
                    ax.arrow(x, y, dx, dy,
                            head_width=0.04, head_length=0.03,
                            fc=color, ec=color, alpha=0.7, 
                            length_includes_head=True, zorder=3)
                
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
        from matplotlib.patches import Wedge
        import matplotlib.colors as mcolors
        
        # Инсет для легенды направлений (вверху слева)
        axins = ax.inset_axes([0.02, 0.86, 0.12, 0.12])  # [left, bottom, width, height]
        axins.set_xlim(-1, 1)
        axins.set_ylim(-1, 1)
        axins.set_aspect('equal')
        axins.axis('off')
        
        n_segments = 36
        for i in range(n_segments):
            angle_start = i * 360 / n_segments
            angle_end = (i + 1) * 360 / n_segments
            angle_mid = (angle_start + angle_end) / 2
            hue = (angle_mid / 360.0)
            rgb = mcolors.hsv_to_rgb([hue, 0.9, 0.8])
            wedge = Wedge((0, 0), 1, angle_start, angle_end, facecolor=rgb, edgecolor='none')
            axins.add_patch(wedge)
        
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


def create_rejection_sampling_wrapper(
    replay_buffer: ReplayBuffer,
    visit_grid: np.ndarray,
    max_x: float = 2.5,
    top_y: float = 4.0,
    rejection_power: float = 0.5,
) -> RejectionSamplingReplayBuffer:
    """
    Create rejection sampling wrapper with the same settings as training.

    This function ensures that analysis notebooks use identical sampling logic
    as the training loop.

    Args:
        replay_buffer: The underlying ReplayBuffer to wrap
        visit_grid: 2D array of visit counts [grid_size_x, grid_size_y]
        max_x: Maximum x coordinate (for grid mapping)
        top_y: Maximum y coordinate (for grid mapping)
        rejection_power: Power for aggressiveness (0.5=smooth, 1.0=normal, 2.0=aggressive)

    Returns:
        RejectionSamplingReplayBuffer instance
    """
    return RejectionSamplingReplayBuffer(
        replay_buffer=replay_buffer,
        visit_grid=visit_grid,
        max_x=max_x,
        top_y=top_y,
        max_rejection_attempts=10,
        rejection_power=rejection_power,
    )


@mlflow_monitoring()
def main(args: Args):
    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.backends.cudnn.benchmark = False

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
            
            # Обновляем параметры продолжения обучения
            if "global_step" in checkpoint:
                args.start_global_step = checkpoint["global_step"]
                print(f"🔄 Обновлен start_global_step из модели: {args.start_global_step}")
            if "additional_info" in checkpoint and "total_episodes_trained" in checkpoint["additional_info"]:
                args.start_episode_count = checkpoint["additional_info"]["total_episodes_trained"]
                print(f"🔄 Обновлен start_episode_count из модели: {args.start_episode_count}")
                
        except Exception as e:
            print(f"❌ Ошибка при загрузке модели: {e}")
            raise e

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.learning_rate)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.learning_rate)

    # Runs structure
    current_date = datetime.now().strftime("%Y-%m-%d")
    map_runs_dir = Path(RUN_PATH) / "map_runs" / current_date
    map_runs_dir.mkdir(parents=True, exist_ok=True)
    
    # Ищем максимальный индекс среди существующих папок, чтобы не перезаписывать
    max_existing_idx = 0
    for path in map_runs_dir.iterdir():
        if path.is_dir() and path.name.startswith("calf_cert_") and f"_seed{args.seed}" in path.name:
            try:
                # Ожидаемый формат: calf_cert_XXX_seedYY
                parts = path.name.split("_")
                # calf, cert, 001, ...
                if len(parts) >= 3 and parts[2].isdigit():
                    idx = int(parts[2])
                    if idx > max_existing_idx:
                        max_existing_idx = idx
            except Exception:
                continue

    calf_counter = max_existing_idx + 1
    
    while True:
        model_dir = map_runs_dir / f"calf_cert_{calf_counter:03d}_seed{args.seed}"
        if not model_dir.exists():
            try:
                model_dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                pass
        calf_counter += 1
    print(f"📁 Создана папка модели: {model_dir}")

    # Сохраняем сообщение о запуске
    run_message_path = model_dir / "RUN_MESSAGE.md"
    with open(run_message_path, "w", encoding="utf-8") as f:
        f.write(f"# Сообщение о запуске тренировки\n\n")
        f.write(f"**Дата и время:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**Seed:** {args.seed}\n\n")
        f.write(f"**Эксперимент:** calf_cert_{calf_counter:03d}\n\n")

        if args.load_model_path:
            abs_model_path = os.path.abspath(args.load_model_path)
            f.write(f"**🔄 Возобновлено из:** `{abs_model_path}`\n\n")

        if args.run_message:
            f.write(f"## Описание\n\n")
            f.write(f"{args.run_message}\n")

    if args.run_message:
        print(f"📝 Сообщение сохранено: {run_message_path}")
    elif args.load_model_path:
        print(f"📝 Сообщение (инфо о загрузке) сохранено: {run_message_path}")
    else:
        # Если нет сообщения и не загружаем модель, файл все равно создан с методанными
        print(f"⚠️  Сообщение о запуске не указано")

    # Сохраняем конфиг тренировки
    resume_info = None
    if args.load_model_path:
        resume_info = {
            "model_path": os.path.abspath(args.load_model_path),
            "buffer_path": str(Path(args.load_model_path).parent / "replay_buffer.pkl")
        }

    config = {
        "experiment_type": "train_calf_cert",
        "timestamp": datetime.now().isoformat(),
        "run_message": args.run_message,
        "resume_info": resume_info,
        "args": asdict(args),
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

    # Сохраняем код функции профиля fallback
    try:
        fallback_profile_path = model_dir / "fallback_profile.py"
        with open(fallback_profile_path, "w", encoding="utf-8") as f:
            f.write("# Код функций профиля fallback, использованный в тренировке\n\n")
            f.write(inspect.getsource(fadeout_profile_function))
            f.write("\n\n")
            f.write(inspect.getsource(fallback_profile))
        print(f"📜 Профиль fallback сохранен: {fallback_profile_path.name}")
    except Exception as e:
        print(f"⚠️  Не удалось сохранить fallback_profile.py: {e}")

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
            "barrier_loss_weight": args.barrier_loss_weight,
            "barrier_margin": args.barrier_margin,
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

    # Load Replay Buffer if resuming training
    if args.load_model_path:
        model_path = Path(args.load_model_path)
        buffer_path = model_path.parent / "replay_buffer.pkl"
        if buffer_path.exists():
            print(f"📥 Загрузка Replay Buffer из: {buffer_path}")
            try:
                with open(buffer_path, "rb") as f:
                    loaded_rb = pickle.load(f)
                
                # Check buffer size compatibility
                if loaded_rb.buffer_size != args.buffer_size:
                    print(f"⚠️  Размер загруженного буфера ({loaded_rb.buffer_size}) не совпадает с args.buffer_size ({args.buffer_size}). Используем загруженный.")
                
                rb = loaded_rb
                rb.device = device  # Ensure device is correct
                
                print(f"✅ Replay Buffer загружен (заполнено: {rb.pos if not rb.full else rb.buffer_size})")
            except Exception as e:
                print(f"❌ Ошибка при загрузке Replay Buffer: {e}")
        else:
            print(f"⚠️  Replay Buffer не найден по пути: {buffer_path}")

    # Controller for safe actions
    if args.env_id.startswith("UnderwaterDrone"):
        obstacle_params = {
            'circle_radius': args.circle_radius,
            'enable_circle': args.with_circle_obstacle,
            'enable_ellipse': True,
        }
        controller = UnderwaterDroneNominalController(
            seed=args.seed,
            obstacle_params=obstacle_params,
            use_gpu=True
        )
        print(f"🎮 MPC контроллер инициализирован (circle_radius={args.circle_radius}, GPU=enabled)")
    else:
        raise ValueError(f"Environment {args.env_id} not supported")

    # Training state
    global_step = args.start_global_step
    episode_count = args.start_episode_count
    
    if global_step > 0 or episode_count > 0:
        print(f"🔄 Возобновление обучения с шага {global_step} и эпизода {episode_count}")
        print(f"   (Прогресс: {episode_count/total_episodes*100:.1f}%)")

    relax_probs = np.full(shape=(envs.num_envs, 1), fill_value=args.calfq_p_relax_init)
    
    # SWITCH: Episode modes (True = Actor, False = MPC)
    # Initialize for first episodes based on init relax prob
    episode_modes = np.random.random(envs.num_envs) < args.calfq_p_relax_init
    
    # Трекинг fallback (использование безопасных действий)
    steps_since_eval = 0
    mpc_steps_since_eval = 0
    
    # Трекинг episode rewards
    episode_rewards_history = []
    episode_rewards_window = deque(maxlen=100)
    
    # Трекинг фактических точек спавна
    actual_spawn_points = []
    visited_states_buffer = []
    grid_size = 100
    global_visit_grid = np.zeros((grid_size, grid_size), dtype=np.int64)

    skipped_bad_zone_spawns = 0
    total_bad_zone_spawns = 0

    # Wrap replay buffer with rejection sampling
    rb_wrapper = create_rejection_sampling_wrapper(
        replay_buffer=rb,
        visit_grid=global_visit_grid,
        max_x=MAX_X,
        top_y=TOP_Y,
        rejection_power=0.3,  # Cube root for even smoother distribution (0.3=very smooth, 0.5=smooth, 1.0=normal)
    )
    print("✅ Replay buffer wrapped with rejection sampling (power=0.3)")

    print("🚀 Начинаем обучение CALF CERT с дугами!")
    print(f"📊 Вероятность спавна в плохой зоне: {args.bad_zone_spawn_probability * 100:.1f}%")
    print(f"🎲 Вероятность случайного спавна (Uniform): {args.uniform_spawn_prob * 100:.1f}%")

    # Прогресс-бары
    # NOTE: Упрощаем вывод, оставляя только главный прогресс и прогресс до eval
    # чтобы таймеры ETA работали корректно и не забивали консоль
    overall_pbar = tqdm(
        total=total_episodes,
        initial=episode_count,
        desc="🌐 Всего эпизодов",
        position=0,
        leave=True,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )
    
    eval_pbar = tqdm(
        total=args.eval_every,
        initial=global_step % args.eval_every,
        desc="📊 Шагов до eval",
        position=1,
        leave=True,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )
    
    evals_dir = model_dir / "evals"
    evals_dir.mkdir(exist_ok=True)
    
    eval_history = []
    training_start_time = time.time()

    # Cycles → arcs → repeats → points
    cycle_pbar = tqdm(range(args.full_cycle_repeats), desc="🔄 Полные циклы", position=2, leave=False)
    for cycle in cycle_pbar:
        # cycle_pbar.set_description(f"🔄 Полный цикл {cycle + 1}/{args.full_cycle_repeats}")
        arcs = generator.generate_arcs(exclude_bad_zone=False)

        arc_pbar = tqdm(
            enumerate(arcs),
            total=len(arcs),
            desc="🎯 Дуги",
            position=3,
            leave=False,
        )
        for arc_idx, arc_points in arc_pbar:
            repeat_pbar = tqdm(
                range(args.arc_repeats), desc="📍 Повторы", position=4, leave=False
            )
            for repeat in repeat_pbar:
                # repeat_pbar.set_description(f"📍 Повтор {repeat + 1}/{args.arc_repeats}")

                if args.randomize_arc_points:
                    point_indices = np.random.permutation(len(arc_points))
                    points_to_iterate = [(idx, arc_points[idx]) for idx in point_indices]
                else:
                    points_to_iterate = list(enumerate(arc_points))

                points_pbar = tqdm(
                    points_to_iterate,
                    total=len(arc_points),
                    desc="🎮 Точки",
                    position=5,
                    leave=False,
                )
                for point_idx, (x, y) in points_pbar:
                    spawn_repeat_pbar = tqdm(
                        range(args.spawn_repeats),
                        desc="🔄 Повторы спавна",
                        position=6,
                        leave=False,
                    )
                    for spawn_repeat_idx in spawn_repeat_pbar:
                        # spawn_repeat_pbar.set_description(f"🔄 Повтор спавна {spawn_repeat_idx + 1}/{args.spawn_repeats}")
                        
                        use_uniform_spawn = np.random.random() < args.uniform_spawn_prob
                        x_noisy, y_noisy = 0.0, 0.0
                        
                        if use_uniform_spawn:
                            for _ in range(10):
                                rx = np.random.uniform(-MAX_X, MAX_X)
                                ry = np.random.uniform(0, TOP_Y)
                                if is_point_in_bad_zone(rx, ry, with_circle=args.with_circle_obstacle, circle_radius=args.circle_radius):
                                    total_bad_zone_spawns += 1
                                    if np.random.random() > args.bad_zone_spawn_probability:
                                        skipped_bad_zone_spawns += 1
                                        continue
                                    else:
                                        x_noisy, y_noisy = rx, ry
                                        break
                                else:
                                    x_noisy, y_noisy = rx, ry
                                    break
                            else:
                                use_uniform_spawn = False
                        
                        if not use_uniform_spawn:
                            x_noisy, y_noisy = add_gaussian_noise_to_spawn(
                                float(x), float(y), 
                                rho=1.0 / args.ro,
                                p=args.spawn_noise_p
                            )
                            if is_point_in_bad_zone(x_noisy, y_noisy, with_circle=args.with_circle_obstacle, circle_radius=args.circle_radius):
                                total_bad_zone_spawns += 1
                                if np.random.random() > args.bad_zone_spawn_probability:
                                    skipped_bad_zone_spawns += 1
                                    continue

                        x_noisy = np.clip(x_noisy, -MAX_X + 0.01, MAX_X - 0.01)
                        y_noisy = np.clip(y_noisy, 0.01, TOP_Y - 0.01)
                        
                        envs.envs[0].set_start_position(x_noisy, y_noisy)
                        obs, _ = envs.reset()
                        
                        obs_single = obs[0] if len(obs.shape) > 1 else obs
                        theta_actual = np.arctan2(obs_single[3], obs_single[2])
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
                            position=7,
                            leave=False,
                            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
                        )
                        
                        # Обновляем вероятность релакса перед началом эпизода (для логирования и планирования)
                        t = min(1.0, episode_count / total_episodes)
                        fadeout_progress = fadeout_profile_function(t)
                        target_relax = args.calfq_p_relax_init + (1.0 - args.calfq_p_relax_init) * fadeout_progress
                        relax_probs = np.full_like(relax_probs, target_relax)

                        # Обновляем режим эпизода (SWITCH)
                        episode_modes = np.random.random(envs.num_envs) < target_relax
                        
                        # Для первого шага episode_modes уже установлены. 
                        # Для последующих шагов episode_modes не меняются до конца эпизода.
                        
                        for step in episode_pbar:
                            global_step += 1
                            eval_pbar.update(1)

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
                            
                            if global_step % args.visit_tracking_frequency == 0:
                                o_vis = obs[0]
                                x_pos = float(o_vis[0])
                                y_pos = float(o_vis[1])
                                grid_x = int((x_pos + MAX_X) / (2 * MAX_X) * grid_size)
                                grid_y = int(y_pos / TOP_Y * grid_size)
                                if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                                    global_visit_grid[grid_x, grid_y] += 1
                                    # Update wrapper's visit grid
                                    rb_wrapper.update_visit_grid(global_visit_grid)

                            # Action proposal from Actor
                            if global_step < args.learning_starts and not args.load_model_path:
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

                            # Action proposal from MPC
                            safe_action = controller.get_action(obs[0])
                            safe_actions = np.broadcast_to(np.asarray(safe_action, dtype=float), actions.shape)
                            
                            # SWITCH LOGIC: Use episode_modes to decide
                            # episode_modes is boolean array (num_envs,). True = Actor, False = MPC
                            current_actions = np.where(
                                episode_modes[:, None], # Broadcast to (num_envs, action_dim)
                                actions,
                                safe_actions,
                            )
                            
                            # Трекинг частоты fallback (использование MPC)
                            # Накапливаем статистику между eval
                            mpc_active_count = np.sum(~episode_modes)
                            mpc_steps_since_eval += mpc_active_count
                            steps_since_eval += envs.num_envs

                            # Step
                            next_obs, rewards, terminations, truncations, infos = envs.step(
                                np.array(current_actions, dtype=float)
                            )

                            # Добавляем переходы в буфер с ФАКТИЧЕСКИ выполненными действиями
                            real_next_obs = next_obs.copy()
                            for idx, (trunc, term) in enumerate(zip(truncations, terminations)):
                                if trunc:
                                    real_next_obs[idx] = infos["final_observation"][idx]
                                
                                # SWITCH UPDATE: Если эпизод закончился, выбираем режим для СЛЕДУЮЩЕГО эпизода
                                if trunc or term:
                                    # Выбираем режим для следующего эпизода на основе текущей relax_prob
                                    # True (Actor) с вероятностью relax_probs[idx]
                                    # False (MPC) с вероятностью 1 - relax_probs[idx]
                                    episode_modes[idx] = np.random.random() < relax_probs[idx]

                            rb.add(obs, real_next_obs, current_actions, rewards, terminations, infos)

                            obs = next_obs

                            # TD3 updates
                            if global_step > args.learning_starts:
                                data = rb_wrapper.sample(args.batch_size)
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

                                # --- Barrier Certificate Loss (Pairwise Comparison) ---
                                if args.barrier_loss_weight > 0:
                                    # Разделяем батч на плохую и хорошую зоны
                                    bad_mask = check_bad_zone_torch(
                                        data.observations,
                                        args.circle_radius,
                                        args.with_circle_obstacle
                                    )
                                    good_mask = ~bad_mask

                                    # Инициализируем barrier_loss для логирования
                                    barrier_loss = torch.tensor(0.0, device=device)

                                    # Минимальное количество примеров для сравнения
                                    min_samples = 3

                                    if bad_mask.sum() >= min_samples and good_mask.sum() >= min_samples:
                                        # Используем min(Q1, Q2) как консервативную оценку
                                        q_values = torch.min(qf1_a_values, qf2_a_values)

                                        q_bad = q_values[bad_mask]
                                        q_good = q_values[good_mask]

                                        # Попарное сравнение: q_bad[i] - q_good[j] + margin
                                        # Требуем: q_bad < q_good - margin
                                        # Или: q_bad - q_good + margin < 0
                                        differences = q_bad[:, None] - q_good[None, :] + args.barrier_margin
                                        violations = torch.relu(differences).flatten()

                                        # LogSumExp для фокуса на худших нарушениях
                                        temperature = 0.2
                                        barrier_loss = temperature * torch.logsumexp(violations / temperature, dim=0)

                                        qf_loss += args.barrier_loss_weight * barrier_loss

                                    # Логируем
                                    if global_step % 1000 == 0:
                                        mlflow.log_metric("train/barrier_loss", barrier_loss.item(), global_step)
                                        mlflow.log_metric("train/barrier_bad_count", bad_mask.sum().item(), global_step)
                                        mlflow.log_metric("train/barrier_good_count", good_mask.sum().item(), global_step)

                                        # Log rejection sampling stats
                                        rs_stats = rb_wrapper.get_stats()
                                        mlflow.log_metric("train/rejection_sampling_mean_p_reject", rs_stats["mean_p_reject"], global_step)
                                        mlflow.log_metric("train/rejection_sampling_max_visits", rs_stats["max_visits"], global_step)
                                        mlflow.log_metric("train/rejection_sampling_min_visits", rs_stats["min_visits"], global_step)
                                        mlflow.log_metric("train/rejection_sampling_rejection_rate", rs_stats["rejection_rate"], global_step)
                                        # Reset stats for next period
                                        rb_wrapper.reset_stats()

                                q_optimizer.zero_grad()
                                qf_loss.backward()
                                q_optimizer.step()

                                if global_step % args.policy_frequency == 0:
                                    actor_loss = -qf1(data.observations, actor(data.observations)).mean()
                                    actor_optimizer.zero_grad()
                                    actor_loss.backward()
                                    actor_optimizer.step()

                                    for param, target_param in zip(actor.parameters(), target_actor.parameters()):
                                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                                    for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                                    for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

                            # Evaluation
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

                                try:
                                    buffer_path = model_dir / "replay_buffer.pkl"
                                    buffer_tmp_path = model_dir / "replay_buffer.tmp.pkl"
                                    with open(buffer_tmp_path, "wb") as f:
                                        pickle.dump(rb, f)
                                    os.replace(buffer_tmp_path, buffer_path)
                                except Exception as e:
                                    tqdm.write(f"⚠️  Ошибка сохранения replay buffer: {e}")
                            
                                # Очищаем и восстанавливаем pbar с корректным временем
                                eval_pbar.reset()
                                eval_pbar.set_description(f"📊 Eval #{global_step // args.eval_every}")
                                # Фикс для корректного отображения времени после паузы на eval
                                eval_pbar.start_t = time.time()
                            
                                eval_start_time = time.time()
                                current_progress_pct = (episode_count / total_episodes) * 100
                            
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
                                
                                eval_num = global_step // args.eval_every
                                current_eval_dir = evals_dir / f"eval_{eval_num:03d}"
                                current_eval_dir.mkdir(exist_ok=True)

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
                            
                                eval_time = time.time() - eval_start_time
                                last_eval_interval = time.time() - last_eval_end_time if 'last_eval_end_time' in locals() else 0
                                last_eval_end_time = time.time()
                                
                                if last_eval_interval > 0:
                                    tqdm.write(f"⏱️  Время с прошлого eval: {last_eval_interval/60:.1f} мин")
                                
                                avg_fallback_rate = mpc_steps_since_eval / steps_since_eval if steps_since_eval > 0 else 0.0
                                
                                # Сброс счетчиков
                                mpc_steps_since_eval = 0
                                steps_since_eval = 0
                                
                                eval_history.append({
                                "progress_pct": current_progress_pct,
                                "eval_time": eval_time,
                                "timestamp": time.time(),
                                "global_step": global_step,
                                "fallback_rate": float(avg_fallback_rate),
                                "relax_prob": float(np.mean(relax_probs)),
                                })
                            
                                eval_history_path = model_dir / "eval_history.json"
                                with open(eval_history_path, "w") as f:
                                    json.dump(eval_history, f, indent=2)
                            
                                if ok:
                                    mlflow.log_metric("evaluation/completed", 1, global_step)
                                    mlflow.log_metric("evaluation/time_seconds", eval_time, global_step)
                            
                                mlflow.log_metric("calf/fallback_rate", avg_fallback_rate, global_step)
                                mlflow.log_metric("calf/relax_prob", np.mean(relax_probs), global_step)
                                
                                mlflow.log_metric("calf/target_relax_prob", target_relax, global_step)
                                mlflow.log_metric("calf/target_fallback_rate", 1.0 - target_relax, global_step)
                            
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
                                    
                                    if visited_states_buffer:
                                        vis_path = current_eval_dir / "visited_states.png"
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
                                        
                                        create_spawn_map_visualization(
                                            spawn_points=visited_states_buffer,
                                            save_path=vis_path_latest,
                                            with_circle_obstacle=args.with_circle_obstacle,
                                            circle_radius=args.circle_radius,
                                            max_x=MAX_X,
                                            top_y=TOP_Y,
                                            title_text=f"Последние посещенные состояния (шаги {global_step-args.eval_every}-{global_step})\nВсего точек: {len(visited_states_buffer)}"
                                        )
                                        
                                        visited_states_buffer = []
                                    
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
                                    pass
                            
                                eval_pbar.set_description("📊 До eval")

                            if terminations[0] or truncations[0]:
                                episode_pbar.set_description(f"⚡ Завершен на шаге {step + 1}")
                                
                                if "episode" in infos:
                                    episode_return = float(infos["episode"]["r"][0])
                                    episode_length = int(infos["episode"]["l"][0])
                                    
                                    episode_rewards_history.append({
                                        "global_step": global_step,
                                        "episode_return": episode_return,
                                        "episode_length": episode_length,
                                        "episode_count": episode_count,
                                        "is_mpc": not episode_modes[0], # True if MPC
                                    })
                                    
                                    episode_rewards_window.append(episode_return)
                                    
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
    
    envs.close()


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)

