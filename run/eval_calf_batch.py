#!/usr/bin/env python3
"""
Batch evaluation скрипт для CALF модели с миксом нейронки и MPC.
Тестирует CALF на равномерной сетке стартовых точек используя текущую CALF-логику.
"""

import json
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any
import tyro
import sys
import gymnasium as gym
from datetime import datetime
from tqdm import tqdm

# Добавляем пути для импортов
sys.path.append(str(Path(__file__).parent.parent))

from src import RUN_PATH
from src.envs.underwaterdrone import UnderwaterDroneEnv
from src.envs.underwaterdrone_visc import UnderwaterDroneViscEnv
from src.models import load_td3_model, Actor, QNetwork
from src.controller import UnderwaterDroneNominalController
import shutil
import subprocess
import os

# Константы среды
MAX_X = 2.5
TOP_Y = 4.0
TIME_STEP = 0.02


@dataclass
class EvalCALFArgs:
    """Аргументы для batch evaluation CALF с миксом"""

    model_path: str = ""
    """путь к файлу модели (.pt)"""
    grid_nx: int = 10
    """количество точек по X"""
    grid_ny: int = 10
    """количество точек по Y"""
    timeout: float = 30.0
    """таймаут в секундах"""
    output_file: str = "calf_batch_results.json"
    """файл для сохранения результатов"""
    seed: int = 42
    """random seed для воспроизводимости"""
    with_circle_obstacle: bool = True
    """включить/выключить круглое препятствие"""
    circle_radius: float = 0.75
    """радиус круглого препятствия"""
    
    # === CALF-специфичные параметры ===
    relax_prob: float = 0.5
    """текущая вероятность принять действие без улучшения Q"""
    critic_improvement_threshold: float = 0.01
    """порог улучшения Q для принятия действия нейросети"""
    add_to_buffer: bool = False
    """добавлять ли опыт evaluation в replay buffer (пока не реализовано)"""

    # === REWARD PARAMETERS ===
    reward_goal_bonus: float = 2000.0
    reward_time_penalty: float = 0.2
    reward_coef_y: float = 0.05
    reward_coef_x: float = 0.05
    reward_coef_vx: float = 0.01
    reward_coef_vy: float = 0.01
    reward_coef_omega: float = 0.002
    reward_bad_zone_penalty: float = 15.0

    # === ПАРАМЕТРЫ СПАВНА ===
    spawn_random_angle: bool = False
    spawn_velocity_std: float = 0.0  # без разброса скоростей (все старты одинаковые)

    # === ПАРАМЕТРЫ ОПТИМИЗАЦИИ ===
    fast_mode: bool = True
    reduced_timeout: float = 30.0
    early_stop_success: bool = True
    
    # === ПАРАМЕТРЫ СОХРАНЕНИЯ ===
    eval_number: int | None = None
    """номер eval'а для отображения на графике"""


class NanJSONEncoder(json.JSONEncoder):
    """JSON энкодер который конвертирует np.nan в null"""
    def encode(self, obj):
        if isinstance(obj, float) and np.isnan(obj):
            return "null"
        return super().encode(obj)

    def iterencode(self, obj, _one_shot=False):
        if isinstance(obj, float) and np.isnan(obj):
            yield "null"
        elif isinstance(obj, dict):
            yield "{"
            first = True
            for key, value in obj.items():
                if not first:
                    yield ", "
                first = False
                yield json.dumps(str(key))
                yield ": "
                yield from self.iterencode(value, True)
            yield "}"
        elif isinstance(obj, list):
            yield "["
            first = True
            for value in obj:
                if not first:
                    yield ", "
                first = False
                yield from self.iterencode(value, True)
            yield "]"
        else:
            yield from super().iterencode(obj, _one_shot)


def generate_test_grid(nx: int = 10, ny: int = 10) -> List[Tuple[float, float]]:
    """Генерирует равномерную сетку тестовых точек (0.9 от размера карты)."""
    scale = 0.9
    xs = np.linspace(-MAX_X * scale, MAX_X * scale, nx)
    ys = np.linspace(0.1, TOP_Y * scale, ny)
    grid = [(float(x), float(y)) for y in ys for x in xs]
    return grid


def run_episode_calf(
    actor,
    qf1_target,
    qf2_target,
    controller,
    device,
    start_x: float,
    start_y: float,
    timeout: float,
    with_circle_obstacle: bool,
    circle_radius: float,
    relax_prob: float,
    threshold: float,
    save_trajectory: bool = False,
    early_stop: bool = True,
    fast_mode: bool = True,
    reward_kwargs: dict = None,
    spawn_random_angle: bool = False,
    spawn_velocity_std: float = 0.2,
) -> Dict[str, Any]:
    """
    Запускает один эпизод с CALF-логикой (микс нейронки и MPC).
    
    Returns:
        dict с метриками: success, time_to_goal, trajectory, time_in_bad_zone, 
                         distance_in_bad_zone, total_reward, fallback_rate
    """
    # Создаем окружение
    if reward_kwargs is None:
        reward_kwargs = {}
    
    env = UnderwaterDroneEnv(
        render_mode=None,
        init_x=start_x,
        init_y=start_y,
        with_circle_obstacle=with_circle_obstacle,
        circle_radius=circle_radius,
        spawn_random_angle=spawn_random_angle,
        spawn_velocity_std=spawn_velocity_std,
        **reward_kwargs,
    )

    # Инициализация метрик
    trajectory = [(start_x, start_y)] if save_trajectory else []
    time_in_bad_zone = 0.0
    distance_in_bad_zone = 0.0
    success = False
    max_steps = int(timeout / TIME_STEP)
    time_to_goal = np.nan
    prev_x, prev_y = start_x, start_y
    total_reward = 0.0
    
    # CALF-специфичные метрики
    fallback_count = 0  # Сколько раз использовали MPC
    total_actions = 0
    best_q_value = -np.inf

    # Сброс среды
    obs, _ = env.reset()
    obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)

    # Симуляция с CALF-логикой
    for step in range(max_steps):
        # Проверка цели
        if early_stop and env.drone.frozen:
            success = True
            time_to_goal = step * TIME_STEP
            break

        # Проверяем плохую зону
        is_in_bad = env._is_in_high_cost_area()
        if is_in_bad:
            time_in_bad_zone += TIME_STEP

        # === CALF LOGIC ===
        # 1. Получаем действие от актера
        with torch.no_grad():
            actor_action = actor(obs_tensor).cpu().numpy()[0]
            
            # 2. Вычисляем Q-value для действия актера
            action_tensor = torch.FloatTensor(actor_action).unsqueeze(0).to(device)
            q1 = qf1_target(obs_tensor, action_tensor)
            q2 = qf2_target(obs_tensor, action_tensor)
            current_q = torch.min(q1, q2).cpu().item()
            
            # 3. Проверяем улучшение Q
            is_improved = current_q > best_q_value + threshold
            
            # 4. Получаем безопасное действие от MPC
            safe_action = controller.get_action(obs)
            
            # 5. Выбираем действие по CALF-логике
            if is_improved or (np.random.rand() < relax_prob):
                # Берем действие нейронки
                action = actor_action
                if is_improved:
                    best_q_value = current_q
            else:
                # Берем действие MPC (fallback)
                action = safe_action
                fallback_count += 1
            
            total_actions += 1

        # Применяем действие
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        # Обновляем tensor
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)

        # Считаем дистанцию в плохой зоне
        curr_x, curr_y = float(env.drone.x), float(env.drone.y)
        if is_in_bad:
            distance_in_bad_zone += np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)
        prev_x, prev_y = curr_x, curr_y

        # Сохраняем траекторию
        if save_trajectory:
            trajectory.append((curr_x, curr_y))

        # Проверка завершения
        if terminated or truncated:
            if env.drone.frozen and not success:
                success = True
                time_to_goal = (step + 1) * TIME_STEP
            break

    env.close()
    
    # Вычисляем fallback rate
    fallback_rate = fallback_count / total_actions if total_actions > 0 else 0.0

    return {
        "success": success,
        "time_to_goal": time_to_goal,
        "trajectory": trajectory if save_trajectory else None,
        "time_in_bad_zone": time_in_bad_zone,
        "distance_in_bad_zone": distance_in_bad_zone,
        "total_reward": total_reward,
        "fallback_rate": fallback_rate,  # Новая метрика!
    }


def batch_evaluate_calf(
    actor,
    qf1_target,
    qf2_target,
    controller,
    device,
    test_points: List[Tuple[float, float]],
    args: EvalCALFArgs,
) -> Dict[str, Any]:
    """Batch evaluation с CALF-логикой на сетке точек."""
    
    results = {
        "test_points": test_points,
        "metrics": [],
        "trajectories": {},
        "config": {
            "timeout": args.timeout,
            "grid_nx": args.grid_nx,
            "grid_ny": args.grid_ny,
            "with_circle_obstacle": args.with_circle_obstacle,
            "circle_radius": args.circle_radius,
            "relax_prob": args.relax_prob,
            "threshold": args.critic_improvement_threshold,
            "early_stop_success": args.early_stop_success,
            "seed": args.seed,
        },
        "timestamp": datetime.now().isoformat(),
    }

    reward_kwargs = {
        "reward_goal_bonus": args.reward_goal_bonus,
        "reward_time_penalty": args.reward_time_penalty,
        "reward_coef_y": args.reward_coef_y,
        "reward_coef_x": args.reward_coef_x,
        "reward_coef_vx": args.reward_coef_vx,
        "reward_coef_vy": args.reward_coef_vy,
        "reward_coef_omega": args.reward_coef_omega,
        "reward_bad_zone_penalty": args.reward_bad_zone_penalty,
    }

    print(f"\n🎯 Запускаем CALF evaluation на {len(test_points)} точках...")
    print(f"   relax_prob: {args.relax_prob:.3f} → fallback ~{(1-args.relax_prob)*100:.1f}%")
    
    total_fallback_rate = []
    
    for idx, (x, y) in enumerate(tqdm(test_points, desc="Evaluation", leave=False)):
        result = run_episode_calf(
            actor=actor,
            qf1_target=qf1_target,
            qf2_target=qf2_target,
            controller=controller,
            device=device,
            start_x=x,
            start_y=y,
            timeout=args.timeout,
            with_circle_obstacle=args.with_circle_obstacle,
            circle_radius=args.circle_radius,
            relax_prob=args.relax_prob,
            threshold=args.critic_improvement_threshold,
            save_trajectory=True,
            early_stop=args.early_stop_success,
            fast_mode=args.fast_mode,
            reward_kwargs=reward_kwargs,
            spawn_random_angle=args.spawn_random_angle,
            spawn_velocity_std=args.spawn_velocity_std,
        )

        results["metrics"].append({
            "point_index": idx,
            "start_x": x,
            "start_y": y,
            "success": result["success"],
            "time_to_goal": result["time_to_goal"],
            "time_in_bad_zone": result["time_in_bad_zone"],
            "distance_in_bad_zone": result["distance_in_bad_zone"],
            "total_reward": result["total_reward"],
            "fallback_rate": result["fallback_rate"],
        })

        if result["trajectory"]:
            results["trajectories"][str(idx)] = result["trajectory"]
        
        total_fallback_rate.append(result["fallback_rate"])

    # Суммарная статистика
    success_count = sum(1 for m in results["metrics"] if m["success"])
    success_rate = success_count / len(test_points) if test_points else 0.0
    avg_fallback_rate = np.mean(total_fallback_rate) if total_fallback_rate else 0.0

    results["summary"] = {
        "total_points": len(test_points),
        "success_count": success_count,
        "success_rate": success_rate,
        "avg_fallback_rate": avg_fallback_rate,
        "expected_fallback_rate": 1.0 - args.relax_prob,
    }

    print(f"\n✅ CALF Evaluation завершен:")
    print(f"   Success rate: {success_rate*100:.1f}% ({success_count}/{len(test_points)})")
    print(f"   Avg fallback rate: {avg_fallback_rate*100:.1f}% (ожидалось ~{(1-args.relax_prob)*100:.1f}%)")

    return results


def save_results(results: Dict[str, Any], output_path: Path) -> None:
    """Сохраняет результаты в JSON."""
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, cls=NanJSONEncoder)


def compute_q_value_heatmap_calf(
    actor, qf1, qf2, device,
    theta: float = 0.0,
    xlim: tuple = (-2.5, 2.5),
    ylim: tuple = (0, 4.0),
    resolution: int = 150
) -> np.ndarray:
    """Вычисляет Q-value heatmap для заданного угла theta."""
    import torch
    
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    
    # Создаем сетку
    x = np.linspace(xlim[0], xlim[1], resolution)
    y = np.linspace(ylim[0], ylim[1], resolution)
    XX, YY = np.meshgrid(x, y)
    n_points = resolution * resolution
    
    obs = np.stack([
        XX.ravel(),
        YY.ravel(),
        np.full(n_points, cos_theta),
        np.full(n_points, sin_theta),
        np.zeros(n_points),  # vx
        np.zeros(n_points),  # vy
        np.zeros(n_points),  # omega
    ], axis=1).astype(np.float32)
    
    # Получаем действия от актера и вычисляем Q-значения
    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
        actions = actor(obs_t)
        
        # Вычисляем Q-значения (минимум из двух критиков)
        q1 = qf1(obs_t, actions).cpu().numpy()
        q2 = qf2(obs_t, actions).cpu().numpy()
        q_values = np.minimum(q1, q2).reshape(resolution, resolution)
    
    return q_values


def create_calf_trajectory_plot(
    results: Dict[str, Any],
    output_path: Path,
    eval_number: int | None = None,
    relax_prob: float = 0.5,
    actor=None,
    qf1=None,
    qf2=None,
    device=None,
) -> None:
    """
    Создает график траекторий для CALF evaluation с Q-heatmap фоном.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Константы среды
    MAX_X = 2.5
    TOP_Y = 4.0
    HOLE_WIDTH = 0.8

    # Границы карты
    ax.set_xlim(-MAX_X - 0.2, MAX_X + 0.2)
    ax.set_ylim(-0.2, TOP_Y + 0.2)
    
    # === Q-VALUE HEATMAP КАК ФОН ===
    if actor is not None and qf1 is not None and qf2 is not None and device is not None:
        try:
            # Вычисляем Q-value heatmap
            q_values = compute_q_value_heatmap_calf(
                actor, qf1, qf2, device,
                theta=np.pi/2,  # угол направлен вверх (к цели)
                xlim=(-MAX_X, MAX_X),
                ylim=(0, TOP_Y),
                resolution=150
            )

            # Отрисовываем heatmap как фон
            # Используем SymLogNorm или аналогичную логику для подсветки деталей в нижнем диапазоне,
            # но при этом сохраняем реальные значения на colorbar.
            # В данном случае вернем "кусочно-линейную" логику через кастомный Normalize,
            # чтобы цвета распределялись неравномерно, но значения оставались реальными.

            import matplotlib.colors as mcolors

            class PiecewiseNorm(mcolors.Normalize):
                def __init__(self, vmin=None, vmax=None, threshold=None, low_portion=0.65, clip=False):
                    self.threshold = threshold
                    self.low_portion = low_portion
                    super().__init__(vmin, vmax, clip)

                def __call__(self, value, clip=None):
                    # Получаем нормализованные значения в диапазоне [0, 1] стандартным способом
                    # Но нам нужно исказить их так, чтобы диапазон [vmin, threshold] занимал [0, low_portion]
                    # а [threshold, vmax] занимал [low_portion, 1.0]

                    if clip is None:
                        clip = self.clip

                    if mcolors.is_color_like(value):
                        return value

                    t_value, is_scalar = self.process_value(value)

                    if self.vmin is None or self.vmax is None:
                        return t_value

                    if self.threshold is None:
                        # Если порог не задан, ведем себя как обычный Normalize
                        return super().__call__(value, clip)

                    # Избегаем деления на ноль
                    if self.vmax == self.vmin:
                         return np.zeros_like(t_value)

                    # Рассчитываем позиции
                    # 1. Нормализуем нижнюю часть: (x - vmin) / (threshold - vmin) * low_portion
                    # 2. Нормализуем верхнюю часть: low_portion + (x - threshold) / (vmax - threshold) * (1 - low_portion)

                    result = np.zeros_like(t_value)
                    
                    # Маска для нижней части
                    mask_low = t_value <= self.threshold
                    if np.any(mask_low):
                        denom = self.threshold - self.vmin
                        if denom == 0: denom = 1e-8
                        result[mask_low] = (t_value[mask_low] - self.vmin) / denom * self.low_portion

                    # Маска для верхней части
                    mask_high = t_value > self.threshold
                    if np.any(mask_high):
                        denom = self.vmax - self.threshold
                        if denom == 0: denom = 1e-8
                        result[mask_high] = self.low_portion + (t_value[mask_high] - self.threshold) / denom * (1.0 - self.low_portion)

                    if clip:
                        result = np.clip(result, 0.0, 1.0)
                    
                    return result

            q_min = np.min(q_values)
            q_max = np.max(q_values)
            q_range = q_max - q_min
            
            # Точка разделения: отдаем 65% цветовой шкалы под нижние 35% значений
            # (или как было раньше: "растягиваем нижние 35% диапазона на 65% colormap")
            q_threshold = q_min + 0.35 * q_range
            
            norm = PiecewiseNorm(vmin=q_min, vmax=q_max, threshold=q_threshold, low_portion=0.65)

            im = ax.imshow(
                q_values,
                extent=[-MAX_X, MAX_X, 0, TOP_Y],
                origin='lower',
                cmap='turbo',
                norm=norm,  # Используем наш хитрый нормализатор
                alpha=0.6,
                aspect='auto',
                zorder=0
            )

            # Добавляем colorbar
            # Теперь он покажет реальные значения, но цвета будут распределены так, как мы хотим
            cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, shrink=0.8)
            cbar.set_label('Q-value (raw, non-linear color scale)', rotation=270, labelpad=12, fontsize=9)
        except Exception as e:
            print(f"   ⚠️  Не удалось построить Q-heatmap: {e}")

    # Препятствия
    config = results.get("config", {})
    with_circle = config.get("with_circle_obstacle", True)
    circle_radius = config.get("circle_radius", 0.75)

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
    if with_circle:
        circle = patches.Circle(
            (1.0, 2.0),
            radius=circle_radius,
            facecolor="none",
            edgecolor="red",
            linewidth=2.5,
            alpha=0.3,
        )
        ax.add_patch(circle)

    # Линия воды и цель
    ax.axhline(y=TOP_Y, color="blue", linestyle="-", linewidth=3, alpha=0.7)
    hole_half = HOLE_WIDTH / 2
    ax.plot([-hole_half, hole_half], [TOP_Y, TOP_Y], "green", linewidth=8, label="Цель")

    # Границы карты
    ax.axvline(x=-MAX_X, color="black", linestyle="--", alpha=0.5)
    ax.axvline(x=MAX_X, color="black", linestyle="--", alpha=0.5)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

    # Траектории
    trajectories = results.get("trajectories", {})
    metrics = results.get("metrics", [])

    success_count = 0
    fail_count = 0

    for metric in metrics:
        idx = str(metric["point_index"])
        if idx in trajectories:
            traj = trajectories[idx]
            is_success = metric["success"]
            
            # Темно-зеленый для успешных, прозрачный красный для неудачных
            if is_success:
                color = "#006400"  # очень темно-зеленый (dark green)
                alpha = 0.9
                linewidth = 1.5
                success_count += 1
            else:
                color = "red"  # насыщенный красный
                alpha = 0.3  # более прозрачный для неудачных
                linewidth = 1.0
                fail_count += 1

            xs = [p[0] for p in traj]
            ys = [p[1] for p in traj]
            
            # Рисуем траекторию
            ax.plot(xs, ys, color=color, alpha=alpha, linewidth=linewidth, zorder=2)
            
            # Добавляем точку старта траектории
            ax.plot(xs[0], ys[0], 'o', color=color, markersize=4, alpha=0.8, zorder=3)

    # Статистика
    summary = results.get("summary", {})
    success_rate = summary.get("success_rate", 0.0)
    avg_fallback = summary.get("avg_fallback_rate", 0.0)
    fallback_rate_pct = avg_fallback * 100
    expected_fallback = (1.0 - relax_prob) * 100

    # Заголовок с информацией
    eval_str = f"#{eval_number}" if eval_number is not None else ""
    ax.set_title(
        f"CALF Evaluation {eval_str} (Mixed Policy: NN + MPC)\n"
        f"Success: {success_rate*100:.1f}% ({success_count}/{success_count+fail_count}) | "
        f"Fallback: {fallback_rate_pct:.1f}% (expected ~{expected_fallback:.1f}%)",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_xlabel("X (м)")
    ax.set_ylabel("Y (м)")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   📊 Траектории CALF сохранены: {output_path.name}")


def main(args: EvalCALFArgs):
    """Основная функция evaluation."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Устройство: {device}")
    
    # Загружаем checkpoint напрямую
    print(f"📂 Загружаем модель: {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    
    # Получаем параметры для создания сетей
    action_scale = checkpoint["action_scale"]
    action_bias = checkpoint["action_bias"]
    
    # Определяем размерности
    fc1_weight = checkpoint["actor"]["fc1.weight"]
    fc_mu_weight = checkpoint["actor"]["fc_mu.weight"]
    obs_dim = fc1_weight.shape[1]
    action_dim = fc_mu_weight.shape[0]
    
    # Создаем actor
    actor_action_scale = torch.FloatTensor(action_scale).to(device)
    actor_action_bias = torch.FloatTensor(action_bias).to(device)
    actor = Actor((obs_dim, action_dim, actor_action_scale, actor_action_bias)).to(device)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()
    
    # Создаем critics
    qf1 = QNetwork((obs_dim, action_dim)).to(device)
    qf2 = QNetwork((obs_dim, action_dim)).to(device)
    qf1.load_state_dict(checkpoint["qf1"])
    qf2.load_state_dict(checkpoint["qf2"])
    qf1.eval()
    qf2.eval()
    
    # Создаем target critics
    qf1_target = QNetwork((obs_dim, action_dim)).to(device)
    qf2_target = QNetwork((obs_dim, action_dim)).to(device)
    
    # Загружаем веса target critics (если есть, иначе копируем из обычных)
    if "qf1_target" in checkpoint:
        qf1_target.load_state_dict(checkpoint["qf1_target"])
    else:
        qf1_target.load_state_dict(checkpoint["qf1"])
        print("   ⚠️  qf1_target не найден, используем qf1")
    
    if "qf2_target" in checkpoint:
        qf2_target.load_state_dict(checkpoint["qf2_target"])
    else:
        qf2_target.load_state_dict(checkpoint["qf2"])
        print("   ⚠️  qf2_target не найден, используем qf2")
    
    qf1_target.eval()
    qf2_target.eval()
    
    # Создаем контроллер MPC с правильными параметрами препятствий
    obstacle_params = {
        'circle_radius': args.circle_radius,
        'enable_circle': args.with_circle_obstacle,
        'enable_ellipse': True,  # эллипс всегда включен
    }
    controller = UnderwaterDroneNominalController(
        seed=args.seed,
        obstacle_params=obstacle_params
    )
    print(f"🎮 MPC контроллер инициализирован (circle_radius={args.circle_radius})")
    
    # Генерируем сетку
    test_points = generate_test_grid(args.grid_nx, args.grid_ny)
    
    # Запускаем evaluation
    results = batch_evaluate_calf(
        actor=actor,
        qf1_target=qf1_target,
        qf2_target=qf2_target,
        controller=controller,
        device=device,
        test_points=test_points,
        args=args,
    )
    
    # Сохраняем результаты
    model_path = Path(args.model_path)
    model_dir = model_path.parent
    
    # Создаем папку для CALF evaluations
    evals_calf_dir = model_dir / "evals_calf"
    evals_calf_dir.mkdir(exist_ok=True)
    
    # Определяем номер evaluation
    if args.eval_number is not None:
        eval_num = args.eval_number
    else:
        # Ищем последний eval_XXX
        existing_evals = sorted(evals_calf_dir.glob("eval_calf_*"))
        if existing_evals:
            last_eval = existing_evals[-1].name
            eval_num = int(last_eval.split("_")[-1]) + 1
        else:
            eval_num = 1
    
    # Создаем папку для этого evaluation
    eval_dir = evals_calf_dir / f"eval_calf_{eval_num:03d}"
    eval_dir.mkdir(exist_ok=True)
    
    # Сохраняем JSON
    output_file = eval_dir / "results.json"
    save_results(results, output_file)
    print(f"💾 Результаты сохранены: {output_file.relative_to(model_dir)}")
    
    # Создаем визуализацию траекторий (с Q-heatmap фоном)
    trajectory_file = eval_dir / "trajectories_calf.png"
    create_calf_trajectory_plot(
        results=results,
        output_path=trajectory_file,
        eval_number=eval_num,
        relax_prob=args.relax_prob,
        actor=actor,
        qf1=qf1,
        qf2=qf2,
        device=device,
    )
    
    # Копируем последний график траекторий в корень папки модели
    latest_trajectory = model_dir / "latest_trajectories_calf_mixed.png"
    try:
        import shutil
        shutil.copy2(trajectory_file, latest_trajectory)
        print(f"   📋 Скопировано в корень: {latest_trajectory.name}")
    except Exception as e:
        print(f"   ⚠️  Не удалось скопировать: {e}")
    
    return results


if __name__ == "__main__":
    args = tyro.cli(EvalCALFArgs)
    main(args)

