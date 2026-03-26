#!/usr/bin/env python3
"""
Simple Mix Evaluation: фиксированное соотношение NN и MPC.
На каждом шаге с вероятностью mpc_prob используем MPC, иначе TD3.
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
class EvalMixSimpleArgs:
    """Аргументы для simple mix evaluation"""

    model_path: str = ""
    """путь к файлу модели (.pt)"""
    grid_nx: int = 10
    """количество точек по X"""
    grid_ny: int = 10
    """количество точек по Y"""
    timeout: float = 30.0
    """таймаут в секундах"""
    output_file: str = "mix_simple_results.json"
    """файл для сохранения результатов"""
    seed: int = 42
    """random seed для воспроизводимости"""
    with_circle_obstacle: bool = True
    """включить/выключить круглое препятствие"""
    circle_radius: float = 0.75
    """радиус круглого препятствия"""

    # === MIX-специфичные параметры ===
    mpc_prob: float = 0.5
    """вероятность использовать MPC (остальное - TD3)"""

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

    # === GPU УСКОРЕНИЕ ===
    use_gpu: bool = False
    """использовать GPU для MPC контроллера"""

    mpc_n_samples: int | None = None
    """количество траекторий для MPC (None = дефолт 50)"""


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


def run_episode_simple_mix(
    actor,
    controller,
    device,
    start_x: float,
    start_y: float,
    timeout: float,
    with_circle_obstacle: bool,
    circle_radius: float,
    mpc_prob: float,
    save_trajectory: bool = False,
    early_stop: bool = True,
    fast_mode: bool = True,
    reward_kwargs: dict = None,
    spawn_random_angle: bool = False,
    spawn_velocity_std: float = 0.2,
) -> Dict[str, Any]:
    """
    Запускает один эпизод с простым миксом NN+MPC.
    На каждом шаге с вероятностью mpc_prob берем MPC, иначе TD3.

    Returns:
        dict с метриками: success, time_to_goal, trajectory, time_in_bad_zone,
                         distance_in_bad_zone, total_reward, mpc_usage_rate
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

    # Mix-специфичные метрики
    mpc_count = 0  # Сколько раз использовали MPC
    total_actions = 0

    # Сброс среды
    obs, _ = env.reset()
    obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)

    # Симуляция с простым миксом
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

        # === SIMPLE MIX LOGIC ===
        # Случайно выбираем источник действия
        if np.random.rand() < mpc_prob:
            # Берем MPC
            action = controller.get_action(obs)
            mpc_count += 1
            # Дебаг: вывод таймингов GPU (если есть)
            if hasattr(controller, 'last_info') and 'timing' in controller.last_info:
                timing = controller.last_info['timing']
                if mpc_count == 1:  # Только первый вызов
                    print(f"   [GPU MPC timing] total={timing['total']:.2f}ms (sample={timing['sample']:.2f}ms, to_gpu={timing['to_gpu']:.2f}ms, simulate={timing['simulate']:.2f}ms, argmin={timing['argmin']:.2f}ms)")
        else:
            # Берем TD3
            with torch.no_grad():
                action = actor(obs_tensor).cpu().numpy()[0]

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

    # Вычисляем MPC usage rate
    mpc_usage_rate = mpc_count / total_actions if total_actions > 0 else 0.0

    return {
        "success": success,
        "time_to_goal": time_to_goal,
        "trajectory": trajectory if save_trajectory else None,
        "time_in_bad_zone": time_in_bad_zone,
        "distance_in_bad_zone": distance_in_bad_zone,
        "total_reward": total_reward,
        "mpc_usage_rate": mpc_usage_rate,
    }


def batch_evaluate_simple_mix(
    actor,
    controller,
    device,
    test_points: List[Tuple[float, float]],
    args: EvalMixSimpleArgs,
) -> Dict[str, Any]:
    """Batch evaluation с простым миксом NN+MPC на сетке точек."""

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
            "mpc_prob": args.mpc_prob,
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

    print(f"\n🎯 Запускаем Simple Mix evaluation на {len(test_points)} точках...")
    print(f"   MPC prob: {args.mpc_prob:.3f} → TD3 ~{(1-args.mpc_prob)*100:.1f}%")

    total_mpc_usage = []

    for idx, (x, y) in enumerate(tqdm(test_points, desc="Evaluation", leave=False)):
        result = run_episode_simple_mix(
            actor=actor,
            controller=controller,
            device=device,
            start_x=x,
            start_y=y,
            timeout=args.timeout,
            with_circle_obstacle=args.with_circle_obstacle,
            circle_radius=args.circle_radius,
            mpc_prob=args.mpc_prob,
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
            "mpc_usage_rate": result["mpc_usage_rate"],
        })

        if result["trajectory"]:
            results["trajectories"][str(idx)] = result["trajectory"]

        total_mpc_usage.append(result["mpc_usage_rate"])

    # Суммарная статистика
    success_count = sum(1 for m in results["metrics"] if m["success"])
    success_rate = success_count / len(test_points) if test_points else 0.0
    avg_mpc_usage = np.mean(total_mpc_usage) if total_mpc_usage else 0.0

    results["summary"] = {
        "total_points": len(test_points),
        "success_count": success_count,
        "success_rate": success_rate,
        "avg_mpc_usage_rate": avg_mpc_usage,
        "expected_mpc_rate": args.mpc_prob,
    }

    print(f"\n✅ Simple Mix Evaluation завершен:")
    print(f"   Success rate: {success_rate*100:.1f}% ({success_count}/{len(test_points)})")
    print(f"   Avg MPC usage: {avg_mpc_usage*100:.1f}% (ожидалось ~{args.mpc_prob*100:.1f}%)")

    return results


def save_results(results: Dict[str, Any], output_path: Path) -> None:
    """Сохраняет результаты в JSON."""
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, cls=NanJSONEncoder)


def create_mix_trajectory_plot(
    results: Dict[str, Any],
    output_path: Path,
    eval_number: int | None = None,
    mpc_prob: float = 0.5,
) -> None:
    """
    Создает график траекторий для simple mix evaluation.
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
    avg_mpc_usage = summary.get("avg_mpc_usage_rate", 0.0)
    mpc_usage_pct = avg_mpc_usage * 100
    expected_mpc = mpc_prob * 100

    # Заголовок с информацией
    eval_str = f"#{eval_number}" if eval_number is not None else ""
    ax.set_title(
        f"Simple Mix Evaluation {eval_str} (NN + MPC)\n"
        f"Success: {success_rate*100:.1f}% ({success_count}/{success_count+fail_count}) | "
        f"MPC usage: {mpc_usage_pct:.1f}% (expected ~{expected_mpc:.1f}%)",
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
    print(f"   📊 Траектории Simple Mix сохранены: {output_path.name}")


def main(args: EvalMixSimpleArgs):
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

    # Создаем контроллер MPC с правильными параметрами препятствий
    obstacle_params = {
        'circle_radius': args.circle_radius,
        'enable_circle': args.with_circle_obstacle,
        'enable_ellipse': True,  # эллипс всегда включен
    }
    # Параметры MPC
    mpc_kwargs = {
        'seed': args.seed,
        'obstacle_params': obstacle_params,
        'use_gpu': args.use_gpu
    }
    if args.mpc_n_samples is not None:
        mpc_kwargs['n_samples'] = args.mpc_n_samples

    controller = UnderwaterDroneNominalController(**mpc_kwargs)
    gpu_mode = "GPU" if args.use_gpu else "CPU"
    print(f"🎮 MPC контроллер инициализирован (circle_radius={args.circle_radius}, mode={gpu_mode}, n_samples={controller.n_samples}, horizon={controller.horizon})")

    # Генерируем сетку
    test_points = generate_test_grid(args.grid_nx, args.grid_ny)

    # Запускаем evaluation
    results = batch_evaluate_simple_mix(
        actor=actor,
        controller=controller,
        device=device,
        test_points=test_points,
        args=args,
    )

    # Сохраняем результаты
    model_path = Path(args.model_path)
    model_dir = model_path.parent

    # Создаем папку для mix evaluations
    evals_mix_dir = model_dir / "evals_mix_simple"
    evals_mix_dir.mkdir(exist_ok=True)

    # Определяем номер evaluation
    if args.eval_number is not None:
        eval_num = args.eval_number
    else:
        # Ищем последний eval_XXX
        existing_evals = sorted(evals_mix_dir.glob("eval_mix_*"))
        if existing_evals:
            last_eval = existing_evals[-1].name
            eval_num = int(last_eval.split("_")[-1]) + 1
        else:
            eval_num = 1

    # Создаем папку для этого evaluation
    eval_dir = evals_mix_dir / f"eval_mix_{eval_num:03d}"
    eval_dir.mkdir(exist_ok=True)

    # Сохраняем JSON
    output_file = eval_dir / "results.json"
    save_results(results, output_file)
    print(f"💾 Результаты сохранены: {output_file.relative_to(model_dir)}")

    # Создаем визуализацию траекторий
    trajectory_file = eval_dir / "trajectories_mix_simple.png"
    create_mix_trajectory_plot(
        results=results,
        output_path=trajectory_file,
        eval_number=eval_num,
        mpc_prob=args.mpc_prob,
    )

    # Копируем последний график траекторий в корень папки модели
    latest_trajectory = model_dir / "latest_trajectories_mix_simple.png"
    try:
        import shutil
        shutil.copy2(trajectory_file, latest_trajectory)
        print(f"   📋 Скопировано в корень: {latest_trajectory.name}")
    except Exception as e:
        print(f"   ⚠️  Не удалось скопировать: {e}")

    return results


if __name__ == "__main__":
    args = tyro.cli(EvalMixSimpleArgs)
    main(args)
