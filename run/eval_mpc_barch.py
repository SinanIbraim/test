#!/usr/bin/env python3
"""
Batch evaluation скрипт для MPC контроллера.
Тестирует SimpleMPC на равномерной сетке стартовых точек.
"""

import json
import numpy as np
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any
import tyro
import sys
from datetime import datetime
import os

# Добавляем пути для импортов
sys.path.append(str(Path(__file__).parent.parent))

from my_src.simple_mpc import SimpleMPC
from my_src.my_drone import FastUnderwaterDrone, is_in_high_cost_area_fast
from src import RUN_PATH

# Константы среды
MAX_X = 2.5
TOP_Y = 4.0
TIME_STEP = 0.02


@dataclass
class EvalArgs:
    """Аргументы для batch evaluation MPC"""

    grid_nx: int = 5
    """количество точек по X"""
    grid_ny: int = 5
    """количество точек по Y"""
    timeout: float = 15.0
    """таймаут в секундах"""
    seed: int = 42
    """random seed для воспроизводимости"""
    with_circle_obstacle: bool = True
    """включить/выключить круглое препятствие"""
    circle_radius: float = 0.75
    """радиус круглого препятствия"""


class NanJSONEncoder(json.JSONEncoder):
    """JSON энкодер который конвертирует np.nan в null"""

    def encode(self, obj):
        if isinstance(obj, float) and np.isnan(obj):
            return "null"
        return super().encode(obj)

    def iterencode(self, obj, _one_shot=False):
        """Обрабатываем np.nan во вложенных структурах"""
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
    """
    Генерирует равномерную сетку тестовых точек (0.9 от размера карты).

    Args:
        nx: количество точек по X
        ny: количество точек по Y

    Returns:
        Список координат (x, y)
    """
    # Границы карты: X=[-2.5, +2.5], Y=[0, 4.0]
    # Сетка 0.9x: X=[-2.25, +2.25], Y=[0.2, 3.8]
    x_min, x_max = -2.25, 2.25
    y_min, y_max = 0.2, 3.8

    x_values = np.linspace(x_min, x_max, nx)
    y_values = np.linspace(y_min, y_max, ny)

    points = []
    for x in x_values:
        for y in y_values:
            points.append((float(x), float(y)))

    print(f"Сгенерировано {len(points)} тестовых точек ({nx}x{ny})")
    print(f"Область: X=[{x_min:.2f}, {x_max:.2f}], Y=[{y_min:.2f}, {y_max:.2f}]")

    return points


def create_mpc_output_directory() -> Path:
    """
    Создает папку для MPC evaluation.
    Структура: run/map_runs/YYYY-MM-DD/mpc_XXX/eval_YYY/

    Returns:
        Path к созданной папке evaluation
    """
    from datetime import datetime

    # Текущая дата
    date_str = datetime.now().strftime("%Y-%m-%d")
    date_dir = Path(RUN_PATH) / "map_runs" / date_str

    # Ищем или создаем папку mpc_XXX
    mpc_counter = 1
    while True:
        mpc_dir = date_dir / f"mpc_{mpc_counter:03d}"
        if not mpc_dir.exists():
            mpc_dir.mkdir(parents=True, exist_ok=True)
            # Создаем базовый config для MPC
            mpc_config = {
                "controller": "SimpleMPC",
                "created": datetime.now().isoformat(),
                "parameters": {
                    "horizon": 5,
                    "n_samples": 100,
                    "cost_weights": [1.0, 0.9, 0.5, 0.1, 10.0],
                },
            }
            with open(mpc_dir / "controller_config.json", "w") as f:
                json.dump(mpc_config, f, indent=2)
            break

        # Проверяем есть ли уже eval папки
        eval_dirs = [
            d for d in mpc_dir.iterdir() if d.is_dir() and d.name.startswith("eval_")
        ]
        if len(eval_dirs) < 10:  # можно переиспользовать если не много eval
            break
        mpc_counter += 1

    # Создаем папку eval_XXX
    eval_counter = 1
    while True:
        eval_dir = mpc_dir / f"eval_{eval_counter:03d}"
        if not eval_dir.exists():
            break
        eval_counter += 1

    eval_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Создана папка MPC evaluation: {eval_dir}")
    return eval_dir


def create_mpc_controller(
    start_x: float, start_y: float, with_circle_obstacle: bool, circle_radius: float = 0.1875
) -> SimpleMPC:
    """
    Создает SimpleMPC контроллер с синхронизированными препятствиями.

    Args:
        start_x, start_y: стартовая позиция дрона
        with_circle_obstacle: включить/выключить круглое препятствие

    Returns:
        Настроенный SimpleMPC контроллер
    """
    # Создаем FastUnderwaterDrone
    drone = FastUnderwaterDrone(init_x=start_x, init_y=start_y)

    # Синхронизируем препятствия с UnderwaterDroneEnv
    # (используем те же параметры что в src/envs/underwaterdrone.py)
    drone.set_ellipse_obstacle(center_x=-3.0, center_y=2.0, a=4.0, b=1.0, enabled=True)
    drone.set_circle_obstacle(
        center_x=1.0, center_y=2.0, radius=circle_radius, enabled=with_circle_obstacle
    )

    # Создаем SimpleMPC контроллер и передаем ему параметры препятствий
    controller = SimpleMPC(
        drone_env=drone, obstacle_params=drone.get_obstacle_params()
    )

    return controller


def run_single_mpc_test(
    start_x: float, start_y: float, timeout: float, with_circle_obstacle: bool, circle_radius: float = 0.1875
) -> Dict[str, Any]:
    """
    Запускает MPC тест из одной стартовой точки.

    Args:
        start_x, start_y: стартовая позиция
        timeout: таймаут в секундах
        with_circle_obstacle: включить/выключить круглое препятствие

    Returns:
        Словарь с результатами теста
    """
    controller = create_mpc_controller(start_x, start_y, with_circle_obstacle, circle_radius)
    drone = controller.drone  # ИСПРАВЛЕНО: используем правильный атрибут

    # Параметры препятствий для проверки плохой зоны
    obstacle_params = drone.get_obstacle_params()

    # Инициализация метрик
    trajectory = [(start_x, start_y)]
    time_in_bad_zone = 0.0
    distance_in_bad_zone = 0.0
    success = False
    max_steps = int(timeout / TIME_STEP)
    time_to_goal = np.nan  # Инициализируем как nan
    prev_x, prev_y = start_x, start_y

    print(f"  Тестируем точку ({start_x:.2f}, {start_y:.2f}), max_steps={max_steps}")

    # Симуляция
    for step in range(max_steps):
        # Текущее состояние для MPC (7D: x, y, cos_theta, sin_theta, v_x, v_y, omega)
        state = np.array(
            [
                drone.x,
                drone.y,
                np.cos(drone.theta),
                np.sin(drone.theta),
                drone.v_x,
                drone.v_y,
                drone.omega,
            ]
        )

        # Проверяем плохую зону
        is_in_bad = is_in_high_cost_area_fast(drone.x, drone.y, **obstacle_params)
        if is_in_bad:
            time_in_bad_zone += TIME_STEP

        # Проверяем достижение цели
        if drone._in_hole():
            success = True
            time_to_goal = step * TIME_STEP
            break

        # Получаем действие от MPC
        try:
            action = controller.get_action(state)
            # Применяем действие
            drone.step(action[0], action[1], dt=TIME_STEP)

            # Считаем дистанцию в плохой зоне
            curr_x, curr_y = float(drone.x), float(drone.y)
            if is_in_bad:
                distance_in_bad_zone += np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)
            prev_x, prev_y = curr_x, curr_y

            # Сохраняем траекторию
            trajectory.append((curr_x, curr_y))

        except Exception as e:
            print(f"    Ошибка MPC на шаге {step}: {e}")
            break

    # Результаты
    result = {
        "start_pos": [float(start_x), float(start_y)],
        "trajectory": trajectory,
        "success": success,
        "time_to_goal": time_to_goal,
        "time_in_bad_zone": float(time_in_bad_zone),
        "distance_in_bad_zone": float(distance_in_bad_zone),
        "total_steps": len(trajectory) - 1,  # -1 т.к. включаем стартовую точку
        "final_pos": trajectory[-1] if trajectory else [start_x, start_y],
    }

    status = "SUCCESS" if success else "TIMEOUT"
    print(
        f"    Результат: {status}, шагов: {result['total_steps']}, плохая зона: {time_in_bad_zone:.2f}с, дистанция: {distance_in_bad_zone:.2f}м"
    )

    return result


def run_batch_evaluation(
    test_points: List[Tuple[float, float]], timeout: float, with_circle_obstacle: bool, circle_radius: float = 0.1875
) -> Dict[str, Any]:
    """
    Запускает batch evaluation для всех тестовых точек.

    Args:
        test_points: список стартовых точек
        timeout: таймаут для каждой точки в секундах
        with_circle_obstacle: включить/выключить круглое препятствие

    Returns:
        Результаты всех тестов
    """
    print(f"\n🚀 Начинаем batch evaluation ({len(test_points)} точек)...")
    start_time = time.time()

    # Получаем параметры препятствий из "эталонного" контроллера
    # Используем первую точку, но это не имеет значения для параметров
    ref_controller = create_mpc_controller(
        test_points[0][0], test_points[0][1], with_circle_obstacle, circle_radius
    )
    obstacle_params = ref_controller.drone.get_obstacle_params()

    results = {
        "metadata": {
            "controller": "SimpleMPC",
            "timeout": timeout,
            "total_points": len(test_points),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "grid_bounds": {"x_min": -2.25, "x_max": 2.25, "y_min": 0.2, "y_max": 3.8},
            "obstacle_params": obstacle_params,
        },
        "points": {},
    }

    success_count = 0

    for i, (x, y) in enumerate(test_points):
        print(f"\n[{i+1}/{len(test_points)}] Точка ({x:.2f}, {y:.2f})")

        point_result = run_single_mpc_test(x, y, timeout, with_circle_obstacle, circle_radius)

        # Ключ для JSON (строковый)
        key = f"({x:.2f},{y:.2f})"
        results["points"][key] = point_result

        if point_result["success"]:
            success_count += 1

    # Итоговая статистика
    total_time = time.time() - start_time
    success_rate = success_count / len(test_points) * 100

    results["metadata"]["success_count"] = success_count
    results["metadata"]["success_rate"] = success_rate
    results["metadata"]["total_time"] = total_time

    print(f"\n✅ Batch evaluation завершен!")
    print(f"   Успешных: {success_count}/{len(test_points)} ({success_rate:.1f}%)")
    print(f"   Время: {total_time:.1f} сек")

    return results


def save_results(results: Dict[str, Any], output_dir: Path, args: EvalArgs) -> None:
    """
    Сохраняет результаты и конфигурацию в указанную папку.

    Args:
        results: результаты тестов
        output_dir: папка для сохранения
        args: аргументы запуска
    """
    # Сохраняем основные результаты
    results_path = output_dir / "results.json"
    print(f"\n💾 Сохраняем результаты в {results_path}")

    with open(results_path, "w") as f:
        json.dump(results, f, cls=NanJSONEncoder, indent=2)

    # Сохраняем конфигурацию запуска
    config = {
        "args": {
            "grid_nx": args.grid_nx,
            "grid_ny": args.grid_ny,
            "timeout": args.timeout,
            "seed": args.seed,
            "with_circle_obstacle": args.with_circle_obstacle,
        },
        "timestamp": datetime.now().isoformat(),
        "total_points": results["metadata"]["total_points"],
        "success_rate": results["metadata"]["success_rate"],
    }

    config_path = output_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"✅ Результаты сохранены в: {output_dir}")
    print(f"   📊 Результаты: {results_path.name}")
    print(f"   ⚙️  Конфигурация: {config_path.name}")


def create_trajectory_plot(results: Dict[str, Any], output_dir: Path) -> None:
    """
    Создает график траекторий и сохраняет в папку evaluation.

    Args:
        results: результаты evaluation
        output_dir: папка для сохранения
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

    # Препятствия (читаем из результатов)
    obstacle_params = results.get("metadata", {}).get("obstacle_params", {})

    if obstacle_params.get("enable_ellipse", True):
        ellipse_params = obstacle_params.get("ellipse", {})
        ellipse = patches.Ellipse(
            (ellipse_params.get("center_x", -3.0), ellipse_params.get("center_y", 2.0)),
            width=2 * ellipse_params.get("a", 4.0),
            height=2 * ellipse_params.get("b", 1.0),
            facecolor="red",
            alpha=0.3,
            edgecolor="red",
            linewidth=2,
        )
        ax.add_patch(ellipse)

    if obstacle_params.get("enable_circle", True):
        circle = patches.Circle(
            (
                obstacle_params.get("circle_center_x", 1.0),
                obstacle_params.get("circle_center_y", 2.0),
            ),
            radius=obstacle_params.get("circle_radius", 0.75),  # Динамический радиус
            facecolor="red",
            alpha=0.3,
            edgecolor="red",
            linewidth=2,
        )
        ax.add_patch(circle)


    # Линия воды и отверстие
    ax.axhline(y=TOP_Y, color="blue", linestyle="-", linewidth=3, alpha=0.7)
    hole_half = HOLE_WIDTH / 2
    ax.plot([-hole_half, hole_half], [TOP_Y, TOP_Y], "green", linewidth=8, label="Цель")

    # Границы карты
    ax.axvline(x=-MAX_X, color="black", linestyle="--", alpha=0.5)
    ax.axvline(x=MAX_X, color="black", linestyle="--", alpha=0.5)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

    # Траектории
    points_data = results["points"]
    success_trajectories = []
    failed_trajectories = []
    start_points = []

    for point_data in points_data.values():
        trajectory = point_data["trajectory"]
        success = point_data["success"]

        if len(trajectory) < 2:
            continue

        x_coords = [point[0] for point in trajectory]
        y_coords = [point[1] for point in trajectory]
        start_points.append(trajectory[0])

        if success:
            success_trajectories.append((x_coords, y_coords))
        else:
            failed_trajectories.append((x_coords, y_coords))

    # Рисуем траектории
    for x_coords, y_coords in failed_trajectories:
        ax.plot(x_coords, y_coords, color="red", alpha=0.7, linewidth=1.0, zorder=1)

    for x_coords, y_coords in success_trajectories:
        ax.plot(x_coords, y_coords, color="green", alpha=0.7, linewidth=1.0, zorder=2)

    # Стартовые точки
    if start_points:
        start_x = [point[0] for point in start_points]
        start_y = [point[1] for point in start_points]
        ax.scatter(start_x, start_y, c="blue", s=30, alpha=0.8, zorder=3, marker="o")

    # Настройки графика
    ax.set_xlabel("X (м)")
    ax.set_ylabel("Y (м)")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # Заголовок
    metadata = results["metadata"]
    controller = metadata["controller"]
    success_rate = metadata["success_rate"]
    total_points = metadata["total_points"]
    success_count = metadata["success_count"]

    title = f"{controller} Evaluation\n"
    title += f"Успех: {success_count}/{total_points} ({success_rate:.1f}%)"
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Легенда
    if success_trajectories:
        ax.plot(
            [],
            [],
            color="green",
            alpha=0.7,
            linewidth=2,
            label=f"Успех ({len(success_trajectories)})",
        )
    if failed_trajectories:
        ax.plot(
            [],
            [],
            color="red",
            alpha=0.7,
            linewidth=2,
            label=f"Неудача ({len(failed_trajectories)})",
        )
    ax.scatter([], [], c="blue", s=30, alpha=0.8, marker="o", label="Старт")
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()

    # Сохраняем график
    plot_path = output_dir / "trajectories.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"📊 График траекторий сохранен: {plot_path.name}")


def main(args: EvalArgs) -> None:
    """Главная функция batch evaluation"""
    print(f"🧪 MPC Batch Evaluation")
    print(f"   Контроллер: SimpleMPC")
    print(f"   Сетка: {args.grid_nx}x{args.grid_ny} точек")
    print(f"   Таймаут: {args.timeout} сек")
    print(f"   Сохранение: автоматическая структура папок")

    # Устанавливаем seed для воспроизводимости
    np.random.seed(args.seed)

    # 1. Генерация тестовых точек
    test_points = generate_test_grid(args.grid_nx, args.grid_ny)

    # 2. Batch evaluation
    results = run_batch_evaluation(
        test_points, args.timeout, args.with_circle_obstacle, args.circle_radius
    )

    # --- ВЫВОД ПАРАМЕТРОВ ПРЕПЯТСТВИЙ ---
    obs_params = results.get("metadata", {}).get("obstacle_params", {})
    print("\n obstacle_params:")
    if obs_params:
        print(f"   - Эллипс: a={obs_params.get('a')}, b={obs_params.get('b')}")
        print(f"   - Круг:   radius={obs_params.get('circle_radius')}")


    # 3. Создание папки MPC evaluation
    output_dir = create_mpc_output_directory()
    save_results(results, output_dir, args)

    # 4. Создание графика сразу в той же папке
    create_trajectory_plot(results, output_dir)

    print(f"\n🎉 Готово! Проверьте папку {output_dir}")


if __name__ == "__main__":
    args = tyro.cli(EvalArgs)
    main(args)
