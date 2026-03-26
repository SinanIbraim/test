#!/usr/bin/env python3
"""
Универсальный скрипт визуализации траекторий из batch evaluation.
Работает с результатами MPC и TD3.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional
import tyro
import sys
import os
import subprocess

# Добавляем пути для импортов
sys.path.append(str(Path(__file__).parent.parent))
from src import RUN_PATH

# Константы среды
MAX_X = 2.5
TOP_Y = 4.0
HOLE_WIDTH = 0.8


@dataclass
class VisualizeArgs:
    """Аргументы для визуализации траекторий"""

    results_file: str = ""
    """путь к JSON файлу с результатами"""
    comparison_file: str = ""
    """путь ко второму JSON для сравнения (опционально)"""
    controller: str = "td3"
    """тип контроллера для автопоиска: 'td3', 'mpc', или '' для любого"""
    save_plot: bool = True
    """сохранить график в файл"""
    show_plot: bool = False
    """показать интерактивный график"""
    output_name: str = ""
    """имя файла для сохранения (без расширения)"""
    dpi: int = 300
    """разрешение сохраняемого изображения"""
    no_circle: bool = False
    """Не рисовать круглый препятствие."""


class NanJSONDecoder(json.JSONDecoder):
    """JSON декодер который конвертирует null в np.nan"""

    def __init__(self, *args, **kwargs):
        super().__init__(object_hook=self.object_hook, *args, **kwargs)

    def object_hook(self, obj):
        for key, value in obj.items():
            if value is None and key in ["time_to_goal"]:
                obj[key] = np.nan
        return obj


def load_results(file_path: str) -> Dict[str, Any]:
    """
    Загружает результаты из JSON файла.

    Args:
        file_path: путь к JSON файлу

    Returns:
        Словарь с результатами
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    print(f"📂 Загружаем результаты: {path}")

    with open(path, "r") as f:
        results = json.load(f, cls=NanJSONDecoder)

    controller = results["metadata"]["controller"]
    total_points = results["metadata"]["total_points"]
    success_count = results["metadata"]["success_count"]
    success_rate = results["metadata"]["success_rate"]

    print(
        f"✅ Загружено: {controller}, {total_points} точек, успех: {success_count} ({success_rate:.1f}%)"
    )

    return results


def draw_environment(ax: plt.Axes, results_data: Dict[str, Any]) -> None:
    """
    Рисует препятствия и цель на графике.

    Args:
        ax: matplotlib axes
    """
    # Границы карты
    ax.set_xlim(-MAX_X - 0.2, MAX_X + 0.2)
    ax.set_ylim(-0.2, TOP_Y + 0.2)

    # --- Динамическая загрузка параметров препятствий ---
    obstacle_params = results_data.get("metadata", {}).get("obstacle_params", {})

    # Эллипс
    if obstacle_params.get("enable_ellipse", True):
        ellipse = patches.Ellipse(
            (
                obstacle_params.get("center_x", -3.0),
                obstacle_params.get("center_y", 2.0),
            ),
            width=2 * obstacle_params.get("a", 4.0),
            height=2 * obstacle_params.get("b", 1.0),
            facecolor="red",
            alpha=0.3,
            edgecolor="red",
            linewidth=2,
        )
        ax.add_patch(ellipse)

    # Круг (с учетом флага --no-circle)
    if not args.no_circle and obstacle_params.get("enable_circle", True):
        circle = patches.Circle(
            (
                obstacle_params.get("circle_center_x", 1.0),
                obstacle_params.get("circle_center_y", 2.0),
            ),
            radius=obstacle_params.get("circle_radius", 0.1875),
            facecolor="red",
            alpha=0.3,
            edgecolor="red",
            linewidth=2,
        )
        ax.add_patch(circle)


    # Линия воды и отверстие
    ax.axhline(y=TOP_Y, color="blue", linestyle="-", linewidth=3, alpha=0.7)
    hole_half = HOLE_WIDTH / 2
    ax.plot(
        [-hole_half, hole_half],
        [TOP_Y, TOP_Y],
        "green",
        linewidth=8,
        label="Отверстие (цель)",
    )

    # Границы карты
    ax.axvline(x=-MAX_X, color="black", linestyle="--", alpha=0.5)
    ax.axvline(x=MAX_X, color="black", linestyle="--", alpha=0.5)
    ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

    # Настройки осей
    ax.set_xlabel("X (м)")
    ax.set_ylabel("Y (м)")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")


def plot_trajectories(
    results: Dict[str, Any],
    ax: plt.Axes,
    color_scheme: str = "success",
    alpha: float = 0.7,
    linewidth: float = 1.0,
    label_prefix: str = "",
) -> None:
    """
    Рисует траектории на графике.

    Args:
        results: результаты из JSON
        ax: matplotlib axes
        color_scheme: схема раскраски ('success', 'time', 'bad_zone')
        alpha: прозрачность линий
        linewidth: толщина линий
        label_prefix: префикс для легенды
    """
    points_data = results["points"]

    success_trajectories = []
    failed_trajectories = []

    for point_key, point_data in points_data.items():
        trajectory = point_data["trajectory"]
        success = point_data["success"]

        if len(trajectory) < 2:
            continue

        # Разделяем на x, y
        x_coords = [point[0] for point in trajectory]
        y_coords = [point[1] for point in trajectory]

        if success:
            success_trajectories.append((x_coords, y_coords))
        else:
            failed_trajectories.append((x_coords, y_coords))

    # Рисуем неудачные траектории (красным)
    for x_coords, y_coords in failed_trajectories:
        ax.plot(
            x_coords, y_coords, color="red", alpha=alpha, linewidth=linewidth, zorder=1
        )

    # Рисуем успешные траектории (зеленым)
    for x_coords, y_coords in success_trajectories:
        ax.plot(
            x_coords,
            y_coords,
            color="green",
            alpha=alpha,
            linewidth=linewidth,
            zorder=2,
        )

    # Стартовые точки
    start_points = []
    for point_data in points_data.values():
        if point_data["trajectory"]:
            start_points.append(point_data["trajectory"][0])

    if start_points:
        start_x = [point[0] for point in start_points]
        start_y = [point[1] for point in start_points]
        ax.scatter(
            start_x,
            start_y,
            c="blue",
            s=30,
            alpha=0.8,
            zorder=3,
            marker="o",
            label=f"{label_prefix}Старт",
        )

    # Добавляем в легенду
    if success_trajectories:
        ax.plot(
            [],
            [],
            color="green",
            alpha=alpha,
            linewidth=linewidth * 2,
            label=f"{label_prefix}Успех ({len(success_trajectories)})",
        )
    if failed_trajectories:
        ax.plot(
            [],
            [],
            color="red",
            alpha=alpha,
            linewidth=linewidth * 2,
            label=f"{label_prefix}Неудача ({len(failed_trajectories)})",
        )


def create_single_plot(
    results: Dict[str, Any], output_path: Optional[Path] = None
) -> str:
    """
    Создает график для одного набора результатов.

    Args:
        results: результаты из JSON
        output_path: путь для сохранения (если None, сохраняет рядом с results.json)

    Returns:
        Путь к сохраненному файлу
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Рисуем окружение
    draw_environment(ax, results)

    # Рисуем траектории
    plot_trajectories(results, ax, alpha=0.7, linewidth=1.0)

    # Заголовок с подробной информацией
    metadata = results["metadata"]
    controller = metadata["controller"]
    success_rate = metadata["success_rate"]
    total_points = metadata["total_points"]
    success_count = metadata["success_count"]
    timeout = metadata.get("timeout", "N/A")

    title = f"{controller} Batch Evaluation\n"
    title += f"Успех: {success_count}/{total_points} ({success_rate:.1f}%)"
    title += f" | Таймаут: {timeout}с"

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()

    # Сохранение
    if output_path:
        save_path = output_path
    else:
        # Автоматически определяем путь сохранения
        # Ищем папку с results.json и сохраняем там
        save_path = Path.cwd() / f"{controller.lower()}_trajectories.png"

    # Убеждаемся что папка существует
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"📊 График сохранен: {save_path}")
    return str(save_path)


def create_comparison_plot(
    results1: Dict[str, Any],
    results2: Dict[str, Any],
    output_path: Optional[Path] = None,
) -> str:
    """
    Создает график сравнения двух контроллеров.

    Args:
        results1: результаты первого контроллера
        results2: результаты второго контроллера
        output_path: путь для сохранения

    Returns:
        Путь к сохраненному файлу
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 10))

    # Первый контроллер
    draw_environment(ax1, results1)
    plot_trajectories(results1, ax1, alpha=0.6, linewidth=1.0, label_prefix="")

    metadata1 = results1["metadata"]
    controller1 = metadata1["controller"]
    success_rate1 = metadata1["success_rate"]
    total_points1 = metadata1["total_points"]
    success_count1 = metadata1["success_count"]

    title1 = (
        f"{controller1}\nУспех: {success_count1}/{total_points1} ({success_rate1:.1f}%)"
    )
    ax1.set_title(title1, fontsize=14, fontweight="bold")
    ax1.legend(loc="upper right", framealpha=0.9)

    # Второй контроллер
    draw_environment(ax2, results2)
    plot_trajectories(results2, ax2, alpha=0.6, linewidth=1.0, label_prefix="")

    metadata2 = results2["metadata"]
    controller2 = metadata2["controller"]
    success_rate2 = metadata2["success_rate"]
    total_points2 = metadata2["total_points"]
    success_count2 = metadata2["success_count"]

    title2 = (
        f"{controller2}\nУспех: {success_count2}/{total_points2} ({success_rate2:.1f}%)"
    )
    ax2.set_title(title2, fontsize=14, fontweight="bold")
    ax2.legend(loc="upper right", framealpha=0.9)

    # Общий заголовок
    fig.suptitle(
        f"Сравнение контроллеров: {controller1} vs {controller2}",
        fontsize=16,
        fontweight="bold",
    )

    plt.tight_layout()

    # Сохранение
    if output_path:
        save_path = output_path
    else:
        save_path = (
            Path.cwd()
            / f"{controller1.lower()}_vs_{controller2.lower()}_comparison.png"
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"📊 График сравнения сохранен: {save_path}")
    return str(save_path)


def find_latest_results(controller_type: str = "") -> str:
    """
    Находит самые последние результаты evaluation.

    Args:
        controller_type: тип контроллера ("td3", "mpc" или "")

    Returns:
        Путь к файлу результатов
    """
    run_dir = Path(RUN_PATH) / "map_runs"  # ищем в map_runs

    # Ищем папки с датами
    date_dirs = []
    for item in run_dir.iterdir():
        if item.is_dir() and len(item.name) == 10 and item.name.count("-") == 2:
            date_dirs.append(item)

    if not date_dirs:
        raise FileNotFoundError("Не найдено папок с датами в run/map_runs/")

    # Сортируем по дате (самая новая первая)
    date_dirs.sort(reverse=True)

    # Ищем папки с моделями
    for date_dir in date_dirs:
        model_dirs = []
        for item in date_dir.iterdir():
            if item.is_dir():
                if controller_type:
                    if controller_type.lower() == "td3" and item.name.startswith(
                        "td3_arcs_"
                    ):
                        model_dirs.append(item)
                    elif controller_type.lower() == "mpc" and item.name.startswith(
                        "mpc_"
                    ):
                        model_dirs.append(item)
                else:
                    if item.name.startswith("td3_arcs_") or item.name.startswith(
                        "mpc_"
                    ):
                        model_dirs.append(item)

        if model_dirs:
            # Сортируем по номеру (самый новый первый)
            model_dirs.sort(key=lambda x: int(x.name.split("_")[-1]), reverse=True)

            # Ищем eval папки внутри
            for model_dir in model_dirs:
                eval_dirs = []
                for item in model_dir.iterdir():
                    if item.is_dir() and item.name.startswith("eval_"):
                        eval_dirs.append(item)

                if eval_dirs:
                    # Сортируем eval папки (самая новая первая)
                    eval_dirs.sort(
                        key=lambda x: int(x.name.split("_")[-1]), reverse=True
                    )

                    # Проверяем наличие results.json
                    for eval_dir in eval_dirs:
                        results_path = eval_dir / "results.json"
                        if results_path.exists():
                            print(f"🔍 Найдены результаты: {results_path}")
                            return str(results_path)

    raise FileNotFoundError(
        f"Не найдено результатов evaluation для {controller_type or 'любого контроллера'}"
    )


def auto_find_latest_results(controller_type: str = "") -> str:
    """
    Автоматически находит последние результаты evaluation.

    Args:
        controller_type: тип контроллера ("td3", "mpc" или "")

    Returns:
        Путь к файлу results.json
    """
    run_dir = Path(RUN_PATH) / "map_runs"

    if not run_dir.exists():
        raise FileNotFoundError("Папка map_runs не найдена")

    # Ищем папки с датами
    date_dirs = []
    for item in run_dir.iterdir():
        if item.is_dir() and len(item.name) == 10 and item.name.count("-") == 2:
            date_dirs.append(item)

    if not date_dirs:
        raise FileNotFoundError("Не найдено папок с датами в map_runs/")

    # Сортируем по дате (самая новая первая)
    date_dirs.sort(reverse=True)

    # Ищем папки с моделями
    for date_dir in date_dirs:
        model_dirs = []
        for item in date_dir.iterdir():
            if item.is_dir():
                if controller_type:
                    if controller_type.lower() == "td3" and item.name.startswith(
                        "td3_arcs_"
                    ):
                        model_dirs.append(item)
                    elif controller_type.lower() == "mpc" and item.name.startswith(
                        "mpc_"
                    ):
                        model_dirs.append(item)
                else:
                    if item.name.startswith("td3_arcs_") or item.name.startswith(
                        "mpc_"
                    ):
                        model_dirs.append(item)

        if model_dirs:
            # Сортируем по номеру (самый новый первый)
            model_dirs.sort(
                key=lambda x: int(x.name.split("_")[-1].split("seed")[0]), reverse=True
            )

            # Ищем eval папки внутри
            for model_dir in model_dirs:
                # Сначала проверяем симлинк latest_eval
                latest_eval_link = model_dir / "latest_eval"
                if latest_eval_link.exists() and latest_eval_link.is_symlink():
                    target_eval_dir = model_dir / latest_eval_link.readlink()
                    results_path = target_eval_dir / "results.json"
                    if results_path.exists():
                        print(
                            f"🔗 Найдены результаты через latest_eval: {results_path}"
                        )
                        return str(results_path)

                # Иначе ищем последнюю eval папку
                eval_dirs = []
                for item in model_dir.iterdir():
                    if item.is_dir() and item.name.startswith("eval_"):
                        eval_dirs.append(item)

                if eval_dirs:
                    # Сортируем eval папки (самая новая первая)
                    eval_dirs.sort(
                        key=lambda x: int(x.name.split("_")[-1]), reverse=True
                    )

                    # Проверяем наличие results.json
                    for eval_dir in eval_dirs:
                        results_path = eval_dir / "results.json"
                        if results_path.exists():
                            print(f"🔍 Найдены результаты: {results_path}")
                            return str(results_path)

    raise FileNotFoundError(
        f"Не найдено результатов evaluation для {controller_type or 'любого контроллера'}"
    )


def main(args: VisualizeArgs) -> None:
    """Главная функция визуализации"""
    print(f"📊 Визуализация траекторий batch evaluation")

    # Находим первый файл результатов
    if args.results_file:
        results_file1 = args.results_file
    else:
        print(
            f"🔍 Автопоиск результатов: {args.controller.upper() if args.controller else 'любой тип'}"
        )
        try:
            results_file1 = auto_find_latest_results(args.controller)
        except FileNotFoundError as e:
            print(f"❌ {e}")
            print(f"💡 Запустите сначала eval_td3_batch.py для создания результатов")
            return

    # Загружаем первые результаты
    try:
        results1 = load_results(results_file1)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        return

    # Определяем папку для сохранения (рядом с results.json)
    results_path1 = Path(results_file1)
    eval_dir1 = results_path1.parent

    # Если указан второй файл для сравнения
    if args.comparison_file:
        try:
            results2 = load_results(args.comparison_file)

            # Создаем график сравнения
            if args.output_name:
                output_filename = f"{args.output_name}_comparison.png"
            else:
                controller1 = results1["metadata"]["controller"].lower()
                controller2 = results2["metadata"]["controller"].lower()
                output_filename = f"{controller1}_vs_{controller2}_comparison.png"

            output_path = eval_dir1 / output_filename
            saved_path = create_comparison_plot(results1, results2, output_path)

        except FileNotFoundError as e:
            print(f"❌ Ошибка загрузки второго файла: {e}")
            return
    else:
        # Создаем одиночный график
        if args.output_name:
            output_filename = f"{args.output_name}.png"
        else:
            controller = results1["metadata"]["controller"].lower()
            output_filename = f"{controller}_trajectories_detailed.png"

        output_path = eval_dir1 / output_filename
        saved_path = create_single_plot(results1, output_path)

    # Показываем график если нужно
    if args.show_plot:
        print(f"👀 Открываем график...")
        try:
            if sys.platform.startswith("win"):
                os.startfile(saved_path)
            elif sys.platform.startswith("darwin"):  # macOS
                subprocess.run(["open", saved_path])
            else:  # Linux
                subprocess.run(["xdg-open", saved_path])
        except Exception as e:
            print(f"⚠️  Не удалось открыть график: {e}")

    print(f"\n✅ Готово!")
    print(f"📁 Файл сохранен в: {saved_path}")
    print(f"📂 Папка evaluation: {eval_dir1}")


if __name__ == "__main__":
    args = tyro.cli(VisualizeArgs)
    main(args)
