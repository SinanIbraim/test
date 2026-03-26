#!/usr/bin/env python3
"""
Скрипт для визуализации всех траекторий из результатов MPC batch evaluation.
Рисует все траектории, препятствия, стартовые точки и цель.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import tyro
import sys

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
    results_file: str = "results.json"
    """путь к JSON файлу с результатами (относительно run/)"""
    save_plot: bool = True
    """сохранить ли график в файл"""
    show_plot: bool = True
    """показать ли график на экране"""
    plot_width: float = 12.0
    """ширина графика в дюймах"""
    plot_height: float = 10.0
    """высота графика в дюймах"""
    max_trajectories: int = 0
    """максимальное количество траекторий для отображения (0 = все)"""
    trajectory_alpha: float = 0.7
    """прозрачность линий траекторий"""


def load_results(results_path: Path) -> Dict[str, Any]:
    """
    Загружает результаты из JSON файла.
    
    Args:
        results_path: путь к файлу с результатами
        
    Returns:
        Словарь с результатами
    """
    print(f"📂 Загружаем результаты из {results_path}")
    
    if not results_path.exists():
        raise FileNotFoundError(f"Файл не найден: {results_path}")
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    total_points = results["metadata"]["total_points"]
    success_count = results["metadata"]["success_count"]
    success_rate = results["metadata"]["success_rate"]
    
    print(f"✅ Загружено {total_points} траекторий")
    print(f"   Успешных: {success_count} ({success_rate:.1f}%)")
    
    return results


def draw_environment(ax: plt.Axes) -> None:
    """
    Рисует окружение: границы, препятствия, цель.
    
    Args:
        ax: matplotlib axes для рисования
    """
    # Границы карты
    ax.set_xlim(-MAX_X - 0.2, MAX_X + 0.2)
    ax.set_ylim(-0.2, TOP_Y + 0.2)
    
    # Препятствия (используем те же параметры что в eval_mpc_batch.py)
    # Эллипс
    ellipse = patches.Ellipse(
        xy=(-3.0, 2.0),  # центр
        width=2 * 4.0,   # 2 * a
        height=2 * 1.0,  # 2 * b
        facecolor='red',
        alpha=0.3,
        edgecolor='red',
        linewidth=2,
        label='Эллиптическое препятствие'
    )
    ax.add_patch(ellipse)
    
    # Круг
    circle = patches.Circle(
        xy=(1.0, 2.0),   # центр
        radius=0.1875,   # правильный размер круга
        facecolor='orange',
        alpha=0.3,
        edgecolor='orange', 
        linewidth=2,
        label='Круглое препятствие'
    )
    ax.add_patch(circle)
    
    # Цель (отверстие на TOP_Y)
    hole_left = -HOLE_WIDTH / 2
    hole_right = HOLE_WIDTH / 2
    
    # Рисуем "поверхность воды" - линии слева и справа от отверстия
    ax.plot([-MAX_X, hole_left], [TOP_Y, TOP_Y], 'b-', linewidth=4, label='Поверхность воды')
    ax.plot([hole_right, MAX_X], [TOP_Y, TOP_Y], 'b-', linewidth=4)
    
    # Отверстие (цель)
    ax.plot([hole_left, hole_right], [TOP_Y, TOP_Y], 'g-', linewidth=6, label='Цель (отверстие)')
    
    # Границы области
    ax.axvline(-MAX_X, color='black', linestyle='--', alpha=0.5)
    ax.axvline(MAX_X, color='black', linestyle='--', alpha=0.5)
    ax.axhline(0, color='black', linestyle='--', alpha=0.5)
    
    # Подписи
    ax.set_xlabel('X координата', fontsize=12)
    ax.set_ylabel('Y координата', fontsize=12)
    ax.set_title('Траектории MPC контроллера', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')


def plot_trajectories(results: Dict[str, Any], args: VisualizeArgs) -> plt.Figure:
    """
    Рисует все траектории на одном графике.
    
    Args:
        results: результаты тестов
        args: аргументы визуализации
        
    Returns:
        matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(args.plot_width, args.plot_height))
    
    # Рисуем окружение
    draw_environment(ax)
    
    # Получаем все траектории
    points_data = results["points"]
    trajectories = []
    
    for point_key, point_data in points_data.items():
        trajectory = point_data["trajectory"]
        success = point_data["success"]
        start_pos = point_data["start_pos"]
        
        trajectories.append({
            "trajectory": trajectory,
            "success": success,
            "start_pos": start_pos,
            "point_key": point_key
        })
    
    # Ограничиваем количество траекторий если нужно
    if args.max_trajectories > 0:
        trajectories = trajectories[:args.max_trajectories]
        print(f"📊 Отображаем первые {len(trajectories)} траекторий")
    else:
        print(f"📊 Отображаем все {len(trajectories)} траекторий")
    
    # Счетчики для легенды
    success_plotted = False
    failure_plotted = False
    
    # Рисуем траектории
    for traj_data in trajectories:
        trajectory = traj_data["trajectory"]
        success = traj_data["success"]
        start_pos = traj_data["start_pos"]
        
        if len(trajectory) < 2:
            continue
            
        # Извлекаем координаты
        x_coords = [point[0] for point in trajectory]
        y_coords = [point[1] for point in trajectory]
        
        # Цвет в зависимости от успеха
        if success:
            color = 'green'
            label = 'Успешные траектории' if not success_plotted else ""
            success_plotted = True
        else:
            color = 'red'
            label = 'Неуспешные траектории' if not failure_plotted else ""
            failure_plotted = True
        
        # Рисуем траекторию
        ax.plot(x_coords, y_coords, color=color, alpha=args.trajectory_alpha, 
                linewidth=1.5, label=label)
        
        # Стартовая точка
        ax.plot(start_pos[0], start_pos[1], 'o', color=color, 
                markersize=4, alpha=0.8)
    
    # Добавляем стартовые точки в легенду
    ax.plot([], [], 'o', color='green', markersize=6, label='Стартовые точки (успех)')
    ax.plot([], [], 'o', color='red', markersize=6, label='Стартовые точки (неудача)')
    
    # Статистика на графике
    total_trajectories = len(trajectories)
    success_count = sum(1 for t in trajectories if t["success"])
    success_rate = success_count / total_trajectories * 100 if total_trajectories > 0 else 0
    
    stats_text = f"""Статистика:
Всего траекторий: {total_trajectories}
Успешных: {success_count} ({success_rate:.1f}%)
Неуспешных: {total_trajectories - success_count}
Контроллер: {results["metadata"]["controller"]}
Таймаут: {results["metadata"]["timeout"]}с"""
    
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
            verticalalignment='top', fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Легенда
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    return fig


def find_results_file(results_file: str) -> Path:
    """
    Ищет файл результатов в структуре папок run/.
    
    Args:
        results_file: имя файла или относительный путь
        
    Returns:
        Полный путь к файлу
    """
    run_path = Path(RUN_PATH)
    
    # Если указан полный путь к файлу
    if Path(results_file).is_absolute():
        return Path(results_file)
    
    # Если путь относительно run/
    direct_path = run_path / results_file
    if direct_path.exists():
        return direct_path
    
    # Ищем в последней созданной папке с датой
    date_dirs = [d for d in run_path.iterdir() if d.is_dir() and d.name.count('-') == 2]
    if date_dirs:
        latest_date_dir = max(date_dirs, key=lambda x: x.name)
        
        # Ищем в последней mpc_batch папке
        mpc_dirs = [d for d in latest_date_dir.iterdir() if d.is_dir() and d.name.startswith('mpc_batch_')]
        if mpc_dirs:
            latest_mpc_dir = max(mpc_dirs, key=lambda x: x.name)
            candidate = latest_mpc_dir / results_file
            if candidate.exists():
                return candidate
    
    # Не найден
    raise FileNotFoundError(f"Не удалось найти файл {results_file} в {run_path}")


def main(args: VisualizeArgs) -> None:
    """Главная функция визуализации"""
    print(f"🎨 Визуализация MPC траекторий")
    print(f"   Файл результатов: {args.results_file}")
    print(f"   Размер графика: {args.plot_width}x{args.plot_height}")
    if args.max_trajectories > 0:
        print(f"   Максимум траекторий: {args.max_trajectories}")
    
    # Ищем и загружаем файл результатов
    try:
        results_path = find_results_file(args.results_file)
        results = load_results(results_path)
    except FileNotFoundError as e:
        print(f"❌ Ошибка: {e}")
        print("\n💡 Подсказка: запустите сначала eval_mpc_batch.py для создания результатов")
        return
    
    # Создаем график
    print(f"\n🎨 Создаем график...")
    fig = plot_trajectories(results, args)
    
    # Сохраняем график
    if args.save_plot:
        # Сохраняем рядом с файлом результатов
        plot_path = results_path.parent / "trajectories_plot.png"
        fig.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"💾 График сохранен: {plot_path}")
    
    # Показываем график
    if args.show_plot:
        print(f"👀 Показываем график...")
        plt.show()
    else:
        plt.close(fig)
    
    print(f"\n✅ Готово!")


if __name__ == "__main__":
    args = tyro.cli(VisualizeArgs)
    main(args)