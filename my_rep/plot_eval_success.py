#!/usr/bin/env python3
import argparse
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import sys
import os
import pandas as pd

# Добавляем пути для импортов
sys.path.append(str(Path(__file__).parent.parent))
from my_src.my_drone import is_in_high_cost_area_fast

# Добавляем путь к analyze для импорта функций анализа reward
analyze_path = Path(__file__).parent.parent / "analyze"
sys.path.insert(0, str(analyze_path))
from src.reward_components import compute_reward_components


def read_eval_metrics(results_path: Path) -> Dict[str, float] | None:
    """Читает метрики из results.json"""
    try:
        with open(results_path, "r") as f:
            data = json.load(f)
        meta = data.get("metadata", {})
        
        # Success rate
        sr = meta.get("success_rate")
        if sr is None:
            succ = meta.get("success_count")
            tot = meta.get("total_points")
            if succ is not None and tot:
                sr = 100.0 * float(succ) / float(tot)
        if sr is None:
            return None
        
        # Параметры препятствий для определения плохой зоны
        obstacle_params = meta.get("obstacle_params", {})
        
        # Вычисляем среднее время и дистанцию в плохой зоне для точек, начинающихся в хорошей зоне
        # А также средний НАСТОЯЩИЙ reward из всех траекторий
        points = data.get("points", {})
        times_in_bad_from_good = []
        distances_in_bad_from_good = []
        all_rewards = []  # Все rewards (не только успешные)
        
        for point_key, point_data in points.items():
            start_x, start_y = point_data.get("start_pos", [0, 0])
            
            # Проверяем, начинается ли точка в хорошей зоне
            if not is_in_high_cost_area_fast(start_x, start_y, **obstacle_params):
                # Точка начинается в хорошей зоне
                time_in_bad = point_data.get("time_in_bad_zone", 0.0)
                distance_in_bad = point_data.get("distance_in_bad_zone", 0.0)
                times_in_bad_from_good.append(time_in_bad)
                distances_in_bad_from_good.append(distance_in_bad)
            
            # Собираем НАСТОЯЩИЙ reward из evaluation (если есть)
            total_reward = point_data.get("total_reward", None)
            if total_reward is not None:
                all_rewards.append(total_reward)
        
        avg_time_in_bad_from_good = np.mean(times_in_bad_from_good) if times_in_bad_from_good else 0.0
        avg_distance_in_bad_from_good = np.mean(distances_in_bad_from_good) if distances_in_bad_from_good else 0.0
        avg_reward = np.mean(all_rewards) if all_rewards else 0.0
        
        return {
            "success_rate": float(sr),
            "avg_time_in_bad_from_good": float(avg_time_in_bad_from_good),
            "avg_distance_in_bad_from_good": float(avg_distance_in_bad_from_good),
            "avg_reward": float(avg_reward),
        }
    except Exception as e:
        print(f"⚠️ Ошибка при чтении {results_path}: {e}")
        return None


def read_eval_history(model_dir: Path) -> List[Dict[str, Any]]:
    """Читает eval_history.json из папки модели"""
    eval_history_path = model_dir / "eval_history.json"
    if not eval_history_path.exists():
        return []
    
    try:
        with open(eval_history_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ Ошибка при чтении {eval_history_path}: {e}")
        return []


def collect_eval_points(model_dir: Path, reward_params: Dict[str, float]) -> Dict[str, Any]:
    """Собирает метрики из всех eval папок и eval_history.json

    Args:
        model_dir: путь к папке модели
        reward_params: параметры для расчета компонентов reward

    Returns:
        Dict с ключами 'success_rate', 'avg_time_in_bad_from_good',
        'avg_distance_in_bad_from_good', 'avg_reward', 'fallback_rate',
        'reward_components_df' (DataFrame с компонентами по eval'ам)
        каждый (кроме df) содержит список (eval_num, value)
    """
    evals_dir = model_dir / "evals"
    if not evals_dir.exists():
        raise FileNotFoundError(f"Папка evals не найдена: {evals_dir}")

    success_points = []
    time_in_bad_points = []
    distance_in_bad_points = []
    reward_points = []

    # Для компонентов reward
    reward_components_data = []

    for child in sorted(evals_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name
        if not name.startswith("eval_"):
            continue
        try:
            num = int(name.split("_")[1])
        except Exception:
            continue

        metrics = read_eval_metrics(child / "results.json")
        if metrics is None:
            continue

        success_points.append((num, metrics["success_rate"]))
        time_in_bad_points.append((num, metrics["avg_time_in_bad_from_good"]))
        distance_in_bad_points.append((num, metrics["avg_distance_in_bad_from_good"]))
        reward_points.append((num, metrics["avg_reward"]))

        # Вычисляем компоненты reward для этого eval'а
        try:
            df_eval = compute_reward_components(child, **reward_params)
            if not df_eval.empty:
                # Вычисляем средние значения компонентов
                mean_components = {
                    'eval_num': num,
                    'goal_bonus': df_eval['goal_bonus'].mean(),
                    'time_penalty': df_eval['time_penalty'].mean(),
                    'position_penalty': df_eval['position_penalty'].mean(),
                    'velocity_penalty': df_eval['velocity_penalty'].mean(),
                    'bad_zone_penalty': df_eval['bad_zone_penalty'].mean(),
                    'total_reward': df_eval['total_reward'].mean(),
                }
                reward_components_data.append(mean_components)
        except Exception as e:
            # Если не удалось вычислить компоненты - пропускаем
            pass

    success_points.sort(key=lambda x: x[0])
    time_in_bad_points.sort(key=lambda x: x[0])
    distance_in_bad_points.sort(key=lambda x: x[0])
    reward_points.sort(key=lambda x: x[0])

    # Создаём DataFrame с компонентами
    reward_components_df = pd.DataFrame(reward_components_data).sort_values('eval_num') if reward_components_data else pd.DataFrame()
    
    # Читаем fallback_rate из eval_history.json
    eval_history = read_eval_history(model_dir)
    fallback_points = []
    for entry in eval_history:
        if "fallback_rate" in entry and "global_step" in entry:
            # Используем индекс в eval_history как номер eval
            eval_num = len(fallback_points) + 1
            fallback_points.append((eval_num, entry["fallback_rate"]))
    
    return {
        "success_rate": success_points,
        "avg_time_in_bad_from_good": time_in_bad_points,
        "avg_distance_in_bad_from_good": distance_in_bad_points,
        "avg_reward": reward_points,
        "fallback_rate": fallback_points,
        "reward_components_df": reward_components_df,
    }


def plot_metrics(
    success_points: List[Tuple[int, float]],
    time_in_bad_points: List[Tuple[int, float]],
    distance_in_bad_points: List[Tuple[int, float]],
    reward_points: List[Tuple[int, float]],
    fallback_points: List[Tuple[int, float]],
    reward_components_df: pd.DataFrame,
    out_path: Path,
    title: str
) -> None:
    """Рисует графики метрик: success rate, avg time in bad zone, fallback rate и компоненты reward"""
    if not success_points:
        raise RuntimeError("Не найдено валидных результатов evaluation")

    xs_success = [n for n, _ in success_points]
    ys_success = [s for _, s in success_points]

    xs_time = [n for n, _ in time_in_bad_points]
    ys_time = [s for _, s in time_in_bad_points]

    xs_distance = [n for n, _ in distance_in_bad_points]
    ys_distance = [s for _, s in distance_in_bad_points]

    xs_reward = [n for n, _ in reward_points]
    ys_reward = [s for _, s in reward_points]

    xs_fallback = [n for n, _ in fallback_points]
    ys_fallback = [s for _, s in fallback_points]

    # Создаем фигуру с тремя подграфиками
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
    
    # === График 1: Success Rate + Fallback + Reward (three y-axes) ===
    # Левая ось Y - success rate
    color_success = "tab:green"
    ax1.plot(xs_success, ys_success, linewidth=2, color=color_success, label="Успех, %")
    ax1.set_xlabel("Номер шага симуляции")
    ax1.set_ylabel("Успех, %", color=color_success)
    ax1.set_ylim(0, 100)
    ax1.set_yticks(range(0, 101, 10))  # Шаг 10%
    ax1.tick_params(axis='y', labelcolor=color_success)
    ax1.grid(True, which="both", axis="both", alpha=0.3)
    
    # Правая ось Y 1 - fallback rate
    if fallback_points:
        ax1_twin1 = ax1.twinx()
        color_fallback = "tab:orange"
        ys_fallback_pct = [y * 100 for y in ys_fallback]  # Конвертируем в проценты
        ax1_twin1.plot(xs_fallback, ys_fallback_pct, linewidth=2, color=color_fallback, label="Fallback rate, %", linestyle='--')
        ax1_twin1.set_ylabel("Fallback rate, %", color=color_fallback)
        ax1_twin1.set_ylim(0, 100)
        ax1_twin1.tick_params(axis='y', labelcolor=color_fallback)
        
        # Правая ось Y 2 - reward (смещаем вправо)
        ax1_twin2 = ax1.twinx()
        ax1_twin2.spines['right'].set_position(('outward', 60))
        color_reward = "tab:purple"
        ax1_twin2.plot(xs_reward, ys_reward, linewidth=2, color=color_reward, label="Реворд")
        ax1_twin2.set_ylabel("Средний реворд", color=color_reward)
        ax1_twin2.tick_params(axis='y', labelcolor=color_reward)
        
        ax1.set_title(f"{title} - Успех, Fallback и Реворд")
        
        # Легенда внизу
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin1.get_legend_handles_labels()
        lines3, labels3 = ax1_twin2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2 + lines3, labels1 + labels2 + labels3, 
                   loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3, framealpha=0.9)
    else:
        # Без fallback - только success и reward
        ax1_twin = ax1.twinx()
        color_reward = "tab:purple"
        ax1_twin.plot(xs_reward, ys_reward, linewidth=2, color=color_reward, label="Реворд")
        ax1_twin.set_ylabel("Средний реворд", color=color_reward)
        ax1_twin.tick_params(axis='y', labelcolor=color_reward)
        
        ax1.set_title(f"{title} - Успех и Реворд")
        
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, 
                   loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, framealpha=0.9)
    
    # === График 2: Time + Distance (two y-axes) ===
    # Левая ось Y - время в плохой зоне
    color_time = "tab:red"
    ax2.plot(xs_time, ys_time, linewidth=2, color=color_time, label="Время")
    ax2.set_xlabel("Номер шага симуляции")
    ax2.set_ylabel("Среднее время в плохой зоне, с", color=color_time)
    ax2.set_ylim(bottom=0)
    ax2.tick_params(axis='y', labelcolor=color_time)
    ax2.grid(True, which="both", axis="both", alpha=0.3)
    
    # Правая ось Y - дистанция в плохой зоне
    ax2_twin = ax2.twinx()
    color_distance = "tab:blue"
    ax2_twin.plot(xs_distance, ys_distance, linewidth=2, color=color_distance, label="Дистанция")
    ax2_twin.set_ylabel("Средняя дистанция в плохой зоне, м", color=color_distance)
    ax2_twin.set_ylim(bottom=0)
    ax2_twin.tick_params(axis='y', labelcolor=color_distance)
    
    ax2.set_title("Среднее время и дистанция в плохой зоне (старт в хорошей зоне)")
    
    # Легенда внизу
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2,
               loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, framealpha=0.9)

    # === График 3: Компоненты reward (stacked bars) ===
    if not reward_components_df.empty:
        categories = ['goal_bonus', 'time_penalty', 'position_penalty', 'velocity_penalty', 'bad_zone_penalty']
        colors_comp = {
            'goal_bonus': '#2ca02c',
            'time_penalty': '#1f77b4',
            'position_penalty': '#ff7f0e',
            'velocity_penalty': '#9467bd',
            'bad_zone_penalty': '#d62728',
        }

        x = reward_components_df['eval_num'].values
        pos_bottom = np.zeros(len(reward_components_df))
        neg_bottom = np.zeros(len(reward_components_df))

        for cat in categories:
            if cat not in reward_components_df.columns:
                continue
            y = reward_components_df[cat].values.astype(float)
            y_pos = np.where(y > 0, y, 0.0)
            y_neg = np.where(y < 0, y, 0.0)

            # Положительная часть
            if np.any(y_pos != 0):
                ax3.bar(x, y_pos, bottom=pos_bottom, label=cat, color=colors_comp.get(cat, None), width=0.8)
                pos_bottom = pos_bottom + y_pos

            # Отрицательная часть
            if np.any(y_neg != 0):
                ax3.bar(x, y_neg, bottom=neg_bottom, color=colors_comp.get(cat, None), width=0.8)
                neg_bottom = neg_bottom + y_neg

        ax3.set_xlabel("Номер шага симуляции")
        ax3.set_ylabel("Средние компоненты reward")
        ax3.set_title("Средние компоненты reward по eval'ам")
        ax3.axhline(0, color='black', linewidth=1, linestyle='--', alpha=0.6)
        ax3.grid(True, axis='y', linestyle=':', alpha=0.6)

        # Легенда внизу
        from matplotlib.patches import Patch
        legend_handles = [Patch(facecolor=colors_comp.get(cat), label=cat) for cat in categories if cat in reward_components_df.columns]
        ax3.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3, framealpha=0.9)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    
    # Обновляем время модификации файла, чтобы редактор увидел изменение
    if out_path.exists():
        os.utime(out_path, None)
    
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Построить графики метрик по eval'ам")
    parser.add_argument("model_dir", type=str, help="Папка модели (например, run/map_runs/.../calf_arcs_XXX_seedYY)")
    parser.add_argument("--output", type=str, default="success_vs_eval.png", help="Имя выходного файла (PNG)")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Папка модели не найдена: {model_dir}")

    # Читаем параметры reward из train_config.json
    config_path = model_dir / "train_config.json"
    if config_path.exists():
        try:
            with open(config_path) as f:
                config = json.load(f)
            reward_params = config.get("reward_params", {})

            # Если reward_params пустой или нет в конфиге, используем дефолтные
            if not reward_params:
                print("⚠️  reward_params не найдены в train_config.json, используем дефолтные значения")
                reward_params = {
                    'time_step': 0.02,
                    'goal_bonus': 2000.0,
                    'time_penalty': 0.2,
                    'coef_y': 0.05,
                    'coef_x': 0.05,
                    'coef_vx': 0.01,
                    'coef_vy': 0.01,
                    'coef_omega': 0.002,
                    'bad_zone_penalty': 15.0,  # дефолтное значение из среды
                    'top_y': 3.8,
                }
            else:
                print(f"✅ Загружены reward_params из train_config.json")
                print(f"   bad_zone_penalty: {reward_params.get('bad_zone_penalty', 'N/A')}")
        except Exception as e:
            print(f"⚠️  Ошибка при чтении train_config.json: {e}")
            print("   Используем дефолтные reward параметры")
            reward_params = {
                'time_step': 0.02,
                'goal_bonus': 2000.0,
                'time_penalty': 0.2,
                'coef_y': 0.05,
                'coef_x': 0.05,
                'coef_vx': 0.01,
                'coef_vy': 0.01,
                'coef_omega': 0.002,
                'bad_zone_penalty': 15.0,
                'top_y': 3.8,
            }
    else:
        print(f"⚠️  Файл train_config.json не найден: {config_path}")
        print("   Используем дефолтные reward параметры")
        reward_params = {
            'time_step': 0.02,
            'goal_bonus': 2000.0,
            'time_penalty': 0.2,
            'coef_y': 0.05,
            'coef_x': 0.05,
            'coef_vx': 0.01,
            'coef_vy': 0.01,
            'coef_omega': 0.002,
            'bad_zone_penalty': 15.0,
            'top_y': 3.8,
        }

    metrics = collect_eval_points(model_dir, reward_params)

    title = f"Метрики: {model_dir.name}"
    out_path = model_dir / args.output
    plot_metrics(
        success_points=metrics["success_rate"],
        time_in_bad_points=metrics["avg_time_in_bad_from_good"],
        distance_in_bad_points=metrics["avg_distance_in_bad_from_good"],
        reward_points=metrics["avg_reward"],
        fallback_points=metrics["fallback_rate"],
        reward_components_df=metrics["reward_components_df"],
        out_path=out_path,
        title=title,
    )
    print(f"✅ Графики сохранены: {out_path}")


if __name__ == "__main__":
    main()


