#!/usr/bin/env python3
"""
Batch evaluation скрипт для обученной TD3 модели. 
Тестирует TD3 на равномерной сетке стартовых точек.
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
from src.models import load_td3_model, Actor
import shutil
import subprocess
import os

# Константы среды
MAX_X = 2.5
TOP_Y = 4.0
TIME_STEP = 0.02
#


@dataclass
class EvalArgs:
    """Аргументы для batch evaluation TD3"""

    model_path: str = ""
    """путь к файлу модели (.pt)"""
    grid_nx: int = 10
    """количество точек по X"""
    grid_ny: int = 10
    """количество точек по Y"""
    timeout: float = 30.0
    """таймаут в секундах"""
    output_file: str = "td3_batch_results.json"
    """файл для сохранения результатов"""
    seed: int = 42
    """random seed для воспроизводимости"""
    with_circle_obstacle: bool = True
    """включить/выключить круглое препятствие"""
    circle_radius: float = 0.75
    """радиус круглого препятствия (стандартное значение из конфига)"""
    flat_zone_viscosity: float = 0.0
    """дополнительный коэффициент вязкости в плоской зоне"""
    flat_zone_height: float = 0.5
    """высота плоской зоны, где применяется дополнительная вязкость"""

    # === REWARD PARAMETERS ===
    reward_goal_bonus: float = 2000.0
    """бонус за достижение цели"""
    reward_time_penalty: float = 0.2
    """штраф за каждый временной шаг"""
    reward_coef_y: float = 0.05
    """коэффициент штрафа за отклонение по Y"""
    reward_coef_x: float = 0.05
    """коэффициент штрафа за отклонение по X"""
    reward_coef_vx: float = 0.01
    """коэффициент штрафа за скорость по X"""
    reward_coef_vy: float = 0.01
    """коэффициент штрафа за скорость по Y"""
    reward_coef_omega: float = 0.002
    """коэффициент штрафа за угловую скорость"""
    reward_bad_zone_penalty: float = 15.0
    """штраф за нахождение в плохой зоне"""

    # === ПАРАМЕТРЫ СПАВНА ===
    spawn_random_angle: bool = False
    """полностью случайный начальный угол (в evaluation обычно False для детерминизма)"""
    spawn_velocity_std: float = 0.2
    """стандартное отклонение для нормального распределения начальных скоростей"""

    # === ПАРАМЕТРЫ ОПТИМИЗАЦИИ ===
    fast_mode: bool = True
    """быстрый режим: уменьшенные таймауты"""
    reduced_timeout: float = 30.0
    """уменьшенный таймаут для быстрого режима (секунды)"""
    early_stop_success: bool = True
    """останавливать симуляцию сразу при достижении цели"""
    
    # === ПАРАМЕТРЫ СОХРАНЕНИЯ ===
    save_to_analyze: bool = False
    """сохранять результаты в analyze/eval_results/ вместо папки модели"""
    eval_number: int | None = None
    """номер eval'а для отображения на графике (опционально)"""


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


# Архитектуры нейросетей теперь импортируются из src.models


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

    # Подавлено для tqdm во время тренировки
    # print(f"Сгенерировано {len(points)} тестовых точек ({nx}x{ny})")
    # print(f"Область: X=[{x_min:.2f}, {x_max:.2f}], Y=[{y_min:.2f}, {y_max:.2f}]")

    return points


def create_output_directory_in_analyze(model_path: str) -> Path:
    """
    Создает папку для результатов в analyze/eval_results/.
    Структура: analyze/eval_results/{model_name}_{timestamp}/
    
    Args:
        model_path: путь к файлу модели (.pt)
        
    Returns:
        Path к созданной папке
    """
    model_file = Path(model_path)
    
    # Получаем название модели
    model_dir = model_file.parent
    if model_dir.name == "latest_eval" or model_dir.name.startswith("eval_"):
        # Идем вверх к корневой папке модели
        while model_dir.name.startswith("eval_") or model_dir.name in ["latest_eval", "evals"]:
            model_dir = model_dir.parent
    
    model_name = model_dir.name  # Например: calf_arcs_005_seed23
    
    # Находим папку analyze/ (относительно run/)
    run_dir = Path(__file__).parent  # run/
    project_root = run_dir.parent  # calf_08_25/
    analyze_dir = project_root / "analyze" / "eval_results"
    analyze_dir.mkdir(parents=True, exist_ok=True)
    
    # Создаем папку с timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = analyze_dir / f"{model_name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Копируем модель в папку (для воспроизводимости)
    output_model_path = output_dir / "model.pt"
    shutil.copy2(model_path, output_model_path)
    
    return output_dir


def create_output_directory_in_model(model_path: str, is_final: bool = False) -> Path:
    """
    Создает папку evaluation внутри папки evals.
    Структура: run/map_runs/YYYY-MM-DD/td3_arcs_XXX/evals/eval_YYY/

    Args:
        model_path: путь к файлу модели (.pt)
        is_final: True если это финальный evaluation (создаст latest_eval)

    Returns:
        Path к созданной папке evaluation
    """
    model_file = Path(model_path)

    def resolve_model_root_dir(model_file_path: Path) -> Path:
        """
        Возвращает корневую папку модели td3_arcs_XXX, даже если model_path указывает на
        latest_eval/model.pt или evals/eval_XXX/model.pt.
        """
        model_dir_local = model_file_path.parent
        # Случай: .../latest_eval/model.pt
        if model_dir_local.name == "latest_eval":
            return model_dir_local.parent
        # Случай: .../evals/eval_XXX/model.pt
        if model_dir_local.name.startswith("eval_") and model_dir_local.parent.name == "evals":
            return model_dir_local.parent.parent
        return model_dir_local

    model_dir = resolve_model_root_dir(model_file)  # папка с моделью (td3_arcs_XXX)

    # Создаем папку evals внутри папки модели
    evals_dir = model_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)

    # Ищем следующий доступный номер eval_XXX в папке evals
    counter = 1
    while True:
        eval_dir = evals_dir / f"eval_{counter:03d}"
        if not eval_dir.exists():
            break
        counter += 1

    # Создаем папку
    eval_dir.mkdir(parents=True, exist_ok=True)

    # print(f"📁 Создана папка evaluation: {eval_dir}")  # Подавлено для tqdm

    # Копируем модель в eval папку
    eval_model_path = eval_dir / "model.pt"
    shutil.copy2(model_path, eval_model_path)
    # print(f"📦 Модель скопирована: {eval_model_path.name}")  # Подавлено для tqdm

    # Создаем симлинк latest_eval ТОЛЬКО если это финальный evaluation
    if is_final:
        latest_eval_link = model_dir / "latest_eval"
        try:
            if latest_eval_link.is_symlink() or latest_eval_link.exists():
                latest_eval_link.unlink()
            # Симлинк должен указывать на путь относительно папки модели
            latest_eval_link.symlink_to(f"evals/{eval_dir.name}")
            # print(f"🔗 Создан ФИНАЛЬНЫЙ симлинк: latest_eval -> evals/{eval_dir.name}")  # Подавлено для tqdm
        except Exception as e:
            pass  # Подавлено для tqdm
    # else:
    #     print(f"⏳ Промежуточный evaluation - симлинк latest_eval не создается")  # Подавлено для tqdm

    return eval_dir


def load_td3_model_updated(
    model_path: str, device: torch.device
) -> Tuple[Any, Dict[str, Any]]:
    """
    Загружает обученную TD3 модель используя src/models.py
    Если основная модель не найдена, ищет в папке evaluation.

    Args:
        model_path: путь к файлу модели
        device: устройство для загрузки

    Returns:
        Tuple из (actor, model_info)
    """
    # print(f"📂 Загружаем модель: {model_path}")  # Подавлено для tqdm

    model_file = Path(model_path)

    # Если основная модель не найдена, ищем в папке evaluation
    if not model_file.exists():
        # print(f"⚠️  Основная модель не найдена, ищем в папке evaluation...")  # Подавлено для tqdm

        # Ищем в latest_eval
        latest_eval_path = model_file.parent / "latest_eval" / "model.pt"
        if latest_eval_path.exists():
            model_path = str(latest_eval_path)
            # print(f"✅ Найдена модель в latest_eval: {model_path}")  # Подавлено для tqdm
        else:
            # Ищем в любой папке eval_XXX
            eval_dirs = list(model_file.parent.glob("eval_*"))
            if eval_dirs:
                # Берем самую новую папку evaluation
                eval_dirs.sort(key=lambda x: int(x.name.split("_")[1]))
                latest_eval_dir = eval_dirs[-1]
                eval_model_path = latest_eval_dir / "model.pt"
                if eval_model_path.exists():
                    model_path = str(eval_model_path)
                    # print(f"✅ Найдена модель в {latest_eval_dir.name}: {model_path}")  # Подавлено для tqdm
                else:
                    raise FileNotFoundError(
                        f"Модель не найдена ни в основной папке, ни в evaluation: {model_path}"
                    )
            else:
                raise FileNotFoundError(f"Модель не найдена: {model_path}")

    # Используем новую функцию из src/models.py
    actor, model_info = load_td3_model(model_path, device)

    # print(f"✅ Модель загружена, global_step: {model_info.get('global_step', 'N/A')}")  # Подавлено для tqdm
    return actor, model_info


def load_td3_full_model(
    model_path: str, device: torch.device
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """
    Загружает полную TD3 модель (actor + critics) для визуализации Q-функции.

    Args:
        model_path: путь к файлу модели
        device: устройство для загрузки

    Returns:
        Tuple из (actor, qf1, qf2, model_info)
    """
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Параметры для создания сетей
    action_scale = checkpoint["action_scale"]
    action_bias = checkpoint["action_bias"]
    
    # Определяем размерности из весов
    fc1_weight = checkpoint["actor"]["fc1.weight"]
    fc_mu_weight = checkpoint["actor"]["fc_mu.weight"]
    
    obs_dim = fc1_weight.shape[1]
    action_dim = fc_mu_weight.shape[0]
    
    # Создаем actor
    from src.models import create_actor_for_eval
    actor = create_actor_for_eval(obs_dim, action_dim, action_scale, action_bias, device)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()
    
    # Создаем critics (если есть в checkpoint)
    qf1, qf2 = None, None
    if "qf1" in checkpoint and "qf2" in checkpoint:
        # Создаем QNetwork для critics
        class QNetwork(nn.Module):
            def __init__(self, obs_dim, action_dim):
                super().__init__()
                self.fc1 = nn.Linear(obs_dim + action_dim, 256)
                self.fc2 = nn.Linear(256, 256)
                self.fc3 = nn.Linear(256, 1)

            def forward(self, x, a):
                x = torch.cat([x, a], 1)
                x = F.relu(self.fc1(x))
                x = F.relu(self.fc2(x))
                x = self.fc3(x)
                return x
        
        qf1 = QNetwork(obs_dim, action_dim).to(device)
        qf2 = QNetwork(obs_dim, action_dim).to(device)
        qf1.load_state_dict(checkpoint["qf1"])
        qf2.load_state_dict(checkpoint["qf2"])
        qf1.eval()
        qf2.eval()
    
    # Информация о модели
    info = {
        "global_step": checkpoint.get("global_step", "N/A"),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "action_scale": action_scale,
        "action_bias": action_bias,
        "has_critics": (qf1 is not None and qf2 is not None),
    }
    
    return actor, qf1, qf2, info


def run_single_td3_test(
    actor: Actor,
    start_x: float,
    start_y: float,
    timeout: float,
    device: torch.device,
    fast_mode: bool = True,
    early_stop: bool = True,
    save_trajectory: bool = True,
    with_circle_obstacle: bool = True,
    circle_radius: float = 0.75,
    flat_zone_viscosity: float = 0.0,
    flat_zone_height: float = 0.5,
    reward_weights: dict = None,
    spawn_random_angle: bool = False,
    spawn_velocity_std: float = 0.2,
) -> Dict[str, Any]:
    """
    ОПТИМИЗИРОВАННЫЙ TD3 тест из одной стартовой точки.
    """
    # Создаем среду (с вязкостью если параметр задан)
    # Распаковываем reward_weights в отдельные параметры
    reward_kwargs = {}
    if reward_weights is not None:
        reward_kwargs = {
            "reward_goal_bonus": reward_weights.get("goal_bonus", 2000.0),
            "reward_time_penalty": reward_weights.get("time_penalty", 0.2),
            "reward_coef_y": reward_weights.get("coef_y", 0.05),
            "reward_coef_x": reward_weights.get("coef_x", 0.05),
            "reward_coef_vx": reward_weights.get("coef_vx", 0.01),
            "reward_coef_vy": reward_weights.get("coef_vy", 0.01),
            "reward_coef_omega": reward_weights.get("coef_omega", 0.002),
            "reward_bad_zone_penalty": reward_weights.get("bad_zone_penalty", 15.0),
        }
    
    if flat_zone_viscosity > 0:
        env = UnderwaterDroneViscEnv(
            render_mode=None,
            init_x=start_x,
            init_y=start_y,
            with_circle_obstacle=with_circle_obstacle,
            circle_radius=circle_radius,
            bad_zone_viscosity=flat_zone_viscosity,
            bad_zone_height=flat_zone_height,
            spawn_random_angle=spawn_random_angle,
            spawn_velocity_std=spawn_velocity_std,
            **reward_kwargs,
        )
    else:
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
    total_reward = 0.0  # Накопленный reward за эпизод

    # Оптимизация для быстрого режима
    if fast_mode:
        max_steps = int(timeout / TIME_STEP)  # Используем переданный timeout

    # Сброс среды
    obs, _ = env.reset()

    # Предварительно переносим observation на GPU для batch inference
    obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(device)

    # ОПТИМИЗИРОВАННАЯ симуляция
    for step in range(max_steps):
        # Быстрая проверка цели - делаем в начале для early stop
        if early_stop and env.drone.frozen:
            success = True
            time_to_goal = step * TIME_STEP
            break

        # Проверяем плохую зону только если нужно
        is_in_bad = env._is_in_high_cost_area()
        if is_in_bad:
            time_in_bad_zone += TIME_STEP

        # BATCH INFERENCE - более эффективно на GPU
        try:
            with torch.no_grad():
                action = actor(obs_tensor).cpu().numpy()[0]

            # Применяем действие
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Накапливаем reward
            total_reward += reward

            # Обновляем tensor для следующей итерации (избегаем создания каждый раз)
            obs_tensor.copy_(torch.FloatTensor(obs).unsqueeze(0))

            # Считаем дистанцию в плохой зоне
            curr_x, curr_y = float(env.drone.x), float(env.drone.y)
            if is_in_bad:
                distance_in_bad_zone += np.sqrt((curr_x - prev_x)**2 + (curr_y - prev_y)**2)
            prev_x, prev_y = curr_x, curr_y

            # Сохраняем траекторию только если нужно
            if save_trajectory:
                trajectory.append((curr_x, curr_y))

            if terminated or truncated:
                break

        except Exception as e:
            tqdm.write(
                f"⚠️  Ошибка TD3 на точке ({start_x:.2f}, {start_y:.2f}), шаг {step}: {e}"
            )
            break

    env.close()

    # Результаты
    result = {
        "start_pos": [float(start_x), float(start_y)],
        "trajectory": trajectory,
        "success": success,
        "time_to_goal": time_to_goal,
        "time_in_bad_zone": float(time_in_bad_zone),
        "distance_in_bad_zone": float(distance_in_bad_zone),
        "total_reward": float(total_reward),  # Добавляем накопленный reward
        "total_steps": len(trajectory) - 1 if save_trajectory else step + 1,
        "final_pos": (
            trajectory[-1] if trajectory else [float(env.drone.x), float(env.drone.y)]
        ),
    }

    return result


def run_batch_evaluation(
    actor: Actor,
    test_points: List[Tuple[float, float]],
    timeout: float,
    device: torch.device,
    with_circle_obstacle: bool,
    circle_radius: float = 0.75,
    flat_zone_viscosity: float = 0.0,
    flat_zone_height: float = 0.5,
    model_path: str = None,
    reward_weights: dict = None,
) -> Dict[str, Any]:
    """
    Запускает batch evaluation для всех тестовых точек с tqdm прогрессом.

    Args:
        actor: обученная TD3 модель
        test_points: список стартовых точек
        timeout: таймаут для каждой точки в секундах
        device: устройство для вычислений
        model_path: путь к модели для определения типа контроллера

    Returns:
        Результаты всех тестов
    """
    # print(f"\n🚀 Начинаем batch evaluation ({len(test_points)} точек)...")  # Подавлено для tqdm
    start_time = time.time()

    # Определяем тип контроллера по пути к модели
    controller_type = "TD3"  # по умолчанию
    if model_path:
        model_file = Path(model_path)
        model_dir = model_file.parent
        
        # Поднимаемся до корня папки модели если нужно
        # Могут быть случаи:
        # - calf_arcs_005_seed23/model.pt
        # - calf_arcs_005_seed23/evals/eval_001/model.pt
        # - calf_arcs_005_seed23/latest_eval/model.pt
        while model_dir.name.startswith("eval_") or model_dir.name == "latest_eval" or model_dir.name == "evals":
            model_dir = model_dir.parent
        
        model_name = model_dir.name.lower()
        if "calf" in model_name:
            controller_type = "CALF"
        elif "td3" in model_name:
            controller_type = "TD3"
    
    # Получаем параметры препятствий из среды
    env_for_params = UnderwaterDroneEnv(with_circle_obstacle=with_circle_obstacle, circle_radius=circle_radius)
    obstacle_params = env_for_params.get_obstacle_params()
    env_for_params.close()


    results = {
        "metadata": {
            "controller": controller_type,
            "timeout": timeout,
            "total_points": len(test_points),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "grid_bounds": {"x_min": -2.25, "x_max": 2.25, "y_min": 0.2, "y_max": 3.8},
            "obstacle_params": obstacle_params,
        },
        "points": {},
    }

    success_count = 0

    # Создаем tqdm прогресс бар (отключен для тихого режима)
    with tqdm(
        test_points,
        desc="🎯 Тестирование точек",
        unit="точек",
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} | Успехов: {postfix} | {elapsed}<{remaining}",
        postfix="0",
        disable=True,  # Отключаем вывод прогресс-бара
    ) as pbar:

        for i, (x, y) in enumerate(pbar):
            # Обновляем описание с текущей точкой
            pbar.set_description(f"🎯 Точка ({x:.2f}, {y:.2f})")

            point_result = run_single_td3_test(
                actor,
                x,
                y,
                timeout,
                device,
                fast_mode=True,  # Включаем быстрый режим
                early_stop=True,  # Ранняя остановка при успехе
                save_trajectory=True,  # Сохраняем траектории
                with_circle_obstacle=with_circle_obstacle,
                circle_radius=circle_radius,
                flat_zone_viscosity=flat_zone_viscosity,
                flat_zone_height=flat_zone_height,
                reward_weights=reward_weights,
            )

            # Ключ для JSON (строковый)
            key = f"({x:.2f},{y:.2f})"
            results["points"][key] = point_result

            if point_result["success"]:
                success_count += 1

            # Обновляем постфикс с количеством успехов
            pbar.set_postfix_str(f"{success_count}")

    # Итоговая статистика
    total_time = time.time() - start_time
    success_rate = success_count / len(test_points) * 100

    results["metadata"]["success_count"] = success_count
    results["metadata"]["success_rate"] = success_rate
    results["metadata"]["total_time"] = total_time

    # Выводим таблицу результатов в консоль
    try:
        from tabulate import tabulate
        
        # Подготовка данных для таблицы
        table_data = [
            ["Успешность", f"{success_rate:.1f}% ({success_count}/{len(test_points)})"],
            ["Общее время", f"{total_time:.1f} сек"],
            ["Среднее время на точку", f"{total_time / len(test_points):.2f} сек"],
            ["Таймаут", f"{timeout} сек"],
            ["Контроллер", controller_type]
        ]
        
        print("\n" + tabulate(table_data, headers=["Метрика", "Значение"], tablefmt="grid"))
        
        # Добавляем краткую статистику по ошибкам
        errors = len(test_points) - success_count
        if errors > 0:
            print(f"\n⚠️  Количество неудач: {errors}")
            
    except ImportError:
        # Fallback если tabulate не установлен
        print(f"\n=== Результаты Evaluation ===")
        print(f"✅ Успешность: {success_rate:.1f}% ({success_count}/{len(test_points)})")
        print(f"⏱️  Время: {total_time:.1f} сек")


    return results


def save_results(
    results: Dict[str, Any],
    output_dir: Path,
    args: EvalArgs,
    model_info: Dict[str, Any],
) -> None:
    """
    Сохраняет результаты и конфигурацию в указанную папку.
    """
    # Добавляем global_step в metadata результатов
    global_step = model_info.get("global_step")
    if global_step is not None:
        results["metadata"]["global_step"] = global_step
    
    # Сохраняем основные результаты
    results_path = output_dir / "results.json"
    # print(f"\n💾 Сохраняем результаты в {results_path}")  # Подавлено для tqdm

    with open(results_path, "w") as f:
        json.dump(results, f, cls=NanJSONEncoder, indent=2)

    # Сохраняем конфигурацию запуска
    config = {
        "evaluation_type": "eval_td3_batch",
        "timestamp": datetime.now().isoformat(),
        "args": {
            "model_path": args.model_path,
            "grid_nx": args.grid_nx,
            "grid_ny": args.grid_ny,
            "timeout": args.timeout,
            "seed": args.seed,
            "with_circle_obstacle": args.with_circle_obstacle,
            "circle_radius": args.circle_radius,
            "flat_zone_viscosity": args.flat_zone_viscosity,
            "flat_zone_height": args.flat_zone_height,
        },
        "model_info": model_info,
        "results_summary": {
            "total_points": results["metadata"]["total_points"],
            "success_rate": results["metadata"]["success_rate"],
            "success_count": results["metadata"]["success_count"],
        },
        "eval_dir": str(output_dir),
    }

    config_path = output_dir / "eval_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)

    # print(f"✅ Результаты сохранены в: {output_dir}")  # Подавлено для tqdm
    # print(f"   📊 Результаты: {results_path.name}")  # Подавлено для tqdm
    # print(f"   ⚙️  Конфигурация: {config_path.name}")  # Подавлено для tqdm
    # print(f"   📦 Модель: model.pt")  # Подавлено для tqdm


def compute_q_value_heatmap(
    actor, qf1, qf2, device: torch.device,
    theta: float = 0.0,
    xlim: Tuple[float, float] = (-2.5, 2.5),
    ylim: Tuple[float, float] = (0, 4.0),
    resolution: int = 100
) -> np.ndarray:
    """
    Вычисляет Q-value heatmap для заданного угла theta.
    
    Args:
        actor: actor network
        qf1, qf2: critic networks
        device: устройство для вычислений
        theta: угол дрона (по умолчанию 0)
        xlim, ylim: границы области
        resolution: разрешение сетки
        
    Returns:
        2D массив Q-значений размера (resolution, resolution)
    """
    # Создаем сетку состояний
    xs = np.linspace(xlim[0], xlim[1], resolution)
    ys = np.linspace(ylim[0], ylim[1], resolution)
    XX, YY = np.meshgrid(xs, ys)
    
    # Формируем наблюдения для всех точек сетки
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)
    n_points = XX.size
    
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


def create_trajectory_plot(
    results: Dict[str, Any], output_dir: Path, evals_img_dir: Path = None, 
    eval_number: int | None = None, actor=None, qf1=None, qf2=None, device=None
) -> None:
    """
    Создает график траекторий и сохраняет в папку evaluation и evals_img.
    
    Args:
        eval_number: номер eval'а для отображения (если None, пытается извлечь из имени папки)
        results: результаты evaluation
        output_dir: папка для сохранения (eval_XXX)
        evals_img_dir: папка для сохранения всех картинок (evals_img)
        actor, qf1, qf2: нейросети для отрисовки Q-heatmap (опционально)
        device: устройство для вычислений Q-значений
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.colors import LinearSegmentedColormap

    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    # Константы среды
    MAX_X = 2.5
    TOP_Y = 4.0
    HOLE_WIDTH = 0.8

    # Извлекаем номер evaluation из параметра или имени папки
    eval_num = eval_number if eval_number is not None else "?"
    if eval_num == "?" and output_dir.name.startswith("eval_"):
        try:
            eval_num = int(output_dir.name.split("_")[1])
        except:
            pass

    # Границы карты
    ax.set_xlim(-MAX_X - 0.2, MAX_X + 0.2)
    ax.set_ylim(-0.2, TOP_Y + 0.2)
    
    # === Q-VALUE HEATMAP КАК ФОН ===
    if actor is not None and qf1 is not None and qf2 is not None and device is not None:
        try:
            # Вычисляем Q-value heatmap
            q_values = compute_q_value_heatmap(
                actor, qf1, qf2, device,
                theta=np.pi / 2,  # угол направлен вверх (к цели)
                xlim=(-MAX_X, MAX_X),
                ylim=(0, TOP_Y),
                resolution=150  # разрешение для плавности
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
            q_threshold = q_min + 0.35 * q_range
            
            norm = PiecewiseNorm(vmin=q_min, vmax=q_max, threshold=q_threshold, low_portion=0.65)

            im = ax.imshow(
                q_values,
                extent=[-MAX_X, MAX_X, 0, TOP_Y],
                origin='lower',
                cmap='turbo',
                norm=norm,
                alpha=0.75,
                aspect='auto',
                zorder=0  # самый нижний слой
            )

            # Добавляем colorbar (компактный)
            cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, shrink=0.8)
            cbar.set_label('Q-value (raw, non-linear color scale)', rotation=270, labelpad=12, fontsize=9)
        except Exception as e:
            # Если что-то пошло не так, просто не рисуем heatmap
            print(f"⚠️  Не удалось построить Q-heatmap: {e}")
            pass

    # --- Динамическая загрузка параметров препятствий ---
    obstacle_params = results.get("metadata", {}).get("obstacle_params", {})

    # Эллипс (только контур, без заливки)
    if obstacle_params.get("enable_ellipse", True):
        ellipse = patches.Ellipse(
            (
                obstacle_params.get("center_x", -3.0),
                obstacle_params.get("center_y", 2.0),
            ),
            width=2 * obstacle_params.get("a", 4.0),
            height=2 * obstacle_params.get("b", 1.0),
            facecolor="none",  # убрана заливка
            edgecolor="red",
            linewidth=2.5,
            alpha=0.5,  # полупрозрачный контур
        )
        ax.add_patch(ellipse)

    # Круг (только контур, без заливки)
    if obstacle_params.get("enable_circle", True):
        circle = patches.Circle(
            (
                obstacle_params.get("circle_center_x", 1.0),
                obstacle_params.get("circle_center_y", 2.0),
            ),
            radius=obstacle_params.get("circle_radius", 0.75),  # Правильное значение из конфига
            facecolor="none",  # убрана заливка
            edgecolor="red",
            linewidth=2.5,
            alpha=0.5,  # полупрозрачный контур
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
    start_points_success = []
    start_points_failed = []

    for point_data in points_data.values():
        trajectory = point_data["trajectory"]
        success = point_data["success"]

        if len(trajectory) < 2:
            continue

        x_coords = [point[0] for point in trajectory]
        y_coords = [point[1] for point in trajectory]
        # Сохраняем стартовую точку отдельно по классам
        if trajectory:
            if success:
                start_points_success.append(trajectory[0])
            else:
                start_points_failed.append(trajectory[0])

        if success:
            success_trajectories.append((x_coords, y_coords))
        else:
            failed_trajectories.append((x_coords, y_coords))

    # Рисуем траектории
    for x_coords, y_coords in failed_trajectories:
        ax.plot(x_coords, y_coords, color="red", alpha=0.3, linewidth=1.0, zorder=1)

    for x_coords, y_coords in success_trajectories:
        ax.plot(x_coords, y_coords, color="#006400", alpha=0.5, linewidth=1.0, zorder=2)

    # Стартовые точки (успех/неуспех)
    if start_points_success:
        sx = [p[0] for p in start_points_success]
        sy = [p[1] for p in start_points_success]
        ax.scatter(sx, sy, c="#006400", s=35, alpha=0.9, zorder=3, marker="o")
    if start_points_failed:
        fx = [p[0] for p in start_points_failed]
        fy = [p[1] for p in start_points_failed]
        ax.scatter(fx, fy, c="red", s=35, alpha=0.3, zorder=3, marker="o")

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
    global_step = metadata.get("global_step")

    title = f"{controller} Evaluation #{eval_num}\n"
    if global_step is not None:
        title += f"Шаг: {global_step:,} | "
    title += f"Успех: {success_count}/{total_points} ({success_rate:.1f}%)"
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Легенда
    if success_trajectories:
        ax.plot(
            [],
            [],
            color="#006400",
            alpha=0.5,
            linewidth=2,
            label=f"Успех ({len(success_trajectories)})",
        )
    if failed_trajectories:
        ax.plot(
            [],
            [],
            color="red",
            alpha=0.3,
            linewidth=2,
            label=f"Неудача ({len(failed_trajectories)})",
        )
    if start_points_success:
        ax.scatter([], [], c="#006400", s=35, alpha=0.9, marker="o", label="Старт (успех)")
    if start_points_failed:
        ax.scatter([], [], c="red", s=35, alpha=0.3, marker="o", label="Старт (неудача)")
    ax.legend(loc="lower center", framealpha=0.9, ncol=5, bbox_to_anchor=(0.5, -0.12))

    plt.tight_layout()

    # Сохраняем график в папку evaluation
    plot_path = output_dir / "trajectories.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    # print(f"📊 График траекторий сохранен: {plot_path.name}")  # Подавлено для tqdm

    # Дополнительно сохраняем в папку evals_img для просмотра динамики
    if evals_img_dir:
        evals_img_dir.mkdir(parents=True, exist_ok=True)

        # Создаем имя файла с timestamp и номером evaluation
        eval_name = output_dir.name  # например "eval_001"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        evals_plot_path = evals_img_dir / f"{eval_name}_{timestamp}_trajectories.png"

        plt.savefig(evals_plot_path, dpi=300, bbox_inches="tight")
        print(f"📁 Копия для динамики: {evals_plot_path.name}")

    plt.close()


def auto_run_visualization(eval_dir: Path, with_circle_obstacle: bool) -> None:
    """
    Автоматически запускает visualize_trajectories.py для созданных результатов.

    Args:
        eval_dir: папка с результатами evaluation
        with_circle_obstacle: нужно ли рисовать круг
    """
    try:
        print(f"\n🎨 Запускаем автоматическую визуализацию...")

        # Путь к скрипту визуализации
        visualize_script = Path(__file__).parent / "visualize_trajectories.py"
        results_file = eval_dir / "results.json"

        if not visualize_script.exists():
            print(f"⚠️  Скрипт визуализации не найден: {visualize_script}")
            return

        # Запускаем визуализацию
        cmd = [
            "python",
            str(visualize_script),
            "--results-file",
            str(results_file),
            "--controller",
            "td3",
        ]

        # Добавляем булевы флаги правильно
        cmd.append("--save-plot")  # Всегда сохраняем
        if not with_circle_obstacle:
            cmd.append("--no-circle")
        # --show-plot не добавляем (по умолчанию False)

        result = subprocess.run(
            cmd, capture_output=True, text=True, cwd=str(Path(__file__).parent.parent)
        )

        if result.returncode == 0:
            print(f"✅ Визуализация создана автоматически")
        else:
            print(f"⚠️  Ошибка визуализации: {result.stderr}")

    except Exception as e:
        print(f"⚠️  Не удалось запустить визуализацию: {e}")


def find_latest_model() -> str:
    """
    Находит самую последнюю обученную модель TD3.

    Returns:
        Путь к файлу модели
    """
    run_dir = Path(RUN_PATH) / "map_runs"  # добавляем map_runs

    # Ищем папки с датами
    date_dirs = []
    for item in run_dir.iterdir():
        if (
            item.is_dir() and len(item.name) == 10 and item.name.count("-") == 2
        ):  # YYYY-MM-DD
            date_dirs.append(item)

    if not date_dirs:
        raise FileNotFoundError("Не найдено папок с датами в run/map_runs/")

    # Сортируем по дате (самая новая первая)
    date_dirs.sort(reverse=True)

    # Ищем папки td3_arcs_* в самой новой дате
    for date_dir in date_dirs:
        td3_dirs = []
        for item in date_dir.iterdir():
            if item.is_dir() and item.name.startswith("td3_arcs_"):
                td3_dirs.append(item)

        if td3_dirs:
            # Сортируем по номеру (самый новый первый)
            # Имя папки имеет формат: td3_arcs_001_seed1
            # Извлекаем номер из третьей части (индекс 2)
            def extract_number(path):
                try:
                    parts = path.name.split("_")
                    if len(parts) >= 3:
                        return int(parts[2])  # td3_arcs_001_seed1 -> 001
                    return 0
                except (ValueError, IndexError):
                    return 0

            td3_dirs.sort(key=extract_number, reverse=True)

            # Проверяем наличие model.pt (сначала в корне, потом в evaluation)
            for td3_dir in td3_dirs:
                # Сначала проверяем основную модель
                model_path = td3_dir / "model.pt"
                if model_path.exists():
                    print(f"🔍 Найдена основная модель: {model_path}")
                    return str(model_path)

                # Если основной модели нет, ищем в папках evaluation
                eval_dirs = list(td3_dir.glob("eval_*"))
                if eval_dirs:
                    # Берем самую новую папку evaluation
                    eval_dirs.sort(key=lambda x: int(x.name.split("_")[1]))
                    latest_eval_dir = eval_dirs[-1]
                    eval_model_path = latest_eval_dir / "model.pt"
                    if eval_model_path.exists():
                        print(f"🔍 Найдена модель в evaluation: {eval_model_path}")
                        return str(eval_model_path)

                # Если в этой папке нет модели, продолжаем поиск в следующей

    raise FileNotFoundError("Не найдено обученных моделей TD3 в run/map_runs/")


def main(args: EvalArgs) -> None:
    """Главная функция batch evaluation"""
    # Подавлено для tqdm во время тренировки
    # print(f"🧪 TD3 Batch Evaluation")
    # print(f"   Контроллер: TD3")
    # print(f"   Сетка: {args.grid_nx}x{args.grid_ny} точек")
    # print(f"   Таймаут: {args.timeout} сек")

    # Устанавливаем device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(f"   Устройство: {device}")  # Подавлено для tqdm

    # Находим модель
    if not args.model_path:
        args.model_path = find_latest_model()

    # Устанавливаем seed для воспроизводимости
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 1. Загрузка модели
    actor, model_info = load_td3_model_updated(args.model_path, device)
    model_info["original_model_path"] = args.model_path
    model_info["device"] = str(device)
    
    # 1b. Дополнительно загружаем полную модель (с critics) для Q-heatmap
    qf1, qf2 = None, None
    try:
        _, qf1, qf2, _ = load_td3_full_model(args.model_path, device)
    except Exception as e:
        # Если не удалось загрузить critics, продолжаем без Q-heatmap
        pass

    # 2. Генерация тестовых точек
    test_points = generate_test_grid(args.grid_nx, args.grid_ny)

    # 3. Batch evaluation - ВСЕГДА последовательный с GPU
    # Подавлено для tqdm во время тренировки
    # print(f"🚀 Запускаем ОПТИМИЗИРОВАННЫЙ последовательный evaluation")
    # print(f"   💾 Устройство inference: {device}")
    # print(f"   ⚡ GPU ускорение: {'ДА' if device.type == 'cuda' else 'НЕТ'}")

    # Используем быстрый режим если включен
    eval_timeout = args.reduced_timeout if args.fast_mode else args.timeout
    # if args.fast_mode:
    #     print(f"   🏃 Быстрый режим: таймаут {eval_timeout}с вместо {args.timeout}с")  # Подавлено для tqdm

    # Собираем reward weights из args
    reward_weights = {
        "goal_bonus": args.reward_goal_bonus,
        "time_penalty": args.reward_time_penalty,
        "coef_y": args.reward_coef_y,
        "coef_x": args.reward_coef_x,
        "coef_vx": args.reward_coef_vx,
        "coef_vy": args.reward_coef_vy,
        "coef_omega": args.reward_coef_omega,
        "bad_zone_penalty": args.reward_bad_zone_penalty,
    }

    results = run_batch_evaluation(
        actor, test_points, eval_timeout, device, args.with_circle_obstacle, args.circle_radius,
        args.flat_zone_viscosity, args.flat_zone_height, model_path=args.model_path,
        reward_weights=reward_weights
    )

    # --- ВЫВОД ПАРАМЕТРОВ ПРЕПЯТСТВИЙ ---
    obs_params = results.get("metadata", {}).get("obstacle_params", {})
    # Подавлено для tqdm во время тренировки
    # print("\n obstacle_params:")
    # if obs_params:
    #     print(f"   - Эллипс: a={obs_params.get('a')}, b={obs_params.get('b')}")
    #     print(f"   - Круг:   radius={obs_params.get('circle_radius')}")

    # 4. Создание папки evaluation
    if args.save_to_analyze:
        # Сохраняем в analyze/eval_results/
        output_dir = create_output_directory_in_analyze(args.model_path)
        print(f"💾 Результаты сохраняются в: analyze/eval_results/{output_dir.name}")
    else:
        # Сохраняем в папку модели (стандартный режим)
        output_dir = create_output_directory_in_model(args.model_path, is_final=True)
    
    save_results(results, output_dir, args, model_info)

    # 5. Создание папки evals_img для просмотра динамики (только если НЕ save_to_analyze)
    evals_img_dir = None
    if not args.save_to_analyze:
        model_dir = Path(args.model_path).parent
        evals_img_dir = model_dir / "evals_img"
        evals_img_dir.mkdir(parents=True, exist_ok=True)

    # 6. Создание графика (с Q-heatmap если critics загружены)
    create_trajectory_plot(
        results, output_dir, evals_img_dir, 
        eval_number=args.eval_number,
        actor=actor, qf1=qf1, qf2=qf2, device=device
    )
    
    # 7. Копируем последний trajectories.png в корень папки модели (только если НЕ save_to_analyze)
    if not args.save_to_analyze:
        latest_trajectory = output_dir / "trajectories.png"
        if latest_trajectory.exists():
            # model_dir = output_dir.parent.parent (т.к. output_dir = model_dir/evals/eval_XXX)
            model_root = output_dir.parent.parent
            
            # Определяем имя в зависимости от типа модели
            model_name = model_root.name
            if "calf" in model_name.lower():
                dest_name = "latest_trajectories_calf.png"
            elif "td3" in model_name.lower():
                dest_name = "latest_trajectories_td3.png"
            else:
                dest_name = "latest_trajectories.png"
            
            dest_path = model_root / dest_name
            shutil.copy2(latest_trajectory, dest_path)
            print(f"📊 Последний график скопирован: {dest_name}")

    # 8. Автоматическая визуализация - УДАЛЕНО, т.к. create_trajectory_plot уже все делает
    # auto_run_visualization(output_dir, args.with_circle_obstacle)

    # Подавлено для tqdm во время тренировки
    # print(f"\n🎉 Готово! Проверьте папку {output_dir}")
    # print(f"📁 Все картинки для динамики в: {evals_img_dir}")


if __name__ == "__main__":
    args = tyro.cli(EvalArgs)
    main(args)
