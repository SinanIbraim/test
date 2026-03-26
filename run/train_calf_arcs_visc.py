import os
import random
import time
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
from my_src.arc_generator import SpawnAreaGenerator
from tqdm import tqdm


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

    # Environment / algo
    env_id: str = "UnderwaterDroneVisc-v0"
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
    full_cycle_repeats: int = 1
    with_circle_obstacle: bool = True
    circle_radius: float = 0.1875
    """радиус круглого препятствия"""

    # Bad zone viscosity
    bad_zone_viscosity: float = 0.0
    """дополнительный коэффициент вязкости в плохой зоне (препятствия)
    0.0 = нет дополнительной вязкости, > 0.0 = повышенное сопротивление"""
    bad_zone_height: float = 0.5
    """высота (оставлен для обратной совместимости, не используется)"""

    # Параметры препятствий для определения плохой зоны
    obstacle_ellipse_center_x: float = -3.0
    obstacle_ellipse_center_y: float = 2.0
    obstacle_ellipse_a: float = 4.0
    obstacle_ellipse_b: float = 1.0
    obstacle_ellipse_enable: bool = True
    obstacle_circle_center_x: float = 1.0
    obstacle_circle_center_y: float = 2.0

    # Auto evaluation
    auto_eval: bool = True
    eval_every: int = 100000
    eval_at_end: bool = True
    eval_grid_size: int = 8
    eval_timeout: float = 20.0
    run_message: str = ""
    """сообщение/описание запуска тренировки"""

    # Reward weights
    reward_goal_bonus: float = 2000.0
    reward_time_penalty: float = 0.2
    reward_coef_y: float = 0.05
    reward_coef_x: float = 0.05
    reward_coef_vx: float = 0.01
    reward_coef_vy: float = 0.01
    reward_coef_omega: float = 0.002
    reward_bad_zone_penalty: float = 15.0

    def __post_init__(self):
        self.mlflow.experiment_name = (
            os.path.basename(__file__)[: -len(".py")] + "__" + self.env_id
        )
        ts = int(time.time())
        self.date_folder = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        self.mlflow.run_name = (
            self.mlflow.experiment_name + "__" + str(self.seed) + "__" + str(ts)
        )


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
    # ========== ИЗМЕНИ ФУНКЦИЮ ЗДЕСЬ ==========
    
    # Ступенчатая функция: 3 ступеньки + последняя четверть с нулевым fallback
    # Ступеньки: [~90%, ~60%, ~30%, 0%]
    if t >= 0.75:
        return 1.0  # последняя четверть (75-100%) - нулевой fallback
    
    # Первые 75%: 3 ступеньки
    n = 3
    step = int((t / 0.75) * n)
    return step / n
    
    # ===========================================


def make_env(
    env_id: str,
    seed: int,
    idx: int,
    capture_video: bool,
    run_name: str,
    max_episode_steps: int,
    with_circle_obstacle: bool,
    circle_radius: float,
    bad_zone_viscosity: float,
    bad_zone_height: float,
    date_folder: str | None = None,
    obstacle_ellipse_center_x: float = -3.0,
    obstacle_ellipse_center_y: float = 2.0,
    obstacle_ellipse_a: float = 4.0,
    obstacle_ellipse_b: float = 1.0,
    obstacle_ellipse_enable: bool = True,
    obstacle_circle_center_x: float = 1.0,
    obstacle_circle_center_y: float = 2.0,
    reward_goal_bonus: float = 2000.0,
    reward_time_penalty: float = 0.2,
    reward_coef_y: float = 0.05,
    reward_coef_x: float = 0.05,
    reward_coef_vx: float = 0.01,
    reward_coef_vy: float = 0.01,
    reward_coef_omega: float = 0.002,
    reward_bad_zone_penalty: float = 15.0,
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
                    bad_zone_viscosity=bad_zone_viscosity,
                    bad_zone_height=bad_zone_height,
                    reward_goal_bonus=reward_goal_bonus,
                    reward_time_penalty=reward_time_penalty,
                    reward_coef_y=reward_coef_y,
                    reward_coef_x=reward_coef_x,
                    reward_coef_vx=reward_coef_vx,
                    reward_coef_vy=reward_coef_vy,
                    reward_coef_omega=reward_coef_omega,
                    reward_bad_zone_penalty=reward_bad_zone_penalty,
                    obstacle_ellipse_center_x=obstacle_ellipse_center_x,
                    obstacle_ellipse_center_y=obstacle_ellipse_center_y,
                    obstacle_ellipse_a=obstacle_ellipse_a,
                    obstacle_ellipse_b=obstacle_ellipse_b,
                    obstacle_ellipse_enable=obstacle_ellipse_enable,
                    obstacle_circle_center_x=obstacle_circle_center_x,
                    obstacle_circle_center_y=obstacle_circle_center_y,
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
                    bad_zone_viscosity=bad_zone_viscosity,
                    bad_zone_height=bad_zone_height,
                    reward_goal_bonus=reward_goal_bonus,
                    reward_time_penalty=reward_time_penalty,
                    reward_coef_y=reward_coef_y,
                    reward_coef_x=reward_coef_x,
                    reward_coef_vx=reward_coef_vx,
                    reward_coef_vy=reward_coef_vy,
                    reward_coef_omega=reward_coef_omega,
                    reward_bad_zone_penalty=reward_bad_zone_penalty,
                    obstacle_ellipse_center_x=obstacle_ellipse_center_x,
                    obstacle_ellipse_center_y=obstacle_ellipse_center_y,
                    obstacle_ellipse_a=obstacle_ellipse_a,
                    obstacle_ellipse_b=obstacle_ellipse_b,
                    obstacle_ellipse_enable=obstacle_ellipse_enable,
                    obstacle_circle_center_x=obstacle_circle_center_x,
                    obstacle_circle_center_y=obstacle_circle_center_y,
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
    bad_zone_viscosity: float,
    bad_zone_height: float,
    model_dir: Path = None,
) -> bool:
    try:
        eval_script = Path(__file__).parent / "eval_td3_batch.py"
        if not eval_script.exists():
            tqdm.write(f"⚠️  Скрипт evaluation не найден: {eval_script}")
            return False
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
        
        # Добавляем параметры (eval скрипт ожидает flat-zone-* названия)
        cmd.extend(["--circle-radius", str(circle_radius)])
        cmd.extend(["--flat-zone-viscosity", str(bad_zone_viscosity)])
        cmd.extend(["--flat-zone-height", str(bad_zone_height)])
        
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


@mlflow_monitoring()
def main(args: Args):
    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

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
                args.bad_zone_viscosity,
                args.bad_zone_height,
                args.date_folder,
                args.obstacle_ellipse_center_x,
                args.obstacle_ellipse_center_y,
                args.obstacle_ellipse_a,
                args.obstacle_ellipse_b,
                args.obstacle_ellipse_enable,
                args.obstacle_circle_center_x,
                args.obstacle_circle_center_y,
                args.reward_goal_bonus,
                args.reward_time_penalty,
                args.reward_coef_y,
                args.reward_coef_x,
                args.reward_coef_vx,
                args.reward_coef_vy,
                args.reward_coef_omega,
                args.reward_bad_zone_penalty,
            )
            for i in range(args.num_envs)
        ]
    )

    # Arcs
    MAX_X = 2.5
    TOP_Y = 4.0
    generator = SpawnAreaGenerator(a=2 * MAX_X, b=TOP_Y, ro=args.ro)
    arcs = generator.generate_arcs()

    total_points = sum(len(arc) for arc in arcs)
    total_episodes_one_cycle = total_points * args.arc_repeats
    total_episodes = total_episodes_one_cycle * args.full_cycle_repeats
    total_steps = total_episodes * args.max_episode_steps
    print(f"Создано {len(arcs)} дуг с {total_points} уникальными точками")
    print(f"Повторов на дугу: {args.arc_repeats}, полных циклов: {args.full_cycle_repeats}")
    print(f"Общее количество эпизодов: {total_episodes}")
    print(f"Максимальные шаги на эпизод: {args.max_episode_steps}")
    print(f"ИТОГО шагов (steps): ~{total_steps:,}")
    print(f"🌊 Вязкость плохой зоны: {args.bad_zone_viscosity} (высота: {args.bad_zone_height})")

    # Networks (TD3 backbones)
    actor, qf1, qf2, target_actor, qf1_target, qf2_target = create_td3_networks(envs, device)
    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.learning_rate)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.learning_rate)

    # Runs structure
    current_date = datetime.now().strftime("%Y-%m-%d")
    map_runs_dir = Path(RUN_PATH) / "map_runs" / current_date
    calf_counter = 1
    while True:
        model_dir = map_runs_dir / f"calf_arcs_visc_{calf_counter:03d}_seed{args.seed}"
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
            f.write(f"**Эксперимент:** calf_arcs_visc_{calf_counter:03d}\n\n")
            f.write(f"**Вязкость плохой зоны:** {args.bad_zone_viscosity} (высота: {args.bad_zone_height})\n\n")
            f.write(f"## Описание\n\n")
            f.write(f"{args.run_message}\n")
        print(f"📝 Сообщение сохранено: {run_message_path}")
    else:
        print(f"⚠️  Сообщение о запуске не указано")

    # Сохраняем конфиг тренировки
    config = {
        "experiment_type": "train_calf_arcs_visc",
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
            "full_cycle_repeats": args.full_cycle_repeats,
            "with_circle_obstacle": args.with_circle_obstacle,
            "circle_radius": args.circle_radius,
            "bad_zone_viscosity": args.bad_zone_viscosity,
            "bad_zone_height": args.bad_zone_height,
            # CALF
            "calfq_threshold": args.calfq_critic_improvement_threshold,
            "calfq_p_relax_init": args.calfq_p_relax_init,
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
            "with_circle_obstacle": args.with_circle_obstacle,
            "circle_radius": args.circle_radius,
            "bad_zone_viscosity": args.bad_zone_viscosity,
            "bad_zone_height": args.bad_zone_height,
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
        controller = UnderwaterDroneNominalController(seed=args.seed)
    else:
        raise ValueError(f"Environment {args.env_id} not supported")

    # Training state
    global_step = 0
    episode_count = 0
    best_q_values = np.full(shape=(envs.num_envs, 1), fill_value=-np.inf)
    relax_probs = np.full(shape=(envs.num_envs, 1), fill_value=args.calfq_p_relax_init)
    
    # Трекинг fallback (использование безопасных действий)
    fallback_window = deque(maxlen=100)  # Окно для скользящего среднего
    
    # Трекинг episode rewards для визуализации
    episode_rewards_history = []  # список словарей: {global_step, episode_return, episode_length}
    episode_rewards_window = deque(maxlen=100)  # окно для скользящего среднего

    print("🚀 Начинаем обучение CALF с дугами и вязкостью!")

    # Прогресс-бары
    overall_pbar = tqdm(
        total=total_episodes,
        desc="🌐 Всего точек",
        position=0,
        leave=True,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
    )
    
    # Прогресс-бар для evaluation (позиция 6, после episode_pbar)
    eval_pbar = tqdm(
        total=args.eval_every,
        desc="📊 До eval",
        position=6,
        leave=False,
        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
    )
    
    # === Трекинг evaluation и прогноз времени ===
    eval_history = []  # список словарей: {progress_pct, eval_time, timestamp}
    training_start_time = time.time()

    # Cycles → arcs → repeats → points
    cycle_pbar = tqdm(range(args.full_cycle_repeats), desc="🔄 Полные циклы", position=1, leave=True)
    for cycle in cycle_pbar:
        cycle_pbar.set_description(f"🔄 Полный цикл {cycle + 1}/{args.full_cycle_repeats}")
        arcs = generator.generate_arcs()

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
                points_pbar = tqdm(
                    enumerate(arc_points),
                    total=len(arc_points),
                    desc="🎮 Точки",
                    position=4,
                    leave=False,
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
                )
                for point_idx, (x, y) in points_pbar:
                    # Set start position and reset
                    envs.envs[0].set_start_position(float(x), float(y))
                    obs, _ = envs.reset(seed=args.seed)

                    # Episode loop
                    episode_pbar = tqdm(
                        range(args.max_episode_steps),
                        desc="⚡ Шаги",
                        position=5,
                        leave=False,
                        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
                    )
                    for step in episode_pbar:
                        global_step += 1
                        
                        # Обновляем прогресс-бар evaluation
                        eval_pbar.update(1)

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
                        
                        # Трекинг частоты fallback
                        fallback_rate = float(np.mean(safe_actions_mask))
                        fallback_window.append(fallback_rate)

                        # Step
                        next_obs, rewards, terminations, truncations, infos = envs.step(
                            np.array(current_actions, dtype=float)
                        )

                        # Update best q
                        best_q_values = np.where(is_improved, current_q, best_q_values)

                        real_next_obs = next_obs.copy()
                        for idx, (trunc, term) in enumerate(zip(truncations, terminations)):
                            if trunc:
                                real_next_obs[idx] = infos["final_observation"][idx]
                            if trunc or term:
                                best_q_values[idx, 0] = -np.inf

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
                        if (
                            args.auto_eval
                            and global_step > 0
                            and global_step % args.eval_every == 0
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
                                global_step=global_step,
                                save_path=str(temp_model_path),
                                additional_info=temp_additional_info,
                            )
                            
                            # Сбрасываем и перезапускаем прогресс-бар evaluation
                            eval_pbar.reset()
                            eval_pbar.set_description(f"📊 Eval #{global_step // args.eval_every}")
                            
                            # === Трекинг времени evaluation ===
                            eval_start_time = time.time()
                            current_progress_pct = (episode_count / total_episodes) * 100
                            
                            ok = run_evaluation(
                                model_path=str(temp_model_path),
                                grid_size=args.eval_grid_size,
                                timeout=args.eval_timeout,
                                description=f"промежуточный (шаг {global_step})",
                                with_circle_obstacle=args.with_circle_obstacle,
                                circle_radius=args.circle_radius,
                                bad_zone_viscosity=args.bad_zone_viscosity,
                                bad_zone_height=args.bad_zone_height,
                                model_dir=model_dir,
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
                                
                                # Логируем целевой relax_prob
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
                                    remaining_steps = args.total_timesteps - global_step
                                    remaining_evals = remaining_steps // args.eval_every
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
                            
                            # Возвращаем нормальное описание
                            eval_pbar.set_description("📊 До eval")

                        if terminations[0] or truncations[0]:
                            episode_pbar.set_description(f"⚡ Завершен на шаге {step + 1}")
                            
                            # Логируем episode reward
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
    
    # Save final model
    final_model_path = model_dir / "model.pt"
    save_td3_model(
        actor=actor,
        qf1=qf1,
        qf2=qf2,
        global_step=global_step,
        save_path=str(final_model_path),
        additional_info={
            "final_global_step": global_step,
            "total_episodes_trained": episode_count,
            "total_arcs": len(arcs),
            "device": str(device),
            "eval_history": eval_history,
            "bad_zone_viscosity": args.bad_zone_viscosity,
            "bad_zone_height": args.bad_zone_height,
        },
    )
    print(f"✅ Финальная модель сохранена: {final_model_path}")

    # Final evaluation (optional)
    if args.eval_at_end:
        try:
            tqdm.write("\n🎯 Запускаем финальный evaluation...")
            final_eval_start = time.time()
            
            ok = run_evaluation(
                model_path=str(final_model_path),
                grid_size=args.eval_grid_size,
                timeout=args.eval_timeout,
                description="финальный",
                with_circle_obstacle=args.with_circle_obstacle,
                circle_radius=args.circle_radius,
                bad_zone_viscosity=args.bad_zone_viscosity,
                bad_zone_height=args.bad_zone_height,
                model_dir=model_dir,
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

