# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/td3/#td3_continuous_actionpy
import os
import random
import time
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from stable_baselines3.common.buffers import ReplayBuffer
from src.utils.mlflow import mlflow_monitoring, MlflowConfig, log_json_artifact
from src import RUN_PATH
from src.models import create_td3_networks, save_td3_model
import stable_baselines3 as sb3
import mlflow
from collections import defaultdict, deque
import sys
from pathlib import Path
import json
import subprocess
import sys

sys.path.append(str(Path(__file__).parent.parent))
from my_src.arc_generator import SpawnAreaGenerator
from tqdm import tqdm
from datetime import datetime


@dataclass
class Args:
    mlflow: MlflowConfig = field(
        default_factory=lambda: MlflowConfig(
            tracking_uri=f"file://{RUN_PATH}/mlruns",
            experiment_name=os.path.basename(__file__)[: -len(".py")],
        )
    )
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    save_model: bool = True
    """whether to save model into the dated folder structure"""
    upload_model: bool = False
    """whether to upload the saved model to huggingface"""
    hf_entity: str = ""
    """the user or org name of the model repository from the Hugging Face Hub"""

    # Algorithm specific arguments
    env_id: str = "UnderwaterDrone-v0"
    """the id of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = int(1e6)
    """the replay memory buffer size"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 256
    """the batch size of sample from the reply memory"""
    policy_noise: float = 0.2
    """the scale of policy noise"""
    exploration_noise: float = 0.1
    """the scale of exploration noise"""
    learning_starts: int = int(25e3)
    """timestep to start learning"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    noise_clip: float = 0.5
    """noise clip parameter of the Target Policy Smoothing Regularization"""
    rolling_average_window: int = 20
    """the rolling average window for the metrics"""
    # extra args for underwater drone
    max_episode_steps: int = 1500
    """maximum number of steps per episode (30 сек при dt=0.02)"""
    # === Arc generation parameters ===
    ro: float = 5.0
    """плотность точек на единицу длины для генерации дуг"""
    arc_repeats: int = 13
    """количество повторов каждой дуги"""
    full_cycle_repeats: int = 1
    """количество полных повторов всего цикла обучения (всех дуг)"""
    with_circle_obstacle: bool = True
    """включить/выключить круглое препятствие"""
    circle_radius: float = 0.1875
    """радиус круглого препятствия"""
    # === Heatmap support (safe + throttled) ===
    # CLI switches
    heatmap_enable: bool = False
    heatmap_frequency: int = 10
    heatmap_res_x: int = 200
    heatmap_res_y: int = 150
    heatmap_video_only: bool = True

    # === Auto evaluation parameters ===
    auto_eval: bool = True
    """автоматически запускать evaluation во время обучения"""
    eval_every: int = 100000
    """запускать evaluation каждые N шагов"""
    eval_at_end: bool = True
    """запускать evaluation в конце обучения"""
    eval_grid_size: int = 8
    """размер сетки для evaluation (8x8 = 64 точки)"""
    eval_timeout: float = 20.0
    """таймаут для каждой точки в evaluation"""
    run_message: str = ""
    """сообщение/описание запуска тренировки"""

    def __post_init__(self):
        self.mlflow.experiment_name = (
            os.path.basename(__file__)[: -len(".py")] + "__" + self.env_id
        )
        timestamp = int(time.time())
        # date folder for nicer videos layout
        from datetime import datetime

        self.date_folder = datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d")
        self.mlflow.run_name = (
            self.mlflow.experiment_name + "__" + str(self.seed) + "__" + str(timestamp)
        )


def make_env(
    env_id,
    seed,
    idx,
    capture_video,
    run_name,
    max_episode_steps,
    with_circle_obstacle,
    circle_radius,
    date_folder=None,
):
    def thunk():
        if capture_video and idx == 0:
            # try heatmap style if supported by the env
            try:
                env = gym.make(
                    env_id,
                    render_mode="rgb_array",
                    render_style="heatmap",
                    seed=seed,
                    max_episode_steps=max_episode_steps,
                    with_circle_obstacle=with_circle_obstacle,
                    circle_radius=circle_radius,
                )
            except TypeError:
                env = gym.make(env_id, render_mode="rgb_array")
            # videos/DATE/RUN_NAME
            video_root = (
                f"{RUN_PATH}/videos/{date_folder}/{run_name}"
                if date_folder
                else f"{RUN_PATH}/videos/{run_name}"
            )
            env = gym.wrappers.RecordVideo(
                env,
                video_root,
                episode_trigger=lambda e: e % 5 == 0,
            )
        else:
            # pass seed & max steps when available
            try:
                env = gym.make(
                    env_id,
                    seed=seed,
                    max_episode_steps=max_episode_steps,
                    with_circle_obstacle=with_circle_obstacle,
                    circle_radius=circle_radius,
                )
            except TypeError:
                env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


# ALGO LOGIC: initialize agent here:
# Классы QNetwork и Actor теперь импортируются из src.models


def run_plot_success(model_dir: Path) -> bool:
    """
    Запускает скрипт построения графика успехов по всем evaluation.
    
    Args:
        model_dir: путь к папке модели (например, run/map_runs/.../td3_arcs_XXX_seedYY)
    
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
    grid_size: int = 8,
    timeout: float = 20.0,
    description: str = "intermediate",
    with_circle_obstacle: bool = True,
    circle_radius: float = 0.1875,
    model_dir: Path = None,
) -> tuple[bool, str]:
    """
    Запускает evaluation для текущей модели.

    Args:
        model_path: путь к модели
        grid_size: размер сетки (NxN)
        timeout: таймаут в секундах
        description: описание evaluation (для логов)
        model_dir: путь к папке модели для построения графика успехов

    Returns:
        tuple[bool, str]: (успех evaluation, путь к папке с результатами)
    """
    try:
        # Путь к скрипту evaluation
        eval_script = Path(__file__).parent / "eval_td3_batch.py"
        if not eval_script.exists():
            tqdm.write(f"⚠️  Скрипт evaluation не найден: {eval_script}")
            return False

        # Команда для запуска evaluation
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
        
        # Захватываем вывод для извлечения пути к результатам
        result = subprocess.run(
            cmd,
            cwd=str(Path(__file__).parent.parent),
            capture_output=True,
            text=True,
        )
        
        # Извлекаем путь к папке с результатами из stdout
        eval_path = ""
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                if "✅ Результаты сохранены в:" in line:
                    eval_path = line.split("✅ Результаты сохранены в: ")[1].strip()
                    break
        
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
        
        return result.returncode == 0, eval_path
    except Exception as e:
        tqdm.write(f"⚠️  Исключение при запуске evaluation: {e}")
        return False, ""


@mlflow_monitoring()
def main(args: Args):
    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    # prepare dated videos path
    dated_videos_path = f"{RUN_PATH}/videos/{args.date_folder}/{args.mlflow.run_name}"
    os.makedirs(f"{RUN_PATH}/videos/{args.date_folder}", exist_ok=True)
    mlflow.set_tag("videos_path", dated_videos_path)

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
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
                args.date_folder,
            )
            for i in range(args.num_envs)
        ]
    )

    # Создаем генератор дуг
    MAX_X = 2.5  # из константы среды
    TOP_Y = 4.0  # из константы среды
    generator = SpawnAreaGenerator(a=2 * MAX_X, b=TOP_Y, ro=args.ro)
    arcs = generator.generate_arcs()

    # Подсчет общего количества эпизодов
    total_points = sum(len(arc) for arc in arcs)
    total_episodes_one_cycle = total_points * args.arc_repeats
    total_episodes = total_episodes_one_cycle * args.full_cycle_repeats
    total_steps = total_episodes * args.max_episode_steps

    print(f"Создано {len(arcs)} дуг с {total_points} уникальными точками")
    print(f"Повторов на дугу: {args.arc_repeats}, полных циклов: {args.full_cycle_repeats}")
    print(f"Общее количество эпизодов: {total_episodes}")
    print(f"Максимальные шаги на эпизод: {args.max_episode_steps}")
    print(f"ИТОГО шагов (steps): ~{total_steps:,}")

    # Создаем все сети TD3 с помощью функции из src.models
    actor, qf1, qf2, target_actor, qf1_target, qf2_target = create_td3_networks(
        envs, device
    )
    q_optimizer = optim.Adam(
        list(qf1.parameters()) + list(qf2.parameters()), lr=args.learning_rate
    )
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.learning_rate)

    # Создаем структуру папок map_runs
    current_date = datetime.now().strftime("%Y-%m-%d")
    map_runs_dir = Path(RUN_PATH) / "map_runs" / current_date

    # Ищем следующий доступный номер td3_arcs_XXX
    td3_counter = 1
    while True:
        model_dir = map_runs_dir / f"td3_arcs_{td3_counter:03d}_seed{args.seed}"
        if not model_dir.exists():
            break
        td3_counter += 1

    # Создаем папку модели
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Создана папка модели: {model_dir}")

    # Сохраняем сообщение о запуске
    if args.run_message:
        run_message_path = model_dir / "RUN_MESSAGE.md"
        with open(run_message_path, "w", encoding="utf-8") as f:
            f.write(f"# Сообщение о запуске тренировки\n\n")
            f.write(f"**Дата и время:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Seed:** {args.seed}\n\n")
            f.write(f"**Эксперимент:** td3_arcs_{td3_counter:03d}\n\n")
            f.write(f"## Описание\n\n")
            f.write(f"{args.run_message}\n")
        print(f"📝 Сообщение сохранено: {run_message_path}")
    else:
        print(f"⚠️  Сообщение о запуске не указано")

    # Сохраняем конфиг тренировки
    config = {
        "experiment_type": "train_td3_arcs",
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
            "with_circle_obstacle": args.with_circle_obstacle,
            "circle_radius": args.circle_radius,
        },
        "arc_generation": {
            "total_arcs": len(arcs),
            "total_episodes": total_episodes,
            "max_x": MAX_X,
            "top_y": TOP_Y,
        },
        "device": str(device),
        "model_dir": str(model_dir),
    }

    config_path = model_dir / "train_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, default=str)

    print(f"💾 Конфиг сохранен: {config_path.name}")

    # Логируем в MLflow
    mlflow.log_params(config["args"])
    mlflow.set_tag("model_dir", str(model_dir))
    mlflow.set_tag("config_path", str(config_path))

    # === Heatmap support (safe + throttled) ===
    # CLI switches
    # add to Args above (defaults off):
    # heatmap_enable: bool = False
    # heatmap_frequency: int = 10
    # heatmap_res_x: int = 200
    # heatmap_res_y: int = 150
    # heatmap_video_only: bool = True

    def q_values(obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Vectorized min(Q1,Q2). Lightweight and no-grad."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            act_t = torch.as_tensor(actions, dtype=torch.float32, device=device)
            q1 = qf1(obs_t, act_t)
            q2 = qf2(obs_t, act_t)
            return torch.min(q1, q2).squeeze(-1).cpu().numpy()

    def q_func(obs_batch: np.ndarray, act_batch: np.ndarray) -> np.ndarray:
        return q_values(obs_batch, act_batch).reshape(-1)

    enable_heatmap = False
    if hasattr(args, "heatmap_enable"):
        enable_heatmap = args.heatmap_enable or (
            args.capture_video and getattr(args, "heatmap_video_only", True)
        )

    if enable_heatmap and hasattr(envs, "envs"):
        for subenv in envs.envs:
            try:
                if hasattr(subenv, "set_q_function"):
                    subenv.set_q_function(q_func)
                if hasattr(subenv, "set_heatmap_update"):
                    subenv.set_heatmap_update(
                        frequency=int(getattr(args, "heatmap_frequency", 10)),
                        resolution_x=int(getattr(args, "heatmap_res_x", 200)),
                        resolution_y=int(getattr(args, "heatmap_res_y", 150)),
                    )
                if (
                    args.capture_video or getattr(args, "heatmap_enable", False)
                ) and hasattr(subenv, "set_render_style"):
                    subenv.set_render_style("heatmap")
            except Exception:
                pass

    rolling_window = defaultdict(lambda: deque(maxlen=args.rolling_average_window))

    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        n_envs=args.num_envs,
        handle_timeout_termination=False,
    )
    start_time = time.time()
    episode_trajectory = []

    global_step = 0
    episode_count = 0
    start_time = time.time()

    print(f"🚀 Начинаем обучение TD3 с дугами!")
    print(f"   📊 Дуг: {len(arcs)}")
    print(f"   📈 Общих эпизодов: {total_episodes:,}")
    print(
        f"   ⏱️  Примерное время: {total_episodes * args.max_episode_steps / 10000:.0f} мин\n"
    )

    # 🌐 Общий прогресс по всем точкам (эпизодам)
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

    # === Уровень 0: ПОЛНЫЕ ЦИКЛЫ ===
    cycle_pbar = tqdm(
        range(args.full_cycle_repeats), desc="🔄 Полные циклы", position=1, leave=True
    )

    for cycle in cycle_pbar:
        cycle_pbar.set_description(
            f"🔄 Полный цикл {cycle + 1}/{args.full_cycle_repeats}"
        )

        # Перегенерируем дуги для каждого цикла (на случай, если генератор станет стохастическим)
        arcs = generator.generate_arcs()

        # === Уровень 1: ДУГИ ===
        arc_pbar = tqdm(
            enumerate(arcs),
            total=len(arcs),
            desc="🎯 Дуги",
            position=2,
            leave=False,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} | Pts: {postfix}",
        )

        for arc_idx, arc_points in arc_pbar:
            r = generator.dr * (arc_idx + 1)  # радиус дуги
            r_max = generator.r_max  # максимальный радиус

            if r <= MAX_X / 2:
                theta_max = np.pi / 2
            else:
                theta_max = np.arcsin(MAX_X / 2 / r)

            # Обновляем описание уровня дуг
            arc_pbar.set_description(
                f"🎯 Дуга {arc_idx+1}/{len(arcs)} | r={r:.3f}/{r_max:.3f} | θ={np.degrees(theta_max):.0f}°"
            )

            # === Уровень 2: ПОВТОРЫ ДУГИ ===
            repeat_pbar = tqdm(
                range(args.arc_repeats),
                desc="📍 Повторы",
                position=3,
                leave=False,
                bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
            )

            for repeat in repeat_pbar:
                repeat_pbar.set_description(f"📍 Повтор {repeat+1}/{args.arc_repeats}")

                # === Уровень 3: ТОЧКИ ДУГИ ===
                points_pbar = tqdm(
                    enumerate(arc_points),
                    total=len(arc_points),
                    desc="🎮 Точки",
                    position=4,
                    leave=False,
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}",
                )

                for point_idx, (x, y) in points_pbar:
                    # Устанавливаем стартовую позицию
                    envs.envs[0].set_start_position(x, y)

                    # Сбрасываем среду
                    obs, _ = envs.reset(seed=args.seed)
                    episode_reward = 0
                    episode_length = 0

                    # Расчет прогресса
                    arc_progress = (
                        (repeat * len(arc_points) + point_idx)
                        / (args.arc_repeats * len(arc_points))
                    ) * 100
                    overall_progress = (episode_count / total_episodes) * 100

                    # Обновляем описание уровня точек
                    points_pbar.set_description(
                        f"🎮 Точка {point_idx+1}/{len(arc_points)} | Дуга: {arc_progress:.1f}%"
                    )
                    # Обновляем точки-прогресс (по всем точкам, а не по дугам)
                    arc_pbar.set_postfix_str(
                        f"{episode_count}/{total_episodes} ({overall_progress:.1f}%)"
                    )

                    # === Уровень 4: ШАГИ ЭПИЗОДА ===
                    episode_pbar = tqdm(
                        range(args.max_episode_steps),
                        desc="⚡ Шаги",
                        position=5,
                        leave=False,
                        bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} | {postfix}",
                    )

                    for step in episode_pbar:
                        global_step += 1
                        episode_length += 1
                        
                        # Обновляем прогресс-бар evaluation
                        eval_pbar.update(1)

                        # === КОД ОБУЧЕНИЯ TD3 ===

                        # ALGO LOGIC: put action logic here
                        if global_step < args.learning_starts:
                            actions = np.array(
                                [
                                    envs.single_action_space.sample()
                                    for _ in range(envs.num_envs)
                                ]
                            )
                        else:
                            with torch.no_grad():
                                actions = actor(torch.Tensor(obs).to(device))
                                actions += torch.normal(
                                    0, actor.action_scale * args.exploration_noise
                                )
                                actions = (
                                    actions.cpu()
                                    .numpy()
                                    .clip(
                                        envs.single_action_space.low,
                                        envs.single_action_space.high,
                                    )
                                )

                        # TRY NOT TO MODIFY: execute the game and log data.
                        next_obs, rewards, terminations, truncations, infos = envs.step(
                            actions
                        )
                        episode_reward += rewards[0]

                        # Record rewards for rolling averages
                        if isinstance(infos, dict):
                            for info in infos.values():
                                if isinstance(info, dict) and "episode" in info.keys():
                                    rolling_window["episodic_return"].append(
                                        info["episode"]["r"]
                                    )
                                    rolling_window["episodic_length"].append(
                                        info["episode"]["l"]
                                    )

                                    # Дополнительные метрики если есть
                                    if "avoidance_score" in info:
                                        rolling_window["avoidance_score"].append(
                                            info["avoidance_score"]
                                        )

                        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
                        real_next_obs = next_obs.copy()
                        for idx, trunc in enumerate(truncations):
                            if trunc and "final_observation" in infos:
                                real_next_obs[idx] = infos["final_observation"][idx]
                        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

                        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
                        obs = next_obs

                        # === ОБУЧЕНИЕ TD3 ===
                        if global_step > args.learning_starts:
                            data = rb.sample(args.batch_size)
                            with torch.no_grad():
                                clipped_noise = (
                                    torch.randn_like(data.actions, device=device)
                                    * args.policy_noise
                                ).clamp(
                                    -args.noise_clip, args.noise_clip
                                ) * target_actor.action_scale

                                next_state_actions = (
                                    target_actor(data.next_observations) + clipped_noise
                                ).clamp(
                                    envs.single_action_space.low[0],
                                    envs.single_action_space.high[0],
                                )
                                qf1_next_target = qf1_target(
                                    data.next_observations, next_state_actions
                                )
                                qf2_next_target = qf2_target(
                                    data.next_observations, next_state_actions
                                )
                                min_qf_next_target = torch.min(
                                    qf1_next_target, qf2_next_target
                                )
                                next_q_value = data.rewards.flatten() + (
                                    1 - data.dones.flatten()
                                ) * args.gamma * (min_qf_next_target).view(-1)

                            qf1_a_values = qf1(data.observations, data.actions).view(-1)
                            qf2_a_values = qf2(data.observations, data.actions).view(-1)
                            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
                            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
                            qf_loss = qf1_loss + qf2_loss

                            # optimize the model
                            q_optimizer.zero_grad()
                            qf_loss.backward()
                            q_optimizer.step()

                            if global_step % args.policy_frequency == 0:
                                actor_loss = -qf1(
                                    data.observations, actor(data.observations)
                                ).mean()
                                actor_optimizer.zero_grad()
                                actor_loss.backward()
                                actor_optimizer.step()

                                # update the target network
                                for param, target_param in zip(
                                    actor.parameters(), target_actor.parameters()
                                ):
                                    target_param.data.copy_(
                                        args.tau * param.data
                                        + (1 - args.tau) * target_param.data
                                    )
                                for param, target_param in zip(
                                    qf1.parameters(), qf1_target.parameters()
                                ):
                                    target_param.data.copy_(
                                        args.tau * param.data
                                        + (1 - args.tau) * target_param.data
                                    )
                                for param, target_param in zip(
                                    qf2.parameters(), qf2_target.parameters()
                                ):
                                    target_param.data.copy_(
                                        args.tau * param.data
                                        + (1 - args.tau) * target_param.data
                                    )

                        # === ОБНОВЛЕНИЕ ПРОГРЕСС-БАРА И ЛОГИРОВАНИЕ ===

                        # Красивая статистика в прогресс-баре
                        avg_reward = (
                            np.mean(list(rolling_window["episodic_return"])[-10:])
                            if rolling_window["episodic_return"]
                            else 0
                        )
                        sps = (
                            int(global_step / (time.time() - start_time))
                            if time.time() - start_time > 0
                            else 0
                        )

                        episode_pbar.set_postfix(
                            {
                                "R": f"{episode_reward:.1f}",
                                "AvgR": f"{avg_reward:.1f}",
                                "SPS": sps,
                            }
                        )

                        # Логирование метрик в MLflow
                        if global_step % 100 == 0:
                            mlflow.log_metric(
                                "progress/arc_progress", arc_progress, global_step
                            )
                            mlflow.log_metric(
                                "progress/overall_progress", overall_progress, global_step
                            )
                            mlflow.log_metric(
                                "progress/current_arc", arc_idx + 1, global_step
                            )
                            mlflow.log_metric("progress/arc_radius", r, global_step)
                            mlflow.log_metric(
                                "progress/arc_theta_max_deg",
                                np.degrees(theta_max),
                                global_step,
                            )

                            if global_step > args.learning_starts:
                                mlflow.log_metric(
                                    "losses/qf1_loss", qf1_loss.item(), global_step
                                )
                                mlflow.log_metric(
                                    "losses/qf2_loss", qf2_loss.item(), global_step
                                )
                                mlflow.log_metric(
                                    "losses/qf_loss", qf_loss.item() / 2.0, global_step
                                )
                                if global_step % args.policy_frequency == 0:
                                    mlflow.log_metric(
                                        "losses/actor_loss", actor_loss.item(), global_step
                                    )

                            mlflow.log_metric("charts/SPS", sps, global_step)

                        # === Auto evaluation logic ===
                        if (
                            args.auto_eval
                            and global_step > 0
                            and global_step % args.eval_every == 0
                            and args.save_model
                        ):

                            # Сохраняем текущую модель для evaluation
                            temp_model_path = model_dir / "model.pt"
                            temp_additional_info = {
                                "intermediate_global_step": global_step,
                                "total_episodes_trained": episode_count,
                                "checkpoint_type": "intermediate",
                                "mlflow_run_id": (
                                    mlflow.active_run().info.run_id
                                    if mlflow.active_run()
                                    else None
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

                            # Запускаем evaluation с сохраненной моделью
                            eval_success, _ = run_evaluation(
                                model_path=str(temp_model_path),
                                grid_size=args.eval_grid_size,
                                timeout=args.eval_timeout,
                                description=f"промежуточный (шаг {global_step})",
                                with_circle_obstacle=args.with_circle_obstacle,
                                circle_radius=args.circle_radius,
                                model_dir=model_dir,
                            )

                            if eval_success:
                                mlflow.log_metric("evaluation/completed", 1, global_step)
                            
                            # Возвращаем нормальное описание
                            eval_pbar.set_description("📊 До eval")

                        # Проверка завершения эпизода
                        if terminations[0] or truncations[0]:
                            episode_pbar.set_description(f"⚡ Завершен на шаге {step+1}")
                            break

                        # Обновляем описание эпизода каждые 50 шагов для плавности
                        if step % 50 == 0:
                            episode_pbar.set_description(
                                f"⚡ Шаг {step+1}/{args.max_episode_steps}"
                            )

                    # Закрываем прогресс-бар эпизода
                    episode_pbar.close()
                    episode_count += 1
                    # Обновляем общий прогресс по всем точкам
                    overall_pbar.update(1)

                    # Логирование эпизода
                    if episode_count % 10 == 0:
                        mlflow.log_metric("episodes/count", episode_count, global_step)
                        mlflow.log_metric("episodes/reward", episode_reward, global_step)
                        mlflow.log_metric("episodes/length", episode_length, global_step)

                # Закрываем прогресс-бар точек
                points_pbar.close()

            # Закрываем прогресс-бар повторов
            repeat_pbar.close()

        # Закрываем прогресс-бар дуг
        arc_pbar.close()

    # Закрываем прогресс-бары
    cycle_pbar.close()
    overall_pbar.close()
    eval_pbar.close()

    # === КРАСИВЫЙ ФИНАЛЬНЫЙ ОТЧЕТ ===
    total_time = time.time() - start_time
    avg_sps = global_step / total_time if total_time > 0 else 0
    avg_episode_reward = (
        np.mean(list(rolling_window["episodic_return"]))
        if rolling_window["episodic_return"]
        else 0
    )

    print(
        f"""
{'='*60}
✅ ОБУЧЕНИЕ TD3 С ДУГАМИ ЗАВЕРШЕНО!
{'='*60}
📊 Статистика:
   🎯 Дуг обработано: {len(arcs)}
   📈 Эпизодов: {episode_count:,} 
   ⚡ Шагов: {global_step:,}
   
⏱️  Время:
   🕐 Общее время: {total_time/3600:.1f}ч {(total_time%3600)/60:.0f}м
   ⚡ Скорость: {avg_sps:.0f} шаг/сек
   📊 Среднее время эпизода: {total_time/episode_count:.1f}с
   
🏆 Результаты:
   🎁 Средняя награда: {avg_episode_reward:.2f}
   📈 Лучшая награда: {max(rolling_window["episodic_return"]) if rolling_window["episodic_return"] else 0:.2f}
   
💾 Данные сохранены в MLflow: {args.mlflow.experiment_name}
🎬 Видео доступны в: run/videos/{args.date_folder}/
 
💾 Модель сохранена: {"ДА" if args.save_model else "НЕТ"}
{'='*60}
"""
    )

    # === СОХРАНЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ ===
    print(f"\n💾 Сохраняем финальную модель...")

    # Путь для сохранения финальной модели
    final_model_path = model_dir / "model.pt"

    # Дополнительная информация
    additional_info = {
        "final_global_step": global_step,
        "total_episodes_trained": episode_count,
        "total_arcs": len(arcs),
        "config": config,
        "checkpoint_type": "final",
        "mlflow_run_id": (
            mlflow.active_run().info.run_id if mlflow.active_run() else None
        ),
    }

    # Сохраняем финальную модель
    save_td3_model(
        actor=actor,
        qf1=qf1,
        qf2=qf2,
        global_step=global_step,
        save_path=str(final_model_path),
        additional_info=additional_info,
    )

    print(f"✅ Финальная модель сохранена: {final_model_path}")

    # Логируем артефакты в MLflow
    try:
        mlflow.log_artifact(str(config_path), "config")
        mlflow.log_artifact(str(final_model_path), "model")
        print(f"📊 Артефакты загружены в MLflow")
    except Exception as e:
        print(f"⚠️  Ошибка загрузки в MLflow: {e}")

    # === Final evaluation ===
    final_eval_path = ""
    if args.eval_at_end:
        final_eval_success, final_eval_path = run_evaluation(
            model_path=str(final_model_path),
            grid_size=args.eval_grid_size,
            timeout=args.eval_timeout,
            description="финальный",
            with_circle_obstacle=args.with_circle_obstacle,
            circle_radius=args.circle_radius,
            model_dir=model_dir,
        )

        # без принтов — чтобы не ломать tqdm

    print(f"\n✅ Все готово! Модель и результаты в: {model_dir}")
    if final_eval_path:
        print(f"📊 Последний евал сохранен в: {final_eval_path}")

    envs.close()


if __name__ == "__main__":
    args = tyro.cli(Args)
    main(args)
