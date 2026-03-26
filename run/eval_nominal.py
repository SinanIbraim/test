#!/usr/bin/env python3
import numpy as np
import time
import gymnasium as gym
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
from src import RUN_PATH
from pathlib import Path
from src.envs.underwaterdrone import (
    OFFSET_LAT,
    DRONE_INERTIA,
    TOP_Y,
    DRONE_MASS,
    GRAVITY,
    DRAG_COEFF,
    HOLE_WIDTH,
    MAX_F_LONG,
    MAX_F_LAT,
    TIME_STEP_SIZE,
)

# Импортируем MPC контроллер и функцию стоимости из вашего файла
from my_src.simple_mpc import SimpleMPC
from my_src.my_drone import FastUnderwaterDrone, compute_cost_fast
# Оригинальный импорт закомментирован для ясности
# from src.controller import SimpleMPC


def make_env(
    env_id,
    seed,
    capture_video=True,
    run_name="underwater_drone_demo",
    init_x=None,
    init_y=None,
):
    def thunk():
        if capture_video:
            env = gym.make(
                env_id, render_mode="rgb_array", init_x=init_x, init_y=init_y
            )
            videos_dir = Path(RUN_PATH) / "videos" / run_name
            videos_dir.mkdir(parents=True, exist_ok=True)
            env = gym.wrappers.RecordVideo(env, f"{videos_dir}")
        else:
            env = gym.make(env_id, render_mode="human")
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


class Controller:
    # ... (код класса PD-контроллера остается без изменений)
    def __init__(
        self,
        kp_theta: float = 20.0,
        kd_theta: float = 6.0,
        kvx: float = 4.0,
        kvy: float = 2.0,
        mass: float = 1.0,
        gravity: float = 1,
        offset: float = 0.2,
        max_f_long: float = 3.0,
        max_f_lat: float = 3.0,
        dt: float = 0.02,
    ) -> None:
        self.kp_theta = kp_theta
        self.kd_theta = kd_theta
        self.kvx = kvx
        self.kvy = kvy
        self.mass = mass
        self.gravity = gravity
        self.offset = offset
        self.max_f_long = max_f_long
        self.max_f_lat = max_f_lat
        self.dt = dt

    def reset(self) -> None:
        pass

    def get_action_lyapunov(self, obs):
        x, y, cos_theta, sin_theta, v_x, v_y, omega = obs
        alpha = 0.5
        theta = np.arctan2(sin_theta, cos_theta)

        norm_r = np.sqrt(x**2 + (TOP_Y - y) ** 2)
        norm_v = np.sqrt(v_x**2 + v_y**2)
        n_x = -x / norm_r
        n_y = (TOP_Y - y) / norm_r
        norm_r_dot = (x * v_x - (TOP_Y - y) * v_y) / norm_r
        n_x_dot = (-v_x - n_x * norm_r_dot) / norm_r
        n_y_dot = (-v_y - n_y * norm_r_dot) / norm_r

        v_x_diff = v_x - alpha * n_x
        v_y_diff = v_y - alpha * n_y
        a_long = v_x_diff * cos_theta + v_y_diff * sin_theta
        a_lat = -v_x_diff * sin_theta + v_y_diff * cos_theta + OFFSET_LAT * omega

        neg_b = (
            DRAG_COEFF * norm_v * (v_x_diff * cos_theta + v_y_diff * sin_theta)
            - DRONE_MASS * GRAVITY * v_y_diff
            - alpha * DRONE_MASS * (v_x_diff * n_x_dot - v_y_diff * n_y_dot)
        )

        target_luapunov = 10 * (v_x_diff**2 + v_y_diff**2) + 10 * omega**2

        eps = 1e-6
        F_long = a_long * (neg_b - target_luapunov) / (eps + a_long**2 + a_lat**2)
        F_lat = a_lat * (neg_b - target_luapunov) / (eps + a_long**2 + a_lat**2)

        return np.array([F_long, F_lat], dtype=np.float32)

    # ---------------------------------------------------------------------
    def get_action(self, state):
        self.kp_y = 2.0
        self.kd_y = 1.2
        self.kp_x = 1.5
        self.kd_x = 0.8
        self.target_y = TOP_Y
        self.hole_half = 0.5 * HOLE_WIDTH

        x, y, cos_theta, sin_theta, v_x, v_y, _ = state

        y_err = self.target_y - y
        Fy = GRAVITY * DRONE_MASS + self.kp_y * y_err - self.kd_y * v_y  # PD‑Anteil

        x_ref = 0.0
        x_err = x_ref - x
        Fx = self.kp_x * x_err - self.kd_x * v_x

        F_long = cos_theta * Fx + sin_theta * Fy
        F_lat = -sin_theta * Fx + cos_theta * Fy

        F_long = np.clip(F_long, -MAX_F_LONG, MAX_F_LONG)
        F_lat = np.clip(F_lat, -MAX_F_LAT, MAX_F_LAT)

        return np.array([F_long, F_lat], dtype=np.float32)


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Evaluate MPC controller')
    parser.add_argument('--capture-video', action='store_true', help='Capture video')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--init-x', type=float, default=None, help='Initial X position')
    parser.add_argument('--init-y', type=float, default=None, help='Initial Y position')
    parser.add_argument('--steps', type=int, default=1500, help='Number of steps to run')
    parser.add_argument('--controller', type=str, choices=['mpc', 'pd'], default='mpc', 
                       help='Controller type: mpc or pd')
    parser.add_argument('--horizon', type=int, default=None, help='MPC horizon length (uses class default if not specified)')
    parser.add_argument('--n-samples', type=int, default=None, help='MPC number of samples (uses class default if not specified)')
    args = parser.parse_args()
    
    # Create the environment with video recording
    seed = args.seed
    env_id = "UnderwaterDrone-v0"
    capture_video = bool(args.capture_video)  # не форсим True
    env_fn = make_env(env_id, seed, capture_video, init_x=args.init_x, init_y=args.init_y)
    env = env_fn()
    # Optional -------------------------------------------------------
    try:
        if not capture_video:
            env.set_axes(True, step=1.0)
    except Exception:
        pass

    print("ENV obstacles:", getattr(env, "get_obstacle_params", lambda: {})())

    # Reset the environment
    observation, info = env.reset(seed=seed)
    
    # Print initial position for reference
    if args.init_x is not None or args.init_y is not None:
        print(f"Starting at fixed position: x={args.init_x}, y={args.init_y}")
    else:
        x, y = observation[0], observation[1]
        print(f"Starting at random position: x={x:.5f}, y={y:.5f}")
        print(f"To use this position again, run with: --init-x {x:.5f} --init-y {y:.5f}")

    # Создаем MPC контроллер  
    if args.controller == 'mpc':
        # Создаем FastUnderwaterDrone для передачи в MPC (с теми же начальными координатами)
        x, y = observation[0], observation[1]
        fast_drone = FastUnderwaterDrone(init_x=x, init_y=y)
        
        # синхронизируем препятствия с реальной средой
        env_obs = env.get_obstacle_params() if hasattr(env, "get_obstacle_params") else {}
        if env_obs:
            if env_obs.get("enable_ellipse", True):
                fast_drone.set_ellipse_obstacle(
                    env_obs["center_x"], env_obs["center_y"], env_obs["a"], env_obs["b"], True
                )
            else:
                fast_drone.set_ellipse_obstacle(0.0, 0.0, 1.0, 1.0, False)
            if env_obs.get("enable_circle", True):
                fast_drone.set_circle_obstacle(
                    env_obs["circle_center_x"], env_obs["circle_center_y"], env_obs["circle_radius"], True
                )
            else:
                fast_drone.set_circle_obstacle(0.0, 0.0, 1.0, False)
        
        # Создаем словарь только с заданными параметрами
        mpc_kwargs = {'drone_env': fast_drone}  # Обязательный параметр!
        if args.horizon is not None:
            mpc_kwargs['horizon'] = args.horizon
        if args.n_samples is not None:
            mpc_kwargs['n_samples'] = args.n_samples
            
        # Принудительно устанавливаем параметры как в CALF для честного сравнения
        mpc_kwargs.setdefault('horizon', 5)        # как в CALF
        mpc_kwargs.setdefault('n_samples', 50)     # как в CALF
            
        controller = SimpleMPC(**mpc_kwargs)
        print("\n--- MPC Controller Parameters ---")
        print(f"Type:          SimpleMPC (from my_src)")
        print(f"Horizon:       {controller.horizon}")
        print(f"Samples:       {controller.n_samples}")
        print(f"Cost Weights:  {controller.cost_weights}")
        print(f"Drone Env:     FastUnderwaterDrone with obstacles")
        print("---------------------------------\n")
        
        print("MPC obstacles:", controller.get_obstacle_params())
    else:
        controller = Controller()
        print("Using PD controller")

    # унифицированные поля, чтобы PD не падал
    if not hasattr(controller, "cost_weights"):
        controller.cost_weights = (1.0, 0.1, 0.5, 0.1, 10.0)
    if not hasattr(controller, "get_obstacle_params"):
        controller.get_obstacle_params = lambda: {}
    if not hasattr(controller, "last_info"):
        controller.last_info = {}
    if not hasattr(controller, "target_x"):
        controller.target_x = 0.0
    if not hasattr(controller, "target_y"):
        controller.target_y = TOP_Y
    if not hasattr(controller, "target_theta"):
        controller.target_theta = np.pi/2

    # Run for specified steps or until terminated
    total_reward = 0
    n_in_spot = 0
    planned_cost_history = []
    realized_cost_history = []
    state_history = []
    
    # Получаем веса для расчета реализованной стоимости
    cost_weights = controller.cost_weights

    for step in tqdm(range(args.steps), desc="Simulating"):
        # Рассчитываем и сохраняем реализованную стоимость ТЕКУЩЕГО состояния
        # Observation: [x, y, cos_theta, sin_theta, v_x, v_y, omega]
        x, y, cos_t, sin_t, vx, vy, omega = observation
        theta = np.arctan2(sin_t, cos_t)
        current_state_6param = np.array([x, y, theta, vx, vy, omega])
        current_state_7param = observation  # Используем исходное 7-параметрическое состояние
        state_history.append(current_state_6param)
        
        # Получаем параметры препятствий от дрона в MPC контроллере
        try:
            obstacle_params = controller.get_obstacle_params()
            realized_cost = compute_cost_fast(
                current_state_7param,
                controller.target_x, controller.target_y, controller.target_theta,
                *cost_weights,
                **obstacle_params
            )
            realized_cost_history.append(realized_cost)
        except Exception:
            pass

        # Get action from controller
        action = controller.get_action(observation)
        # Сохраняем стоимость плана
        if 'best_cost' in controller.last_info:
            planned_cost_history.append(controller.last_info['best_cost'])

        # Apply action
        observation, reward, terminated, truncated, info = env.step(action)
        if info["is_in_high_cost_area"]:
            n_in_spot += 1
        total_reward += reward
        if terminated or truncated:
            break
    # Clean up
    env.close()

    # Сохраняем график стоимости
    if args.controller == 'mpc' and planned_cost_history:
        # сохраняем рядом с видео
        output_dir = Path(RUN_PATH) / "videos" / "underwater_drone_demo"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Сохраняем историю состояний
        state_history_path = output_dir / "state_history.npy"
        np.save(state_history_path, np.array(state_history))
        print(f"State history saved to {state_history_path}")

        # Сохраняем историю стоимостей
        planned_cost_path = output_dir / "planned_cost_history.npy"
        np.save(planned_cost_path, np.array(planned_cost_history))
        print(f"Planned cost history saved to {planned_cost_path}")

        realized_cost_path = output_dir / "realized_cost_history.npy"
        np.save(realized_cost_path, np.array(realized_cost_history))
        print(f"Realized cost history saved to {realized_cost_path}")

        plt.figure(figsize=(12, 6))
        plt.plot(planned_cost_history, label='Planned Cost (Best Trajectory)', color='blue', alpha=0.7)
        plt.plot(realized_cost_history, label='Realized Cost (Actual State)', color='red', linestyle='--', alpha=0.8)
        plt.title("MPC Cost Over Time")
        plt.xlabel("Time Step")
        plt.ylabel("Cost")
        plt.yscale('log')
        plt.legend()
        plt.grid(True, which="both", ls="-")
        
        cost_plot_path = output_dir / "cost_plot.png"
        plt.savefig(cost_plot_path)
        print(f"Cost plot saved to {cost_plot_path}")

        # Сохраняем график состояний
        if state_history:
            state_history = np.array(state_history)
            time_axis = np.arange(len(state_history)) * TIME_STEP_SIZE

            fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
            fig.suptitle('State Variables Over Time', fontsize=16)

            # Позиция
            axs[0].plot(time_axis, state_history[:, 0], label='x')
            axs[0].plot(time_axis, state_history[:, 1], label='y')
            axs[0].set_ylabel('Position')
            axs[0].legend()
            axs[0].grid(True)

            # Скорость
            axs[1].plot(time_axis, state_history[:, 3], label='v_x')
            axs[1].plot(time_axis, state_history[:, 4], label='v_y')
            axs[1].set_ylabel('Velocity')
            axs[1].legend()
            axs[1].grid(True)

            # Угол и угловая скорость
            axs[2].plot(time_axis, state_history[:, 2], label='theta (angle)')
            axs[2].plot(time_axis, state_history[:, 5], label='omega (ang. vel.)')
            axs[2].set_ylabel('Angle / Angular Vel.')
            axs[2].set_xlabel('Time (s)')
            axs[2].legend()
            axs[2].grid(True)
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            state_plot_path = output_dir / "state_plot.png"
            plt.savefig(state_plot_path)
            print(f"State plot saved to {state_plot_path}")
        
        print(f"All files saved to {output_dir}")

    # Сообщение о сохранении видео уже выводится самим gym-враппером
    # print(f"Video saved to {RUN_PATH}/videos/underwater_drone_demo")


if __name__ == "__main__":
    main()
