import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Optional

def visualize_state_history(
    states: List[np.ndarray], 
    time: Optional[np.ndarray] = None,
    title: str = "Drone State History",
    figsize: Tuple[int, int] = (10, 8),
    show_trajectory: bool = True,
    show_high_cost_area: bool = True,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    drone_env: Optional = None
) -> None:
    """
    Визуализирует историю состояний дрона на плоскости XY.
    Автоматически определяет формат состояний (6 или 7 параметров).
    
    Args:
        drone_env: Дрон для получения параметров препятствий (опционально)
    """
    if len(states) == 0:
        print("Нет данных для визуализации")
        return
    
    states_array = np.array(states)
    
    # Автоматически определяем формат состояний
    state_size = states_array.shape[1] if states_array.ndim > 1 else len(states[0])
    
    if state_size == 7:
        # 7-параметрический формат: [x, y, cos_theta, sin_theta, v_x, v_y, omega]
        x = states_array[:, 0]
        y = states_array[:, 1]
        print(f"Обработка {state_size}-параметрических состояний (cos/sin формат)")
    elif state_size == 6:
        # 6-параметрический формат: [x, y, theta, v_x, v_y, omega]
        x = states_array[:, 0]
        y = states_array[:, 1]
        print(f"Обработка {state_size}-параметрических состояний (угол формат)")
    else:
        raise ValueError(f"Неподдерживаемый размер состояния: {state_size}. Ожидается 6 или 7 параметров.") 
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Рисуем области высокого коста
    if show_high_cost_area:
        # Получаем параметры препятствий от дрона или используем значения по умолчанию
        if drone_env is not None and hasattr(drone_env, 'get_obstacle_params'):
            obstacle_params = drone_env.get_obstacle_params()
        else:
            # Параметры по умолчанию
            obstacle_params = {
                'center_x': -3.0, 'center_y': 2.0, 'a': 4.0, 'b': 1.0,
                'circle_center_x': 1.0, 'circle_center_y': 2.0, 'circle_radius': 0.1875,
                'enable_ellipse': True, 'enable_circle': True
            }

        x_grid = np.linspace(-2.5, 2.5, 400)
        y_grid = np.linspace(0, 4.5, 400)
        xx, yy = np.meshgrid(x_grid, y_grid)

        # Инициализируем маску препятствий
        obstacle_mask = np.zeros_like(xx, dtype=bool)
        
        # Эллиптическое препятствие (если включено)
        if obstacle_params.get('enable_ellipse', True):
            center_x = obstacle_params.get('center_x', 0.0)
            center_y = obstacle_params.get('center_y', 2.0)
            a = obstacle_params.get('a', 4.0)
            b = obstacle_params.get('b', 1.0)
            
            dx = xx - center_x
            dy = yy - center_y
            ellipse_val = ((dx / a) ** 2) + ((dy / b) ** 2)
            ellipse_mask = ellipse_val <= 1.0
            obstacle_mask = obstacle_mask | ellipse_mask
            
            # Рисуем контур эллипса
            ax.contour(xx, yy, ellipse_val, levels=[1], colors=['red'], linewidths=2, linestyles='-')
        
        # Круглое препятствие (если включено)
        if obstacle_params.get('enable_circle', True):
            circle_center_x = obstacle_params.get('circle_center_x', 1.0)
            circle_center_y = obstacle_params.get('circle_center_y', 2.0)
            circle_radius = obstacle_params.get('circle_radius', 0.1875)
            
            dx_circle = xx - circle_center_x
            dy_circle = yy - circle_center_y
            circle_val = (dx_circle**2 + dy_circle**2) / (circle_radius**2)
            circle_mask = circle_val <= 1.0
            obstacle_mask = obstacle_mask | circle_mask
            
            # Рисуем контур круга
            ax.contour(xx, yy, circle_val, levels=[1], colors=['red'], linewidths=2, linestyles='--')
        
        # Заливаем объединенную область препятствий
        if np.any(obstacle_mask):
            ax.contourf(xx, yy, obstacle_mask.astype(int), levels=[0.5, 1.5], colors=['red'], alpha=0.2)
    
    if show_trajectory and len(states) > 1:
        ax.plot(x, y, 'b-', alpha=0.6, linewidth=1, label='Траектория')
    
    if time is not None and len(time) == len(states):
        color_values = time
        cbar_label = 'Время (с)'
    else:
        color_values = np.arange(len(states))
        cbar_label = 'Время (шаги)'
    
    scatter = ax.scatter(x, y, c=color_values, cmap='plasma', s=30, zorder=3)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(cbar_label)
    
    if len(states) > 0:
        ax.scatter(x[0], y[0], c='green', s=100, marker='o', 
                  label='Старт', zorder=4, edgecolors='black')
        if len(states) > 1:
            ax.scatter(x[-1], y[-1], c='red', s=100, marker='s', 
                      label='Финиш', zorder=4, edgecolors='black')

    goal_x = 0.0
    goal_y = 4.0
    ax.scatter(goal_x, goal_y, c='blue', s=100, marker='*', 
                  label='Цель', zorder=4, edgecolors='black')
    
    ax.set_xlabel('X координата')
    ax.set_ylabel('Y координата') 
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect('equal')
    
    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)
    
    plt.tight_layout()
    plt.show()

def visualize_state_history_with_velocity(
    states: List[np.ndarray],
    title: str = "Drone State History with Velocity",
    figsize: Tuple[int, int] = (12, 8),
    arrow_scale: float = 0.1,
    velocity_scale: float = 0.05,
    drone_env: Optional = None
) -> None:
    if len(states) == 0:
        print("Нет данных для визуализации")
        return
    
    states_array = np.array(states)
    
    # Автоматически определяем формат состояний
    state_size = states_array.shape[1] if states_array.ndim > 1 else len(states[0])
    
    if state_size == 7:
        # 7-параметрический формат: [x, y, cos_theta, sin_theta, v_x, v_y, omega]
        x, y, cos_theta, sin_theta, v_x, v_y, _ = states_array.T
        # Восстанавливаем угол из cos/sin
        theta = np.arctan2(sin_theta, cos_theta)
    elif state_size == 6:
        # 6-параметрический формат: [x, y, theta, v_x, v_y, omega]
        x, y, theta, v_x, v_y, _ = states_array.T
    else:
        raise ValueError(f"Неподдерживаемый размер состояния: {state_size}. Ожидается 6 или 7 параметров.")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if len(states) > 1:
        ax.plot(x, y, 'b-', alpha=0.6, linewidth=2, label='Траектория')
    
    for i, (xi, yi, thetai, vxi, vyi) in enumerate(zip(x, y, theta, v_x, v_y)):
        color_intensity = i / (len(states) - 1) if len(states) > 1 else 0
        color = plt.cm.plasma(color_intensity)
        
        ax.scatter(xi, yi, c=[color], s=30, zorder=3)
        
        dx_dir = arrow_scale * np.cos(thetai)
        dy_dir = arrow_scale * np.sin(thetai)
        ax.arrow(xi, yi, dx_dir, dy_dir,
                head_width=arrow_scale*0.2, head_length=arrow_scale*0.15,
                fc='red', ec='red', alpha=0.7, zorder=2)
        
        dx_vel = velocity_scale * vxi
        dy_vel = velocity_scale * vyi
        ax.arrow(xi, yi, dx_vel, dy_vel,
                head_width=arrow_scale*0.15, head_length=arrow_scale*0.1,
                fc='green', ec='green', alpha=0.7, zorder=2)
    
    if len(states) > 0:
        ax.scatter(x[0], y[0], c='blue', s=100, marker='o',
                  label='Старт', zorder=4, edgecolors='black')
        if len(states) > 1:
            ax.scatter(x[-1], y[-1], c='orange', s=100, marker='s',
                      label='Финиш', zorder=4, edgecolors='black')
    
    ax.set_xlabel('X координата')
    ax.set_ylabel('Y координата')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(['Траектория', 'Старт', 'Финиш', 'Направление (красный)', 'Скорость (зеленый)'])
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.show()

def save_state_visualization(
    states: List[np.ndarray],
    filename: str,
    title: str = "Drone State History",
    drone_env: Optional = None,
    **kwargs
) -> None:
    plt.ioff()
    visualize_state_history(states, title=title, drone_env=drone_env, **kwargs)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    plt.ion()
    print(f"Визуализация сохранена в {filename}")
