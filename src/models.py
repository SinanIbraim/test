"""
Модуль с архитектурами нейронных сетей для TD3.
Единое место для всех моделей, избегает дублирования кода.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, Tuple
import gymnasium as gym


class QNetwork(nn.Module):
    """Q-функция для TD3 (Critic)"""
    
    def __init__(self, env_or_dims: Union[gym.Env, Tuple[int, int]]):
        super().__init__()
        
        if isinstance(env_or_dims, tuple):
            obs_dim, action_dim = env_or_dims
        else:
            obs_dim = np.array(env_or_dims.single_observation_space.shape).prod()
            action_dim = np.prod(env_or_dims.single_action_space.shape)
        
        # Сеть принимает concatenated [obs, action]
        input_dim = obs_dim + action_dim
        
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для Q-функции.
        
        Args:
            x: состояния [batch, obs_dim]
            a: действия [batch, action_dim]
            
        Returns:
            Q-values [batch, 1]
        """
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class Actor(nn.Module):
    """Actor сеть для TD3 (Policy)"""
    
    def __init__(self, env_or_dims: Union[gym.Env, Tuple[int, int, np.ndarray, np.ndarray]]):
        super().__init__()
        
        if isinstance(env_or_dims, tuple):
            obs_dim, action_dim, action_scale, action_bias = env_or_dims
        else:
            obs_dim = np.array(env_or_dims.single_observation_space.shape).prod()
            action_dim = np.prod(env_or_dims.single_action_space.shape)
            
            # Автоматически вычисляем action_scale и action_bias из среды
            action_scale = (env_or_dims.single_action_space.high - env_or_dims.single_action_space.low) / 2.0
            action_bias = (env_or_dims.single_action_space.high + env_or_dims.single_action_space.low) / 2.0
        
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mu = nn.Linear(256, action_dim)
        
        # Регистрируем buffers для масштабирования действий
        self.register_buffer(
            "action_scale", 
            torch.tensor(action_scale, dtype=torch.float32)
        )
        self.register_buffer(
            "action_bias", 
            torch.tensor(action_bias, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для Actor.
        
        Args:
            x: состояния [batch, obs_dim]
            
        Returns:
            Действия [batch, action_dim] в правильном диапазоне
        """
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc_mu(x))
        return x * self.action_scale + self.action_bias


def create_td3_networks(env: gym.Env, device: torch.device) -> Tuple[Actor, QNetwork, QNetwork, Actor, QNetwork, QNetwork]:
    """
    Создает все сети для TD3: actor, 2 critics и их target копии.
    
    Args:
        env: environment для получения размерностей
        device: устройство для размещения сетей
        
    Returns:
        Tuple из (actor, qf1, qf2, target_actor, qf1_target, qf2_target)
    """
    # Основные сети
    actor = Actor(env).to(device)
    qf1 = QNetwork(env).to(device)
    qf2 = QNetwork(env).to(device)
    
    # Target сети
    target_actor = Actor(env).to(device)
    qf1_target = QNetwork(env).to(device)
    qf2_target = QNetwork(env).to(device)
    
    # Копируем веса в target сети
    target_actor.load_state_dict(actor.state_dict())
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())
    
    return actor, qf1, qf2, target_actor, qf1_target, qf2_target


def create_actor_for_eval(obs_dim: int, action_dim: int, action_scale: np.ndarray, action_bias: np.ndarray, device: torch.device) -> Actor:
    """
    Создает Actor для evaluation (без env).
    
    Args:
        obs_dim: размерность наблюдений
        action_dim: размерность действий
        action_scale: масштаб действий
        action_bias: смещение действий
        device: устройство
        
    Returns:
        Actor сеть
    """
    dims = (obs_dim, action_dim, action_scale, action_bias)
    actor = Actor(dims).to(device)
    return actor


def save_td3_model(
    actor: Actor, 
    qf1: QNetwork, 
    qf2: QNetwork, 
    global_step: int, 
    save_path: str,
    additional_info: dict = None,
    qf1_target: QNetwork = None,
    qf2_target: QNetwork = None,
) -> None:
    """
    Сохраняет TD3 модель.
    
    Args:
        actor: actor сеть
        qf1, qf2: critic сети
        global_step: текущий шаг обучения
        save_path: путь для сохранения
        additional_info: дополнительная информация
        qf1_target, qf2_target: target critic сети (опционально, для CALF)
    """
    checkpoint = {
        "actor": actor.state_dict(),
        "qf1": qf1.state_dict(), 
        "qf2": qf2.state_dict(),
        "global_step": global_step,
        "action_scale": actor.action_scale.cpu().numpy(),
        "action_bias": actor.action_bias.cpu().numpy(),
    }
    
    # Добавляем target critics если переданы
    if qf1_target is not None:
        checkpoint["qf1_target"] = qf1_target.state_dict()
    if qf2_target is not None:
        checkpoint["qf2_target"] = qf2_target.state_dict()
    
    if additional_info:
        checkpoint.update(additional_info)
    
    torch.save(checkpoint, save_path)


def load_td3_model(model_path: str, device: torch.device) -> Tuple[Actor, dict]:
    """
    Загружает TD3 модель.
    
    Args:
        model_path: путь к модели
        device: устройство
        
    Returns:
        Tuple из (actor, checkpoint_info)
    """
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Параметры для создания actor
    action_scale = checkpoint["action_scale"]
    action_bias = checkpoint["action_bias"] 
    
    # Определяем размерности из весов actor
    fc1_weight = checkpoint["actor"]["fc1.weight"]
    fc_mu_weight = checkpoint["actor"]["fc_mu.weight"]
    
    obs_dim = fc1_weight.shape[1]
    action_dim = fc_mu_weight.shape[0]
    
    # Создаем actor
    actor = create_actor_for_eval(obs_dim, action_dim, action_scale, action_bias, device)
    actor.load_state_dict(checkpoint["actor"])
    actor.eval()
    
    # Информация о модели
    info = {
        "global_step": checkpoint.get("global_step", "N/A"),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "action_scale": action_scale,
        "action_bias": action_bias,
    }
    
    return actor, info