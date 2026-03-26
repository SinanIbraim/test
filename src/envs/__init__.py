from .underwaterdrone import UnderwaterDroneEnv
from .underwaterdrone_visc import UnderwaterDroneViscEnv

# Регистрируем среду с вязкостью
import gymnasium as gym

gym.register(
    id="UnderwaterDroneVisc-v0",
    entry_point="src.envs:UnderwaterDroneViscEnv",
    max_episode_steps=1500,
)
