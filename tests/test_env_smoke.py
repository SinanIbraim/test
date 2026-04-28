import numpy as np

from MPC.nominal_controller import UnderwaterDroneSimpleMPCController, build_fallback_controller
from envs.underwaterdrone import MAX_X, UnderwaterDroneEnv, VIEW_X_MAX, VIEW_X_MIN


def test_env_smoke():
    env = UnderwaterDroneEnv(render_mode=None)
    obs, info = env.reset(seed=0)
    assert obs.shape[0] == 7
    action = env.action_space.sample()
    next_obs, reward, term, trunc, info = env.step(action)
    assert next_obs.shape[0] == 7
    assert isinstance(reward, float)
    env.close()


def test_env_start_below_bad_zone():
    env = UnderwaterDroneEnv(render_mode=None, start_below_bad_zone=True, start_y_margin_below_bad_zone=0.10)
    for seed in range(3):
        obs, _ = env.reset(seed=seed)
        assert float(obs[1]) < env._bad_zone_lower_y()
    env.close()


def test_env_bad_zone_termination_and_dense_safety_cost():
    env = UnderwaterDroneEnv(render_mode=None, terminate_on_bad_zone=True)
    env.set_start_position(1.0, 2.0)
    obs, info = env.reset(seed=0)
    assert info["is_in_high_cost_area"] is True
    assert info["safety_cost"] >= 1.0
    _, reward, term, trunc, next_info = env.step(np.zeros(2, dtype=np.float32))
    assert term is True
    assert trunc is False
    assert next_info["is_in_high_cost_area"] is True
    assert reward < 0.0
    env.close()


def test_env_horizontal_viewport_extended():
    env = UnderwaterDroneEnv(render_mode=None)
    assert MAX_X == 3.0
    assert VIEW_X_MIN == -3.0
    assert VIEW_X_MAX == 3.0
    assert env.view_x_min == -3.0
    assert env.view_x_max == 3.0
    assert env.start_x_range == (-2.75, 2.75)
    env.close()


def test_mpc_fallback_controller_smoke():
    env = UnderwaterDroneEnv(render_mode=None)
    obs, _ = env.reset(seed=0)
    controller = build_fallback_controller("mpc", seed=0, env=env)
    assert isinstance(controller, UnderwaterDroneSimpleMPCController)
    action = controller.get_action(obs)
    assert action.shape == (2,)
    assert np.all(np.isfinite(action))
    assert float(action[0]) >= float(env.action_space.low[0])
    assert float(action[0]) <= float(env.action_space.high[0])
    assert float(action[1]) >= float(env.action_space.low[1])
    assert float(action[1]) <= float(env.action_space.high[1])
    env.close()
