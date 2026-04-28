import torch
import numpy as np

from src.checkpointing import inspect_checkpoint, load_checkpoint, save_checkpoint
from src.config import TrainConfig
from src.new_method import build_method_preset
from src.networks import create_safe_networks
from src.replay_buffer import SequenceReplayBuffer


def test_train_config_smoke():
    cfg = TrainConfig(total_timesteps=20, learning_starts=5, batch_size=4, buffer_size=200, log_every=10, checkpoint_every=20, eval_every=1000, tensorboard=False, cuda=False, max_episode_steps=50, horizons=(1,))
    assert cfg.total_timesteps == 20
    assert cfg.method_name == "new_method"
    assert cfg.method_preset == "simplified_default"


def test_train_config_live_eval_defaults():
    cfg = TrainConfig()
    assert cfg.max_episode_steps == 1500
    assert cfg.eval_every == 2000
    assert cfg.eval_episodes == 1
    assert cfg.eval_max_episode_steps == 1500
    assert cfg.eval_policy_mode == "shielded"
    assert cfg.eval_capture_video is False
    assert cfg.eval_capture_frame_skip >= 1
    assert cfg.barrier_margin_floor > 0.0
    assert cfg.fallback_controller == "mpc"
    assert cfg.terminate_on_bad_zone is True
    assert cfg.imitation_enabled is True


def test_shield_heavy_safety_first_uses_calf_terms_in_actor():
    cfg = TrainConfig(
        method_preset="shield_heavy",
        curriculum_stage="safety_first",
        safety_enabled=True,
        barrier_enabled=True,
        barrier_in_actor=True,
        stage2_barrier_in_actor=True,
        lyapunov_enabled=True,
        lyapunov_in_actor=True,
        store_fallback_transitions=True,
    )

    preset = build_method_preset(cfg)
    stage1, stage2, stage3 = preset.stages

    assert stage1.actor_use_safety is True
    assert stage1.actor_use_barrier is True
    assert stage1.actor_use_lyapunov is True
    assert stage1.store_fallback_transitions is True
    assert stage1.safety_weight > 0.0
    assert stage1.barrier_weight > 0.0
    assert stage1.lyapunov_weight > 0.0

    assert stage2.actor_use_safety is True
    assert stage2.actor_use_barrier is True
    assert stage2.actor_use_lyapunov is True

    assert stage3.actor_use_safety is True
    assert stage3.actor_use_barrier is True
    assert stage3.actor_use_lyapunov is True


def test_checkpoint_inspection_roundtrip(tmp_path):
    device = torch.device("cpu")
    nets = create_safe_networks(
        obs_dim=7,
        action_dim=2,
        action_low=np.array([-1.0, -0.5], dtype=np.float32),
        action_high=np.array([1.0, 0.5], dtype=np.float32),
        horizons=(1, 4),
        device=device,
        lyapunov_enabled=False,
        safety_enabled=True,
        barrier_enabled=False,
        recurrent_enabled=True,
    )
    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(ckpt_path, nets, {"actor": None, "reward": None}, {"hidden_sizes": [512, 512, 256], "activation": "silu", "recurrent_enabled": True, "safety_enabled": True, "barrier_enabled": False, "lyapunov_enabled": False, "horizons": [1, 4]})

    spec = inspect_checkpoint(ckpt_path)
    assert spec["obs_dim"] == 7
    assert spec["action_dim"] == 2
    reloaded, meta = load_checkpoint(ckpt_path, device=device)
    assert reloaded.actor.obs_dim == 7
    assert reloaded.actor.action_dim == 2
    assert tuple(meta["horizons"]) == (1, 4)


def test_replay_buffer_cached_targets_roundtrip():
    device = torch.device("cpu")
    buffer = SequenceReplayBuffer(obs_dim=3, action_dim=2, capacity=32, device=device)
    buffer.add(
        obs=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        action=np.array([0.1, -0.2], dtype=np.float32),
        reward=0.5,
        next_obs=np.array([1.5, 2.5, 3.5], dtype=np.float32),
        done=True,
        executed_action=np.array([0.2, -0.1], dtype=np.float32),
        fallback_action=np.array([0.3, -0.05], dtype=np.float32),
        intervention=True,
        obs_goal_sq=9.0,
        next_goal_sq=4.0,
        obs_min_margin=0.25,
        next_min_margin=0.5,
        safety_cost=1.0,
    )

    batch = buffer.sample_sequences(batch_size=1, burn_in_len=0, train_seq_len=1)
    assert batch.stage_costs.shape == (1, 1, 1)
    assert batch.goal_sq.shape == (1, 2, 1)
    assert batch.min_margins.shape == (1, 2, 1)
    assert float(batch.stage_costs[0, 0, 0]) == 1.0
    assert float(batch.goal_sq[0, 0, 0]) == 9.0
    assert float(batch.goal_sq[0, 1, 0]) == 4.0
    assert float(batch.intervention_mask[0, 0, 0]) == 1.0


def test_replay_buffer_can_store_executed_action_distinct_from_actor_action():
    device = torch.device("cpu")
    buffer = SequenceReplayBuffer(obs_dim=2, action_dim=2, capacity=8, device=device)
    actor_action = np.array([0.9, 0.4], dtype=np.float32)
    executed_action = np.array([0.1, -0.2], dtype=np.float32)

    buffer.add(
        obs=np.array([0.0, 0.0], dtype=np.float32),
        action=executed_action,
        reward=0.0,
        next_obs=np.array([0.1, 0.2], dtype=np.float32),
        done=True,
        info={"actor_action": actor_action.tolist()},
        executed_action=executed_action,
        fallback_action=np.array([0.15, -0.25], dtype=np.float32),
        intervention=True,
        obs_goal_sq=1.0,
        next_goal_sq=0.8,
        obs_min_margin=0.2,
        next_min_margin=0.3,
        safety_cost=0.0,
    )

    batch = buffer.sample_sequences(batch_size=1, burn_in_len=0, train_seq_len=1)
    np.testing.assert_allclose(batch.actions[0, 0].cpu().numpy(), executed_action)
    np.testing.assert_allclose(batch.executed_actions[0, 0].cpu().numpy(), executed_action)
    assert float(batch.intervention_mask[0, 0, 0]) == 1.0
