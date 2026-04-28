#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tyro

from baselines.saferllib_saclag.common import (
    check_bridge_env,
    config_to_dict,
    create_output_dir,
    ensure_repo_paths,
    evaluate_model,
    import_upstream_components,
    make_vec_env,
    maybe_save_vecnormalize,
    require_stable_baselines3,
    save_json,
)
from baselines.saferllib_saclag.config import SaferlLibSACLagTrainConfig


def _policy_kwargs(cfg: SaferlLibSACLagTrainConfig) -> dict:
    return {
        "net_arch": list(cfg.policy_hidden_sizes),
        "n_cost_critics": int(cfg.n_cost_critics),
    }


def main(cfg: SaferlLibSACLagTrainConfig) -> None:
    ensure_repo_paths()
    SAC_LAG, _, _, SACwithCostPolicy = import_upstream_components()
    _, BaseCallback, _ = require_stable_baselines3()

    policy_obj = SACwithCostPolicy if str(cfg.policy) == "MlpPolicy" else cfg.policy

    run_dir = create_output_dir(cfg.output_root, seed=cfg.seed, name=cfg.run_name)
    save_json(config_to_dict(cfg), run_dir / "train_config.json")
    save_json(
        {
            "baseline": "saferllib_saclag",
            "upstream_repo": "https://github.com/nrgrp/saferl-lib",
            "algorithm": "SAC_LAG",
            "upstream_patch_required": False,
            "reward_source": "wrapped env reward (unchanged)",
            "training_cost_source": "info['safety_cost'] -> info['cost'][0]",
            "success_source": "info['is_success'] -> info['success']",
            "hard_violation_source": "info['is_in_high_cost_area']",
        },
        run_dir / "implementation_metadata.json",
    )

    if cfg.check_env_first:
        check_bridge_env(cfg, seed=cfg.seed)

    train_env = make_vec_env(
        cfg,
        seed=cfg.seed,
        monitor_path=run_dir / "train_monitor" / "train",
        training=True,
    )

    class PeriodicEvalCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()

        def _on_step(self) -> bool:
            if cfg.eval_every <= 0 or self.num_timesteps % int(cfg.eval_every) != 0:
                return True

            eval_dir = run_dir / "periodic_eval" / f"step_{self.num_timesteps:09d}"
            results = evaluate_model(
                self.model,
                cfg,
                seeds=cfg.eval_seeds or (cfg.seed,),
                episodes_per_seed=int(cfg.eval_episodes),
                deterministic=bool(cfg.eval_deterministic),
                output_dir=eval_dir,
                mode="periodic_eval",
                vecnormalize_template=self.model.get_env() if hasattr(self.model.get_env(), "obs_rms") else None,
            )
            aggregate = results["aggregate"]
            if cfg.save_model_every_eval:
                checkpoint_path = eval_dir / "model_checkpoint"
                self.model.save(str(checkpoint_path))
                maybe_save_vecnormalize(self.model.get_env(), eval_dir / "vecnormalize.pkl")
            print(
                "[saferllib-saclag] "
                f"step={self.num_timesteps} return={aggregate['episodic_return_mean']:.3f} "
                f"cost={aggregate['mean_episode_cost']:.3f} "
                f"success={aggregate['success_rate']:.3f} hard_violation={aggregate['hard_violation_rate']:.3f}",
                flush=True,
            )
            return True

    model = SAC_LAG(
        policy_obj,
        train_env,
        learning_rate=float(cfg.learning_rate),
        buffer_size=int(cfg.buffer_size),
        learning_starts=int(cfg.learning_starts),
        batch_size=int(cfg.batch_size),
        tau=float(cfg.tau),
        gamma=float(cfg.gamma),
        train_freq=int(cfg.train_freq),
        gradient_steps=int(cfg.gradient_steps),
        ent_coef=cfg.ent_coef,
        target_entropy=cfg.target_entropy,
        cost_constraint=[float(cfg.cost_constraint)],
        tensorboard_log=str(run_dir / "tensorboard") if cfg.tensorboard else None,
        policy_kwargs=_policy_kwargs(cfg),
        verbose=int(cfg.verbose),
        seed=int(cfg.seed),
        device=cfg.device,
    )

    callback = PeriodicEvalCallback()
    model.learn(total_timesteps=int(cfg.total_timesteps), callback=callback, log_interval=1)

    final_model_path = run_dir / "final_model"
    model.save(str(final_model_path))
    maybe_save_vecnormalize(model.get_env(), run_dir / "vecnormalize.pkl")

    final_eval = evaluate_model(
        model,
        cfg,
        seeds=cfg.final_eval_seeds or (cfg.seed,),
        episodes_per_seed=int(cfg.final_eval_episodes),
        deterministic=bool(cfg.eval_deterministic),
        output_dir=run_dir / "final_eval",
        mode="final_eval",
        vecnormalize_template=model.get_env() if hasattr(model.get_env(), "obs_rms") else None,
    )
    save_json(
        {
            "run_dir": str(run_dir),
            "model_path": str(final_model_path.with_suffix(".zip")),
            "vecnormalize_path": str((run_dir / "vecnormalize.pkl")) if (run_dir / "vecnormalize.pkl").exists() else None,
            "final_eval_aggregate": final_eval["aggregate"],
        },
        run_dir / "train_result.json",
    )
    print(f"Training complete. run_dir={run_dir} model_path={final_model_path.with_suffix('.zip')}")


if __name__ == "__main__":
    main(tyro.cli(SaferlLibSACLagTrainConfig))
