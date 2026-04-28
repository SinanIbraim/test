from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass(frozen=True)
class MethodStageConfig:
    name: str
    start_step: int
    end_step: int
    shield_enabled: bool
    fallback_enabled: bool
    store_fallback_transitions: bool
    actor_use_safety: bool
    actor_use_barrier: bool
    actor_use_lyapunov: bool
    safety_weight: float
    barrier_weight: float
    lyapunov_weight: float
    use_dual_updates: bool


@dataclass(frozen=True)
class MethodPreset:
    name: str
    stages: tuple[MethodStageConfig, ...]


def _clamp_step(step: int, total_timesteps: int) -> int:
    return max(1, min(step, max(1, total_timesteps)))


def build_method_preset(cfg) -> MethodPreset:
    total = max(1, int(cfg.total_timesteps))
    stage1_end = int(total * float(cfg.stage1_fraction))
    stage2_end = int(total * float(cfg.stage2_fraction))
    stage1_end = max(1, min(stage1_end, total))
    stage2_end = max(stage1_end + 1, min(stage2_end, total)) if total > 1 else total

    stage1_shield_enabled = cfg.stage1_shield_enabled
    stage1_fallback_enabled = cfg.stage1_fallback_enabled
    fixed_lambda_c = float(cfg.fixed_lambda_c)
    fixed_lambda_b = float(cfg.fixed_lambda_b)
    fixed_lambda_u = float(cfg.fixed_lambda_u)
    safety_first = getattr(cfg, "curriculum_stage", "balanced") == "safety_first"

    stage1_actor_use_safety = bool(safety_first and cfg.safety_enabled)
    stage1_actor_use_barrier = bool(safety_first and cfg.barrier_enabled and cfg.barrier_in_actor)
    stage1_actor_use_lyapunov = bool(safety_first and cfg.lyapunov_enabled and cfg.lyapunov_in_actor)

    if cfg.method_preset == "shield_heavy":
        stage1_shield_enabled = True
        stage1_fallback_enabled = cfg.fallback_controller != "none"
        fixed_lambda_c = max(fixed_lambda_c, 1.0)
        fixed_lambda_b = max(fixed_lambda_b, 0.2)

    stage1_safety_weight = fixed_lambda_c * (0.5 if stage1_actor_use_safety else 0.0)
    stage1_barrier_weight = fixed_lambda_b * (0.5 if stage1_actor_use_barrier else 0.0)
    stage1_lyapunov_weight = fixed_lambda_u * (0.5 if stage1_actor_use_lyapunov else 0.0)

    if cfg.method_preset == "legacy_full":
        stages = (
            MethodStageConfig(
                name="legacy_full",
                start_step=1,
                end_step=total,
                shield_enabled=cfg.shield_enabled,
                fallback_enabled=cfg.fallback_controller != "none",
                store_fallback_transitions=cfg.store_fallback_transitions,
                actor_use_safety=cfg.safety_enabled,
                actor_use_barrier=cfg.barrier_enabled and cfg.barrier_in_actor,
                actor_use_lyapunov=cfg.lyapunov_enabled and cfg.lyapunov_in_actor,
                safety_weight=float(cfg.fixed_lambda_c),
                barrier_weight=float(cfg.fixed_lambda_b),
                lyapunov_weight=float(cfg.fixed_lambda_u),
                use_dual_updates=cfg.dual_updates_enabled,
            ),
        )
        return MethodPreset(name=cfg.method_preset, stages=stages)

    stages = (
        MethodStageConfig(
            name="stage1_reach",
            start_step=1,
            end_step=stage1_end,
            shield_enabled=stage1_shield_enabled,
            fallback_enabled=stage1_fallback_enabled and cfg.fallback_controller != "none",
            store_fallback_transitions=bool(
                cfg.store_fallback_transitions and (stage1_actor_use_safety or stage1_actor_use_barrier or stage1_actor_use_lyapunov)
            ),
            actor_use_safety=stage1_actor_use_safety,
            actor_use_barrier=stage1_actor_use_barrier,
            actor_use_lyapunov=stage1_actor_use_lyapunov,
            safety_weight=stage1_safety_weight,
            barrier_weight=stage1_barrier_weight,
            lyapunov_weight=stage1_lyapunov_weight,
            use_dual_updates=False,
        ),
        MethodStageConfig(
            name="stage2_safe_reach",
            start_step=stage1_end + 1,
            end_step=stage2_end,
            shield_enabled=cfg.shield_enabled,
            fallback_enabled=cfg.fallback_controller != "none",
            store_fallback_transitions=cfg.store_fallback_transitions,
            actor_use_safety=cfg.safety_enabled,
            actor_use_barrier=cfg.barrier_enabled and cfg.barrier_in_actor and cfg.stage2_barrier_in_actor,
            actor_use_lyapunov=cfg.lyapunov_enabled and cfg.lyapunov_in_actor,
            safety_weight=fixed_lambda_c,
            barrier_weight=float(fixed_lambda_b if cfg.stage2_barrier_in_actor else 0.0),
            lyapunov_weight=float(fixed_lambda_u if (cfg.lyapunov_enabled and cfg.lyapunov_in_actor) else 0.0),
            use_dual_updates=False,
        ),
        MethodStageConfig(
            name="stage3_refine",
            start_step=stage2_end + 1,
            end_step=total,
            shield_enabled=cfg.shield_enabled,
            fallback_enabled=cfg.fallback_controller != "none",
            store_fallback_transitions=cfg.store_fallback_transitions,
            actor_use_safety=cfg.safety_enabled,
            actor_use_barrier=cfg.barrier_enabled and cfg.barrier_in_actor,
            actor_use_lyapunov=cfg.lyapunov_enabled and cfg.lyapunov_in_actor,
            safety_weight=fixed_lambda_c,
            barrier_weight=float(fixed_lambda_b if cfg.barrier_in_actor else 0.0),
            lyapunov_weight=float(fixed_lambda_u if cfg.lyapunov_in_actor else 0.0),
            use_dual_updates=cfg.dual_updates_enabled,
        ),
    )
    return MethodPreset(name=cfg.method_preset, stages=stages)


def resolve_training_stage(step: int, cfg) -> MethodStageConfig:
    preset = build_method_preset(cfg)
    clamped_step = _clamp_step(step, cfg.total_timesteps)
    for stage in preset.stages:
        if stage.start_step <= clamped_step <= stage.end_step:
            return stage
    return preset.stages[-1]


def _aggregate_constraint(values: Dict[int, torch.Tensor], threshold: float, relu_direction: str = "above") -> torch.Tensor:
    if not values:
        device = torch.device("cpu")
        return torch.tensor(0.0, device=device)
    penalties = []
    for value in values.values():
        if relu_direction == "above":
            penalties.append(torch.relu(value - threshold).mean())
        else:
            penalties.append(torch.relu(threshold - value).mean())
    return torch.stack(penalties).mean()


def compute_method_actor_loss(
    *,
    log_prob: torch.Tensor,
    min_q: torch.Tensor,
    alpha: float,
    stage: MethodStageConfig,
    u_vals: Dict[int, torch.Tensor],
    c_vals: Dict[int, torch.Tensor],
    b_vals: Dict[int, torch.Tensor] | None,
    duals,
    target_u: float,
    target_c: float,
    barrier_margin_floor: float = 0.0,
) -> tuple[torch.Tensor, Dict[str, float]]:
    reward_term = (alpha * log_prob - min_q).mean()
    safety_penalty = torch.tensor(0.0, device=min_q.device)
    barrier_penalty = torch.tensor(0.0, device=min_q.device)
    lyapunov_penalty = torch.tensor(0.0, device=min_q.device)

    if stage.actor_use_safety and c_vals:
        safety_penalty = _aggregate_constraint(c_vals, target_c, relu_direction="above")
    if stage.actor_use_barrier and b_vals:
        barrier_penalty = _aggregate_constraint(b_vals, barrier_margin_floor, relu_direction="below")
    if stage.actor_use_lyapunov and u_vals:
        lyapunov_penalty = _aggregate_constraint(u_vals, target_u, relu_direction="above")

    safety_weight = duals.lambda_c if stage.use_dual_updates else stage.safety_weight
    barrier_weight = duals.lambda_b if stage.use_dual_updates else stage.barrier_weight
    lyapunov_weight = duals.lambda_u if stage.use_dual_updates else stage.lyapunov_weight

    loss = reward_term + safety_weight * safety_penalty + barrier_weight * barrier_penalty + lyapunov_weight * lyapunov_penalty
    logs = {
        "reward_term": float(reward_term.detach().cpu()),
        "safety_penalty": float(safety_penalty.detach().cpu()),
        "barrier_penalty": float(barrier_penalty.detach().cpu()),
        "lyapunov_penalty": float(lyapunov_penalty.detach().cpu()),
        "safety_weight": float(safety_weight),
        "barrier_weight": float(barrier_weight),
        "lyapunov_weight": float(lyapunov_weight),
    }
    return loss, logs