from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass
class DualVariables:
    lambda_u: float = 0.1
    lambda_c: float = 1.0
    lambda_b: float = 1.0


def compute_reward_critic_loss(q1: torch.Tensor, q2: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)


def compute_lyapunov_losses(pred_u: Dict[int, torch.Tensor], target_u: Dict[int, torch.Tensor], v_now: Dict[int, torch.Tensor], v_future: Dict[int, torch.Tensor], goal_sq: torch.Tensor, rho: Dict[int, float], bounded_weight: float, descent_weight: float) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = torch.tensor(0.0, device=goal_sq.device)
    logs: Dict[str, float] = {}
    for h, u in pred_u.items():
        td = F.mse_loss(u, target_u[h])
        bounded = F.mse_loss(u, goal_sq)
        desc = torch.relu(v_future[h] - float(rho[h]) * v_now[h]).pow(2).mean()
        total = total + td + bounded_weight * bounded + descent_weight * desc
        logs[f"u_td_h{h}"] = float(td.detach().cpu())
    return total, logs


def compute_safety_losses(pred_c: Dict[int, torch.Tensor], target_c: Dict[int, torch.Tensor], mse_weight: float = 1.0, constraint_weight: float = 1.0) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = torch.tensor(0.0, device=next(iter(pred_c.values())).device)
    logs: Dict[str, float] = {}
    for h, c in pred_c.items():
        mse = F.mse_loss(c, target_c[h])
        cons = torch.relu(target_c[h] - c).pow(2).mean()
        total = total + mse_weight * mse + constraint_weight * cons
        logs[f"c_mse_h{h}"] = float(mse.detach().cpu())
    return total, logs


def compute_barrier_losses(pred_b: Dict[int, torch.Tensor], target_b: Dict[int, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
    total = torch.tensor(0.0, device=next(iter(pred_b.values())).device)
    logs: Dict[str, float] = {}
    for h, b in pred_b.items():
        loss = F.mse_loss(b, target_b[h])
        total = total + loss
        logs[f"b_mse_h{h}"] = float(loss.detach().cpu())
    return total, logs


def compute_actor_loss(log_prob: torch.Tensor, min_q: torch.Tensor, u_vals: Dict[int, torch.Tensor], c_vals: Dict[int, torch.Tensor], b_vals: Dict[int, torch.Tensor] | None, duals: DualVariables, alpha: float, target_u: float = 0.5, target_c: float = 0.2, barrier_margin_floor: float = 0.0) -> torch.Tensor:
    penalty_u = torch.tensor(0.0, device=min_q.device)
    penalty_c = torch.tensor(0.0, device=min_q.device)
    penalty_b = torch.tensor(0.0, device=min_q.device)
    if u_vals:
        penalty_u = torch.stack([torch.relu(v - target_u).mean() for v in u_vals.values()]).mean()
    if c_vals:
        penalty_c = torch.stack([torch.relu(v - target_c).mean() for v in c_vals.values()]).mean()
    if b_vals:
        penalty_b = torch.stack([torch.relu(barrier_margin_floor - v).mean() for v in b_vals.values()]).mean()
    return (alpha * log_prob - min_q + duals.lambda_u * penalty_u + duals.lambda_c * penalty_c + duals.lambda_b * penalty_b).mean()


def update_dual_variables(duals: DualVariables, mean_u: float, mean_c: float, mean_b_violation: float, target_u: float, target_c: float, dual_lr: float, barrier_enabled: bool, mean_c_violation: float | None = None, lambda_u_max: float = 100.0, lambda_c_max: float = 100.0, lambda_b_max: float = 100.0) -> DualVariables:
    duals.lambda_u = min(lambda_u_max, max(0.0, duals.lambda_u + dual_lr * (mean_u - target_u)))
    delta_c = mean_c_violation if mean_c_violation is not None else (mean_c - target_c)
    duals.lambda_c = min(lambda_c_max, max(0.0, duals.lambda_c + dual_lr * delta_c))
    if barrier_enabled:
        duals.lambda_b = min(lambda_b_max, max(0.0, duals.lambda_b + dual_lr * mean_b_violation))
    return duals