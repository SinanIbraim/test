from __future__ import annotations

from collections import Counter

import numpy as np


def safe_mean(values):
    return float(np.mean(values)) if values else float("nan")


def summarize_rollout(
    reward_window,
    ep_len_window,
    intervention_window,
    accept_window,
    safe_target_window,
    fallback_ep_window,
    rejection_reason_window: Counter,
    success_window=None,
    violation_window=None,
    min_margin_window=None,
):
    total_rejections = float(sum(rejection_reason_window.values()))
    out = {
        "reward_mean": safe_mean(reward_window),
        "reward_std": float(np.std(reward_window)) if reward_window else float("nan"),
        "ep_len_mean": safe_mean(ep_len_window),
        "intervention_rate": safe_mean(intervention_window),
        "actor_accepted_rate": safe_mean(accept_window),
        # Backward-compatible alias used by older scripts.
        "accept_rate": safe_mean(accept_window),
        "safe_target_reached_rate": safe_mean(safe_target_window),
        "fallback_rate_ep": safe_mean(fallback_ep_window),
        "success_rate": safe_mean(success_window) if success_window is not None else safe_mean(safe_target_window),
        "violation_rate": safe_mean(violation_window) if violation_window is not None else float("nan"),
        "min_safety_margin": safe_mean(min_margin_window) if min_margin_window is not None else float("nan"),
    }
    for reason in ["risk_h1", "risk_h4", "risk_h8", "barrier_h1", "barrier_h4", "barrier_h8", "hard_geometry"]:
        out[f"reject_{reason}_rate"] = (rejection_reason_window.get(reason, 0) / total_rejections) if total_rejections > 0 else 0.0
    return out
