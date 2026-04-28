from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ActionFilterConfig:
    horizons: tuple[int, ...] = (1, 4, 8)
    safety_thresholds: Dict[int, float] = field(default_factory=lambda: {1: 0.10, 4: 0.20, 8: 0.30})
    barrier_thresholds: Dict[int, float] = field(default_factory=lambda: {1: 0.0, 4: 0.0, 8: 0.0})
    lyapunov_eps: Dict[int, float] = field(default_factory=lambda: {1: 0.0, 4: 0.0, 8: 0.0})
    use_lyapunov_compare: bool = False
    use_barrier: bool = False


@dataclass
class ActionDecision:
    actor_action: List[float]
    fallback_action: List[float]
    final_action: List[float]
    actor_accepted: bool
    intervention: bool
    rejection_reasons: List[str]
    risk_values: Dict[int, float]
    barrier_values: Dict[int, float]
    lyapunov_actor: Dict[int, float]
    lyapunov_fallback: Dict[int, float]
    active_rejection_reasons: List[str] = field(default_factory=list)
    would_accept_actor: bool = True


class ActionFilter:
    def __init__(self, cfg: ActionFilterConfig):
        self.cfg = cfg

    def select_action(self, actor_action: np.ndarray, fallback_action: np.ndarray, risk_values: Optional[Dict[int, float]] = None, barrier_values: Optional[Dict[int, float]] = None, lyapunov_actor: Optional[Dict[int, float]] = None, lyapunov_fallback: Optional[Dict[int, float]] = None, hard_geometry_safe: bool = True):
        rv, bv = risk_values or {}, barrier_values or {}
        ua, uf = lyapunov_actor or {}, lyapunov_fallback or {}
        reasons = []
        for h in self.cfg.horizons:
            if float(rv.get(h, 0.0)) > float(self.cfg.safety_thresholds.get(h, 1.0)):
                reasons.append(f"risk_h{h}")
        if self.cfg.use_barrier:
            for h in self.cfg.horizons:
                if float(bv.get(h, 0.0)) < float(self.cfg.barrier_thresholds.get(h, 0.0)):
                    reasons.append(f"barrier_h{h}")
        if self.cfg.use_lyapunov_compare:
            for h in self.cfg.horizons:
                if float(ua.get(h, 0.0)) > float(uf.get(h, 0.0)) + float(self.cfg.lyapunov_eps.get(h, 0.0)):
                    reasons.append(f"lyapunov_h{h}")
        if not hard_geometry_safe:
            reasons.append("hard_geometry")
        accepted = len(reasons) == 0
        final_action = actor_action if accepted else fallback_action
        return np.asarray(final_action, dtype=np.float32), ActionDecision(np.asarray(actor_action, dtype=np.float32).tolist(), np.asarray(fallback_action, dtype=np.float32).tolist(), np.asarray(final_action, dtype=np.float32).tolist(), accepted, not accepted, list(reasons), {int(k): float(v) for k, v in rv.items()}, {int(k): float(v) for k, v in bv.items()}, {int(k): float(v) for k, v in ua.items()}, {int(k): float(v) for k, v in uf.items()}, list(reasons), accepted)
