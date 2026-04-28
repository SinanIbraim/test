from __future__ import annotations

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def create_run_dir(prefix: str, seed: int) -> Path:
    date = datetime.now().strftime("%Y-%m-%d")
    base = ROOT / "run" / "experiments" / date
    idx = 1
    while True:
        path = base / f"{prefix}_{idx:03d}_seed{seed}"
        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            return path
        idx += 1
