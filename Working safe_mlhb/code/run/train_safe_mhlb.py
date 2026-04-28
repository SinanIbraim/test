#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tyro

from src.config import TrainConfig
from src.trainer import train


def main(cfg: TrainConfig) -> None:
    result = train(cfg)
    print(f"Training complete. run_dir={result['run_dir']} model_path={result['model_path']}")


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
