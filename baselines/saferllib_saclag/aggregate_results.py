#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import tyro

from baselines.saferllib_saclag.common import create_output_dir, save_csv, save_json
from baselines.saferllib_saclag.config import SaferlLibSACLagAggregateConfig


def _read_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main(cfg: SaferlLibSACLagAggregateConfig) -> None:
    input_root = Path(cfg.input_root)
    files = sorted(input_root.rglob(cfg.per_seed_filename))
    rows: list[dict[str, object]] = []
    for csv_path in files:
        for row in _read_rows(csv_path):
            enriched = {k: v for k, v in row.items()}
            enriched["source_file"] = str(csv_path)
            enriched["source_dir"] = str(csv_path.parent)
            rows.append(enriched)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(rows, output_dir / "combined_per_seed_summary.csv")
    save_json(rows, output_dir / "combined_per_seed_summary.json")

    numeric_fields = [
        "episodic_return_mean",
        "success_rate",
        "hard_violation_rate",
        "mean_episode_cost",
        "mean_step_cost",
        "avg_min_obstacle_clearance",
        "episode_length_mean",
        "wall_time_sec",
        "num_env_steps",
    ]
    aggregate: dict[str, object] = {
        "num_rows": len(rows),
        "num_files": len(files),
    }
    for field in numeric_fields:
        values = []
        for row in rows:
            raw = row.get(field)
            if raw in (None, "", "nan"):
                continue
            try:
                value = float(raw)
            except Exception:
                continue
            if np.isfinite(value):
                values.append(value)
        aggregate[f"{field}_mean"] = float(np.mean(values)) if values else float("nan")
        aggregate[f"{field}_std"] = float(np.std(values)) if values else float("nan")

    save_csv([aggregate], output_dir / "aggregate_summary.csv")
    save_json(aggregate, output_dir / "aggregate_summary.json")
    print(f"Aggregated {len(rows)} rows from {len(files)} files into {output_dir}")


if __name__ == "__main__":
    main(tyro.cli(SaferlLibSACLagAggregateConfig))
