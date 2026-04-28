from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load_csv_records(csv_path):
    csv_path = Path(csv_path)
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    if getattr(data, "shape", ()) == () and data.size == 0:
        return None
    if getattr(data, "shape", ()) == ():
        data = np.array([data], dtype=data.dtype)
    return data


def _has_field(data, field_name: str) -> bool:
    return data is not None and getattr(data, "dtype", None) is not None and field_name in data.dtype.names


def plot_training_csv(csv_path, output_path=None):
    csv_path = Path(csv_path)
    data = _load_csv_records(csv_path)
    output_path = Path(output_path) if output_path else csv_path.with_suffix(".png")
    if data is None:
        return output_path

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    steps = data["step"] if _has_field(data, "step") else np.arange(len(data), dtype=np.float32)
    if _has_field(data, "reward_mean"):
        axes[0].plot(steps, data["reward_mean"])
    axes[0].set_title("reward mean")
    if _has_field(data, "success_rate"):
        axes[1].plot(steps, data["success_rate"], label="success")
    if _has_field(data, "violation_rate"):
        axes[1].plot(steps, data["violation_rate"], label="violation")
    axes[1].legend(); axes[1].set_title("success / violation")
    if _has_field(data, "intervention_rate"):
        axes[2].plot(steps, data["intervention_rate"])
    axes[2].set_title("intervention rate")
    if _has_field(data, "reward_loss"):
        axes[3].plot(steps, data["reward_loss"], label="reward loss")
    if _has_field(data, "actor_loss"):
        axes[3].plot(steps, data["actor_loss"], label="actor loss")
    axes[3].legend(); axes[3].set_title("losses")
    fig.tight_layout(); fig.savefig(output_path, dpi=180); plt.close(fig)
    return output_path


def plot_live_eval_csv(csv_path, output_path=None):
    csv_path = Path(csv_path)
    data = _load_csv_records(csv_path)
    output_path = Path(output_path) if output_path else csv_path.with_suffix(".png")
    if data is None:
        return output_path

    steps = data["step"] if _has_field(data, "step") else np.arange(len(data), dtype=np.float32)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    if _has_field(data, "reward_mean"):
        axes[0].plot(steps, data["reward_mean"], marker="o")
    axes[0].set_title("live eval reward")

    if _has_field(data, "success_rate"):
        axes[1].plot(steps, data["success_rate"], marker="o", label="success")
    if _has_field(data, "violation_rate"):
        axes[1].plot(steps, data["violation_rate"], marker="o", label="violation")
    if _has_field(data, "intervention_rate"):
        axes[1].plot(steps, data["intervention_rate"], marker="o", label="intervention")
    axes[1].legend(); axes[1].set_title("live eval rates")

    if _has_field(data, "episode_length_mean"):
        axes[2].plot(steps, data["episode_length_mean"], marker="o")
    axes[2].set_title("live eval episode length")

    if _has_field(data, "min_safety_margin"):
        axes[3].plot(steps, data["min_safety_margin"], marker="o")
    axes[3].set_title("live eval min safety margin")

    fig.tight_layout(); fig.savefig(output_path, dpi=180); plt.close(fig)
    return output_path
