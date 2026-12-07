"""Persistence helpers for Q-tables, episode logs, and run summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .train import TrainingResult


def save_run(out_dir: str | Path, label: str, Q: np.ndarray, result: TrainingResult) -> None:
    """Save Q-table (.npy), per-episode rewards (.csv), and summary stats (.json)."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    np.save(target / f"q_table_{label}.npy", Q)

    with (target / f"rewards_{label}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "reward", "steps"])
        for idx, (reward, steps) in enumerate(zip(result.rewards, result.steps), start=1):
            writer.writerow([idx, reward, steps])

    tail = result.rewards[-10:] if result.rewards else [0.0]
    summary = {
        "episodes_run": len(result.rewards),
        "stopped_early": result.stopped_early,
        "mean_last_10": float(np.mean(tail)),
        "best": float(max(result.rewards)) if result.rewards else 0.0,
    }
    with (target / f"summary_{label}.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
