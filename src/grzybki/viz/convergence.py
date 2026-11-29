from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_convergence(
    history: list[dict[str, Any]],
    out_path: str | Path,
    snapshots: list[dict[str, Any]] | None = None,
    title: str | None = None,
) -> Path:
    if not history:
        raise ValueError("history is empty")
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    t = [record["t"] for record in history]
    best = [record["best_score"] for record in history]
    candidate = [record["score"] for record in history]

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
    ax.scatter(t, candidate, s=8, alpha=0.25, color="#7f7f7f", label="candidate")
    ax.plot(t, best, color="#1f77b4", linewidth=2.0, label="best")
    if snapshots:
        snapshot_t = [snapshot["t"] for snapshot in snapshots]
        snapshot_mean = [snapshot["fitness_mean"] for snapshot in snapshots]
        ax.plot(
            snapshot_t,
            snapshot_mean,
            color="#ff7f0e",
            linewidth=1.2,
            alpha=0.8,
            label="population mean",
        )
    ax.set_xlabel("evaluations")
    ax.set_ylabel("J")
    ax.set_title(title or "FGO convergence")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return output


DEFAULT_METRIC_KEYS: tuple[str, ...] = ("C", "D", "FT", "J")
METRIC_LABELS = {
    "C": "cost C",
    "D": "detour D",
    "FT": "fault tolerance FT",
    "J": "objective J",
}
METRIC_COLORS = {"C": "#1f77b4", "D": "#ff7f0e", "FT": "#2ca02c", "J": "#d62728"}


def plot_metrics(
    history: list[dict[str, Any]],
    out_path: str | Path,
    title: str | None = None,
    keys: Sequence[str] = DEFAULT_METRIC_KEYS,
) -> Path:
    """Plot ``details.metrics[key]`` against evaluations, one panel per key.

    Records whose metrics lack any of ``keys`` are skipped, so a problem kind
    with a different metric set passes its own ``keys``.
    """
    keys = list(keys)
    if not keys:
        raise ValueError("keys must not be empty")
    records = [
        record
        for record in history
        if isinstance(record.get("details"), dict)
        and isinstance(record["details"].get("metrics"), dict)
        and all(key in record["details"]["metrics"] for key in keys)
    ]
    if not records:
        raise ValueError("history contains no metric details")
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    t = [record["t"] for record in records]
    series = {
        key: [record["details"]["metrics"][key] for record in records] for key in keys
    }

    columns = 2 if len(keys) > 1 else 1
    rows = math.ceil(len(keys) / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 3 * rows),
        dpi=140,
        sharex=True,
        squeeze=False,
    )
    flat = axes.ravel()
    for index, (axis, key) in enumerate(zip(flat, keys)):
        color = METRIC_COLORS.get(key, f"C{index % 10}")
        axis.plot(t, series[key], color=color, linewidth=1.4)
        axis.set_title(METRIC_LABELS.get(key, key))
        axis.grid(alpha=0.25)
    for axis in flat[len(keys):]:
        axis.set_visible(False)
    for axis in axes[-1, :]:
        axis.set_xlabel("evaluations")
    fig.suptitle(title or "Network metrics")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return output
