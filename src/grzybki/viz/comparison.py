"""Map of the FGO network against the real reference subnetwork (EPSG:2180 km)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

from .basemap import OUTLINE_ATTRIBUTION, draw_labels, load_outline

RAIL_COLOR = "#c8c8c8"
REFERENCE_COLOR = "#d1495b"
FGO_COLOR = "#00798c"


def plot_comparison(
    comparison: Any,
    out_path: str | Path,
    *,
    title: str | None = None,
    labels: bool = True,
    outline: bool = True,
    dpi: int = 140,
) -> Path:
    """Draw the full rail graph, the reference subnetwork and the FGO network.

    ``comparison`` is a ``grzybki.problem.reference.RailComparison``.
    """
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    reference = comparison.reference
    rail = reference.rail
    terminals = comparison.terminal_xy_km

    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)
    if outline:
        _draw_outline(ax)
    ax.add_collection(
        LineCollection(
            [g / 1000.0 for g in rail.geometry],
            colors=RAIL_COLOR,
            linewidths=0.5,
            zorder=1,
            label="rail network",
        )
    )
    ax.add_collection(
        LineCollection(
            reference.polylines_km(),
            colors=REFERENCE_COLOR,
            linewidths=[1.4 + 0.6 * min(int(t), 3) for t in rail.tracks[reference.edges]],
            alpha=0.85,
            zorder=2,
            label="reference subnetwork (real)",
        )
    )
    fgo = comparison.fgo_graph
    ax.add_collection(
        LineCollection(
            [np.vstack([fgo.points[e.u], fgo.points[e.v]]) for e in fgo.edges],
            colors=FGO_COLOR,
            linewidths=1.6,
            linestyles=(0, (4, 1.5)),
            zorder=3,
            label="FGO network",
        )
    )
    steiner = fgo.points[fgo.active_steiner_indices] if fgo.steiner_count else np.empty((0, 2))
    if len(steiner):
        ax.scatter(steiner[:, 0], steiner[:, 1], s=8, color=FGO_COLOR, zorder=4)
    ax.scatter(terminals[:, 0], terminals[:, 1], s=22, color="#222222", zorder=5, label="terminals")

    stacked = np.vstack([terminals, *reference.polylines_km(), fgo.points])
    pad = 0.06 * float(np.ptp(stacked, axis=0).max())
    ax.set_xlim(stacked[:, 0].min() - pad, stacked[:, 0].max() + pad)
    ax.set_ylim(stacked[:, 1].min() - pad, stacked[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("EPSG:2180 x [km]")
    ax.set_ylabel("EPSG:2180 y [km]")
    ax.set_title(title or "FGO vs real rail network")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
    ax.text(
        0.01,
        0.99,
        _summary(comparison),
        transform=ax.transAxes,
        fontsize=7.5,
        family="monospace",
        va="top",
        ha="left",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        zorder=6,
    )
    ax.text(
        0.99,
        0.005,
        f"Rail: © OpenStreetMap contributors, ODbL 1.0. Border: {OUTLINE_ATTRIBUTION}",
        transform=ax.transAxes,
        fontsize=5.5,
        color="#666666",
        ha="right",
        va="bottom",
    )
    if labels:
        fig.canvas.draw()
        draw_labels(ax, terminals, comparison.names, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return output


def _draw_outline(ax: Any) -> None:
    from ..rail.graph import to_epsg2180

    for ring in load_outline("PL"):
        xy = to_epsg2180(ring[:, 0], ring[:, 1]) / 1000.0
        ax.add_patch(
            Polygon(xy, closed=True, facecolor="#f6f4ee", edgecolor="#9a9a9a", linewidth=0.8, zorder=0)
        )


def _summary(comparison: Any) -> str:
    fgo, real = comparison.fgo_metrics, comparison.real_metrics
    overlap = comparison.overlap
    lines = [
        f"{'':5s}{'FGO':>9s}{'real':>9s}",
        f"{'J':5s}{fgo.objective:9.3f}{real.objective:9.3f}",
        f"{'C km':5s}{fgo.cost:9.0f}{real.cost:9.0f}",
        f"{'D':5s}{fgo.detour:9.3f}{real.detour:9.3f}",
        f"{'FT':5s}{fgo.fault_tolerance:9.3f}{real.fault_tolerance:9.3f}",
    ]
    buffers = overlap.get("buffers_km") or []
    if buffers:
        key = f"{buffers[len(buffers) // 2]:g}km"
        precision = overlap["precision"].get(key)
        control = overlap["random_control"].get(key)
        if precision is not None:
            text = f"FGO within {key}: {precision:.0%}"
            if control is not None:
                text += f" (random {control:.0%})"
            lines.append(text)
    return "\n".join(lines)
