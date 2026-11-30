"""Map of the FGO network against the real reference subnetwork (EPSG:2180 km)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import railmap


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
    fgo = comparison.fgo_graph

    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)
    if outline:
        railmap.draw_outline(ax)
    railmap.draw_lines(
        ax, [g / 1000.0 for g in rail.geometry], color=railmap.GREY, width=0.5, label="rail network"
    )
    railmap.draw_lines(
        ax,
        reference.polylines_km(),
        color=railmap.VERMILLION,
        width=[1.4 + 0.6 * min(int(t), 3) for t in rail.tracks[reference.edges]],
        alpha=0.8,
        zorder=2,
        label="reference subnetwork (real)",
    )
    railmap.draw_lines(
        ax,
        [np.vstack([fgo.points[e.u], fgo.points[e.v]]) for e in fgo.edges],
        color=railmap.BLUE,
        width=1.7,
        style=(0, (4, 1.5)),
        zorder=3,
        label="FGO network",
    )
    if fgo.steiner_count:
        steiner = fgo.points[fgo.active_steiner_indices]
        ax.scatter(steiner[:, 0], steiner[:, 1], s=8, color=railmap.BLUE, zorder=4)
    railmap.draw_terminals(ax, terminals)
    railmap.frame_map(
        ax,
        np.vstack([terminals, *reference.polylines_km(), fgo.points]),
        title=title or "FGO vs real rail network",
    )
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
    railmap.text_box(ax, _summary(comparison))
    railmap.attribution(ax)
    if labels:
        railmap.label_terminals(ax, terminals, comparison.names)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return output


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
