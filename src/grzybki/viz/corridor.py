"""Corridor map: least-cost-routed links over the cost surface (EPSG:2180 km)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from . import railmap


def plot_corridor(
    problem: Any,
    decoded: Any,
    out_path: str | Path,
    *,
    title: str | None = None,
    labels: bool = True,
    names: list[str] | None = None,
    dpi: int = 140,
) -> tuple[Path, dict[str, Any]]:
    """Draw the corridor zone, straight links and their least-cost routes.

    ``problem`` is a ``CorridorProblem`` and ``decoded`` its ``DecodedNetwork``.
    Returns the figure path and a summary of routed against straight cost.
    """
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    graph = decoded.graph
    links = problem.route_links(graph)
    points_km = problem.to_metres(graph.points) / 1000.0
    terminals = points_km[: graph.terminal_count]

    fig, ax = plt.subplots(figsize=(8, 8), dpi=dpi)
    railmap.draw_outline(ax)
    surface = problem.surface
    x0, x1, y0, y1 = (v / 1000.0 for v in surface.extent)
    zone = (problem.multipliers < 1.0).astype(float)
    ax.imshow(
        np.ma.masked_where(zone == 0, zone),
        origin="lower",
        extent=(x0, x1, y0, y1),
        cmap=ListedColormap([railmap.SKY]),
        alpha=0.55,
        interpolation="nearest",
        zorder=1,
    )
    ax.plot([], [], color=railmap.SKY, linewidth=6, alpha=0.55,
            label=f"rail corridor (cost ×{problem.alpha:g} within {problem.radius_km:g} km)")
    railmap.draw_lines(
        ax,
        [np.vstack([points_km[e.u], points_km[e.v]]) for e in graph.edges],
        color="#777777",
        width=0.8,
        style=(0, (3, 2)),
        zorder=2,
        label="straight links",
    )
    railmap.draw_lines(
        ax,
        [link.path_m / 1000.0 for link in links],
        color=railmap.BLUE,
        width=1.8,
        zorder=3,
        label="least-cost routes",
    )
    steiner = points_km[graph.active_steiner_indices] if graph.steiner_count else np.empty((0, 2))
    if len(steiner):
        ax.scatter(steiner[:, 0], steiner[:, 1], s=9, color=railmap.BLUE, zorder=4)
    railmap.draw_terminals(ax, terminals)

    routed = sum(link.routed_cost_m for link in links) / 1000.0
    straight = sum(link.straight_cost_m for link in links) / 1000.0
    length = sum(np.linalg.norm(np.diff(link.path_m, axis=0), axis=1).sum() for link in links) / 1000.0
    railmap.frame_map(
        ax,
        np.vstack([terminals, *[link.path_m / 1000.0 for link in links]]),
        title=title or f"Corridor network (alpha = {problem.alpha:g})",
    )
    railmap.text_box(
        ax,
        "\n".join(
            [
                f"J = {decoded.score:.4f}",
                f"straight cost   {straight:8.0f} eq-km",
                f"routed cost     {routed:8.0f} eq-km",
                f"routed length   {length:8.0f} km",
            ]
        ),
    )
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
    railmap.attribution(ax)
    if labels and names:
        railmap.label_terminals(ax, terminals, names)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    summary = {
        "links": len(links),
        "straight_cost_eq_km": straight,
        "routed_cost_eq_km": routed,
        "routed_length_km": length,
    }
    return output, summary
