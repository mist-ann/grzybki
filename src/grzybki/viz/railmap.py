"""Shared pieces for maps in EPSG:2180 km (comparison and corridor maps).

Colours follow the Okabe–Ito palette, which stays distinguishable under the
common forms of colour-vision deficiency.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

from .basemap import OUTLINE_ATTRIBUTION, draw_labels, load_outline
from .palette import BLACK, BLUE, GREEN, LIGHT_GREY, ORANGE, PURPLE, SKY, VERMILLION  # noqa: F401

GREY = LIGHT_GREY
LAND = "#F6F4EE"

OSM_ATTRIBUTION = "Rail: © OpenStreetMap contributors, ODbL 1.0"


def draw_outline(ax: Any, iso: str = "PL") -> None:
    """Country outline projected to EPSG:2180 km (needs pyproj)."""
    from ..rail.graph import to_epsg2180

    for ring in load_outline(iso):
        xy = to_epsg2180(ring[:, 0], ring[:, 1]) / 1000.0
        ax.add_patch(
            Polygon(xy, closed=True, facecolor=LAND, edgecolor="#9A9A9A", linewidth=0.8, zorder=0)
        )


def draw_lines(
    ax: Any,
    lines: Sequence[np.ndarray],
    *,
    color: str,
    width: float | Sequence[float] = 1.0,
    style: Any = "solid",
    alpha: float = 1.0,
    zorder: int = 1,
    label: str | None = None,
) -> None:
    if not len(lines):
        return
    ax.add_collection(
        LineCollection(
            list(lines),
            colors=color,
            linewidths=width,
            linestyles=style,
            alpha=alpha,
            zorder=zorder,
            label=label,
        )
    )


def draw_terminals(ax: Any, points: np.ndarray, *, label: str = "terminals") -> None:
    ax.scatter(points[:, 0], points[:, 1], s=22, color=BLACK, zorder=5, label=label)


def frame_map(ax: Any, points: np.ndarray, *, title: str, pad_fraction: float = 0.06) -> None:
    """Equal-aspect km axes fitted to ``points``."""
    pad = pad_fraction * float(np.ptp(points, axis=0).max())
    ax.set_xlim(points[:, 0].min() - pad, points[:, 0].max() + pad)
    ax.set_ylim(points[:, 1].min() - pad, points[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("EPSG:2180 x [km]")
    ax.set_ylabel("EPSG:2180 y [km]")
    ax.set_title(title)


def text_box(ax: Any, text: str, *, corner: str = "upper left") -> None:
    x, ha = (0.01, "left") if "left" in corner else (0.99, "right")
    y, va = (0.99, "top") if "upper" in corner else (0.01, "bottom")
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=7.5,
        family="monospace",
        va=va,
        ha=ha,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        zorder=6,
    )


def attribution(ax: Any, extra: str | None = None) -> None:
    parts = [OSM_ATTRIBUTION, f"Border: {OUTLINE_ATTRIBUTION}"]
    if extra:
        parts.append(extra)
    ax.text(
        0.99,
        0.005,
        ". ".join(parts),
        transform=ax.transAxes,
        fontsize=5.5,
        color="#666666",
        ha="right",
        va="bottom",
    )


def label_terminals(ax: Any, points: np.ndarray, names: Sequence[str]) -> None:
    """Non-overlapping labels; call after the axis limits are final."""
    ax.figure.canvas.draw()
    draw_labels(ax, points, names, fontsize=6.5)
