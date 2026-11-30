"""Construction-cost surface over Poland (EPSG:2180) for the corridor problem.

The raster stores, per cell, the distance from the cell centre to the nearest
rail line. A cost multiplier is derived at load time:

    c(p) = alpha  if the cell is within ``radius`` of track, else 1.0

so the corridor discount ``alpha`` and ``radius`` can change without
rebuilding the raster. Points outside the raster cost 1.0. The cost of a
straight link is the line integral of ``c`` along it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

FORMAT_VERSION = 1
DISTANCE_CAP_M = 50_000.0


@dataclass
class CostSurface:
    rail_distance_m: np.ndarray
    """``(ny, nx)`` distance to the nearest rail line, capped at 50 km.
    Row 0 is the southern edge."""
    x0: float
    """EPSG:2180 x of the western raster edge (metres)."""
    y0: float
    """EPSG:2180 y of the southern raster edge (metres)."""
    cell_m: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rail_distance_m = np.asarray(self.rail_distance_m, dtype=np.float32)
        if self.rail_distance_m.ndim != 2 or min(self.rail_distance_m.shape) < 2:
            raise ValueError("rail_distance_m must be a 2-D grid of at least 2x2 cells")
        if self.cell_m <= 0:
            raise ValueError("cell_m must be positive")

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.rail_distance_m.shape)  # type: ignore[return-value]

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)`` in metres."""
        ny, nx = self.shape
        return (self.x0, self.x0 + nx * self.cell_m, self.y0, self.y0 + ny * self.cell_m)

    def multipliers(self, alpha: float, radius_m: float) -> np.ndarray:
        if not 0.0 < alpha:
            raise ValueError("alpha must be positive")
        if radius_m < 0:
            raise ValueError("radius_m must be non-negative")
        return np.where(self.rail_distance_m <= radius_m, alpha, 1.0).astype(float)

    def sample(self, multipliers: np.ndarray, xy_m: np.ndarray) -> np.ndarray:
        """Bilinear lookup of ``multipliers`` at points (metres); 1.0 outside."""
        xy_m = np.asarray(xy_m, dtype=float).reshape(-1, 2)
        ny, nx = multipliers.shape
        fx = (xy_m[:, 0] - self.x0) / self.cell_m - 0.5
        fy = (xy_m[:, 1] - self.y0) / self.cell_m - 0.5
        inside = (fx >= -0.5) & (fx <= nx - 0.5) & (fy >= -0.5) & (fy <= ny - 0.5)
        fx = np.clip(fx, 0.0, nx - 1.0)
        fy = np.clip(fy, 0.0, ny - 1.0)
        ix = np.minimum(fx.astype(np.int64), nx - 2)
        iy = np.minimum(fy.astype(np.int64), ny - 2)
        tx = fx - ix
        ty = fy - iy
        value = (
            multipliers[iy, ix] * (1 - tx) * (1 - ty)
            + multipliers[iy, ix + 1] * tx * (1 - ty)
            + multipliers[iy + 1, ix] * (1 - tx) * ty
            + multipliers[iy + 1, ix + 1] * tx * ty
        )
        return np.where(inside, value, 1.0)

    def line_costs(
        self,
        multipliers: np.ndarray,
        start_m: np.ndarray,
        end_m: np.ndarray,
        step_m: float | None = None,
    ) -> np.ndarray:
        """Integral of the multiplier along each segment, in metres.

        Each segment is split into equal pieces no longer than ``step_m``
        (default: one cell) and the multiplier is sampled at piece midpoints,
        so a uniform multiplier of 1 gives exactly the segment length.
        """
        start_m = np.asarray(start_m, dtype=float).reshape(-1, 2)
        end_m = np.asarray(end_m, dtype=float).reshape(-1, 2)
        if len(start_m) == 0:
            return np.zeros(0)
        step = self.cell_m if step_m is None else float(step_m)
        delta = end_m - start_m
        lengths = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        counts = np.maximum(1, np.ceil(lengths / step)).astype(np.int64)
        owner = np.repeat(np.arange(len(lengths)), counts)
        first = np.repeat(np.cumsum(counts) - counts, counts)
        t = (np.arange(counts.sum()) - first + 0.5) / counts[owner]
        points = start_m[owner] + t[:, None] * delta[owner]
        values = self.sample(multipliers, points)
        totals = np.bincount(owner, weights=values, minlength=len(lengths))
        return totals * (lengths / counts)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            rail_distance_m=self.rail_distance_m,
            geometry=np.array([self.x0, self.y0, self.cell_m]),
            metadata=np.array(
                json.dumps({"format_version": FORMAT_VERSION, **self.metadata}, ensure_ascii=False)
            ),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CostSurface":
        with np.load(Path(path), allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if metadata.pop("format_version", None) != FORMAT_VERSION:
                raise ValueError(f"unsupported cost surface format in {path}")
            x0, y0, cell = (float(v) for v in data["geometry"])
            return cls(
                rail_distance_m=data["rail_distance_m"],
                x0=x0,
                y0=y0,
                cell_m=cell,
                metadata=metadata,
            )


def build_cost_surface(
    rail: Any,
    *,
    cell_m: float = 1000.0,
    margin_m: float = 60_000.0,
    source: str | None = None,
) -> CostSurface:
    """Rasterize distance to the nearest line of a ``RailGraph`` (EPSG:2180)."""
    lines = [np.asarray(g, dtype=float) for g in rail.geometry if len(g) >= 2]
    if not lines:
        raise ValueError("rail graph has no geometry")
    stacked = np.vstack(lines)
    x0 = np.floor((stacked[:, 0].min() - margin_m) / cell_m) * cell_m
    y0 = np.floor((stacked[:, 1].min() - margin_m) / cell_m) * cell_m
    nx = int(np.ceil((stacked[:, 0].max() + margin_m - x0) / cell_m))
    ny = int(np.ceil((stacked[:, 1].max() + margin_m - y0) / cell_m))

    spacing = cell_m / 4.0
    samples = []
    for line in lines:
        for a, b in zip(line[:-1], line[1:]):
            count = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
            t = np.arange(count + 1) / count
            samples.append(a + t[:, None] * (b - a))
    tree = cKDTree(np.vstack(samples))
    xs = x0 + (np.arange(nx) + 0.5) * cell_m
    ys = y0 + (np.arange(ny) + 0.5) * cell_m
    grid_x, grid_y = np.meshgrid(xs, ys)
    distance, _ = tree.query(
        np.column_stack([grid_x.ravel(), grid_y.ravel()]),
        distance_upper_bound=DISTANCE_CAP_M,
    )
    distance = np.minimum(distance, DISTANCE_CAP_M).reshape(ny, nx)
    return CostSurface(
        rail_distance_m=distance,
        x0=float(x0),
        y0=float(y0),
        cell_m=float(cell_m),
        metadata={
            "crs": "EPSG:2180",
            "layer": "distance to nearest rail line (m), capped at 50 km",
            "source": source,
            "rail_osm_timestamp": getattr(rail, "metadata", {}).get("osm_timestamp"),
            "attribution": "© OpenStreetMap contributors, ODbL 1.0",
        },
    )
