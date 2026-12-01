"""Corridor-aware Steiner network (``kind="corridor"``).

Same encoding as the Euclidean formulation,
``x = (x1, y1, ..., xK, yK, theta)``, in the same
normalized frame (the instance's EPSG:2180 projection). Only the edge cost
changes: a straight link costs the line integral of the cost surface along
it, so building near existing track (multiplier ``alpha``) is cheaper.

* The MST minimizes cost over Delaunay edges plus each point's ``neighbours``
  nearest points (``neighbours=None``: all pairs). The Euclidean MST is a
  subgraph of the Delaunay triangulation, so ``alpha = 1`` reproduces
  the Euclidean formulation exactly.
* Extra edges (``theta``) are Delaunay edges ranked by cost.
* ``C`` is construction cost in normalized length units (``C_km``: in
  "equivalent new-line km"), normalized by the terminal-only cost-MST. ``D``
  stays geometric and ``FT`` is unchanged, so ``J = 1`` is still the cheapest
  terminal-only tree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ..config import ObjectiveWeights
from .base import Evaluation
from .costsurface import CostSurface
from .decoder import DecodedNetwork
from .graph import NetworkGraph, build_network, delaunay_edges
from .instance import Instance
from .metrics import MSTBaseline, compute_metrics, terminal_mst_baseline


@dataclass
class RoutedLink:
    u: int
    v: int
    path_m: np.ndarray
    """Least-cost route on the raster, EPSG:2180 metres."""
    routed_cost_m: float
    straight_cost_m: float


@dataclass
class CorridorProblem:
    kind: ClassVar[str] = "corridor"

    instance: Instance
    K: int
    surface: CostSurface
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    alpha: float = 0.3
    radius_km: float = 1.0
    neighbours: int | None = 10
    surface_path: str | None = None

    def __post_init__(self) -> None:
        if self.K < 0:
            raise ValueError("K must be non-negative")
        if self.neighbours is not None and self.neighbours < 1:
            raise ValueError("neighbours must be positive or None")
        if not all(t.has_xy for t in self.instance.terminals):
            self.instance.project(method="epsg2180")
        projection = self.instance.projection
        if projection is None or projection.method != "epsg2180" or not projection.is_isotropic:
            raise ValueError("the corridor problem needs an instance projected with epsg2180")
        self._origin = np.array([projection.x_min, projection.y_min])
        self._span = float(projection.x_max - projection.x_min)
        self._km_per_unit = projection.km_per_unit
        self._multipliers = self.surface.multipliers(self.alpha, self.radius_km * 1000.0)
        self._terminals = self.instance.xy
        n = len(self._terminals)
        rows, cols = np.triu_indices(n, k=1)
        costs = np.zeros((n, n))
        costs[rows, cols] = self._line_costs(self._terminals[rows], self._terminals[cols])
        costs[cols, rows] = costs[rows, cols]
        self._terminal_costs = costs
        self._baseline = terminal_mst_baseline(self._terminals, costs=costs)
        self._grid: Any = None

    @property
    def dimension(self) -> int:
        return 2 * self.K + 1

    @property
    def baseline(self) -> MSTBaseline:
        return self._baseline

    @property
    def km_per_unit(self) -> float | None:
        return self._km_per_unit

    @property
    def multipliers(self) -> np.ndarray:
        """Cost multiplier per raster cell (``alpha`` near track, else 1)."""
        return self._multipliers

    def to_metres(self, xy: np.ndarray) -> np.ndarray:
        return self._origin + np.asarray(xy, dtype=float) * self._span

    def evaluate(self, vector: np.ndarray) -> Evaluation:
        decoded = self.decode(vector)
        metrics = decoded.metrics.to_dict()
        length = decoded.graph.total_length
        metrics["L"] = length
        if self._km_per_unit is not None:
            metrics["L_km"] = length * self._km_per_unit
        return Evaluation(
            score=decoded.score, metrics=metrics, payload=decoded, extra={"theta": decoded.theta}
        )

    def decode(self, vector: np.ndarray) -> DecodedNetwork:
        vector = np.asarray(vector, dtype=float).reshape(-1)
        if vector.size != self.dimension:
            raise ValueError(f"expected vector of length {self.dimension}, got {vector.size}")
        if not np.all(np.isfinite(vector)):
            raise ValueError("vector must contain only finite values")
        steiner = vector[: 2 * self.K].reshape(self.K, 2)
        points = np.vstack([self._terminals, steiner])
        theta = float(vector[-1])
        delaunay = delaunay_edges(points)
        graph = build_network(
            points,
            terminal_count=len(self._terminals),
            theta=theta,
            costs=self._costs(points, delaunay),
            delaunay=delaunay,
        )
        metrics = compute_metrics(graph, self.weights, self._baseline, km_per_unit=self._km_per_unit)
        return DecodedNetwork(vector=vector.copy(), graph=graph, metrics=metrics, theta=theta)

    def _line_costs(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        """Cost of straight links between normalized points, in normalized units."""
        metres = self.surface.line_costs(self._multipliers, self.to_metres(start), self.to_metres(end))
        return metres / self._span

    def _costs(
        self, points: np.ndarray, delaunay: list[tuple[int, int, float]]
    ) -> np.ndarray:
        """Cost matrix over candidate pairs (Delaunay + k nearest); inf elsewhere."""
        count = len(points)
        n = len(self._terminals)
        if self.neighbours is None or self.neighbours >= count - 1:
            u, v = np.triu_indices(count, k=1)
        else:
            _, nearest = cKDTree(points).query(points, k=self.neighbours + 1)
            near_u = np.repeat(np.arange(count), self.neighbours)
            near_v = nearest[:, 1:].ravel()
            tri = np.asarray([(a, b) for a, b, _ in delaunay], dtype=np.int64).reshape(-1, 2)
            first = np.concatenate([np.minimum(near_u, near_v), tri[:, 0]])
            second = np.concatenate([np.maximum(near_u, near_v), tri[:, 1]])
            keys = np.unique(first * count + second)
            u, v = np.divmod(keys, count)
        values = np.empty(len(u))
        cached = (u < n) & (v < n)
        values[cached] = self._terminal_costs[u[cached], v[cached]]
        values[~cached] = self._line_costs(points[u[~cached]], points[v[~cached]])
        costs = np.full((count, count), np.inf)
        costs[u, v] = values
        costs[v, u] = values
        return costs

    def route_links(self, graph: NetworkGraph) -> list[RoutedLink]:
        """Least-cost raster route of every edge (display only; slow)."""
        grid, shape = self._grid_graph()
        ny, nx = shape
        points_m = self.to_metres(graph.points)
        cells = self._cell_index(points_m)
        by_source: dict[int, list[Any]] = {}
        for edge in graph.edges:
            by_source.setdefault(edge.u, []).append(edge)
        links = []
        for u, edges in by_source.items():
            straight = self._line_costs(
                np.repeat(graph.points[[u]], len(edges), axis=0),
                graph.points[[e.v for e in edges]],
            ) * self._span
            limit = float(straight.max()) * 1.05 + 4 * self.surface.cell_m
            distances, predecessors = dijkstra(
                grid, directed=False, indices=cells[u], limit=limit, return_predecessors=True
            )
            for edge, straight_cost in zip(edges, straight):
                target = cells[edge.v]
                if not np.isfinite(distances[target]):
                    path = np.vstack([points_m[u], points_m[edge.v]])
                    routed = float(straight_cost)
                else:
                    chain = [target]
                    while chain[-1] != cells[u]:
                        chain.append(int(predecessors[chain[-1]]))
                    chain.reverse()
                    rows, cols = np.divmod(np.asarray(chain), nx)
                    centres = np.column_stack(
                        [
                            self.surface.x0 + (cols + 0.5) * self.surface.cell_m,
                            self.surface.y0 + (rows + 0.5) * self.surface.cell_m,
                        ]
                    )
                    path = np.vstack([points_m[u], centres, points_m[edge.v]])
                    routed = float(distances[target])
                links.append(RoutedLink(edge.u, edge.v, path, routed, float(straight_cost)))
        return links

    def _cell_index(self, points_m: np.ndarray) -> np.ndarray:
        ny, nx = self.surface.shape
        col = np.clip(((points_m[:, 0] - self.surface.x0) / self.surface.cell_m).astype(int), 0, nx - 1)
        row = np.clip(((points_m[:, 1] - self.surface.y0) / self.surface.cell_m).astype(int), 0, ny - 1)
        return row * nx + col

    def _grid_graph(self) -> tuple[Any, tuple[int, int]]:
        if self._grid is None:
            values = self._multipliers
            ny, nx = values.shape
            index = np.arange(ny * nx).reshape(ny, nx)
            rows, cols, weights = [], [], []
            cell = self.surface.cell_m
            # 8-neighbour grid: each cell (r, c) links to (r + dy, c + dx).
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                first, last = max(0, -dx), nx - max(0, dx)
                a = index[0 : ny - dy, first:last]
                b = index[dy:ny, first + dx : last + dx]
                va = values.ravel()[a.ravel()]
                vb = values.ravel()[b.ravel()]
                step = cell * (np.sqrt(2.0) if dx and dy else 1.0)
                rows.append(a.ravel())
                cols.append(b.ravel())
                weights.append(step * 0.5 * (va + vb))
            matrix = coo_matrix(
                (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                shape=(ny * nx, ny * nx),
            ).tocsr()
            self._grid = (matrix, (ny, nx))
        return self._grid

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "instance": self.instance.name,
            "n": self.instance.n,
            "K": self.K,
            "dimension": self.dimension,
            "weights": self.weights.to_dict(),
            "alpha": self.alpha,
            "radius_km": self.radius_km,
            "neighbours": self.neighbours,
            "cost_surface": {
                "path": self.surface_path,
                "cell_m": self.surface.cell_m,
                "rail_osm_timestamp": self.surface.metadata.get("rail_osm_timestamp"),
            },
            "baseline": {
                "C_mst": self._baseline.cost,
                "D_mst": self._baseline.detour,
                "C_mst_km": (
                    None if self._km_per_unit is None else self._baseline.cost * self._km_per_unit
                ),
            },
            "km_per_unit": self._km_per_unit,
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], instance: Instance, surface: CostSurface | None = None
    ) -> "CorridorProblem":
        """Rebuild from ``to_dict`` output; loads the surface from its recorded path."""
        if data.get("kind") != cls.kind:
            raise ValueError(f"expected problem kind {cls.kind!r}, got {data.get('kind')!r}")
        path = (data.get("cost_surface") or {}).get("path")
        if surface is None:
            if not path:
                raise ValueError("problem has no cost_surface path")
            surface = CostSurface.load(Path(path))
        return cls(
            instance=instance,
            K=int(data["K"]),
            surface=surface,
            weights=ObjectiveWeights.from_dict(data.get("weights") or {}),
            alpha=float(data["alpha"]),
            radius_km=float(data["radius_km"]),
            neighbours=None if data.get("neighbours") is None else int(data["neighbours"]),
            surface_path=path,
        )
