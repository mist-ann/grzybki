"""Real-network baseline: reference subnetwork and comparison with FGO.

Both networks are scored in one frame, EPSG:2180 kilometres, with the
base metric definitions from ``problem.metrics`` and one MST baseline built from
the instance's terminals. ``J_real`` and ``J_FGO`` are therefore directly
comparable; ``J = 1`` is still the terminal-only MST.

The *reference subnetwork* for a terminal set is the union of the rail edges
on the shortest paths between all terminal pairs. Every leaf of it is a
terminal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from ..config import ObjectiveWeights
from ..rail.graph import RailGraph, to_epsg2180
from ..rail.stations import snap_points
from .graph import Edge, NetworkGraph
from .metrics import MSTBaseline, Metrics, compute_metrics, terminal_mst_baseline
from .projection import Projection

DEFAULT_BUFFERS_KM: tuple[float, ...] = (2.0, 5.0, 10.0)
REFERENCE_SPEED_KMH = 160.0
"""Speed that turns straight-line distance into the reference time for D_time."""


@dataclass
class ReferenceNetwork:
    rail: RailGraph
    """The rail graph with a node inserted for each terminal that split an edge."""
    terminal_nodes: np.ndarray
    """Rail node per terminal."""
    snap_distance_m: np.ndarray
    snap_split: np.ndarray
    edges: np.ndarray
    """Indices into ``rail`` edges forming the reference subnetwork."""
    weight: str
    """Edge weight the shortest paths minimized: ``length_km`` or ``time_h``."""

    @property
    def length_km(self) -> float:
        return float(self.rail.length_km[self.edges].sum())

    @property
    def track_km(self) -> float:
        return float(np.sum(self.rail.length_km[self.edges] * self.rail.tracks[self.edges]))

    def polylines_km(self) -> list[np.ndarray]:
        return [self.rail.geometry[edge] / 1000.0 for edge in self.edges]

    def network_graph(self, terminal_xy_km: np.ndarray) -> NetworkGraph:
        """The subnetwork as a ``NetworkGraph`` in km, terminals first.

        Terminal points are the given terminal positions, so straight-line
        distances in ``D`` match the FGO side; edge lengths are rail lengths.
        """
        terminal_xy_km = np.asarray(terminal_xy_km, dtype=float).reshape(-1, 2)
        local = {int(node): index for index, node in enumerate(self.terminal_nodes)}
        points = [point for point in terminal_xy_km]
        edges = []
        for edge in self.edges:
            ends = []
            for node in (int(self.rail.edge_u[edge]), int(self.rail.edge_v[edge])):
                if node not in local:
                    local[node] = len(points)
                    points.append(self.rail.node_xy[node] / 1000.0)
                ends.append(local[node])
            edges.append(Edge(ends[0], ends[1], float(self.rail.length_km[edge]), kind="rail"))
        return NetworkGraph(
            points=np.asarray(points, dtype=float),
            terminal_count=len(terminal_xy_km),
            steiner_count=len(points) - len(terminal_xy_km),
            edges=edges,
        )

    def pair_matrix(self, weight: str) -> np.ndarray:
        """Shortest ``weight`` between terminals, on the subnetwork only."""
        if weight not in {"length_km", "time_h"}:
            raise ValueError("weight must be 'length_km' or 'time_h'")
        values = self.rail.length_km if weight == "length_km" else self.rail.time_h
        u, v = self.rail.edge_u[self.edges], self.rail.edge_v[self.edges]
        w = np.maximum(values[self.edges], 1e-12)
        n = self.rail.node_count
        matrix = csr_matrix((np.concatenate([w, w]), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n, n))
        return dijkstra(matrix, directed=False, indices=self.terminal_nodes)[:, self.terminal_nodes]


def reference_subnetwork(
    rail: RailGraph,
    terminal_xy_m: np.ndarray,
    *,
    weight: str = "length_km",
    node_radius_m: float = 500.0,
) -> ReferenceNetwork:
    """Snap terminals (EPSG:2180 metres) and collect the all-pairs shortest-path edges."""
    snap = snap_points(rail, terminal_xy_m, node_radius_m=node_radius_m)
    graph, nodes = snap.graph, snap.nodes
    if len(set(nodes.tolist())) < len(nodes):
        raise ValueError("two terminals snap to the same rail node")
    if weight not in {"length_km", "time_h"}:
        raise ValueError("weight must be 'length_km' or 'time_h'")
    values = graph.length_km if weight == "length_km" else graph.time_h
    distances, predecessors = dijkstra(
        graph.to_csr(weight), directed=False, indices=nodes, return_predecessors=True
    )
    if not np.all(np.isfinite(distances[:, nodes])):
        raise ValueError("some terminals are not connected in the rail graph")

    cheapest: dict[tuple[int, int], int] = {}
    for edge in range(graph.edge_count):
        a, b = int(graph.edge_u[edge]), int(graph.edge_v[edge])
        key = (min(a, b), max(a, b))
        if key not in cheapest or values[edge] < values[cheapest[key]]:
            cheapest[key] = edge

    used: set[int] = set()
    for row, source in enumerate(nodes):
        for target in nodes[row + 1 :]:
            node = int(target)
            while node != source:
                previous = int(predecessors[row, node])
                used.add(cheapest[(min(previous, node), max(previous, node))])
                node = previous
    return ReferenceNetwork(
        rail=graph,
        terminal_nodes=nodes,
        snap_distance_m=snap.distance_m,
        snap_split=snap.split,
        edges=np.asarray(sorted(used), dtype=np.int64),
        weight=weight,
    )


def network_to_km(
    graph: NetworkGraph, projection: Projection, terminal_xy_m: np.ndarray | None = None
) -> NetworkGraph:
    """Move a decoded network from a run's normalized frame to EPSG:2180 km.

    Edge lengths become straight-line km. ``terminal_xy_m`` (EPSG:2180
    metres), when given, replaces the round-tripped terminal positions.
    """
    lonlat = projection.inverse_array(graph.points)
    points = to_epsg2180(lonlat[:, 0], lonlat[:, 1]) / 1000.0
    if terminal_xy_m is not None:
        points[: graph.terminal_count] = np.asarray(terminal_xy_m, dtype=float) / 1000.0
    edges = [
        Edge(edge.u, edge.v, float(np.linalg.norm(points[edge.u] - points[edge.v])), edge.kind)
        for edge in graph.edges
    ]
    return NetworkGraph(
        points=points,
        terminal_count=graph.terminal_count,
        steiner_count=graph.steiner_count,
        edges=edges,
        requested_extra_edges=graph.requested_extra_edges,
    )


def buffer_share(
    lines_km: Sequence[np.ndarray],
    reference_km: Sequence[np.ndarray],
    buffers_km: Sequence[float],
    *,
    spacing_km: float = 0.2,
) -> dict[str, float]:
    """Length share of ``lines_km`` within each buffer distance of ``reference_km``."""
    points, weights = _length_samples(lines_km, spacing_km)
    if weights.sum() <= 0:
        return {_key(b): 0.0 for b in buffers_km}
    reference = np.vstack([_densify(line, spacing_km / 2) for line in reference_km])
    distance, _ = cKDTree(reference).query(points)
    total = weights.sum()
    return {_key(b): float(weights[distance <= b].sum() / total) for b in buffers_km}


def random_segments(
    count: int, length_km: float, bounds: tuple[float, float, float, float], seed: int
) -> list[np.ndarray]:
    """Straight segments with uniform centres in ``bounds`` and uniform direction."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = bounds
    centres = np.column_stack([rng.uniform(x0, x1, count), rng.uniform(y0, y1, count)])
    angle = rng.uniform(0.0, np.pi, count)
    half = 0.5 * length_km * np.column_stack([np.cos(angle), np.sin(angle)])
    return [np.vstack([c - h, c + h]) for c, h in zip(centres, half)]


@dataclass
class RailComparison:
    names: list[str]
    terminal_xy_km: np.ndarray
    weights: ObjectiveWeights
    baseline: MSTBaseline
    fgo_graph: NetworkGraph
    fgo_metrics: Metrics
    reference: ReferenceNetwork
    real_metrics: Metrics
    real_detour_time: float
    overlap: dict[str, Any]
    pairs: dict[str, Any]
    settings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        reference = self.reference
        return {
            "frame": "EPSG:2180 km",
            "weights": self.weights.to_dict(),
            "baseline": {"C_mst_km": self.baseline.cost, "D_mst": self.baseline.detour},
            "fgo": self.fgo_metrics.to_dict(),
            "real": {
                **self.real_metrics.to_dict(),
                "track_km": reference.track_km,
                "D_time": self.real_detour_time,
                "path_weight": reference.weight,
            },
            "snap": {
                "max_m": float(reference.snap_distance_m.max()),
                "mean_m": float(reference.snap_distance_m.mean()),
                "split_edges": int(reference.snap_split.sum()),
                "terminals": [
                    {"name": name, "distance_m": float(d), "split": bool(s)}
                    for name, d, s in zip(
                        self.names, reference.snap_distance_m, reference.snap_split
                    )
                ],
            },
            "overlap": self.overlap,
            "pairs": self.pairs,
            "settings": self.settings,
        }


def compare_with_rail(
    rail: RailGraph,
    terminal_xy_m: np.ndarray,
    fgo_graph_km: NetworkGraph,
    weights: ObjectiveWeights,
    *,
    names: Sequence[str] | None = None,
    buffers_km: Sequence[float] = DEFAULT_BUFFERS_KM,
    path_weight: str = "length_km",
    node_radius_m: float = 500.0,
    control_count: int = 2000,
    seed: int = 0,
) -> RailComparison:
    """Score the FGO network and the real reference subnetwork side by side.

    ``fgo_graph_km`` must already be in EPSG:2180 km (see ``network_to_km``)
    with the terminals first, in the order of ``terminal_xy_m``.
    """
    terminal_xy_m = np.asarray(terminal_xy_m, dtype=float).reshape(-1, 2)
    n = len(terminal_xy_m)
    if fgo_graph_km.terminal_count != n:
        raise ValueError("FGO network and terminal list differ in size")
    names = list(names) if names is not None else [f"T{i + 1}" for i in range(n)]
    terminal_km = terminal_xy_m / 1000.0
    baseline = terminal_mst_baseline(terminal_km)

    fgo_metrics = compute_metrics(fgo_graph_km, weights, baseline, km_per_unit=1.0)
    reference = reference_subnetwork(
        rail, terminal_xy_m, weight=path_weight, node_radius_m=node_radius_m
    )
    real_graph = reference.network_graph(terminal_km)
    real_metrics = compute_metrics(real_graph, weights, baseline, km_per_unit=1.0)

    rows, cols = np.triu_indices(n, k=1)
    straight = np.linalg.norm(terminal_km[rows] - terminal_km[cols], axis=1)
    real_path = reference.pair_matrix("length_km")[rows, cols]
    real_time = reference.pair_matrix("time_h")[rows, cols]
    real_detour_time = float(np.mean(real_time / (straight / REFERENCE_SPEED_KMH)))
    fgo_path = _pair_lengths(fgo_graph_km)[rows, cols]

    fgo_lines = [
        np.vstack([fgo_graph_km.points[e.u], fgo_graph_km.points[e.v]]) for e in fgo_graph_km.edges
    ]
    reference_lines = reference.polylines_km()
    edge_lengths = [e.length for e in fgo_graph_km.edges]
    segment_km = float(np.mean(edge_lengths)) if edge_lengths else 0.0
    bounds = (
        float(terminal_km[:, 0].min()),
        float(terminal_km[:, 0].max()),
        float(terminal_km[:, 1].min()),
        float(terminal_km[:, 1].max()),
    )
    full_lines = [g / 1000.0 for g in reference.rail.geometry]
    if segment_km > 0:
        segments = random_segments(control_count, segment_km, bounds, seed)
        control = buffer_share(segments, reference_lines, buffers_km)
        control_full = buffer_share(segments, full_lines, buffers_km)
    else:
        control = control_full = {_key(b): None for b in buffers_km}
    overlap = {
        "buffers_km": list(buffers_km),
        "precision": buffer_share(fgo_lines, reference_lines, buffers_km),
        "recall": buffer_share(reference_lines, fgo_lines, buffers_km),
        "random_control": control,
        "precision_full_network": buffer_share(fgo_lines, full_lines, buffers_km),
        "random_control_full_network": control_full,
        "random_segment_km": segment_km,
        "random_count": control_count,
        "random_seed": seed,
        "note": (
            "precision: share of FGO length near the reference subnetwork; "
            "recall: share of reference length near FGO; random_control: "
            "precision of random straight segments as long as the mean FGO "
            "edge, centred in the terminals' bounding box; *_full_network: the "
            "same against the whole rail graph instead of the reference subnetwork"
        ),
    }
    pairs = {
        "count": int(len(rows)),
        "spearman_path_km": _spearman(fgo_path, real_path),
        "spearman_detour": _spearman(fgo_path / straight, real_path / straight),
        "mean_path_ratio_fgo_to_real": float(np.mean(fgo_path / real_path)),
    }
    return RailComparison(
        names=names,
        terminal_xy_km=terminal_km,
        weights=weights,
        baseline=baseline,
        fgo_graph=fgo_graph_km,
        fgo_metrics=fgo_metrics,
        reference=reference,
        real_metrics=real_metrics,
        real_detour_time=real_detour_time,
        overlap=overlap,
        pairs=pairs,
        settings={
            "node_radius_m": node_radius_m,
            "reference_speed_kmh": REFERENCE_SPEED_KMH,
        },
    )


def _pair_lengths(graph: NetworkGraph) -> np.ndarray:
    n = graph.node_count
    if not graph.edges:
        return np.full((graph.terminal_count, graph.terminal_count), np.inf)
    u = np.array([e.u for e in graph.edges])
    v = np.array([e.v for e in graph.edges])
    w = np.maximum(np.array([e.length for e in graph.edges], dtype=float), 1e-12)
    matrix = csr_matrix((np.concatenate([w, w]), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n, n))
    terminals = np.arange(graph.terminal_count)
    return dijkstra(matrix, directed=False, indices=terminals)[:, terminals]


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    return float(spearmanr(a, b).statistic)


def _length_samples(lines: Sequence[np.ndarray], spacing: float) -> tuple[np.ndarray, np.ndarray]:
    points, weights = [], []
    for line in lines:
        line = np.asarray(line, dtype=float)
        for a, b in zip(line[:-1], line[1:]):
            length = float(np.linalg.norm(b - a))
            if length <= 0:
                continue
            count = max(1, int(np.ceil(length / spacing)))
            t = (np.arange(count) + 0.5) / count
            points.append(a + t[:, None] * (b - a))
            weights.append(np.full(count, length / count))
    if not points:
        return np.empty((0, 2)), np.empty(0)
    return np.vstack(points), np.concatenate(weights)


def _densify(line: np.ndarray, spacing: float) -> np.ndarray:
    line = np.asarray(line, dtype=float)
    out = [line[:1]]
    for a, b in zip(line[:-1], line[1:]):
        count = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        t = np.arange(1, count + 1) / count
        out.append(a + t[:, None] * (b - a))
    return np.vstack(out)


def _key(buffer_km: float) -> str:
    return f"{buffer_km:g}km"
