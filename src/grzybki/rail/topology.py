"""Build a simplified topological rail graph from OSM railway ways.

Pipeline (see ``build_rail_graph``):

1. Split every way at junctions: way ends and nodes shared by two or more
   ways.
2. Contract degree-2 nodes, so only junctions and line ends remain.
3. Project every remaining junction onto nearby edges of the same line
   (shared ``ref``) and split those edges there. The separately mapped tracks
   of a double-track line then meet at the same nodes. Dead ends also close
   small mapping gaps to any line.
4. Repeat until stable: merge edges between the same two nodes that are
   tracks of one line (shared ``ref``, similar length) into one edge with
   ``tracks = k``, then contract degree-2 nodes again.
5. Keep the largest connected component by length.

Projecting junctions only onto edges that share a line number keeps lines
that merely cross (for example on a bridge) apart.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .graph import CRS, RailGraph, to_epsg2180
from .osm import OsmData

Projector = Callable[[np.ndarray, np.ndarray], np.ndarray]

ATTRIBUTION = "© OpenStreetMap contributors, ODbL 1.0"
_SPEED = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(mph)?", re.IGNORECASE)
_NOT_ELECTRIFIED = {"no", "false", "0"}


@dataclass(frozen=True)
class TopologyConfig:
    parallel_snap_m: float = 25.0
    """Max lateral distance between tracks of one line (step 3)."""
    gap_snap_m: float = 15.0
    """Max gap a dead end closes to any line (step 3)."""
    end_snap_m: float = 10.0
    """A projection this close to an edge end joins that end instead of splitting."""
    parallel_length_tol: float = 0.10
    """Relative length difference allowed between merged tracks (step 4)."""
    sample_spacing_m: float = 10.0
    corridor_coverage: float = 0.8
    """Share of each edge that must lie within ``parallel_snap_m`` of the other
    for two same-line edges to count as parallel tracks (step 5)."""
    corridor_end_gap_m: float = 3000.0
    """Max distance between the ends that a corridor merge joins (step 5)."""
    corridor_end_gap_fraction: float = 0.10
    """... and at most this share of the edge length (but at least 100 m)."""
    gauges: tuple[str, ...] | None = ("1435",)
    """Keep ways whose ``gauge`` lists one of these (in mm) or has no gauge
    tag; ``None`` keeps all. The default drops broad-gauge-only (1520 mm)
    lines, which standard-gauge trains cannot use."""
    maxspeed_main: float = 80.0
    """Default for ``usage=main`` ways without ``maxspeed``."""
    maxspeed_branch: float = 60.0
    """Default for other ways without ``maxspeed``."""
    max_rounds: int = 20

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Edge:
    u: int
    v: int
    coords: np.ndarray
    length_m: float
    speed: float
    tracks: int
    electrified: bool
    refs: frozenset[str]


class _Graph:
    def __init__(self) -> None:
        self.xy: dict[int, np.ndarray] = {}
        self.edges: dict[int, _Edge] = {}
        self.incident: dict[int, set[int]] = defaultdict(set)
        self._next_edge = 0
        self._next_node = -1

    def new_node(self, xy: np.ndarray) -> int:
        node = self._next_node
        self._next_node -= 1
        self.xy[node] = np.asarray(xy, dtype=float)
        return node

    def add_edge(self, edge: _Edge) -> int:
        eid = self._next_edge
        self._next_edge += 1
        self.edges[eid] = edge
        self.incident[edge.u].add(eid)
        self.incident[edge.v].add(eid)
        return eid

    def remove_edge(self, eid: int) -> _Edge:
        edge = self.edges.pop(eid)
        for node in (edge.u, edge.v):
            incident = self.incident.get(node)
            if incident is not None:
                incident.discard(eid)
                if not incident:
                    del self.incident[node]
        return edge

    def degree(self, node: int) -> int:
        return sum(
            2 if self.edges[eid].u == self.edges[eid].v else 1
            for eid in self.incident.get(node, ())
        )

    def total_m(self) -> float:
        return float(sum(edge.length_m for edge in self.edges.values()))


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[int, int] = {}

    def find(self, item: int) -> int:
        parent = self.parent.setdefault(item, item)
        if parent != item:
            parent = self.find(parent)
            self.parent[item] = parent
        return parent

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a == root_b:
            return
        # Keep real OSM nodes (ids >= 0) as roots where possible.
        if root_a < 0 <= root_b:
            root_a, root_b = root_b, root_a
        self.parent[root_b] = root_a


def build_rail_graph(
    osm: OsmData,
    config: TopologyConfig | None = None,
    *,
    project: Projector | None = None,
    source: str | None = None,
) -> RailGraph:
    """Build the simplified graph; counters go to ``metadata["build"]``.

    ``project`` maps lon/lat arrays to an ``(n, 2)`` array of metres and
    defaults to EPSG:2180 (needs pyproj).
    """
    config = config or TopologyConfig()
    project = project or to_epsg2180
    report: dict[str, Any] = defaultdict(int)

    graph = _segments(osm, project, config, report)
    report["raw_km"] = graph.total_m() / 1000.0
    report["segments"] = len(graph.edges)

    _contract(graph)
    union = _project_junctions(graph, config, report)
    _relabel(graph, union, report)
    _simplify(graph, config, report)
    for _ in range(config.max_rounds):
        union = _match_corridors(graph, config, report)
        if not union.parent:
            break
        _relabel(graph, union, report)
        _simplify(graph, config, report)
    _keep_largest_component(graph, report)

    metadata = {
        "source": source,
        "osm_timestamp": osm.timestamp,
        "attribution": ATTRIBUTION,
        "config": config.to_dict(),
        "build": dict(report),
    }
    return _to_rail_graph(graph, metadata)


def parse_maxspeed(value: str | None) -> float | None:
    """Leading number of an OSM ``maxspeed`` value in km/h, or ``None``."""
    if value is None:
        return None
    match = _SPEED.match(value)
    if match is None:
        return None
    speed = float(match.group(1))
    if match.group(2):
        speed *= 1.609344
    return speed if speed > 0 else None


def _segments(
    osm: OsmData, project: Projector, config: TopologyConfig, report: dict[str, Any]
) -> _Graph:
    graph = _Graph()
    ways = []
    for way in osm.ways:
        if config.gauges is not None and "gauge" in way.tags:
            gauges = {part.strip() for part in way.tags["gauge"].split(";")}
            if not gauges & set(config.gauges):
                report["ways_excluded_gauge"] += 1
                continue
        ways.append(way)
    used = sorted({node for way in ways for node in way.node_ids})
    lonlat = np.asarray([osm.nodes[node] for node in used], dtype=float).reshape(-1, 2)
    projected = np.asarray(project(lonlat[:, 0], lonlat[:, 1]), dtype=float).reshape(-1, 2)
    position = {node: index for index, node in enumerate(used)}
    for node, index in position.items():
        graph.xy[node] = projected[index]

    occurrences: dict[int, int] = defaultdict(int)
    for way in ways:
        for node in way.node_ids:
            occurrences[node] += 1
        occurrences[way.node_ids[0]] += 1
        occurrences[way.node_ids[-1]] += 1

    for way in ways:
        speed, electrified, tracks, refs = _way_attributes(way.tags, config, report)
        nodes = way.node_ids
        coords = projected[[position[node] for node in nodes]]
        cuts = [i for i, node in enumerate(nodes) if occurrences[node] >= 2]
        for start, end in zip(cuts[:-1], cuts[1:]):
            piece = coords[start : end + 1]
            if nodes[start] == nodes[end]:
                report["closed_ways_dropped"] += 1
                continue
            graph.add_edge(
                _Edge(
                    u=nodes[start],
                    v=nodes[end],
                    coords=piece,
                    length_m=_polyline_length(piece),
                    speed=speed,
                    tracks=tracks,
                    electrified=electrified,
                    refs=refs,
                )
            )
    report["ways"] = len(ways)
    report["dropped_vertices"] = osm.dropped_vertices
    return graph


def _way_attributes(
    tags: dict[str, str], config: TopologyConfig, report: dict[str, Any]
) -> tuple[float, bool, int, frozenset[str]]:
    speed = parse_maxspeed(tags.get("maxspeed"))
    if speed is None:
        if tags.get("usage") == "main":
            speed = config.maxspeed_main
            report["maxspeed_default_main"] += 1
        else:
            speed = config.maxspeed_branch
            report["maxspeed_default_branch"] += 1
    value = tags.get("electrified")
    if value is None:
        electrified = False
        report["electrified_default"] += 1
    else:
        electrified = value.strip().lower() not in _NOT_ELECTRIFIED
    tracks_tag = tags.get("tracks", "").strip()
    tracks = int(tracks_tag) if tracks_tag.isdigit() and int(tracks_tag) > 0 else 1
    refs = frozenset(
        part.strip() for part in tags.get("ref", "").split(";") if part.strip()
    )
    return speed, electrified, tracks, refs


def _contract(graph: _Graph) -> bool:
    """Merge the two edges at each degree-2 node; never creates loops."""
    changed = False
    work = [node for node in list(graph.incident) if len(graph.incident[node]) == 2]
    while work:
        node = work.pop()
        incident = graph.incident.get(node)
        if incident is None or len(incident) != 2:
            continue
        first, second = (graph.edges[eid] for eid in incident)
        if first.u == first.v or second.u == second.v:
            continue
        a = first.u if first.v == node else first.v
        b = second.v if second.u == node else second.u
        if a == b:
            continue  # parallel pair or balloon loop: leave to _merge_parallel
        head = first.coords if first.v == node else first.coords[::-1]
        tail = second.coords if second.u == node else second.coords[::-1]
        length = first.length_m + second.length_m
        if length > 0:
            speed = length / (first.length_m / first.speed + second.length_m / second.speed)
        else:
            speed = max(first.speed, second.speed)
        for eid in list(incident):
            graph.remove_edge(eid)
        graph.xy.pop(node, None)
        graph.add_edge(
            _Edge(
                u=a,
                v=b,
                coords=np.vstack([head, tail[1:]]),
                length_m=length,
                speed=speed,
                tracks=min(first.tracks, second.tracks),
                electrified=first.electrified and second.electrified,
                refs=first.refs | second.refs,
            )
        )
        changed = True
        work.extend(n for n in (a, b) if len(graph.incident.get(n, ())) == 2)
    return changed


def _project_junctions(
    graph: _Graph, config: TopologyConfig, report: dict[str, Any]
) -> _UnionFind:
    union = _UnionFind()
    if not graph.edges:
        return union
    edge_ids = list(graph.edges)
    samples = []
    owners = []
    for eid in edge_ids:
        points = _densify(graph.edges[eid].coords, config.sample_spacing_m)
        samples.append(points)
        owners.append(np.full(len(points), eid, dtype=np.int64))
    tree = cKDTree(np.vstack(samples))
    owner = np.concatenate(owners)
    radius = max(config.parallel_snap_m, config.gap_snap_m)

    splits: dict[int, list[tuple[float, np.ndarray, int]]] = defaultdict(list)
    for node in list(graph.incident):
        degree = graph.degree(node)
        if degree == 2:
            continue
        own = [graph.edges[eid] for eid in graph.incident[node]]
        refs = frozenset().union(*(edge.refs for edge in own))
        point = graph.xy[node]
        candidates = set(owner[tree.query_ball_point(point, radius)].tolist())
        for eid in candidates:
            edge = graph.edges[eid]
            if node in (edge.u, edge.v):
                continue
            same_line = bool(refs & edge.refs)
            limit = config.parallel_snap_m if same_line else 0.0
            if degree == 1:
                limit = max(limit, config.gap_snap_m)
            if limit <= 0.0:
                continue
            distance, along, foot, total = _project_point(point, edge.coords)
            if distance > limit:
                continue
            if along <= config.end_snap_m:
                union.union(node, edge.u)
                report["junction_end_joins"] += 1
            elif along >= total - config.end_snap_m:
                union.union(node, edge.v)
                report["junction_end_joins"] += 1
            else:
                splits[eid].append((along, foot, node))

    for eid, items in splits.items():
        edge = graph.remove_edge(eid)
        items.sort(key=lambda item: item[0])
        cuts: list[tuple[float, np.ndarray, list[int]]] = []
        for along, foot, node in items:
            if cuts and along - cuts[-1][0] <= config.end_snap_m:
                cuts[-1][2].append(node)
            else:
                cuts.append((along, foot, [node]))
        cumulative = _cumulative(edge.coords)
        total = cumulative[-1]
        scale = edge.length_m / total if total > 0 else 0.0
        previous_node, previous_along = edge.u, 0.0
        for along, foot, members in cuts:
            split_node = graph.new_node(foot)
            for member in members:
                union.union(member, split_node)
            _add_piece(graph, edge, cumulative, previous_along, along, previous_node, split_node, scale)
            previous_node, previous_along = split_node, along
            report["junction_splits"] += 1
        _add_piece(graph, edge, cumulative, previous_along, total, previous_node, edge.v, scale)
    return union


def _add_piece(
    graph: _Graph,
    edge: _Edge,
    cumulative: np.ndarray,
    start: float,
    end: float,
    u: int,
    v: int,
    scale: float,
) -> None:
    coords = _sub_polyline(edge.coords, cumulative, start, end)
    graph.add_edge(
        _Edge(
            u=u,
            v=v,
            coords=coords,
            length_m=(end - start) * scale,
            speed=edge.speed,
            tracks=edge.tracks,
            electrified=edge.electrified,
            refs=edge.refs,
        )
    )


def _simplify(graph: _Graph, config: TopologyConfig, report: dict[str, Any]) -> None:
    for _ in range(config.max_rounds):
        changed = _merge_parallel(graph, config, report)
        changed = _contract(graph) or changed
        report["rounds"] += 1
        if not changed:
            break


def _match_corridors(
    graph: _Graph, config: TopologyConfig, report: dict[str, Any]
) -> _UnionFind:
    """Join the ends of same-line edges that run side by side (step 5).

    Tracks of one line can reach a station at junctions that are hundreds of
    metres apart, too far for junction projection. Such edges still lie
    within ``parallel_snap_m`` of each other along most of their length; their
    ends are joined so that ``_merge_parallel`` can merge them.
    """
    union = _UnionFind()
    eids = list(graph.edges)
    if len(eids) < 2:
        return union
    spacing = 5.0 * config.sample_spacing_m
    samples = [_densify(graph.edges[eid].coords, config.sample_spacing_m) for eid in eids]
    tree = cKDTree(np.vstack(samples))
    owner = np.concatenate(
        [np.full(len(points), eid, dtype=np.int64) for eid, points in zip(eids, samples)]
    )

    def coverage(eid: int) -> dict[int, float]:
        points = _densify(graph.edges[eid].coords, spacing)
        hits: dict[int, int] = defaultdict(int)
        for neighbours in tree.query_ball_point(points, config.parallel_snap_m):
            for other in set(owner[neighbours].tolist()):
                if other != eid:
                    hits[other] += 1
        return {other: count / len(points) for other, count in hits.items()}

    covered = {eid: coverage(eid) for eid in eids}
    seen: set[tuple[int, int]] = set()
    for eid in eids:
        edge = graph.edges[eid]
        for other, share in covered[eid].items():
            pair = (min(eid, other), max(eid, other))
            if pair in seen or share < config.corridor_coverage:
                continue
            seen.add(pair)
            partner = graph.edges[other]
            if not edge.refs & partner.refs:
                continue
            if covered[other].get(eid, 0.0) < config.corridor_coverage:
                continue
            longest = max(edge.length_m, partner.length_m)
            if abs(edge.length_m - partner.length_m) > (
                config.parallel_length_tol * longest + 2.0 * config.parallel_snap_m
            ):
                continue
            limit = min(
                config.corridor_end_gap_m,
                max(100.0, config.corridor_end_gap_fraction * min(edge.length_m, partner.length_m)),
            )
            ends = _pair_ends(graph, edge, partner)
            if ends is None or max(gap for _, _, gap in ends) > limit:
                continue
            for a, b, gap in ends:
                if a != b:
                    union.union(a, b)
                    report["corridor_end_joins"] += 1
                    report["corridor_max_end_gap_m"] = max(
                        report["corridor_max_end_gap_m"], gap
                    )
    return union


def _pair_ends(
    graph: _Graph, first: _Edge, second: _Edge
) -> list[tuple[int, int, float]] | None:
    """Match the ends of two side-by-side edges by orientation."""

    def gap(a: int, b: int) -> float:
        return float(np.linalg.norm(graph.xy[a] - graph.xy[b]))

    same = gap(first.u, second.u) + gap(first.v, second.v)
    flipped = gap(first.u, second.v) + gap(first.v, second.u)
    if same <= flipped:
        pairs = [(first.u, second.u), (first.v, second.v)]
    else:
        pairs = [(first.u, second.v), (first.v, second.u)]
    if pairs[0][0] == pairs[1][0] or pairs[0][1] == pairs[1][1]:
        return None  # an edge whose ends would collapse into one node
    return [(a, b, gap(a, b)) for a, b in pairs]


def _relabel(graph: _Graph, union: _UnionFind, report: dict[str, Any]) -> None:
    """Collapse each union-find cluster to one node at its members' centroid."""
    members: dict[int, list[int]] = defaultdict(list)
    for node in list(graph.xy):
        if node in union.parent:
            members[union.find(node)].append(node)
    largest = 0.0
    for root, group in members.items():
        if len(group) < 2:
            continue
        real = [node for node in group if node >= 0] or group
        centroid = np.mean([graph.xy[node] for node in real], axis=0)
        largest = max(
            largest, max(float(np.linalg.norm(graph.xy[node] - centroid)) for node in group)
        )
        for node in group:
            if node == root:
                continue
            for eid in list(graph.incident.get(node, ())):
                edge = graph.edges[eid]
                graph.incident[node].discard(eid)
                if edge.u == node:
                    edge.u = root
                if edge.v == node:
                    edge.v = root
                graph.incident[root].add(eid)
            graph.incident.pop(node, None)
            graph.xy.pop(node, None)
        graph.xy[root] = centroid
    report["largest_cluster_radius_m"] = largest

    for eid, edge in list(graph.edges.items()):
        if edge.u == edge.v:
            graph.remove_edge(eid)
            report["loops_dropped"] += 1
            report["loops_dropped_km"] += edge.length_m / 1000.0


def _merge_parallel(graph: _Graph, config: TopologyConfig, report: dict[str, Any]) -> bool:
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for eid, edge in graph.edges.items():
        if edge.u != edge.v:
            groups[(min(edge.u, edge.v), max(edge.u, edge.v))].append(eid)
    changed = False
    slack = 2.0 * config.parallel_snap_m
    for (a, b), eids in groups.items():
        if len(eids) < 2:
            continue
        eids.sort(key=lambda eid: graph.edges[eid].length_m)
        buckets: list[list[int]] = []
        for eid in eids:
            edge = graph.edges[eid]
            for bucket in buckets:
                first = graph.edges[bucket[0]]
                longest = max(edge.length_m, first.length_m)
                if (first.refs & edge.refs or not (first.refs or edge.refs)) and abs(
                    edge.length_m - first.length_m
                ) <= config.parallel_length_tol * longest + slack:
                    bucket.append(eid)
                    break
            else:
                buckets.append([eid])
        for bucket in buckets:
            if len(bucket) < 2:
                continue
            edges = [graph.remove_edge(eid) for eid in bucket]
            base = edges[0]
            coords = base.coords if base.u == a else base.coords[::-1]
            graph.add_edge(
                _Edge(
                    u=a,
                    v=b,
                    coords=coords,
                    length_m=float(np.mean([edge.length_m for edge in edges])),
                    speed=max(edge.speed for edge in edges),
                    # Each separately mapped track adds one; a way that already
                    # carries tracks=k counts as k.
                    tracks=max(len(edges), max(edge.tracks for edge in edges)),
                    electrified=any(edge.electrified for edge in edges),
                    refs=frozenset().union(*(edge.refs for edge in edges)),
                )
            )
            report["parallel_merged"] += len(edges) - 1
            changed = True
    return changed


def _keep_largest_component(graph: _Graph, report: dict[str, Any]) -> None:
    nodes = list(graph.incident)
    if not nodes:
        return
    index = {node: i for i, node in enumerate(nodes)}
    eids = list(graph.edges)
    rows = [index[graph.edges[eid].u] for eid in eids]
    cols = [index[graph.edges[eid].v] for eid in eids]
    matrix = coo_matrix((np.ones(len(eids)), (rows, cols)), shape=(len(nodes), len(nodes)))
    count, labels = connected_components(matrix, directed=False)
    lengths = np.array([graph.edges[eid].length_m for eid in eids])
    km = np.bincount(labels[rows], weights=lengths, minlength=count) / 1000.0
    keep = int(np.argmax(km))
    report["components"] = int(count)
    report["dropped_components"] = int(count - 1)
    report["dropped_km"] = float(km.sum() - km[keep])
    for eid, row in zip(eids, rows):
        if labels[row] != keep:
            graph.remove_edge(eid)
    for node in [node for node in graph.xy if node not in graph.incident]:
        del graph.xy[node]


def _to_rail_graph(graph: _Graph, metadata: dict[str, Any]) -> RailGraph:
    nodes = sorted(graph.incident)
    index = {node: i for i, node in enumerate(nodes)}
    node_xy = np.asarray([graph.xy[node] for node in nodes], dtype=float).reshape(-1, 2)
    edges = sorted(
        graph.edges.values(), key=lambda edge: (index[edge.u], index[edge.v], edge.length_m)
    )
    geometry = []
    for edge in edges:
        coords = edge.coords.copy()
        coords[0] = node_xy[index[edge.u]]
        coords[-1] = node_xy[index[edge.v]]
        geometry.append(coords)
    return RailGraph(
        node_xy=node_xy,
        edge_u=[index[edge.u] for edge in edges],
        edge_v=[index[edge.v] for edge in edges],
        length_km=[edge.length_m / 1000.0 for edge in edges],
        maxspeed=[edge.speed for edge in edges],
        tracks=[edge.tracks for edge in edges],
        electrified=[edge.electrified for edge in edges],
        line_refs=[tuple(sorted(edge.refs)) for edge in edges],
        geometry=geometry,
        metadata=metadata,
        crs=CRS,
    )


def _cumulative(coords: np.ndarray) -> np.ndarray:
    steps = np.linalg.norm(np.diff(coords, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _polyline_length(coords: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(coords, axis=0), axis=1).sum())


def _densify(coords: np.ndarray, spacing: float) -> np.ndarray:
    steps = np.diff(coords, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    counts = np.maximum(1, np.ceil(lengths / spacing)).astype(np.int64)
    piece = np.repeat(np.arange(len(steps)), counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    fraction = (np.arange(counts.sum()) - starts + 1) / np.repeat(counts, counts)
    points = coords[piece] + fraction[:, None] * steps[piece]
    return np.vstack([coords[:1], points])


def _project_point(
    point: np.ndarray, coords: np.ndarray
) -> tuple[float, float, np.ndarray, float]:
    """Distance to the polyline, arc position of the foot, the foot, total length."""
    start = coords[:-1]
    steps = coords[1:] - start
    squared = np.einsum("ij,ij->i", steps, steps)
    t = np.einsum("ij,ij->i", point - start, steps) / np.where(squared > 0, squared, 1.0)
    t = np.clip(t, 0.0, 1.0)
    feet = start + t[:, None] * steps
    distances = np.linalg.norm(feet - point, axis=1)
    best = int(np.argmin(distances))
    lengths = np.sqrt(squared)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    along = float(cumulative[best] + t[best] * lengths[best])
    return float(distances[best]), along, feet[best], float(cumulative[-1])


def _point_at(coords: np.ndarray, cumulative: np.ndarray, along: float) -> np.ndarray:
    index = int(np.clip(np.searchsorted(cumulative, along, side="right") - 1, 0, len(coords) - 2))
    span = cumulative[index + 1] - cumulative[index]
    t = (along - cumulative[index]) / span if span > 0 else 0.0
    return coords[index] + t * (coords[index + 1] - coords[index])


def _sub_polyline(
    coords: np.ndarray, cumulative: np.ndarray, start: float, end: float
) -> np.ndarray:
    inner = coords[(cumulative > start) & (cumulative < end)]
    return np.vstack(
        [_point_at(coords, cumulative, start), inner, _point_at(coords, cumulative, end)]
    )
