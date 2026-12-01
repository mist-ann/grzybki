"""Railway stations: parse the OSM cache, pick main stations, snap to the graph."""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .graph import RailGraph

# Values of OSM ``station=*`` that are not mainline rail.
NON_RAIL_STATION_TYPES = frozenset(
    {"subway", "light_rail", "monorail", "funicular", "miniature", "tram"}
)

# Main station per original city (instance spelling -> OSM station name). Used
# before the name heuristic in ``pick_main_station``. Where a city has several
# large stations, the one with most long-distance services is chosen.
MAIN_STATIONS: dict[str, str] = {
    "Warsaw": "Warszawa Centralna",
    "Kraków": "Kraków Główny",
    "Wrocław": "Wrocław Główny",
    "Łódź": "Łódź Fabryczna",
    "Poznań": "Poznań Główny",
    "Gdańsk": "Gdańsk Główny",
    "Szczecin": "Szczecin Główny",
    "Lublin": "Lublin Główny",
    "Bydgoszcz": "Bydgoszcz Główna",
    "Białystok": "Białystok",
    "Katowice": "Katowice",
    "Gdynia": "Gdynia Główna",
    "Częstochowa": "Częstochowa",
    "Sosnowiec": "Sosnowiec Główny",
    "Radom": "Radom Główny",
    "Gliwice": "Gliwice",
    "Rzeszów": "Rzeszów Główny",
    "Toruń": "Toruń Główny",
    "Kielce": "Kielce Główne",
    "Zabrze": "Zabrze",
    "Bytom": "Bytom",
    "Bielsko-Biala": "Bielsko-Biała Główna",
    "Olsztyn": "Olsztyn Główny",
    # "Ruda Śląska" itself is only a halt; Ruda Chebzie is the city's main station.
    "Ruda Śląska": "Ruda Chebzie",
    "Rybnik": "Rybnik",
    "Tychy": "Tychy",
    "Opole": "Opole Główne",
    "Elbląg": "Elbląg",
    "Płock": "Płock",
    "Wałbrzych": "Wałbrzych Miasto",
}


@dataclass(frozen=True)
class Station:
    osm_id: str
    """``node/123``, ``way/456`` or ``relation/789``."""
    name: str
    lon: float
    lat: float
    kind: str
    """OSM ``railway=*`` value: ``station`` or ``halt``."""
    tags: dict[str, str]


def parse_stations(payload: dict[str, Any]) -> list[Station]:
    """Named mainline stations and halts from an Overpass ``out center`` reply."""
    stations: list[Station] = []
    for element in payload.get("elements", []):
        tags = {str(k): str(v) for k, v in (element.get("tags") or {}).items()}
        kind = tags.get("railway")
        if kind not in {"station", "halt"} or not tags.get("name"):
            continue
        if tags.get("station") in NON_RAIL_STATION_TYPES:
            continue
        if "lon" in element and "lat" in element:
            lon, lat = element["lon"], element["lat"]
        elif element.get("center"):
            lon, lat = element["center"]["lon"], element["center"]["lat"]
        else:
            continue
        stations.append(
            Station(
                osm_id=f"{element['type']}/{element['id']}",
                name=tags["name"],
                lon=float(lon),
                lat=float(lat),
                kind=kind,
                tags=tags,
            )
        )
    return stations


def load_stations(path: str | Path) -> list[Station]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return parse_stations(json.load(handle))


def pick_main_station(
    city: str,
    lon: float,
    lat: float,
    stations: Sequence[Station],
    *,
    radius_km: float = 15.0,
    overrides: dict[str, str] | None = None,
) -> Station:
    """Choose the main station of ``city`` among stations within ``radius_km``.

    Order: the ``overrides`` name (default ``MAIN_STATIONS``); a station named
    ``"<city> Główny/Główna/Główne"``; a station named exactly ``city``; the
    nearest station whose name starts with ``city``. Names are compared without
    diacritics. Raises ``LookupError`` if nothing matches.
    """
    overrides = MAIN_STATIONS if overrides is None else overrides
    nearby = sorted(
        (
            (_distance_km(lon, lat, station.lon, station.lat), station)
            for station in stations
        ),
        key=lambda item: item[0],
    )
    nearby = [(d, s) for d, s in nearby if d <= radius_km and s.kind == "station"]
    wanted = overrides.get(city)
    if wanted is not None:
        for _, station in nearby:
            if station.name == wanted:
                return station
        raise LookupError(f"no station named {wanted!r} within {radius_km} km of {city}")

    key = _fold(city)
    for _, station in nearby:
        name = _fold(station.name)
        if name.startswith(key + " glown"):
            return station
    for _, station in nearby:
        if _fold(station.name) == key:
            return station
    for _, station in nearby:
        if _fold(station.name).startswith(key):
            return station
    raise LookupError(f"no station matching {city!r} within {radius_km} km")


@dataclass
class SnapResult:
    graph: RailGraph
    """The input graph, plus a node for each point that split an edge."""
    nodes: np.ndarray
    """Graph node index per point."""
    distance_m: np.ndarray
    """Distance from each point to its node."""
    split: np.ndarray
    """True where the point split an edge instead of reusing a node."""


def snap_points(
    graph: RailGraph, xy: np.ndarray, *, node_radius_m: float = 500.0
) -> SnapResult:
    """Attach points (EPSG:2180 metres) to the graph.

    A point reuses the nearest node if it is within ``node_radius_m``;
    otherwise the nearest edge is split at the foot of the perpendicular and a
    new node is inserted. Edge length is shared between the two halves in
    proportion to the geometry.
    """
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    nodes = np.zeros(len(xy), dtype=np.int64)
    distance = np.zeros(len(xy))
    split = np.zeros(len(xy), dtype=bool)
    for index, point in enumerate(xy):
        node, node_distance = graph.nearest_node(*point)
        if node_distance <= node_radius_m:
            nodes[index], distance[index] = node, node_distance
            continue
        edge, along, foot, edge_distance = _nearest_edge(graph, point)
        if edge_distance >= node_distance:
            nodes[index], distance[index] = node, node_distance
            continue
        graph, new_node = split_edge(graph, edge, along, foot)
        nodes[index], distance[index], split[index] = new_node, edge_distance, True
    return SnapResult(graph=graph, nodes=nodes, distance_m=distance, split=split)


def split_edge(
    graph: RailGraph, edge: int, along_m: float, point: np.ndarray
) -> tuple[RailGraph, int]:
    """New graph with ``edge`` split at arc position ``along_m`` of its geometry."""
    coords = graph.geometry[edge]
    cumulative = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))])
    total = float(cumulative[-1])
    fraction = along_m / total if total > 0 else 0.5
    inner = cumulative > along_m
    first = np.vstack([coords[cumulative < along_m], point])
    second = np.vstack([point, coords[inner]])
    new_node = graph.node_count
    keep = [i for i in range(graph.edge_count) if i != edge]

    def pick(values: np.ndarray, *extra: Any) -> np.ndarray:
        return np.concatenate([values[keep], np.asarray(extra, dtype=values.dtype)])

    split = RailGraph(
        node_xy=np.vstack([graph.node_xy, point]),
        edge_u=pick(graph.edge_u, graph.edge_u[edge], new_node),
        edge_v=pick(graph.edge_v, new_node, graph.edge_v[edge]),
        length_km=pick(
            graph.length_km,
            graph.length_km[edge] * fraction,
            graph.length_km[edge] * (1.0 - fraction),
        ),
        maxspeed=pick(graph.maxspeed, graph.maxspeed[edge], graph.maxspeed[edge]),
        tracks=pick(graph.tracks, graph.tracks[edge], graph.tracks[edge]),
        electrified=pick(graph.electrified, graph.electrified[edge], graph.electrified[edge]),
        line_refs=[graph.line_refs[i] for i in keep] + [graph.line_refs[edge]] * 2,
        geometry=[graph.geometry[i] for i in keep] + [first, second],
        metadata=graph.metadata,
        crs=graph.crs,
    )
    return split, new_node


def _nearest_edge(graph: RailGraph, point: np.ndarray) -> tuple[int, float, np.ndarray, float]:
    """Edge index, arc position, foot point and distance of the closest edge."""
    best: tuple[int, float, np.ndarray, float] | None = None
    for edge in _candidate_edges(graph, point):
        coords = graph.geometry[edge]
        start = coords[:-1]
        steps = coords[1:] - start
        squared = np.einsum("ij,ij->i", steps, steps)
        t = np.clip(
            np.einsum("ij,ij->i", point - start, steps) / np.where(squared > 0, squared, 1.0),
            0.0,
            1.0,
        )
        feet = start + t[:, None] * steps
        distances = np.linalg.norm(feet - point, axis=1)
        piece = int(np.argmin(distances))
        if best is None or distances[piece] < best[3]:
            lengths = np.sqrt(squared)
            along = float(lengths[:piece].sum() + t[piece] * lengths[piece])
            best = (edge, along, feet[piece], float(distances[piece]))
    if best is None:
        raise ValueError("graph has no edges")
    return best


def _candidate_edges(graph: RailGraph, point: np.ndarray, count: int = 64) -> Iterable[int]:
    vertices = np.vstack(graph.geometry)
    owners = np.repeat(np.arange(graph.edge_count), [len(g) for g in graph.geometry])
    k = min(count, len(vertices))
    _, index = cKDTree(vertices).query(point, k=k)
    candidates = set(owners[np.atleast_1d(index)].tolist())
    # A long straight piece can be closer than any of its vertices; include
    # every edge whose bounding box is within the k-th vertex distance.
    reach = float(np.linalg.norm(vertices[np.atleast_1d(index)[-1]] - point))
    for edge, coords in enumerate(graph.geometry):
        low, high = coords.min(axis=0) - reach, coords.max(axis=0) + reach
        if np.all(point >= low) and np.all(point <= high):
            candidates.add(edge)
    return sorted(candidates)


def _distance_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((phi2 - phi1) / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0088 * math.asin(math.sqrt(min(1.0, a)))


def _fold(text: str) -> str:
    """Lowercase without diacritics (``ł`` -> ``l``)."""
    text = text.replace("ł", "l").replace("Ł", "L")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower().strip()
