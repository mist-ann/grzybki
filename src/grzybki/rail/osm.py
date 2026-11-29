"""Parse an Overpass JSON cache (``out geom``) into nodes and ways. No network."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OsmWay:
    id: int
    node_ids: tuple[int, ...]
    tags: dict[str, str]


@dataclass
class OsmData:
    nodes: dict[int, tuple[float, float]]
    """OSM node id -> (lon, lat) in degrees."""
    ways: list[OsmWay]
    timestamp: str | None = None
    dropped_vertices: int = 0
    """Way vertices skipped because the cache had no coordinates for them."""


def parse_overpass(payload: dict[str, Any]) -> OsmData:
    """Read ``way`` elements with ``nodes`` and ``geometry``.

    Coordinates come from each way's ``geometry`` (``out geom``) or from
    ``node`` elements, if the cache has them. Vertices without coordinates are
    dropped; ways left with fewer than two vertices are skipped.
    """
    nodes: dict[int, tuple[float, float]] = {}
    raw_ways: list[dict[str, Any]] = []
    for element in payload.get("elements", []):
        kind = element.get("type")
        if kind == "node" and "lon" in element and "lat" in element:
            nodes[int(element["id"])] = (float(element["lon"]), float(element["lat"]))
        elif kind == "way":
            raw_ways.append(element)

    for element in raw_ways:
        node_ids = element.get("nodes") or []
        geometry = element.get("geometry") or []
        if len(geometry) == len(node_ids):
            for node_id, point in zip(node_ids, geometry):
                if point and "lon" in point and "lat" in point:
                    nodes.setdefault(int(node_id), (float(point["lon"]), float(point["lat"])))

    ways: list[OsmWay] = []
    dropped = 0
    for element in raw_ways:
        kept = []
        for node_id in element.get("nodes") or []:
            node_id = int(node_id)
            if node_id in nodes:
                if not kept or kept[-1] != node_id:
                    kept.append(node_id)
            else:
                dropped += 1
        if len(kept) < 2:
            continue
        tags = {str(k): str(v) for k, v in (element.get("tags") or {}).items()}
        ways.append(OsmWay(id=int(element["id"]), node_ids=tuple(kept), tags=tags))

    timestamp = (payload.get("osm3s") or {}).get("timestamp_osm_base")
    return OsmData(nodes=nodes, ways=ways, timestamp=timestamp, dropped_vertices=dropped)


def load_overpass(path: str | Path) -> OsmData:
    with Path(path).open("r", encoding="utf-8") as handle:
        return parse_overpass(json.load(handle))
