#!/usr/bin/env python3
"""Build the topological Polish rail graph from the cached Overpass download.

Reads the cache written by ``scripts/fetch_osm_rail.py`` (no network access)
and writes ``<out>.npz`` and ``<out>.json``. Needs pyproj (``grzybki[geo]``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import dijkstra

from grzybki.rail import TopologyConfig, build_rail_graph, load_overpass, to_epsg2180

# Sanity check from docs/real_network_notes.md: rail distance between the two main
# stations is about 290 km. Coordinates are approximate station positions.
CHECK_FROM = ("Warszawa Centralna", 21.0030, 52.2288)
CHECK_TO = ("Kraków Główny", 19.9474, 50.0681)
CHECK_KM = 290.0
CHECK_TOLERANCE = 0.10


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cache", type=Path, default=Path("data/reference/osm_rail_poland.json")
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/reference/rail_graph_pl"),
        help="output prefix; writes <out>.npz and <out>.json",
    )
    defaults = TopologyConfig()
    parser.add_argument("--parallel-snap-m", type=float, default=defaults.parallel_snap_m)
    parser.add_argument("--gap-snap-m", type=float, default=defaults.gap_snap_m)
    parser.add_argument(
        "--all-gauges",
        action="store_true",
        help="keep broad-gauge-only lines (default: standard gauge only)",
    )
    args = parser.parse_args()

    if not args.cache.exists():
        print(
            f"error: {args.cache} not found; run scripts/fetch_osm_rail.py first",
            file=sys.stderr,
        )
        return 1

    config = TopologyConfig(
        parallel_snap_m=args.parallel_snap_m,
        gap_snap_m=args.gap_snap_m,
        gauges=None if args.all_gauges else defaults.gauges,
    )
    started = time.perf_counter()
    osm = load_overpass(args.cache)
    graph = build_rail_graph(osm, config, source=str(args.cache))
    elapsed = time.perf_counter() - started
    npz_path, json_path = graph.save(args.out)

    print(f"built in {elapsed:.1f} s from {len(osm.ways)} ways (OSM {osm.timestamp})")
    print(json.dumps(graph.summary(), indent=2))
    print("build report:")
    print(json.dumps(graph.metadata["build"], indent=2))

    ends = to_epsg2180(
        np.array([CHECK_FROM[1], CHECK_TO[1]]), np.array([CHECK_FROM[2], CHECK_TO[2]])
    )
    nodes = [graph.nearest_node(x, y) for x, y in ends]
    distance = dijkstra(graph.to_csr("length_km"), indices=nodes[0][0])[nodes[1][0]]
    low, high = CHECK_KM * (1 - CHECK_TOLERANCE), CHECK_KM * (1 + CHECK_TOLERANCE)
    status = "ok" if low <= distance <= high else "WARNING: outside expected range"
    print(
        f"check: {CHECK_FROM[0]} -> {CHECK_TO[0]} = {distance:.0f} km "
        f"(expected {low:.0f}-{high:.0f} km; snapped "
        f"{nodes[0][1]:.0f} m / {nodes[1][1]:.0f} m) {status}"
    )
    print(f"wrote {npz_path} and {json_path}")
    print(graph.metadata["attribution"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
