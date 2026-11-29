#!/usr/bin/env python3
"""Build station instances (poland_stations_<n>.json) from the Phase 1 city sets.

Each Phase 1 city (``data/instances/poland_<n>.json``) is replaced by its main
railway station from the OSM station cache (``scripts/fetch_osm_stations.py``).
City populations come from the GeoNames dump cached by
``scripts/fetch_poland_cities.py``. Both caches must already exist; this
script makes no network requests.

Terminal order follows the city ranking, so ``poland_stations_15`` is a prefix
of ``poland_stations_30``. ``metadata.city``, ``metadata.population`` and
``metadata.station_id`` hold one value per terminal, in terminal order.

If the rail graph exists (``scripts/build_rail_graph.py``), every station is
also snapped to it and the snap distances are reported.
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from grzybki.problem.instance import Instance, Terminal
from grzybki.rail.stations import load_stations, pick_main_station

SCRIPTS = Path(__file__).resolve().parent
OSM_ATTRIBUTION = "© OpenStreetMap contributors, ODbL 1.0"
GEONAMES_ATTRIBUTION = "GeoNames, CC BY 4.0"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def city_populations(cities: Instance, geonames: Path) -> list[int]:
    """GeoNames population of each city, matched by name and position."""
    ranked = load_script("fetch_poland_cities").load_ranked(geonames)
    populations = []
    for terminal in cities.terminals:
        matches = [
            row
            for row in ranked
            if row["name"] == terminal.name
            and abs(row["lon"] - terminal.lon) < 0.05
            and abs(row["lat"] - terminal.lat) < 0.05
        ]
        if not matches:
            raise LookupError(f"{terminal.name} not found in {geonames}")
        populations.append(int(max(row["population"] for row in matches)))
    return populations


def build_instance(
    size: int,
    cities: Instance,
    stations_path: Path,
    geonames: Path,
) -> Instance:
    stations = load_stations(stations_path)
    with stations_path.open("r", encoding="utf-8") as handle:
        osm_timestamp = (json.load(handle).get("osm3s") or {}).get("timestamp_osm_base")
    chosen = [
        pick_main_station(t.name, t.lon, t.lat, stations) for t in cities.terminals
    ]
    retrieved = dt.date.fromtimestamp(geonames.stat().st_mtime).isoformat()
    return Instance(
        name=f"poland_stations_{size}",
        description=(
            f"Main railway stations of the {size} largest Polish cities "
            f"(the cities of {cities.name})."
        ),
        source=(
            f"Stations: OpenStreetMap railway=station via Overpass "
            f"(OSM data {osm_timestamp}). Populations: GeoNames Poland dump, "
            f"retrieved {retrieved}. See docs/data.md."
        ),
        license=(
            f"Station coordinates {OSM_ATTRIBUTION}; populations "
            f"{GEONAMES_ATTRIBUTION}. Attribution required."
        ),
        crs="EPSG:4326",
        terminals=[
            Terminal(name=s.name, lon=round(s.lon, 5), lat=round(s.lat, 5)) for s in chosen
        ],
        metadata={
            "generator": "build_station_instance",
            "cities_instance": cities.name,
            "city": cities.names,
            "population": city_populations(cities, geonames),
            "station_id": [s.osm_id for s in chosen],
            "selection": (
                "Main station per city from grzybki.rail.stations.MAIN_STATIONS, "
                "else a 'Główny/Główna' or same-name station within 15 km."
            ),
            "population_source": f"GeoNames PL.zip, retrieved {retrieved}",
            "station_source": f"OpenStreetMap, data timestamp {osm_timestamp}",
            "notes": "Per-terminal lists (city, population, station_id) follow terminal order.",
        },
    )


def report_snapping(instance: Instance, rail_graph: Path) -> None:
    from scipy.sparse.csgraph import dijkstra

    from grzybki.rail import RailGraph, to_epsg2180
    from grzybki.rail.stations import snap_points

    graph = RailGraph.load(rail_graph)
    lonlat = instance.lonlat
    snap = snap_points(graph, to_epsg2180(lonlat[:, 0], lonlat[:, 1]))
    for terminal, distance, split in zip(instance.terminals, snap.distance_m, snap.split):
        how = "split edge" if split else "node"
        print(f"  {terminal.name:28s} {distance:6.0f} m ({how})")
    names = instance.names
    if "Warszawa Centralna" in names and "Kraków Główny" in names:
        a, b = names.index("Warszawa Centralna"), names.index("Kraków Główny")
        km = dijkstra(snap.graph.to_csr("length_km"), indices=snap.nodes[a])[snap.nodes[b]]
        print(f"  check: Warszawa Centralna -> Kraków Główny = {km:.0f} km (expected ~290)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[15, 30])
    parser.add_argument("--cities-dir", type=Path, default=Path("data/instances"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/instances"))
    parser.add_argument(
        "--stations", type=Path, default=Path("data/reference/osm_stations_poland.json")
    )
    parser.add_argument(
        "--geonames", type=Path, default=Path("data/reference/geonames_PL.zip")
    )
    parser.add_argument(
        "--rail-graph", type=Path, default=Path("data/reference/rail_graph_pl")
    )
    args = parser.parse_args()

    for path, script in [
        (args.stations, "scripts/fetch_osm_stations.py"),
        (args.geonames, "scripts/fetch_poland_cities.py"),
    ]:
        if not path.exists():
            print(f"error: {path} not found; run {script} first", file=sys.stderr)
            return 1

    has_graph = args.rail_graph.with_name(args.rail_graph.name + ".npz").exists()
    for size in args.sizes:
        cities = Instance.from_json(args.cities_dir / f"poland_{size}.json")
        instance = build_instance(size, cities, args.stations, args.geonames)
        out = args.out_dir / f"{instance.name}.json"
        instance.save(out)
        print(f"wrote {out}")
        for city, terminal, population in zip(
            instance.metadata["city"], instance.terminals, instance.metadata["population"]
        ):
            print(f"  {city:16s} -> {terminal.name:28s} pop {population:>9,d}")
        if has_graph:
            print(f"snapping {instance.name} to {args.rail_graph}:")
            report_snapping(instance, args.rail_graph)
    if not has_graph:
        print("rail graph not found; skipped snapping check")
    print(OSM_ATTRIBUTION, "|", GEONAMES_ATTRIBUTION)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
