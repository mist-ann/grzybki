"""Real rail network data: OSM parsing, the topological rail graph, stations
and origin–destination demand."""

from .demand import gravity_demand, haversine_km, instance_demand, uniform_demand
from .graph import CRS, RailGraph, to_epsg2180
from .osm import OsmData, OsmWay, load_overpass, parse_overpass
from .stations import (
    MAIN_STATIONS,
    SnapResult,
    Station,
    load_stations,
    parse_stations,
    pick_main_station,
    snap_points,
    split_edge,
)
from .topology import TopologyConfig, build_rail_graph, parse_maxspeed

__all__ = [
    "CRS",
    "MAIN_STATIONS",
    "OsmData",
    "OsmWay",
    "RailGraph",
    "SnapResult",
    "Station",
    "TopologyConfig",
    "build_rail_graph",
    "gravity_demand",
    "haversine_km",
    "instance_demand",
    "load_overpass",
    "load_stations",
    "parse_maxspeed",
    "parse_overpass",
    "parse_stations",
    "pick_main_station",
    "snap_points",
    "split_edge",
    "to_epsg2180",
    "uniform_demand",
]
