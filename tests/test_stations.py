from pathlib import Path

import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra

from grzybki.problem import Instance
from grzybki.rail import RailGraph
from grzybki.rail.demand import haversine_km, instance_demand
from grzybki.rail.stations import (
    Station,
    parse_stations,
    pick_main_station,
    snap_points,
    split_edge,
)


def station(name: str, lon: float, lat: float, kind: str = "station") -> Station:
    return Station(osm_id=f"node/{abs(hash(name)) % 10**6}", name=name, lon=lon, lat=lat, kind=kind, tags={})


def test_parse_stations_filters_and_reads_centres() -> None:
    payload = {
        "elements": [
            {"type": "node", "id": 1, "lon": 21.0, "lat": 52.2, "tags": {"railway": "station", "name": "A"}},
            {"type": "way", "id": 2, "center": {"lon": 19.9, "lat": 50.0}, "tags": {"railway": "halt", "name": "B"}},
            {"type": "node", "id": 3, "lon": 21.0, "lat": 52.2, "tags": {"railway": "station", "station": "subway", "name": "Metro"}},
            {"type": "node", "id": 4, "lon": 21.0, "lat": 52.2, "tags": {"railway": "station"}},
            {"type": "relation", "id": 5, "tags": {"railway": "station", "name": "No position"}},
        ]
    }
    stations = parse_stations(payload)
    assert [(s.osm_id, s.name, s.kind) for s in stations] == [
        ("node/1", "A", "station"),
        ("way/2", "B", "halt"),
    ]
    assert (stations[1].lon, stations[1].lat) == (19.9, 50.0)


def test_pick_main_station_order() -> None:
    stations = [
        station("Kraków Płaszów", 19.99, 50.03),
        station("Kraków Główny", 19.947, 50.068),
        station("Kraków Główny Zachód", 19.945, 50.067, kind="halt"),
        station("Lodz Kaliska", 19.43, 51.76),
        station("Łódź Fabryczna", 19.47, 51.77),
        station("Gliwice Łabędy", 18.59, 50.34),
        station("Gliwice", 18.67, 50.30),
        station("Kielce Herby", 20.60, 50.90),
        station("Far Away", 15.0, 54.0),
    ]
    none = {}
    assert pick_main_station("Kraków", 19.94, 50.06, stations, overrides=none).name == "Kraków Główny"
    # Diacritics are ignored; overrides win over the heuristic.
    assert pick_main_station("Lodz", 19.45, 51.76, stations, overrides=none).name == "Lodz Kaliska"
    assert pick_main_station("Łódź", 19.45, 51.76, stations).name == "Łódź Fabryczna"
    assert pick_main_station("Gliwice", 18.67, 50.29, stations, overrides=none).name == "Gliwice"
    assert pick_main_station("Kielce", 20.63, 50.87, stations, overrides=none).name == "Kielce Herby"
    with pytest.raises(LookupError):
        pick_main_station("Nowhere", 22.0, 49.0, stations, overrides=none)
    with pytest.raises(LookupError):
        pick_main_station("Kraków", 19.94, 50.06, stations, overrides={"Kraków": "Kraków Missing"})


def line_graph() -> RailGraph:
    # 0 --(10 km straight)-- 1 --(5 km)-- 2
    return RailGraph(
        node_xy=[[0, 0], [10000, 0], [10000, 5000]],
        edge_u=[0, 1],
        edge_v=[1, 2],
        length_km=[10.0, 5.0],
        maxspeed=[120, 80],
        tracks=[2, 1],
        electrified=[True, False],
        line_refs=[("1",), ("2",)],
        geometry=[[[0, 0], [10000, 0]], [[10000, 0], [10000, 5000]]],
    )


def test_split_edge_preserves_length_and_attributes() -> None:
    graph, node = split_edge(line_graph(), 0, 2500.0, np.array([2500.0, 0.0]))
    assert node == 3
    assert graph.total_km == pytest.approx(15.0)
    new = [i for i in range(graph.edge_count) if node in (graph.edge_u[i], graph.edge_v[i])]
    assert sorted(graph.length_km[new]) == pytest.approx([2.5, 7.5])
    assert all(graph.maxspeed[i] == 120 and graph.tracks[i] == 2 for i in new)
    distances = dijkstra(graph.to_csr(), indices=0)
    assert distances[node] == pytest.approx(2.5)
    assert distances[2] == pytest.approx(15.0)


def test_snap_points_reuses_nodes_or_splits_edges() -> None:
    points = np.array([[200.0, 300.0], [4000.0, 120.0], [10000.0, 4900.0]])
    snap = snap_points(line_graph(), points, node_radius_m=500.0)
    assert snap.nodes[0] == 0 and not snap.split[0]
    assert snap.split.tolist() == [False, True, False]
    assert snap.nodes[2] == 2
    assert snap.distance_m[1] == pytest.approx(120.0)
    assert snap.graph.node_count == 4
    assert np.allclose(snap.graph.node_xy[snap.nodes[1]], [4000.0, 0.0])
    distances = dijkstra(snap.graph.to_csr(), indices=snap.nodes[1])
    assert distances[0] == pytest.approx(4.0)
    assert distances[2] == pytest.approx(11.0)


INSTANCES = Path(__file__).resolve().parents[1] / "data" / "instances"


@pytest.mark.parametrize("size", [15, 30])
def test_station_instances_load_offline(size: int) -> None:
    instance = Instance.from_json(INSTANCES / f"poland_stations_{size}.json")
    cities = Instance.from_json(INSTANCES / f"poland_{size}.json")
    metadata = instance.metadata
    assert instance.n == size
    assert metadata["city"] == cities.names
    assert len(metadata["population"]) == size
    assert all(population > 0 for population in metadata["population"])
    assert all(station_id.split("/")[0] in {"node", "way", "relation"} for station_id in metadata["station_id"])
    assert len(set(instance.names)) == size
    # Each station lies within 15 km of its city's centre.
    for station, city in zip(instance.terminals, cities.terminals):
        assert haversine_km([station.lon, city.lon], [station.lat, city.lat])[0, 1] < 15.0
    demand = instance_demand(instance)
    assert demand.sum() == pytest.approx(1.0)


def test_station_instance_15_is_prefix_of_30() -> None:
    small = Instance.from_json(INSTANCES / "poland_stations_15.json")
    large = Instance.from_json(INSTANCES / "poland_stations_30.json")
    assert small.to_dict()["terminals"] == large.to_dict()["terminals"][:15]
    for key in ("city", "population", "station_id"):
        assert small.metadata[key] == large.metadata[key][:15]
