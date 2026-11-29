import numpy as np
import pytest
from scipy.sparse.csgraph import dijkstra

from grzybki.rail import (
    RailGraph,
    TopologyConfig,
    build_rail_graph,
    parse_maxspeed,
    parse_overpass,
)


def metres(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Toy projector: the toy caches store metres in lon/lat."""
    return np.column_stack([lon, lat])


def cache(nodes: dict[int, tuple[float, float]], ways: list[tuple[list[int], dict]]) -> dict:
    elements = []
    for index, (node_ids, tags) in enumerate(ways, start=1):
        elements.append(
            {
                "type": "way",
                "id": index,
                "nodes": node_ids,
                "geometry": [{"lon": nodes[n][0], "lat": nodes[n][1]} for n in node_ids],
                "tags": {
                    key: value
                    for key, value in {
                        "usage": "main",
                        "maxspeed": "100",
                        "electrified": "contact_line",
                        **tags,
                    }.items()
                    if value is not None
                },
            }
        )
    return {"osm3s": {"timestamp_osm_base": "2026-11-15T00:00:00Z"}, "elements": elements}


def build(nodes, ways, **config) -> RailGraph:
    osm = parse_overpass(cache(nodes, ways))
    return build_rail_graph(osm, TopologyConfig(**config), project=metres)


def components(graph: RailGraph) -> int:
    return int(graph.metadata["build"]["components"])


def test_parse_overpass_reads_geometry_and_node_elements() -> None:
    payload = {
        "osm3s": {"timestamp_osm_base": "2026-11-15T00:00:00Z"},
        "elements": [
            {"type": "node", "id": 9, "lon": 3.0, "lat": 3.0},
            {
                "type": "way",
                "id": 1,
                "nodes": [1, 2, 2, 7, 9],
                "geometry": [
                    {"lon": 0.0, "lat": 0.0},
                    {"lon": 1.0, "lat": 0.0},
                    {"lon": 1.0, "lat": 0.0},
                    None,
                    {"lon": 3.0, "lat": 3.0},
                ],
                "tags": {"ref": "1"},
            },
            {"type": "way", "id": 2, "nodes": [7], "geometry": [None]},
        ],
    }
    osm = parse_overpass(payload)
    assert osm.timestamp == "2026-11-15T00:00:00Z"
    assert len(osm.ways) == 1
    assert osm.ways[0].node_ids == (1, 2, 9)  # duplicate dropped, 7 has no coordinates
    assert osm.dropped_vertices == 2
    assert osm.nodes[9] == (3.0, 3.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("120", 120.0), ("80;60", 80.0), ("100 mph", 160.9344), ("none", None), ("0", None), (None, None)],
)
def test_parse_maxspeed(value, expected) -> None:
    if expected is None:
        assert parse_maxspeed(value) is None
    else:
        assert parse_maxspeed(value) == pytest.approx(expected)


def test_splits_ways_at_junctions() -> None:
    nodes = {1: (0, 0), 2: (1000, 0), 3: (2000, 0), 4: (1000, 1000)}
    graph = build(nodes, [([1, 2, 3], {"ref": "1"}), ([2, 4], {"ref": "2"})])
    assert graph.node_count == 4
    assert graph.edge_count == 3
    assert sorted(graph.length_km) == pytest.approx([1.0, 1.0, 1.0])
    junction, _ = graph.nearest_node(1000, 0)
    assert np.sum(graph.edge_u == junction) + np.sum(graph.edge_v == junction) == 3


def test_contracts_degree_two_nodes_with_harmonic_speed() -> None:
    nodes = {1: (0, 0), 2: (1000, 0), 3: (3000, 0)}
    graph = build(
        nodes,
        [
            ([1, 2], {"ref": "1", "maxspeed": "100"}),
            ([2, 3], {"ref": "1a", "maxspeed": "50", "electrified": "no"}),
        ],
    )
    assert graph.edge_count == 1
    assert graph.length_km[0] == pytest.approx(3.0)
    assert graph.maxspeed[0] == pytest.approx(3.0 / (1.0 / 100 + 2.0 / 50))
    assert not graph.electrified[0]
    assert graph.line_refs[0] == ("1", "1a")
    assert graph.geometry[0].shape == (3, 2)


def test_merges_parallel_tracks_sharing_both_ends() -> None:
    nodes = {1: (0, 0), 2: (5000, 0), 3: (2500, 8)}
    graph = build(nodes, [([1, 2], {"ref": "1"}), ([1, 3, 2], {"ref": "1"})])
    assert graph.edge_count == 1
    assert graph.tracks[0] == 2
    assert graph.length_km[0] == pytest.approx(5.0, abs=0.01)


def test_projects_junction_onto_parallel_track() -> None:
    # Two tracks of line 1, 6 m apart; a branch joins only the southern one.
    nodes = {
        1: (0, 0), 2: (5000, 0), 3: (10000, 0),
        11: (0, 6), 12: (10000, 6),
        20: (5000, -3000),
    }
    graph = build(
        nodes,
        [
            ([1, 2, 3], {"ref": "1"}),
            ([11, 12], {"ref": "1"}),
            ([2, 20], {"ref": "1", "usage": "branch"}),
        ],
    )
    assert components(graph) == 1
    assert graph.edge_count == 3
    assert graph.total_km == pytest.approx(13.0, abs=0.02)
    assert sorted(graph.tracks.tolist()) == [1, 2, 2]
    assert graph.metadata["build"]["junction_splits"] >= 1


def test_does_not_join_crossing_lines_with_other_refs() -> None:
    # Line 9 passes 5 m from a junction of line 1 without a shared node (bridge).
    nodes = {1: (0, 0), 2: (1000, 0), 3: (2000, 0), 4: (500, -1000), 31: (1005, -3000), 32: (1005, 3000)}
    graph = build(
        nodes,
        [([1, 2, 3], {"ref": "1"}), ([2, 4], {"ref": "1"}), ([31, 32], {"ref": "9"})],
    )
    assert components(graph) == 2
    assert graph.total_km == pytest.approx(6.0)  # line 9 is the larger component


def test_dead_end_closes_small_gap_to_any_line() -> None:
    nodes = {1: (0, 0), 2: (2000, 0), 3: (1000, 8), 4: (1000, 1000)}
    graph = build(nodes, [([1, 2], {"ref": "1"}), ([3, 4], {"ref": "5"})])
    assert components(graph) == 1
    assert graph.edge_count == 3


def test_joins_side_by_side_tracks_reaching_different_junctions() -> None:
    # Tracks run 10 m apart but fan out to ends 200 m apart.
    nodes = {
        1: (0, -100), 2: (1000, 0), 3: (19000, 0), 4: (20000, -100),
        11: (0, 100), 12: (1000, 10), 13: (19000, 10), 14: (20000, 100),
    }
    graph = build(nodes, [([1, 2, 3, 4], {"ref": "7"}), ([11, 12, 13, 14], {"ref": "7"})])
    assert graph.edge_count == 1
    assert graph.tracks[0] == 2
    assert graph.metadata["build"]["corridor_end_joins"] == 2
    assert graph.total_km == pytest.approx(20.0, abs=0.1)


def test_defaults_for_missing_tags_are_counted() -> None:
    nodes = {1: (0, 0), 2: (1000, 0), 3: (1000, 1000), 4: (2000, 0)}
    graph = build(
        nodes,
        [
            ([1, 2], {"ref": "1", "maxspeed": None, "usage": "main"}),
            ([2, 3], {"ref": "2", "maxspeed": None, "usage": "branch", "electrified": None}),
            ([2, 4], {"ref": "3"}),
        ],
    )
    speeds = {graph.line_refs[i]: graph.maxspeed[i] for i in range(graph.edge_count)}
    assert speeds == {("1",): 80.0, ("2",): 60.0, ("3",): 100.0}
    electrified = {graph.line_refs[i]: graph.electrified[i] for i in range(graph.edge_count)}
    assert electrified[("2",)] is np.False_
    report = graph.metadata["build"]
    assert report["maxspeed_default_main"] == 1
    assert report["maxspeed_default_branch"] == 1
    assert report["electrified_default"] == 1


def test_gauge_filter() -> None:
    nodes = {1: (0, 0), 2: (1000, 0), 3: (2000, 0), 4: (1000, 1000)}
    ways = [
        ([1, 2], {"ref": "1"}),
        ([2, 3], {"ref": "1", "gauge": "1435;1520"}),
        ([2, 4], {"ref": "65", "gauge": "1520"}),
    ]
    graph = build(nodes, ways)
    assert graph.total_km == pytest.approx(2.0)
    assert graph.metadata["build"]["ways_excluded_gauge"] == 1
    assert build(nodes, ways, gauges=None).total_km == pytest.approx(3.0)


def test_keeps_largest_component_and_reports_dropped_km() -> None:
    nodes = {1: (0, 0), 2: (5000, 0), 3: (0, 9000), 4: (1000, 9000)}
    graph = build(nodes, [([1, 2], {"ref": "1"}), ([3, 4], {"ref": "2"})])
    assert graph.total_km == pytest.approx(5.0)
    assert graph.metadata["build"]["dropped_km"] == pytest.approx(1.0)


def toy_graph() -> RailGraph:
    return RailGraph(
        node_xy=[[0, 0], [1000, 0], [1000, 1000]],
        edge_u=[0, 0, 1],
        edge_v=[1, 1, 2],
        length_km=[1.2, 1.0, 1.0],
        maxspeed=[160, 50, 100],
        tracks=[2, 1, 1],
        electrified=[True, False, True],
        line_refs=[("1",), ("9",), ("2",)],
        geometry=[[[0, 0], [600, 50], [1000, 0]], [[0, 0], [1000, 0]], [[1000, 0], [1000, 1000]]],
        metadata={"source": "toy"},
    )


def test_to_csr_keeps_cheapest_parallel_edge() -> None:
    graph = toy_graph()
    by_length = dijkstra(graph.to_csr("length_km"), indices=0)
    by_time = dijkstra(graph.to_csr("time_h"), indices=0)
    assert by_length[2] == pytest.approx(2.0)  # 1.0 km line 9 + 1.0 km
    assert by_time[2] == pytest.approx(1.2 / 160 + 1.0 / 100)  # faster line 1
    with pytest.raises(ValueError):
        graph.to_csr("cost")


def test_save_load_round_trip(tmp_path) -> None:
    graph = toy_graph()
    npz, sidecar = graph.save(tmp_path / "nested" / "rail")
    assert npz.name == "rail.npz" and sidecar.name == "rail.json"
    loaded = RailGraph.load(tmp_path / "nested" / "rail")
    for name in ("node_xy", "edge_u", "edge_v", "length_km", "maxspeed", "tracks", "electrified"):
        assert np.array_equal(getattr(loaded, name), getattr(graph, name)), name
    assert loaded.line_refs == graph.line_refs
    assert all(np.array_equal(a, b) for a, b in zip(loaded.geometry, graph.geometry))
    assert loaded.metadata == {"source": "toy"}
    assert loaded.crs == "EPSG:2180"
    assert loaded.summary() == graph.summary()


def test_rail_graph_validates_shapes() -> None:
    with pytest.raises(ValueError):
        RailGraph(
            node_xy=[[0, 0], [1, 0]],
            edge_u=[0],
            edge_v=[5],
            length_km=[1.0],
            maxspeed=[100],
            tracks=[1],
            electrified=[True],
            line_refs=[("1",)],
            geometry=[[[0, 0], [1, 0]]],
        )
