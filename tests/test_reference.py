import json
import math

import numpy as np
import pytest
from click.testing import CliRunner

from grzybki.cli import main
from grzybki.config import ObjectiveWeights
from grzybki.problem import Instance
from grzybki.problem.graph import Edge, NetworkGraph, minimum_spanning_tree_edges
from grzybki.problem.reference import (
    buffer_share,
    compare_with_rail,
    random_segments,
    reference_subnetwork,
)
from grzybki.rail import RailGraph

KM = 1000.0


def toy_rail() -> RailGraph:
    """A(0,0) B(10,0) C(20,0) D(10,10) E(10,-10), coordinates in km.

    A-B, B-C, B-D: 10 km at 100 km/h. A-D: 21 km at 200 km/h (longer than A-B-D
    but faster). C-D: 25 km. B-E: a 10 km spur no terminal pair needs.
    """
    nodes = np.array([[0, 0], [10, 0], [20, 0], [10, 10], [10, -10]], dtype=float) * KM
    edges = [(0, 1, 10, 100), (1, 2, 10, 100), (1, 3, 10, 100), (0, 3, 21, 200), (2, 3, 25, 100), (1, 4, 10, 100)]
    return RailGraph(
        node_xy=nodes,
        edge_u=[e[0] for e in edges],
        edge_v=[e[1] for e in edges],
        length_km=[e[2] for e in edges],
        maxspeed=[e[3] for e in edges],
        tracks=[2, 1, 1, 1, 1, 1],
        electrified=[True] * len(edges),
        line_refs=[(str(i),) for i in range(len(edges))],
        geometry=[nodes[[e[0], e[1]]] for e in edges],
    )


TERMINALS_M = np.array([[0, 0], [20, 0], [10, 10]], dtype=float) * KM  # A, C, D


def edge_pairs(reference) -> set[tuple[int, int]]:
    rail = reference.rail
    return {
        tuple(sorted((int(rail.edge_u[e]), int(rail.edge_v[e])))) for e in reference.edges
    }


def test_reference_subnetwork_matches_hand_result() -> None:
    reference = reference_subnetwork(toy_rail(), TERMINALS_M)
    assert edge_pairs(reference) == {(0, 1), (1, 2), (1, 3)}
    assert reference.length_km == pytest.approx(30.0)
    assert reference.track_km == pytest.approx(40.0)
    assert reference.terminal_nodes.tolist() == [0, 2, 3]
    graph = reference.network_graph(TERMINALS_M / KM)
    degree = graph.degree
    assert all(degree[i] == 1 for i in range(3))  # leaves are the terminals


def test_reference_subnetwork_by_time_uses_faster_line() -> None:
    reference = reference_subnetwork(toy_rail(), TERMINALS_M, weight="time_h")
    # A-D now uses the fast direct line; C-D still goes C-B-D.
    assert edge_pairs(reference) == {(0, 1), (1, 2), (0, 3), (1, 3)}
    with pytest.raises(ValueError):
        reference_subnetwork(toy_rail(), TERMINALS_M, weight="cost")


def test_reference_subnetwork_rejects_shared_or_disconnected_nodes() -> None:
    with pytest.raises(ValueError):
        reference_subnetwork(toy_rail(), np.array([[0, 0], [100, 0], [20000, 0]], dtype=float))
    rail = toy_rail()
    island = RailGraph(
        node_xy=np.vstack([rail.node_xy, [[90000, 90000], [91000, 90000]]]),
        edge_u=np.append(rail.edge_u, 5),
        edge_v=np.append(rail.edge_v, 6),
        length_km=np.append(rail.length_km, 1.0),
        maxspeed=np.append(rail.maxspeed, 100),
        tracks=np.append(rail.tracks, 1),
        electrified=np.append(rail.electrified, True),
        line_refs=rail.line_refs + [("x",)],
        geometry=rail.geometry + [np.array([[90000, 90000], [91000, 90000]])],
    )
    with pytest.raises(ValueError):
        reference_subnetwork(island, np.array([[0, 0], [20000, 0], [90000, 90000]], dtype=float))


def mst_graph(points_km: np.ndarray) -> NetworkGraph:
    edges = minimum_spanning_tree_edges(points_km)
    return NetworkGraph(points=points_km, terminal_count=len(points_km), steiner_count=0, edges=edges)


def test_compare_with_rail_scores_both_networks_on_one_baseline() -> None:
    terminals_km = TERMINALS_M / KM
    comparison = compare_with_rail(
        toy_rail(),
        TERMINALS_M,
        mst_graph(terminals_km),
        ObjectiveWeights(),
        names=["A", "C", "D"],
        control_count=200,
    )
    fgo, real = comparison.fgo_metrics, comparison.real_metrics
    assert fgo.objective == pytest.approx(1.0)  # the terminal MST is the baseline
    assert real.cost == pytest.approx(30.0)
    expected_d = (1.0 + 2 * 20.0 / math.hypot(10, 10)) / 3
    assert real.detour == pytest.approx(expected_d)
    assert real.fault_tolerance == pytest.approx(0.0)  # a tree: every edge is a bridge
    baseline = comparison.baseline
    assert real.objective == pytest.approx(
        0.4 * 30.0 / baseline.cost + 0.4 * expected_d / baseline.detour + 0.2
    )
    data = comparison.to_dict()
    assert data["real"]["track_km"] == pytest.approx(40.0)
    assert data["snap"]["max_m"] == pytest.approx(0.0)
    assert set(data["overlap"]["precision"]) == {"2km", "5km", "10km"}
    assert all(0.0 <= v <= 1.0 for v in data["overlap"]["precision"].values())
    assert data["pairs"]["count"] == 3
    json.dumps(data)


def test_buffer_share_and_random_segments() -> None:
    line = [np.array([[0.0, 0.0], [10.0, 0.0]])]
    near = [np.array([[0.0, 1.0], [10.0, 1.0]])]
    shares = buffer_share(line, near, [0.5, 2.0])
    assert shares == {"0.5km": 0.0, "2km": 1.0}
    half = buffer_share([np.array([[0.0, 0.0], [20.0, 0.0]])], near, [2.0])
    assert half["2km"] == pytest.approx((10 + math.sqrt(3)) / 20, abs=0.01)
    segments = random_segments(50, 3.0, (0.0, 100.0, 0.0, 50.0), seed=1)
    assert len(segments) == 50
    assert all(np.linalg.norm(s[1] - s[0]) == pytest.approx(3.0) for s in segments)
    again = random_segments(50, 3.0, (0.0, 100.0, 0.0, 50.0), seed=1)
    assert all(np.array_equal(a, b) for a, b in zip(segments, again))


def test_compare_cli_end_to_end(tmp_path) -> None:
    pytest.importorskip("pyproj")
    from grzybki.rail import to_epsg2180

    lonlat = [(19.0, 52.0), (20.0, 52.0), (19.5, 52.6), (20.4, 52.5)]
    instance = Instance.from_lonlat("geo4", lonlat, names=["W", "E", "N", "NE"])
    instance_path = tmp_path / "geo4.json"
    instance.save(instance_path)
    xy = to_epsg2180(np.array([p[0] for p in lonlat]), np.array([p[1] for p in lonlat]))
    pairs = [(0, 1), (0, 2), (1, 3), (2, 3), (1, 2)]
    lengths = [1.1 * np.linalg.norm(xy[a] - xy[b]) / KM for a, b in pairs]
    RailGraph(
        node_xy=xy,
        edge_u=[a for a, _ in pairs],
        edge_v=[b for _, b in pairs],
        length_km=lengths,
        maxspeed=[120] * len(pairs),
        tracks=[1] * len(pairs),
        electrified=[True] * len(pairs),
        line_refs=[("1",)] * len(pairs),
        geometry=[xy[[a, b]] for a, b in pairs],
    ).save(tmp_path / "rail")

    runner = CliRunner()
    run_dir = tmp_path / "run"
    result = runner.invoke(
        main,
        ["optimize", str(instance_path), "--out", str(run_dir), "--seed", "3",
         "--population", "6", "--max-evals", "18", "--K", "2"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        main, ["compare", str(run_dir), "--rail-graph", str(tmp_path / "rail"), "--dpi", "40"]
    )
    assert result.exit_code == 0, result.output
    assert "J" in result.output
    data = json.loads((run_dir / "comparison.json").read_text(encoding="utf-8"))
    assert data["instance"] == "geo4"
    assert 0 < data["real"]["C_km"] <= sum(lengths) + 1e-9
    assert data["fgo"]["J"] == pytest.approx(data["J_run"], abs=0.02)
    assert (run_dir / "figures" / "comparison.png").exists()

    result = runner.invoke(main, ["compare", str(run_dir), "--rail-graph", str(tmp_path / "missing")])
    assert result.exit_code != 0
    assert "rail graph not found" in result.output


def test_compare_cli_rejects_synthetic_instance(tmp_path) -> None:
    instance = Instance.from_xy("flat", [[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], names=["A", "B", "C"])
    instance.save(tmp_path / "flat.json")
    runner = CliRunner()
    run_dir = tmp_path / "run"
    result = runner.invoke(
        main,
        ["optimize", str(tmp_path / "flat.json"), "--out", str(run_dir), "--population", "4",
         "--max-evals", "8", "--K", "1"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(main, ["compare", str(run_dir), "--rail-graph", str(tmp_path / "rail")])
    assert result.exit_code != 0
    assert "lon/lat" in result.output
