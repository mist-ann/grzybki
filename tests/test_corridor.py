import json

import numpy as np
import pytest
from click.testing import CliRunner

from grzybki.cli import main
from grzybki.problem import Instance, NetworkProblem
from grzybki.problem.costsurface import CostSurface, build_cost_surface
from grzybki.problem.graph import build_network
from grzybki.rail import RailGraph


def band_surface(alpha_rows: slice = slice(4, 6)) -> CostSurface:
    """10 x 10 cells of 1 km from (0, 0); rows 4-5 (y 4-6 km) are on a line."""
    distance = np.full((10, 10), 10_000.0)
    distance[alpha_rows, :] = 0.0
    return CostSurface(rail_distance_m=distance, x0=0.0, y0=0.0, cell_m=1000.0)


def test_surface_sampling_and_line_costs() -> None:
    surface = band_surface()
    multipliers = surface.multipliers(alpha=0.25, radius_m=500.0)
    assert surface.sample(multipliers, [[5000.0, 5000.0]])[0] == pytest.approx(0.25)
    assert surface.sample(multipliers, [[5000.0, 1500.0]])[0] == pytest.approx(1.0)
    assert surface.sample(multipliers, [[-5000.0, 5000.0]])[0] == 1.0  # outside
    # Bilinear between a corridor row centre (y = 5.5 km) and a plain one (6.5 km).
    assert surface.sample(multipliers, [[5000.0, 6000.0]])[0] == pytest.approx(0.625)
    ones = surface.multipliers(alpha=1.0, radius_m=500.0)
    start, end = np.array([[0.0, 0.0], [1000.0, 9000.0]]), np.array([[7000.0, 3000.0], [9000.0, 1000.0]])
    assert surface.line_costs(ones, start, end) == pytest.approx(np.linalg.norm(end - start, axis=1))
    along = surface.line_costs(multipliers, [[1500.0, 5000.0]], [[8500.0, 5000.0]])[0]
    assert along == pytest.approx(0.25 * 7000.0)
    across = surface.line_costs(multipliers, [[5000.0, 500.0]], [[5000.0, 9500.0]])[0]
    assert 0.25 * 9000.0 < across < 9000.0
    with pytest.raises(ValueError):
        surface.multipliers(alpha=0.0, radius_m=500.0)


def test_surface_save_load_and_build_from_rail(tmp_path) -> None:
    rail = RailGraph(
        node_xy=[[0, 0], [20000, 0]],
        edge_u=[0],
        edge_v=[1],
        length_km=[20.0],
        maxspeed=[100],
        tracks=[1],
        electrified=[True],
        line_refs=[("1",)],
        geometry=[[[0, 0], [20000, 0]]],
        metadata={"osm_timestamp": "t"},
    )
    surface = build_cost_surface(rail, cell_m=1000.0, margin_m=5000.0)
    assert surface.sample(surface.rail_distance_m.astype(float), [[10000.0, 0.0]])[0] < 600.0
    assert surface.sample(surface.rail_distance_m.astype(float), [[10000.0, 4000.0]])[0] == pytest.approx(4000.0, abs=600.0)
    surface.save(tmp_path / "s.npz")
    loaded = CostSurface.load(tmp_path / "s.npz")
    assert np.array_equal(loaded.rail_distance_m, surface.rail_distance_m)
    assert (loaded.x0, loaded.y0, loaded.cell_m) == (surface.x0, surface.y0, surface.cell_m)
    assert loaded.metadata["rail_osm_timestamp"] == "t"


def test_build_network_with_costs_keeps_lengths_euclidean() -> None:
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    costs = np.array(
        [[0, 9, 1, 9], [9, 0, 9, 1], [1, 9, 0, 1], [9, 1, 1, 0]], dtype=float
    )
    graph = build_network(points, terminal_count=4, theta=0.0, costs=costs)
    assert {e.key for e in graph.edges} == {(0, 2), (2, 3), (1, 3)}
    assert all(e.cost == pytest.approx(1.0) for e in graph.edges)
    assert all(e.length == pytest.approx(1.0) for e in graph.edges)
    assert all("cost" in edge for edge in graph.to_dict()["edges"])
    plain = build_network(points, terminal_count=4, theta=0.0)
    assert all("cost" not in edge for edge in plain.to_dict()["edges"])
    with pytest.raises(ValueError):
        build_network(points, terminal_count=4, theta=0.0, costs=np.full((4, 4), np.inf))


# The corridor problem works in EPSG:2180, which needs pyproj.
LONLAT = [(19.0, 52.0), (20.0, 52.1), (19.4, 52.7), (20.3, 52.6), (19.7, 51.6)]


def geo_instance() -> Instance:
    return Instance.from_lonlat("geo5", LONLAT, names=["A", "B", "C", "D", "E"])


def geo_surface() -> CostSurface:
    from grzybki.rail import to_epsg2180

    xy = to_epsg2180(np.array([p[0] for p in LONLAT]), np.array([p[1] for p in LONLAT]))
    pairs = [(0, 1), (1, 3), (3, 2), (2, 0), (0, 4)]
    rail = RailGraph(
        node_xy=xy,
        edge_u=[a for a, _ in pairs],
        edge_v=[b for _, b in pairs],
        length_km=[np.linalg.norm(xy[a] - xy[b]) / 1000 for a, b in pairs],
        maxspeed=[100] * 5,
        tracks=[1] * 5,
        electrified=[True] * 5,
        line_refs=[("1",)] * 5,
        geometry=[xy[[a, b]] for a, b in pairs],
    )
    return build_cost_surface(rail, cell_m=2000.0, margin_m=20000.0)


def test_alpha_one_reproduces_euclidean_formulation() -> None:
    pytest.importorskip("pyproj")
    from grzybki.problem.corridor import CorridorProblem

    surface = geo_surface()
    corridor = CorridorProblem(geo_instance(), K=3, surface=surface, alpha=1.0)
    flat = NetworkProblem(geo_instance().project(method="epsg2180"), K=3)
    rng = np.random.default_rng(5)
    for _ in range(50):
        vector = rng.random(corridor.dimension)
        a, b = flat.decode(vector), corridor.decode(vector)
        assert b.score == pytest.approx(a.score, rel=1e-12)
        assert {e.key for e in a.graph.edges} == {e.key for e in b.graph.edges}
    assert corridor.baseline.cost == pytest.approx(flat.baseline.cost, rel=1e-12)


def test_corridor_discount_lowers_cost_and_round_trips(tmp_path) -> None:
    pytest.importorskip("pyproj")
    from grzybki.problem.corridor import CorridorProblem

    surface = geo_surface()
    path = surface.save(tmp_path / "surface.npz")
    cheap = CorridorProblem(geo_instance(), K=3, surface=surface, alpha=0.2, surface_path=str(path))
    full = CorridorProblem(geo_instance(), K=3, surface=surface, alpha=1.0)
    assert cheap.baseline.cost < 0.5 * full.baseline.cost  # the terminal MST follows track
    vector = np.random.default_rng(1).random(cheap.dimension)
    evaluation = cheap.evaluate(vector)
    assert {"C", "D", "FT", "J", "L", "L_km"} <= set(evaluation.metrics)
    exhaustive = CorridorProblem(geo_instance(), K=3, surface=surface, alpha=0.2, neighbours=None)
    assert exhaustive.decode(vector).graph.edges  # all-pairs candidates work too

    data = cheap.to_dict()
    assert data["kind"] == "corridor" and data["alpha"] == 0.2
    rebuilt = CorridorProblem.from_dict(json.loads(json.dumps(data)), geo_instance())
    assert rebuilt.decode(vector).score == pytest.approx(cheap.decode(vector).score)

    links = cheap.route_links(cheap.decode(vector).graph)
    assert links
    for link in links:
        assert link.routed_cost_m <= link.straight_cost_m * 1.05 + 4 * surface.cell_m


def test_corridor_requires_epsg2180() -> None:
    pytest.importorskip("pyproj")
    from grzybki.problem.corridor import CorridorProblem

    instance = geo_instance().project(method="equirectangular")
    with pytest.raises(ValueError):
        CorridorProblem(instance, K=1, surface=geo_surface())


def test_corridor_cli_end_to_end(tmp_path) -> None:
    pytest.importorskip("pyproj")
    instance_path = tmp_path / "geo5.json"
    geo_instance().save(instance_path)
    surface_path = geo_surface().save(tmp_path / "surface.npz")
    runner = CliRunner()
    run_dir = tmp_path / "run"
    result = runner.invoke(
        main,
        ["optimize", str(instance_path), "--problem", "corridor", "--cost-surface", str(surface_path),
         "--alpha", "0.3", "--out", str(run_dir), "--population", "6", "--max-evals", "24", "--K", "2"],
    )
    assert result.exit_code == 0, result.output
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["problem"]["kind"] == "corridor"
    assert manifest["extra"]["instance"]["projection"]["method"] == "epsg2180"
    result = runner.invoke(main, ["visualize", str(run_dir), "--no-animation", "--dpi", "40"])
    assert result.exit_code == 0, result.output
    assert (run_dir / "figures" / "corridor.png").exists()
    assert json.loads((run_dir / "figures" / "corridor.json").read_text())["links"] > 0

    result = runner.invoke(
        main,
        ["optimize", str(instance_path), "--problem", "corridor", "--cost-surface",
         str(tmp_path / "missing.npz"), "--out", str(tmp_path / "x"), "--max-evals", "8"],
    )
    assert result.exit_code != 0
    assert "cost surface not found" in result.output
