#!/usr/bin/env python3
"""Assemble the self-contained ``results/`` folder.

Run after ``scripts/analyze_experiments.py``. Adds data summaries (rail graph,
stations, demand, real network), overview maps, the seed-42 single-run
gallery from ``runs/`` and ``results/README.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from grzybki.config import ObjectiveWeights  # noqa: E402
from grzybki.problem import Instance  # noqa: E402
from grzybki.problem.costsurface import CostSurface  # noqa: E402
from grzybki.problem.graph import NetworkGraph, minimum_spanning_tree_edges  # noqa: E402
from grzybki.problem.reference import compare_with_rail  # noqa: E402
from grzybki.rail import RailGraph, instance_demand, to_epsg2180  # noqa: E402
from grzybki.rail.stations import snap_points  # noqa: E402
from grzybki.viz import palette, railmap  # noqa: E402

SINGLE_RUNS = {
    "stations15_euclidean": "runs/corridor/stations15_euclidean",
    "stations15_alpha1.0": "runs/corridor/stations15_a1.0",
    "stations15_alpha0.6": "runs/corridor/stations15_a0.6",
    "stations15_alpha0.3": "runs/corridor/stations15_a0.3",
    "stations15_alpha0.1": "runs/corridor/stations15_a0.1",
    "stations30_euclidean": "runs/corridor/stations30_euclidean",
    "stations30_alpha1.0": "runs/corridor/stations30_a1.0",
    "stations30_alpha0.6": "runs/corridor/stations30_a0.6",
    "stations30_alpha0.3": "runs/corridor/stations30_a0.3",
    "stations30_alpha0.1": "runs/corridor/stations30_a0.1",
}
RUN_FILES = ("summary.json", "manifest.json", "comparison.json")
FIGURE_FILES = ("network.png", "corridor.png", "corridor.json", "comparison.png", "convergence.png", "metrics.png", "report.html")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--rail-graph", default="data/reference/rail_graph_pl")
    parser.add_argument("--cost-surface", default="data/reference/cost_surface_pl.npz")
    args = parser.parse_args()

    results = args.results
    (results / "data").mkdir(parents=True, exist_ok=True)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    rail = RailGraph.load(args.rail_graph)
    surface = CostSurface.load(args.cost_surface)

    rail_summary = {**rail.summary(), "build": rail.metadata.get("build"), "osm_timestamp": rail.metadata.get("osm_timestamp")}
    (results / "data" / "rail_graph_summary.json").write_text(json.dumps(rail_summary, indent=2), encoding="utf-8")
    station_rows = stations_table(rail, results / "data")
    demand_rows = demand_table(results / "data")
    real_rows = real_network_table(rail, results / "data")
    plot_rail_graph(rail, results / "figures" / "rail_graph.png")
    plot_cost_surface(surface, results / "figures" / "cost_surface.png")
    gallery = copy_single_runs(results / "single_runs")
    log = Path("results_experiments.log")
    if log.exists():
        shutil.move(str(log), results / "experiments" / "run.log")
    write_readme(results, rail_summary, station_rows, demand_rows, real_rows, gallery)
    print(f"collected results in {results}")
    return 0


def stations_table(rail: RailGraph, out: Path) -> list[dict[str, Any]]:
    instance = Instance.from_json("data/instances/poland_stations_30.json")
    lonlat = instance.lonlat
    snap = snap_points(rail, to_epsg2180(lonlat[:, 0], lonlat[:, 1]))
    rows = [
        {
            "rank": i + 1,
            "city": city,
            "station": station,
            "OSM id": osm_id,
            "population (GeoNames)": f"{population:,}",
            "snap to rail graph m": f"{distance:.0f}",
            "snapped by": "edge split" if split else "node",
        }
        for i, (city, station, osm_id, population, distance, split) in enumerate(
            zip(instance.metadata["city"], instance.names, instance.metadata["station_id"],
                instance.metadata["population"], snap.distance_m, snap.split)
        )
    ]
    write_rows(out / "stations_30", rows)
    return rows


def demand_table(out: Path, top: int = 15) -> list[dict[str, Any]]:
    instance = Instance.from_json("data/instances/poland_stations_30.json")
    demand = instance_demand(instance)
    cities = instance.metadata["city"]
    rows_idx, cols_idx = np.triu_indices(instance.n, k=1)
    order = np.argsort(demand[rows_idx, cols_idx])[::-1][:top]
    rows = [
        {"pair": f"{cities[rows_idx[k]]} – {cities[cols_idx[k]]}", "share of demand": f"{2 * demand[rows_idx[k], cols_idx[k]]:.1%}"}
        for k in order
    ]
    write_rows(out / "demand_top_pairs", rows)
    return rows


def real_network_table(rail: RailGraph, out: Path) -> list[dict[str, Any]]:
    rows = []
    for name in ("poland_stations_15", "poland_stations_30"):
        instance = Instance.from_json(f"data/instances/{name}.json")
        lonlat = instance.lonlat
        terminals = to_epsg2180(lonlat[:, 0], lonlat[:, 1])
        km = terminals / 1000.0
        mst = NetworkGraph(points=km, terminal_count=len(km), steiner_count=0, edges=minimum_spanning_tree_edges(km))
        for weight in ("length_km", "time_h"):
            comparison = compare_with_rail(rail, terminals, mst, ObjectiveWeights(), path_weight=weight, control_count=10)
            real = comparison.to_dict()["real"]
            rows.append(
                {
                    "instance": name,
                    "reference built from": "shortest paths" if weight == "length_km" else "fastest paths",
                    "J": f"{real['J']:.3f}",
                    "C km": f"{real['C_km']:.0f}",
                    "track km": f"{real['track_km']:.0f}",
                    "D": f"{real['D']:.3f}",
                    "D_time": f"{real['D_time']:.3f}",
                    "FT": f"{real['FT']:.3f}",
                    "terminal MST km": f"{comparison.baseline.cost:.0f}",
                }
            )
    write_rows(out / "real_network", rows)
    return rows


def plot_rail_graph(rail: RailGraph, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 8), dpi=140)
    railmap.draw_outline(ax)
    geometry = [g / 1000.0 for g in rail.geometry]
    multi = rail.tracks > 1
    railmap.draw_lines(ax, [g for g, e, m in zip(geometry, rail.electrified, multi) if not e and not m],
                       color=palette.LIGHT_GREY, width=0.7, label="single track, not electrified")
    railmap.draw_lines(ax, [g for g, e, m in zip(geometry, rail.electrified, multi) if e and not m],
                       color=palette.GREY, width=0.9, label="single track, electrified")
    railmap.draw_lines(ax, [g for g, m in zip(geometry, multi) if m], color=palette.BLUE, width=1.6, label="multi-track")
    degree = np.bincount(np.concatenate([rail.edge_u, rail.edge_v]), minlength=rail.node_count)
    junctions = rail.node_xy[degree >= 3] / 1000.0
    ax.scatter(junctions[:, 0], junctions[:, 1], s=2, color=palette.VERMILLION, zorder=4, label="junctions")
    railmap.frame_map(ax, np.vstack(geometry), title=f"Rail graph: {rail.total_km:,.0f} km, {rail.node_count} nodes, {rail.edge_count} edges")
    ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
    railmap.attribution(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cost_surface(surface: CostSurface, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7.5), dpi=140)
    x0, x1, y0, y1 = (v / 1000.0 for v in surface.extent)
    image = ax.imshow(np.minimum(surface.rail_distance_m, 20_000) / 1000.0, origin="lower",
                      extent=(x0, x1, y0, y1), cmap="cividis_r", interpolation="nearest")
    fig.colorbar(image, ax=ax, shrink=0.8, label="distance to nearest rail line [km] (capped at 20)")
    ax.set_aspect("equal")
    ax.set_xlabel("EPSG:2180 x [km]")
    ax.set_ylabel("EPSG:2180 y [km]")
    ax.set_title(f"Cost-surface raster ({surface.shape[1]} x {surface.shape[0]} cells of {surface.cell_m / 1000:g} km)")
    railmap.attribution(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def copy_single_runs(target: Path) -> dict[str, list[str]]:
    copied: dict[str, list[str]] = {}
    for name, source in SINGLE_RUNS.items():
        source_dir = Path(source)
        if not source_dir.exists():
            continue
        destination = target / name
        (destination / "figures").mkdir(parents=True, exist_ok=True)
        files = []
        for file in RUN_FILES:
            if (source_dir / file).exists():
                shutil.copy2(source_dir / file, destination / file)
                files.append(file)
        for file in FIGURE_FILES:
            if (source_dir / "figures" / file).exists():
                shutil.copy2(source_dir / "figures" / file, destination / "figures" / file)
                files.append(f"figures/{file}")
        copied[name] = files
    return copied


def write_rows(stem: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def table(rows: list[dict[str, Any]]) -> str:
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in rows]
    return "\n".join(lines)


def write_readme(results: Path, rail_summary: dict, stations: list, demand: list, real: list, gallery: dict) -> None:
    summary_path = results / "experiments" / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    maps = sorted((results / "figures" / "maps").glob("*.png")) if (results / "figures" / "maps").exists() else []
    gallery_lines = [f"- `single_runs/{name}/` — " + ", ".join(f"`{f}`" for f in files if f.startswith("figures/")) for name, files in gallery.items()]
    text = f"""# grzybki — results

Everything produced for Phase 2, in one place. The written analysis with all tables is
[`docs/results.md`](../docs/results.md); the specification is [`docs/phase2_spec.md`](../docs/phase2_spec.md).

## Contents

| Path | What |
| --- | --- |
| `experiments/cells/*.json` | {summary.get('cells', '?')} experiment runs (formulation × instance × algorithm × seed): best vector, metrics, best-so-far curve, comparison with real rail |
| `experiments/summary.json` | All aggregated tables in one JSON |
| `experiments/run.log` | Log of the experiment run |
| `tables/*.md`, `tables/*.csv` | FGO vs baselines, Wilcoxon tests, alpha sweep, FGO vs real network |
| `figures/final_scores.png`, `figures/convergence.png` | Algorithms compared over 10 seeds |
| `figures/alpha_sweep.png` | Corridor formulation: overlap with track and geometric J against alpha |
| `figures/maps/*.png` | Median-seed networks: comparison with real rail and least-cost corridor routes ({len(maps)} maps) |
| `figures/rail_graph.png`, `figures/cost_surface.png` | Input data: the topological rail graph and the distance-to-rail raster |
| `data/` | Rail graph summary, station table with snap distances, top demand pairs, real-network metrics |
| `single_runs/` | Seed-42 runs used during development (figures, report.html, comparison.json) |

## Input data

- Rail graph: {rail_summary['total_km']:,.0f} km of standard-gauge line, {rail_summary['nodes']} nodes, {rail_summary['edges']} edges,
  {rail_summary['multi_track_km']:,.0f} km multi-track, {rail_summary['electrified_km']:,.0f} km electrified (OSM {rail_summary.get('osm_timestamp')}).
- Stations: the main station of each of the 30 largest cities, snapped within {max(float(r['snap to rail graph m']) for r in stations):.0f} m of the graph (`data/stations_30.md`).

### Real network (reference subnetwork between the stations)

{table(real)}

## Single runs (seed 42)

{chr(10).join(gallery_lines)}

## Reproduce

```bash
python3 scripts/fetch_osm_rail.py && python3 scripts/build_rail_graph.py
python3 scripts/build_cost_surface.py
python3 scripts/run_experiments.py --workers 16
python3 scripts/analyze_experiments.py
python3 scripts/collect_results.py
```

## Attribution

Rail and station data © OpenStreetMap contributors (ODbL 1.0); populations GeoNames (CC BY 4.0); country
outline Natural Earth (public domain). Figures and tables here are produced works based on these data.
"""
    (results / "README.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
