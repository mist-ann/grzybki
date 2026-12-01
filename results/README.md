# grzybki — results

Everything produced for the real-network work, in one place. The written analysis with all tables is
[`docs/results.md`](../docs/results.md); the specification is [`docs/real_network_spec.md`](../docs/real_network_spec.md).

## Contents

| Path | What |
| --- | --- |
| `experiments/cells/*.json` | 160 experiment runs (formulation × instance × algorithm × seed): best vector, metrics, best-so-far curve, comparison with real rail |
| `experiments/summary.json` | All aggregated tables in one JSON |
| `experiments/run.log` | Log of the experiment run |
| `tables/*.md`, `tables/*.csv` | FGO vs baselines, Wilcoxon tests, alpha sweep, FGO vs real network |
| `figures/final_scores.png`, `figures/convergence.png` | Algorithms compared over 10 seeds |
| `figures/alpha_sweep.png` | Corridor formulation: overlap with track and geometric J against alpha |
| `figures/maps/*.png` | Median-seed networks: comparison with real rail and least-cost corridor routes (14 maps) |
| `figures/rail_graph.png`, `figures/cost_surface.png` | Input data: the topological rail graph and the distance-to-rail raster |
| `data/` | Rail graph summary, station table with snap distances, top demand pairs, real-network metrics |
| `single_runs/` | Seed-42 runs used during development (figures, report.html, comparison.json) |

## Input data

- Rail graph: 18,720 km of standard-gauge line, 1601 nodes, 2412 edges,
  7,215 km multi-track, 12,061 km electrified (OSM 2026-11-15T16:40:51Z).
- Stations: the main station of each of the 30 largest cities, snapped within 457 m of the graph (`data/stations_30.md`).

### Real network (reference subnetwork between the stations)

| instance | reference built from | J | C km | track km | D | D_time | FT | terminal MST km |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poland_stations_15 | shortest paths | 2.295 | 7178 | 11976 | 1.341 | 1.763 | 0.961 | 1488 |
| poland_stations_15 | fastest paths | 1.598 | 4483 | 8111 | 1.380 | 1.703 | 0.876 | 1488 |
| poland_stations_30 | shortest paths | 2.148 | 9128 | 14677 | 1.334 | 1.865 | 0.967 | 2030 |
| poland_stations_30 | fastest paths | 1.696 | 6756 | 11304 | 1.357 | 1.816 | 0.917 | 2030 |

## Single runs (seed 42)

- `single_runs/stations15_euclidean/` — `figures/network.png`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations15_alpha1.0/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations15_alpha0.6/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations15_alpha0.3/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations15_alpha0.1/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations30_euclidean/` — `figures/network.png`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations30_alpha1.0/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations30_alpha0.6/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations30_alpha0.3/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`
- `single_runs/stations30_alpha0.1/` — `figures/network.png`, `figures/corridor.png`, `figures/corridor.json`, `figures/comparison.png`, `figures/convergence.png`, `figures/metrics.png`, `figures/report.html`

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
