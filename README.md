# grzybki

Fungal Growth Optimizer (FGO) for idealized railway network design, with a focus on Polish city terminal sets.

The project encodes a network as Steiner points plus a redundancy parameter, decodes each vector into a graph with an MST and extra Delaunay edges, and minimizes a normalized cost/detour/fault-tolerance objective.

## Install

```bash
python3 -m pip install -e .
python3 -m pip install -e '.[dev]'   # tests
```

Python 3.10+ is required. The runtime dependencies are NumPy, SciPy, Matplotlib, NetworkX, Click, imageio and pyproj (EPSG:2180, the default projection). FFmpeg is optional and only needed for MP4 animations.

## Quick start

```bash
grzybki optimize data/instances/poland_15.json \
  --seed 42 --max-evals 20000 --out runs/poland_15_seed42

grzybki visualize runs/poland_15_seed42 \
  --out runs/poland_15_seed42/figures
```

For a fast smoke run:

```bash
grzybki optimize data/instances/poland_15.json \
  --seed 1 --max-evals 300 --population 10 --snapshot-interval 50 \
  --out runs/smoke

grzybki visualize runs/smoke --out runs/smoke/figures --fps 5
```

Run the test suite with:

```bash
python3 -m pytest
```

## Algorithm summary

A solution is a vector in `[0, 1]^(2K+1)`:

```text
x = (x1, y1, ..., xK, yK, theta)
```

The decoder:

1. Adds the `K` Steiner points to the fixed terminals.
2. Builds the Euclidean minimum spanning tree over all points.
3. Computes the Delaunay triangulation and adds the first `floor(theta * m)` non-MST edges.
4. Recursively removes degree-1 Steiner points.
5. Computes the objective.

The objective is:

```text
J = w1 * C / C_MST + w2 * D / D_MST + w3 * (1 - FT)
```

Defaults are `(w1, w2, w3) = (0.4, 0.4, 0.2)`. The terminal-only MST has `J = 1`; lower values are better. For geographic instances, metrics also report the network length in kilometres (`C_km`). See [docs/algorithm_spec.md](docs/algorithm_spec.md) for formulas, draw order, and documented deviations.

## CLI

### `optimize`

```text
grzybki optimize [INSTANCE] [OPTIONS]
```

`INSTANCE` is a path or a name under `data/instances/` (for example `poland_15`). The `--instance` option is an alias, so `grzybki optimize --instance poland_15` also works.

| Option                      | Default                              | Meaning                                                                                        |
| --------------------------- | ------------------------------------ | ---------------------------------------------------------------------------------------------- |
| `--out PATH`                | `runs/<instance>_seed<seed>`         | Run directory                                                                                  |
| `--seed INT`                | `42`                                 | RNG seed; use `-1` for a random seed                                                           |
| `--population INT`          | `30`                                 | FGO population size `N`                                                                        |
| `--max-evals INT`           | `20000`                              | Evaluation budget, including initialization                                                    |
| `--K INT`                   | `n - 2`                              | Number of Steiner points                                                                       |
| `--M FLOAT`                 | `0.6`                                | Exploration threshold parameter                                                                |
| `--Ep FLOAT`                | `0.7`                                | Extra exploration step probability                                                             |
| `--R FLOAT`                 | `0.9`                                | Movement-toward-best threshold                                                                 |
| `--w1/--w2/--w3 FLOAT`      | `0.4/0.4/0.2`                        | Objective weights                                                                              |
| `--projection`              | `epsg2180`                           | `epsg2180` (PUWG 1992) or the older local `equirectangular` approximation                      |
| `--nutrient-mode`           | `fitness`                            | `fitness` or `inverse`                                                                         |
| `--snapshot-interval INT`   | `100`                                | Snapshot cadence in evaluations                                                                |
| `--checkpoint-interval INT` | `1000`                               | Checkpoint cadence; `0` disables periodic checkpoints                                          |
| `--save-vectors`            | off                                  | Include candidate vectors in `history.jsonl`                                                   |
| `--resume PATH`             | off                                  | Resume from a checkpoint directory                                                             |
| `--problem`                 | `euclidean`                          | `euclidean` or `corridor` (construction cost from a cost surface; uses `epsg2180`)             |
| `--cost-surface PATH`       | `data/reference/cost_surface_pl.npz` | Corridor: raster from `scripts/build_cost_surface.py`                                          |
| `--alpha FLOAT`             | `0.3`                                | Corridor: cost multiplier near existing track                                                  |
| `--corridor-radius KM`      | `1.0`                                | Corridor: distance from track that gets the discount                                           |
| `--corridor-neighbours INT` | `10`                                 | Corridor: MST candidates are Delaunay edges plus this many nearest neighbours; `0` = all pairs |

### `visualize`

```text
grzybki visualize RUN_DIR [OPTIONS]
```

| Option                       | Default           | Meaning                                                                               |
| ---------------------------- | ----------------- | ------------------------------------------------------------------------------------- |
| `--out PATH`                 | `RUN_DIR/figures` | Figure directory                                                                      |
| `--animation/--no-animation` | on                | Write a GIF or MP4 animation from snapshots                                           |
| `--animation-format`         | `gif`             | `gif` or `mp4`                                                                        |
| `--fps INT`                  | `10`              | Animation frame rate                                                                  |
| `--dpi INT`                  | `140`             | Figure resolution                                                                     |
| `--reference PATH`           | off               | Optional GeoJSON reference lines                                                      |
| `--report`                   | on                | Write `report.html`                                                                   |
| `--labels/--no-labels`       | on                | Label terminals with their names; labels are placed to avoid each other and the nodes |
| `--outline/--no-outline`     | on                | Draw the Poland border (Natural Earth, bundled) when most terminals fall inside it    |

### `compare`

```text
grzybki compare RUN_DIR [--rail-graph data/reference/rail_graph_pl] [OPTIONS]
```

This scores the run's best network and the real rail network with the same `C`, `D`, `FT` and `J`. Both are scored in EPSG:2180 km against one terminal-MST baseline, so `J = 1` is still the terminal-only MST. It writes `RUN_DIR/comparison.json` and `RUN_DIR/figures/comparison.png`, and needs the rail graph from `scripts/build_rail_graph.py` plus `pyproj`. The real side is the _reference subnetwork_: the union of rail edges on the shortest paths between all terminal pairs. The output also includes buffer overlap (the share of FGO length within 2/5/10 km of real track, and the reverse) against a random-segment control, and Spearman agreement of pair path lengths.

| Option                                                            | Default                        | Meaning                                                                            |
| ----------------------------------------------------------------- | ------------------------------ | ---------------------------------------------------------------------------------- |
| `--rail-graph PREFIX`                                             | `data/reference/rail_graph_pl` | Rail graph to compare with                                                         |
| `--path-weight`                                                   | `length_km`                    | `length_km` (shortest) or `time_h` (fastest) paths define the reference subnetwork |
| `--buffer KM`                                                     | `2 5 10`                       | Overlap buffer distances; repeat the option                                        |
| `--node-radius M`                                                 | `500`                          | Snap a terminal to a rail node within this distance, else split the nearest edge   |
| `--out PATH`                                                      | `RUN_DIR/comparison.json`      | Output JSON                                                                        |
| `--figure/--no-figure`, `--labels/--no-labels`, `--dpi`, `--seed` | on, on, 140, 0                 | Figure and random-control settings                                                 |

## Run artifacts

```text
runs/<run>/
  manifest.json          # instance, problem, config, environment, schema version
  summary.json           # best score, best vector, evaluations, runtime
  best.json              # best vector, metrics, decoded graph
  history.jsonl          # one record per evaluation
  snapshots.jsonl        # periodic best vectors and population fitness summaries
  checkpoints/
    state.npz            # population, fitness, best vector, t, iteration
    state.json           # RNG state
  figures/
    convergence.png
    metrics.png
    network.png
    animation.gif
    report.html
```

The run schema is version 2: `manifest.json` stores `problem.kind` (currently always `euclidean`) next to the problem's parameters (`K`, weights, MST baseline). Version 1 runs, written before `kind` existed, still load and are treated as `euclidean`. A run with an unknown schema version or problem kind fails with an error.

`history.jsonl` records include `t`, `iteration`, `stage`, `operator`, `accepted`, `score`, `best_score`, and optional `details.metrics` plus `details.theta`. With `--save-vectors`, each record also includes the candidate `vector`.

## Data

Polish settlement terminal sets fetched by `scripts/fetch_poland_cities.py` (nested prefixes of one population ranking, from 15 cities down to 5000 places):

- `data/instances/poland_{15,30,50,100,500,1000,5000}.json`

and synthetic unit-square terminal sets (regular polygons and uniform, clustered, ring, and grid layouts) generated by `scripts/gen_instances.py`:

- `data/instances/{polygon,uniform,clustered,ring,grid}_{15,30,50,100,500,1000,5000}.json`

and the main railway stations of the 15 and 30 largest cities, with populations:

- `data/instances/poland_stations_{15,30}.json`

`poland_*` coordinates are approximate settlement centres and are © GeoNames (CC BY 4.0). Station coordinates are © OpenStreetMap contributors (ODbL 1.0). Synthetic files use unit-square `x`/`y` values. They are intended for idealized experiments.

Optional fetchers write to `data/reference/`, which is ignored by Git:

```bash
python3 scripts/fetch_osm_rail.py --out data/reference/osm_rail_poland.geojson
python3 scripts/fetch_bdot10k.py --out data/reference/bdot10k_wfs.geojson
python3 scripts/build_rail_graph.py          # writes data/reference/rail_graph_pl.{npz,json}
python3 scripts/build_cost_surface.py        # writes data/reference/cost_surface_pl.npz
python3 scripts/fetch_osm_stations.py --bbox  # caches data/reference/osm_stations_poland.json
python3 scripts/build_station_instance.py     # writes data/instances/poland_stations_{15,30}.json
```

OSM data is © OpenStreetMap contributors and available under ODbL 1.0. BDOT10k is open data from GUGiK. Always retain attribution when redistributing derived data.

## Experiments and results

The experiment matrix compares FGO with differential evolution and random search under the same budget, on the station instances, for the Euclidean and corridor formulations, over 10 seeds:

```bash
python3 scripts/run_experiments.py --workers 16   # 160 runs, one JSON each in results/experiments/cells/ (~40 min on 16 cores)
python3 scripts/analyze_experiments.py            # tables, Wilcoxon tests, figures, maps, docs/results.md
python3 scripts/collect_results.py                # data summaries, single-run gallery, results/README.md
```

## Benchmarks

```bash
python3 scripts/benchmark.py \
  --max-evals 20000 --population 30 --seed 42 \
  --out runs/benchmark_20k.json
```

On the development machine, the default 20,000-evaluation budget takes about 36 s for `poland_15` and 85 s for `poland_30`. Use `--max-evals 2000` while iterating, and `--repeat` or `--sweep` for sensitivity studies. See [docs/benchmarks.md](docs/benchmarks.md) for measured runtimes, the `M` sensitivity sweep, and recommended settings.

## Repository layout

```text
src/grzybki/
  config.py            # objective and FGO configuration
  problem/             # Problem protocol, instances, projection, decoder, graph, metrics, comparison
  fgo/                 # operators, RNG, optimizer, checkpoints
  export/              # schema and JSONL writers
  viz/                 # convergence, network, animation, report
  rail/                # OSM parsing, rail graph, stations, demand
  cli.py               # Click entry points
data/instances/        # fetched Poland ladder and synthetic terminal sets
scripts/               # OSM/BDOT10k fetchers, rail graph build, benchmark harness
tests/                 # pytest suite
docs/                  # algorithm, data, and benchmark documentation
```

## License

Code is released under the MIT License. Data files retain their own licenses and attribution requirements; see [docs/data.md](docs/data.md).
