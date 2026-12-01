# Real-network specification

This document states what the real-network code computes: every formulation, metric, default and departure from
[real_network_notes.md](real_network_notes.md). The Euclidean formulation (the FGO operators, the Euclidean decoder
and `C`/`D`/`FT`/`J`) is specified in [algorithm_spec.md](algorithm_spec.md); data sources and licences are in [data.md](data.md);
numbers are in [results.md](results.md).

## 1. Common ground

- **Projection.** EPSG:2180 (PUWG 1992) is the default for every run since 30 Nov 2026. Terminal coordinates
  are normalized isotropically to `[0, 1]^2` with a 5% margin. Runs made earlier with the local equirectangular
  projection keep it and still decode exactly.
- **Problem interface** (`grzybki.problem.base`). A formulation has `kind`, `dimension`,
  `evaluate(x) -> Evaluation(score, metrics, payload, extra)` and `to_dict()`. The optimizer reads only `score`.
  `metrics` is a flat dict recorded in `history.jsonl` under `details.metrics`, and `extra` holds fields recorded
  next to it (`theta`).
- **Run schema v2.** `manifest.json` records `problem.kind` together with that problem's parameters.
  Version 1 runs load as `kind = "euclidean"`. `--resume` refuses runs whose terminals, projection or problem
  parameters differ.
- **Weights and baseline.** `J = w1 C/C_MST + w2 D/D_MST + w3 (1 - FT)`, with `(w1, w2, w3) = (0.4, 0.4, 0.2)`.
  `C_MST` and `D_MST` come from the terminal-only MST of the same formulation, so that MST always scores `J = 1`.

## 2. Formulations

### 2.1 Euclidean (`kind = "euclidean"`)

The solution vector is `x = (x1, y1, ..., xK, yK, theta) ∈ [0, 1]^(2K+1)`, with `K = n - 2` by default. The decoder:

1. Builds the Euclidean MST over terminals plus Steiner points.
2. Adds the shortest `floor(theta * m)` non-MST Delaunay edges.
3. Removes Steiner leaves recursively.

`C` is total length.

### 2.2 Corridor-aware Steiner network (`kind = "corridor"`, formulation A)

The encoding and normalized frame are the same as 2.1, and EPSG:2180 is required. Only the construction cost of a
straight link changes:

```text
cost(u, v) = ∫ c(p) ds,   c(p) = alpha if p is within radius of rail track, else 1
```

- **Cost surface** (`scripts/build_cost_surface.py`). The raster holds the distance from each 1 km cell centre to
  the nearest rail line of the rail graph (section 3), capped at 50 km. `c` is derived at load time, so `alpha`
  (default 0.3) and `radius` (default 1 km) are run parameters. Outside the raster `c = 1`. Lookup is bilinear,
  and the integral samples the midpoints of equal pieces no longer than one cell, so `c ≡ 1` gives exactly the
  Euclidean length.
- **MST.** The minimum-cost spanning tree over Delaunay edges plus each point's 10 nearest neighbours
  (`--corridor-neighbours 0` uses all pairs). The Euclidean MST lies within the Delaunay edges, so at
  `alpha = 1` the decoder equals 2.1.
- **Extra edges.** Delaunay edges ranked by cost.
- **Pruning.** As in 2.1.
- **Metrics.**
  - `C` is the summed construction cost, normalized by the terminal-only cost-MST. `C_km` is in equivalent
    new-line km.
  - `D` is geometric: shortest paths by Euclidean length divided by straight-line distance.
  - `FT` is unchanged.
  - `L` / `L_km` give the geometric network length.
- **Display only.** Each link is re-routed along the least-cost path on an 8-neighbour raster grid (SciPy
  Dijkstra) and shown in `corridor.png`, with routed and straight cost reported in `corridor.json`. The optimizer
  never sees routed costs.

### 2.3 Not implemented

- **Formulation B (existing-network upgrades and closures, 2D)** and its Pareto analysis: skipped by decision.
- **Extra cost layers (land use, water, Natura 2000, DEM; commit 32):** not built. The notes recommend
  rail-only results, and those layers need large external datasets.

## 3. Real network

### 3.1 Rail graph (`grzybki.rail`, `scripts/build_rail_graph.py`)

The graph is built from OSM `railway=rail`, `usage=main|branch` ways without `service=*`, clipped to Poland.
Ways tagged only with broad gauge (1520 mm) are dropped. The build:

1. Splits ways at shared nodes and way ends.
2. Contracts degree-2 nodes.
3. Projects junctions onto nearby tracks of the same line (`ref`, within 25 m), and lets dead ends close gaps of up
   to 15 m to any line.
4. Repeatedly merges same-line edges between the same two nodes, within 10% length, into one edge with
   `tracks = k`, then contracts again.
5. Joins the ends of same-line edges that lie within 25 m of each other along at least 80% of their length (end
   gap at most 3 km and 10% of the length).
6. Keeps the largest component.

When pieces are joined in series, the speed is the length-weighted harmonic mean, the edge counts as electrified
only if every piece is, and the track count is the minimum. When tracks are merged in parallel, the speed is the
maximum, the edge counts as electrified if any track is, and the track count is `max(count, max tracks)`. Missing
`maxspeed` defaults to 80 km/h (main) or 60 km/h (branch). The result is 1,601 nodes, 2,412 edges and 18,720 km;
about 180 km is still counted twice.

### 3.2 Stations and demand

- **Station instances.** `poland_stations_{15,30}` replace each city of `poland_{15,30}` by its main station
  (curated `MAIN_STATIONS` table, then a "Główny/Główna" or same-name fallback within 15 km). `metadata.population`
  holds GeoNames city populations, in terminal order.
- **Snapping** (`snap_points`). A point reuses the nearest rail node within 500 m. Otherwise it splits the nearest
  edge at the foot of the perpendicular, and the edge length is shared in proportion to the geometry.
- **Demand** (`grzybki.rail.demand`). `T_ij = P_i P_j / d_ij^gamma`, where `d` is great-circle km (at least 1 km)
  and `gamma = 1`. The matrix is symmetric with a zero diagonal, and `sum T = 1`. The unweighted mode gives every
  pair equal weight. No formulation uses demand yet; it was meant for formulation B.

### 3.3 Comparison (`grzybki compare`, `grzybki.problem.reference`)

- **Reference subnetwork.** The union of rail edges on the shortest paths (`length_km` by default, `time_h`
  optional) between all terminal pairs, after snapping. Its leaves are terminals.
- **Common frame.** The FGO network is moved to EPSG:2180 km, with edge length equal to straight-line km. Both
  networks are scored with `compute_metrics` against one terminal-MST baseline built from the true terminal
  positions. In `D`, straight-line distances use the true positions for both networks, while real path lengths are
  rail km between the snapped nodes; access legs are ignored. `D_time` is the mean fastest time on the reference
  divided by straight-line distance at 160 km/h. The run's own `J` is reported as `J_run`.
- **Overlap.** The length share of one network within 2/5/10 km of the other (precision against the reference,
  recall the reverse), and also against the full rail graph. Networks are sampled every 0.2 km. The **random
  control** is straight segments of the mean FGO edge length, with uniform centres in the terminals' bounding box
  and uniform direction.
- **Pair agreement.** Spearman correlation of FGO against real pair path lengths, and of detour ratios.

## 4. Experiments (`scripts/run_experiments.py`, `scripts/analyze_experiments.py`)

- **Algorithms** (`grzybki.baselines`). Each sees the objective through the same budget wrapper: candidates are
  clipped to `[0, 1]^d`, evaluations are counted, and the run stops exactly at the budget.
  - **FGO:** population 30, `M = 0.6`, `Ep = 0.7`, `R = 0.9`, nutrient mode `fitness`.
  - **Differential evolution:** SciPy `best1bin`, mutation (0.5, 1), recombination 0.7, an initial population of
    30 uniform random vectors, `updating = "immediate"`, no polishing and no early stopping.
  - **Random search:** uniform vectors.
- **Budget and seeds.** 20,000 evaluations per run (initial population included) and seeds 0–9. A seed fixes the
  algorithm's random stream; the instance is the same for every seed.
- **Matrix.** FGO on Euclidean and corridor `alpha ∈ {0.6, 0.3, 0.1}`. DE and random search on Euclidean and
  corridor `alpha = 0.3`. Both station instances. 160 runs in total. `alpha = 1` is omitted because it equals
  Euclidean on every evaluation (verified for seed 42 on both instances).
- **Statistics.** Median and interquartile range over seeds. FGO is compared with each baseline by a paired
  Wilcoxon signed-rank test (two-sided) per instance and formulation, without multiple-comparison correction;
  with 10 pairs, the smallest attainable p is 0.002.

## 5. Departures from real_network_notes.md

| Design | Implementation | Why |
| --- | --- | --- |
| Cluster junctions within 30 m to merge parallel tracks | Project junctions onto same-line tracks, plus a corridor end-joining step | Separately mapped tracks rarely share junctions |
| Populations from GUS | GeoNames | Already used by the pipeline; some values are rounded |
| Steiner points span the raster extent | Steiner points use the run's normalized frame | Makes `alpha = 1` exactly the Euclidean formulation |
| Cost MST over all pairs | Delaunay plus 10 nearest neighbours (all pairs optional) | Speed: ~105 evals/s on 30 stations |
| `alpha` baked into the raster | Distance raster; `alpha` and radius are run options | `alpha` sweeps need no rebuild |
| GTFS station importance | Not used | Optional in the notes |
| 2D, Pareto front, extra cost layers, PSO baseline | Not implemented | Skipped or optional |
