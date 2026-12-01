# Data sources and formats

## Poland instances

`scripts/fetch_poland_cities.py` fetches a population ranking of Polish settlements from GeoNames and writes one instance file per size. All files are nested prefixes of one ranking, so `poland_15` is a subset of `poland_30`, which is a subset of `poland_50`, and so on:

| File | Terminals | Purpose |
| --- | --- | --- |
| `data/instances/poland_15.json` | 15 | Fast experiments and smoke runs |
| `data/instances/poland_30.json` | 30 | Main Euclidean comparison runs |
| `data/instances/poland_{50,100,500,1000,5000}.json` | 50–5,000 | Scaling studies and stress runs |

Regenerate them (writes JSON files into `data/instances/`, caches the ~2 MB dump under `data/reference/`, which is ignored by Git):

```bash
python3 scripts/fetch_poland_cities.py                       # default ladder 15..5000
python3 scripts/fetch_poland_cities.py --sizes 50 100        # subset
python3 scripts/fetch_poland_cities.py --force               # re-download the dump
```

Provenance: GeoNames Poland dump (`https://download.geonames.org/export/dump/PL.zip`), retrieved 2026-11-17. Polish populated places (feature class `P`) with population > 0 are ranked by population; city sections (`PPLX`), historical/abandoned places, and districts recorded as standalone places (Warsaw boroughs, Fordon) are dropped so no city appears twice. Coordinates are rounded to 4 decimals (~11 m). Names follow GeoNames spelling (for example `Warsaw`, not `Warszawa`).

Attribution: GeoNames, CC BY 4.0 — keep the attribution when redistributing derived data.

Each file has this shape:

```json
{
  "name": "poland_15",
  "description": "Polish settlement terminal set (15 largest places by population) for idealized FGO experiments.",
  "source": "GeoNames Poland dump (PL.zip), download.geonames.org, retrieved 2026-11-17; see docs/data.md",
  "license": "CC-BY-4.0 (GeoNames); attribution required.",
  "crs": "EPSG:4326",
  "terminals": [
    {"name": "Warsaw", "lon": 21.0111, "lat": 52.23},
    {"name": "Kraków", "lon": 19.9366, "lat": 50.0614}
  ]
}
```

Coordinates are approximate settlement centres, not station locations. They are suitable for idealized experiments and must be replaced with verified station or node coordinates before operational use.

The files load without network access:

```python
from grzybki.problem import Instance, NetworkProblem

instance = Instance.from_json("data/instances/poland_15.json")
instance.project()
problem = NetworkProblem(instance, K=13)
```

## Synthetic instances

`data/instances/` also ships synthetic terminal sets produced by `scripts/gen_instances.py`. Their terminals carry unit-square `x`/`y` coordinates (`"crs": "unit-square"`), not longitude/latitude: plotting skips the country outline for them, and kilometre metrics such as `C_km` are unavailable because there is no geographic scale.

| Files | Terminals | Layout |
| --- | --- | --- |
| `polygon_{15,30,50,100,500,1000,5000}.json` | 15, 30, 50, 100, 500, 1,000, 5,000 | exact vertices of a regular n-gon (radius 0.45, first vertex at the top) |
| `uniform_{15,30,50,100,500,1000,5000}.json` | 15, 30, 50, 100, 500, 1,000, 5,000 | uniform random points, seed 0 |
| `clustered_{15,30,50,100,500,1000,5000}.json` | 15, 30, 50, 100, 500, 1,000, 5,000 | 3 Gaussian clusters (spread 0.08), seed 0 |
| `ring_{15,30,50,100,500,1000,5000}.json` | 15, 30, 50, 100, 500, 1,000, 5,000 | noisy ring around the centre, seed 0 |
| `grid_{15,30,50,100,500,1000,5000}.json` | 15, 30, 50, 100, 500, 1,000, 5,000 | near-regular grid |

This gives 35 reproducible synthetic instances across five layouts, from small smoke-test inputs to 5,000-terminal stress-test inputs. The larger sizes are useful for scaling tests and may require substantially more runtime and memory when optimized.

The regular-polygon family gives controlled, highly symmetric benchmark sets; the exact polygon instances need no randomness and are fully reproducible, while a `--jitter` option perturbs the vertices.

Generate the full size range (writes JSON files into `data/instances/` by default):

```bash
for kind in uniform clustered ring grid polygon; do
  python3 scripts/gen_instances.py --kind "$kind" \
    --sizes 15 30 50 100 500 1000 5000 --seed 0
done
```

To generate only one layout or a subset of sizes, pass the desired `--kind` and `--sizes`, for example `python3 scripts/gen_instances.py --kind uniform --sizes 50 100 --seed 3`. The default invocation still generates only the default polygon family.

In Python the same layouts are available through `grzybki.problem.synthetic_instance(kind, n, seed=...)` with `kind` in `uniform`, `clustered`, `ring`, `grid`, `polygon` (polygon accepts `radius`, `rotation_deg`, `jitter`).

## Projection

The default projection is `epsg2180` (PUWG 1992, via `pyproj`). It is fitted to the instance extent with a 5% margin and normalized isotropically to `[0, 1]^2`, so one normalized unit is the same number of kilometres in every direction. This is the frame of the rail graph, cost surface and `grzybki compare`.

`--projection equirectangular` selects the older local approximation, which distorts distances by up to about 6% across Poland. It was the default before 30 Nov 2026. Runs made then keep their stored projection and still reload and decode exactly. A new run of the same seed gives different `J` values, because the terminal geometry changed slightly.

The projection metadata is recorded in `manifest.json`. Raw longitude/latitude values must not be passed directly to the decoder.

## Country outline (bundled)

`src/grzybki/data/outline_PL.geojson` is Poland's border from Natural Earth 1:50m admin-0 countries, v5.1.2, rounded to 4 decimals (6.5 KB, 316 points). `grzybki visualize` draws it under network plots. Natural Earth is public domain; plots carry the note "Made with Natural Earth". To regenerate it, or to add another country:

```bash
python3 scripts/build_country_outline.py --iso PL --scale 50m
```

The raw download is cached under `data/reference/` (gitignored). Only countries listed in `grzybki.viz.basemap.BUNDLED_OUTLINES` are considered when plotting.

## Optional fetchers

Fetchers are optional, require network access, and write to `data/reference/`, which is ignored by Git. They cache raw responses so repeated runs do not re-query remote services.

### OpenStreetMap rail lines

```bash
python3 scripts/fetch_osm_rail.py --out data/reference/osm_rail_poland.geojson
```

By default the script queries the Overpass API for ways tagged `railway=rail` with `usage=main` or `usage=branch`, clipped to Poland's administrative boundary (`--country PL`), and drops service tracks (`service=*`: sidings, yards, spurs). It writes GeoJSON `LineString` features. In November 2026 this returned about 27,500 ways (about 500,000 vertices, 28 MB GeoJSON) and took about 2.5 minutes.

Useful overrides:

- `--bbox min_lon,min_lat,max_lon,max_lat` replaces the country boundary with a bounding box.
- `--railway 'rail|light_rail|narrow_gauge'` widens the `railway=*` filter (a regex).
- `--usage ''` disables the `usage=*` filter; `--include-service` keeps service tracks.

The default cache is `data/reference/osm_rail_poland.json`. Use `--force` to refresh the cache; changing filters without `--force` reuses the old cached response.

Overlay the result on a run with:

```bash
grzybki visualize runs/poland_30_seed42 --reference data/reference/osm_rail_poland.geojson
```

Attribution: © OpenStreetMap contributors, ODbL 1.0.

### Topological rail graph

```bash
python3 scripts/build_rail_graph.py
```

This reads the Overpass cache above, with no network access. It writes `data/reference/rail_graph_pl.npz` (arrays) and `rail_graph_pl.json` (line refs, metadata, build report). Load the result with `grzybki.rail.RailGraph.load("data/reference/rail_graph_pl")`.

Nodes are junctions and line ends, with coordinates in EPSG:2180 metres. Each edge is one stretch of line with its polyline, `length_km`, `maxspeed`, `tracks`, `electrified` and `line_refs` (PKP PLK line numbers). `to_csr("length_km" | "time_h")` gives a SciPy shortest-path matrix. `grzybki.rail.topology` builds the graph in these steps:

1. Split ways at shared nodes and way ends.
2. Contract degree-2 nodes.
3. Project junctions onto nearby tracks of the same line (within 25 m). Dead ends also close gaps of up to 15 m to any line.
4. Merge edges of one line between the same two nodes into one edge with `tracks = k`.
5. Join the ends of same-line edges that run side by side for at least 80% of their length but reach junctions up to 3 km apart in stations.
6. Keep the largest connected component.

When tracks are joined in series, an edge takes the length-weighted harmonic mean speed, which preserves travel time. It counts as electrified only if every piece is, and it takes the smallest track count. When tracks are merged in parallel, the edge takes the fastest speed, and it counts as electrified if any track is. Requiring a shared `ref` keeps lines that only cross (for example on bridges) apart. Ways tagged only with broad gauge (`gauge=1520`) are dropped by default (`--all-gauges` keeps them). Missing `maxspeed` defaults to 80 km/h on `usage=main` lines and 60 km/h on branch lines; missing `electrified` counts as not electrified. The build report in the JSON sidecar counts each default that was used.

Built from the 15 Nov 2026 cache in about 30 s:

| Quantity | Value |
| --- | --- |
| Nodes / edges | 1,601 / 2,412 |
| Line length | 18,720 km (raw ways: 27,517 km including each track separately) |
| Multi-track / electrified | 7,215 km / ~12,000 km |
| Dropped | 354 broad-gauge ways; 19 small components, 282 km |
| Warszawa Centralna → Kraków Główny | 293 km |

Known limitations:

- About 180 km of line is still counted twice. These are tracks of one line that only partly overlap, because one continues past the other's junction.
- The dropped components are mostly lines cut off by the national border, such as lines 107/108 in the Bieszczady (linked through Ukraine) and several Sudetes lines (linked through Czechia). Line 55 near Sokołów Podlaski is probably a gap in the OSM data.

Attribution: © OpenStreetMap contributors, ODbL 1.0. The graph is a derived database under the same licence. Keep it in the ignored `data/reference/` and do not commit it.

### Stations and station instances

```bash
python3 scripts/fetch_osm_stations.py --bbox --endpoint https://overpass.kumi.systems/api/interpreter
python3 scripts/build_station_instance.py      # writes data/instances/poland_stations_{15,30}.json
```

`fetch_osm_stations.py` caches every `railway=station|halt` (nodes, ways and relations, reduced to centre points) as `data/reference/osm_stations_poland.json`. In November 2026, overpass-api.de did not respond, and the country-area query timed out on the mirror. The `--bbox` query of Poland's bounding box worked on the kumi mirror. It returned 5,979 named stations and halts, including some just across the border, but the mirror's data was from 31 May 2026. `grzybki.rail.stations.parse_stations` drops metro, tram and similar `station=*` types.

`build_station_instance.py` replaces each city of `poland_15` / `poland_30` with its main station. Stations are chosen from the `MAIN_STATIONS` table in `grzybki.rail.stations` (for example Warsaw → Warszawa Centralna, Łódź → Łódź Fabryczna, Ruda Śląska → Ruda Chebzie, Wałbrzych → Wałbrzych Miasto); other cities fall back to a "Główny/Główna" or same-name station within 15 km. City populations come from the cached GeoNames dump (`data/reference/geonames_PL.zip`), matched by name and position. The script makes no network requests. The station instances have the usual instance format, plus per-terminal lists in terminal order: `metadata.city`, `metadata.population` and `metadata.station_id` (`node/…`). `poland_stations_15` is a prefix of `poland_stations_30`. These small files are committed, with OSM and GeoNames attribution in their `license` field.

If the rail graph exists, the script also snaps each station to it with `grzybki.rail.stations.snap_points`. A station reuses the nearest node within 500 m; otherwise it splits the nearest edge, and the edge length is shared in proportion to the geometry. All 30 stations snap within 460 m (22 to existing nodes, 8 by splitting an edge), and Warszawa Centralna → Kraków Główny is 293 km.

Populations are GeoNames values; some are rounded (Gdynia 257,000, Tychy 130,000). GUS figures would be more authoritative.

### Demand

`grzybki.rail.demand.instance_demand(instance)` returns the gravity matrix `T_ij = P_i P_j / d_ij^γ`. Here `P` is `metadata.population`, `d` is the great-circle distance in km (raised to at least 1 km), and γ = 1 by default. The matrix is symmetric with a zero diagonal and `T.sum() == 1`, so a demand-weighted mean of a pair quantity `x` is `(T * x).sum()`. `weighted=False` gives every pair the same weight, matching the Euclidean formulation's unweighted `D`. With γ = 1 on `poland_stations_30`, the top pairs are Warszawa–Łódź (3.2% of demand), Katowice–Sosnowiec (2.8%) and Gdańsk–Gdynia (2.2%). The eight Upper Silesian cities together take 22.6%, so choose γ with care for demand-weighted objectives.

### BDOT10k WFS

```bash
python3 scripts/fetch_bdot10k.py \
  --type-name ms:BDOT10k_powiaty \
  --out data/reference/bdot10k_counties.geojson
```

The GUGiK WFS endpoint is:

```text
https://mapy.geoportal.gov.pl/wss/service/PZGIK/BDOT/WFS/PobieranieBDOT10k
```

The service exposes the county index (`ms:BDOT10k_powiaty`) as a WFS layer. Railway geometry is distributed in county BDOT10k packages rather than as a single nationwide WFS layer, so the default script fetches the county index and the caller can pass another available `--type-name`. The layer name and endpoint should be re-checked against the current GUGiK service before production use.

Attribution: GUGiK BDOT10k open data.

## Reference data for the real network

The following sources are useful for the real-network work. They are not bundled, and each has its own license and attribution requirements.

| Source | Use | License/terms |
| --- | --- | --- |
| OpenStreetMap / Geofabrik | Rail geometry, stations, tags | ODbL 1.0 |
| OpenRailwayMap | Rendered rail infrastructure reference | ODbL 1.0 for OSM-derived data |
| GUGiK BDOT10k | Topographic rail and infrastructure layers | Open data, attribution required |
| PKP PLK PDP API | Line and station infrastructure data | PKP PLK terms; verify before redistribution |
| PKP PLK SILK WMS | Reference maps and visualization | PKP PLK terms |
| UTK | Rail statistics and network reports | Public reports; check terms |
| GUS | City populations and administrative data | Public statistics; check terms |
| PolishTrainsGTFS | Schedules and station lists | GTFS terms; check upstream license |
| GISCO TEN-T | European TEN-T network geometry | European Commission terms; attribution required |

When combining sources, keep source names, retrieval dates, licenses, and attribution in the derived dataset metadata.

## Comparison helper

`grzybki.problem.comparison` measures how far decoded edges are from reference rail lines. The graph and reference lines must be in the same normalized coordinate space.

```python
import numpy as np
from grzybki.problem import (
    Instance,
    NetworkProblem,
    load_geojson_lines,
    project_lines,
    compare_network_to_reference,
)

instance = Instance.from_json("data/instances/poland_15.json")
instance.project()
problem = NetworkProblem(instance, K=13)

lines = load_geojson_lines("data/reference/osm_rail_poland.geojson")
lines = project_lines(instance.projection, lines)

result = problem.decode(np.zeros(problem.dimension))
comparison = compare_network_to_reference(result.graph, lines)
print(comparison["summary"])
```

`compare_network_to_reference` uses each edge midpoint and reports mean, median, 95th percentile, and maximum distance to the nearest reference polyline. This is a diagnostic, not part of the objective.

## Real-network comparison (`grzybki compare`)

`grzybki.problem.reference` compares a run with the rail graph. It works as follows:

1. Snap each terminal into the rail graph with `snap_points`.
2. Build the reference subnetwork: the union of the edges on the shortest paths (`length_km`, or `time_h` with `--path-weight`) between all terminal pairs.
3. Score it with `compute_metrics`. `C` is rail km of the subnetwork (`track_km` also counts each track); `D` uses rail path length over the straight-line distance between the true terminal positions; `FT` counts terminal-separating bridges. `J` uses the same weights and baseline as the FGO side.
4. Score the FGO network the same way, after moving it from the run's normalized frame to EPSG:2180 km (`network_to_km`).

Access legs from a terminal to its rail node are ignored, so use station instances for a fair comparison; city centres sit 0.8 km from track on average. `D_time` is the mean fastest travel time on the subnetwork divided by straight-line distance at 160 km/h.

Results for seed-42, 20k-evaluation runs, with the rail graph from the 15 Nov 2026 OSM cache:

| Run | J_FGO | J_real | C km FGO / real | D FGO / real | FT FGO / real | FGO within 5 km of reference (random) | ... of full network (random) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `poland_stations_15` | 0.907 | 2.295 | 1,622 / 7,178 | 1.310 / 1.341 | 0.39 / 0.96 | 48% (22%) | 56% (42%) |
| `poland_stations_30` | 0.911 | 2.148 | 2,216 / 9,128 | 1.372 / 1.335 | 0.39 / 0.97 | 54% (25%) | 61% (41%) |
| `poland_15` (city centres) | 0.871 | 2.078 | 1,909 / 7,323 | 1.318 / 1.232 | 0.55 / 0.97 | 50% (23%) | 60% (43%) |
| `poland_30` (city centres) | 0.788 | 1.898 | 2,994 / 10,038 | 1.475 / 1.312 | 0.72 / 0.97 | 56% (27%) | 62% (41%) |

Under this objective, the real network is much more expensive, 4–4.5 times the FGO length. It has about the same detour and far more fault tolerance. With fastest paths (`--path-weight time_h`), the `poland_stations_15` subnetwork shrinks to 4,483 km (`J_real` = 1.598, `D` = 1.380, `FT` = 0.88), because shortest-by-length routes use many slow branch lines. Pair path lengths agree strongly (Spearman 0.80–0.93), but detour ratios do not (about 0.1–0.2).

`J_FGO` matches the run's own `J` within 0.001 for runs made after the 15 Nov 2026 projection fix. The old `poland_30_seed42` run was optimized in the earlier anisotropic frame, so rescoring it in km gives 0.788 instead of its recorded 0.833.

## Corridor-aware formulation (`--problem corridor`)

`scripts/build_cost_surface.py` rasterizes the distance from each 1 km cell to the nearest rail line (780 × 732 cells, about 12 s, 1.5 MB). The multiplier is `alpha` within `--corridor-radius` of track and 1 elsewhere, applied at load time, so an `alpha` sweep needs no rebuild. `grzybki.problem.corridor.CorridorProblem` uses the Euclidean encoding and normalized frame (EPSG:2180 is required). A link costs the line integral of the multiplier, sampled once per cell. The MST minimizes cost over Delaunay edges plus 10 nearest neighbours per point; this contains the Euclidean MST, so `alpha = 1` is the Euclidean formulation. Extra edges are ranked by cost. `C` is cost normalized by the terminal-only cost-MST, and `C_km` is equivalent new-line km. `D` and `FT` are unchanged. `visualize` also draws `corridor.png`, which re-routes each link along its least-cost raster path for display only, and writes `corridor.json`.

Speed for one process is about 105 evaluations/s on `poland_stations_30` and 179 on `poland_stations_15` (Euclidean: 252 / 465). It drops to about 70 / 90 with eight runs in parallel.

**Regression:** with `alpha = 1`, all 20,000 evaluations of seed-42 runs on both station instances match `--problem euclidean` to within 2e-15, with identical final results.

**Alpha sweep** (seed 42, 20k evaluations). `J_own` is the corridor objective, and `J_geo` is the geometric Euclidean objective from `grzybki compare`. Overlap is the share of FGO length near track; the random control is 41–42% at 5 km against the full network.

| Run | alpha | J_own | J_geo | C eq-km | length km | within 2 km of any rail | within 5 km of any rail | within 5 km of reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stations_15 | 1.0 | 0.909 | 0.909 | 1,631 | 1,631 | 39% | 67% | 60% |
| stations_15 | 0.6 | 0.902 | 0.910 | 1,458 | 1,628 | 45% | 72% | 60% |
| stations_15 | 0.3 | 0.898 | 0.921 | 1,372 | 1,711 | 48% | 73% | 66% |
| stations_15 | 0.1 | 0.879 | 0.930 | 1,223 | 1,703 | 50% | 76% | 66% |
| stations_30 | 1.0 | 0.900 | 0.900 | 2,139 | 2,139 | 37% | 62% | 56% |
| stations_30 | 0.6 | 0.905 | 0.915 | 1,883 | 2,112 | 47% | 75% | 70% |
| stations_30 | 0.3 | 0.869 | 0.917 | 1,733 | 2,208 | 49% | 75% | 70% |
| stations_30 | 0.1 | 0.858 | 0.921 | 1,652 | 2,310 | 50% | 76% | 76% |

As `alpha` falls, overlap with real track rises from 62–67% to 76% within 5 km (random 41–42%). The geometric `J` worsens only slightly, by 0.02. The stations_30 run at `alpha = 0.6` has a higher `J_own` than at 1.0, which is single-seed noise.

## Data hygiene

- Do not commit large raw downloads; `data/reference/` is ignored.
- Committed Poland/synthetic instances are produced by reviewed scripts; keep the scripts, not large raw downloads, as the source of truth.
- Record the retrieval date, endpoint, query, and license for every external dataset.
- Treat approximate city centres as placeholders, not as station coordinates.
- Check that coordinates are in the expected CRS before projecting.
