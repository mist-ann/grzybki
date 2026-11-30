#!/usr/bin/env python3
"""Build the corridor cost surface (distance-to-rail raster) from the rail graph.

Reads ``data/reference/rail_graph_pl`` (``scripts/build_rail_graph.py``) and
writes ``data/reference/cost_surface_pl.npz``. The corridor discount ``alpha``
and radius are applied when the surface is used (``grzybki optimize
--problem corridor --alpha ... --corridor-radius ...``), not stored here.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from grzybki.problem.costsurface import build_cost_surface
from grzybki.rail import RailGraph


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rail-graph", type=Path, default=Path("data/reference/rail_graph_pl"))
    parser.add_argument("--out", type=Path, default=Path("data/reference/cost_surface_pl.npz"))
    parser.add_argument("--cell-m", type=float, default=1000.0, help="raster cell size")
    args = parser.parse_args()

    if not args.rail_graph.with_name(args.rail_graph.name + ".npz").exists():
        print(f"error: {args.rail_graph}.npz not found; run scripts/build_rail_graph.py", file=sys.stderr)
        return 1
    started = time.perf_counter()
    rail = RailGraph.load(args.rail_graph)
    surface = build_cost_surface(rail, cell_m=args.cell_m, source=str(args.rail_graph))
    path = surface.save(args.out)
    ny, nx = surface.shape
    distance = surface.rail_distance_m
    print(f"built {nx} x {ny} cells of {args.cell_m:g} m in {time.perf_counter() - started:.1f} s")
    for radius in (500, 1000, 2000):
        print(f"  cells within {radius} m of track: {np.mean(distance <= radius):.1%}")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(surface.metadata["attribution"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
