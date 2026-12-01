#!/usr/bin/env python3
"""Run the real-network experiment matrix in parallel, one JSON per cell.

Cells already present in the output directory are skipped, so an interrupted
run can be resumed. See ``grzybki.experiments.default_matrix`` for the matrix
and ``scripts/analyze_experiments.py`` for the tables and figures.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from grzybki.experiments import DEFAULT_BUDGET, Cell, default_matrix, run_cell  # noqa: E402

_STATE: dict = {}


def _init(surface_path: str, rail_path: str, budget: int, out: str) -> None:
    from grzybki.problem.costsurface import CostSurface
    from grzybki.rail import RailGraph

    _STATE["surface"] = CostSurface.load(surface_path)
    _STATE["rail"] = RailGraph.load(rail_path)
    _STATE["budget"] = budget
    _STATE["out"] = Path(out)


def _work(cell: Cell) -> tuple[str, float, float]:
    started = time.perf_counter()
    record = run_cell(
        cell, budget=_STATE["budget"], surface=_STATE["surface"], rail=_STATE["rail"]
    )
    path = _STATE["out"] / f"{cell.name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record), encoding="utf-8")
    tmp.replace(path)
    return cell.name, record["best_score"], time.perf_counter() - started


def _cost(cell: Cell) -> float:
    """Rough relative runtime, to start the slowest cells first."""
    size = 4.0 if cell.instance.endswith("30") else 1.0
    return size * (2.5 if cell.formulation == "corridor" else 1.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("runs/collected/experiments/cells"))
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    parser.add_argument("--cost-surface", default="data/reference/cost_surface_pl.npz")
    parser.add_argument("--rail-graph", default="data/reference/rail_graph_pl")
    parser.add_argument("--only", default=None, help="run only cells whose name contains this")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cells = [c for c in default_matrix(range(args.seeds)) if args.only is None or args.only in c.name]
    todo = [c for c in cells if not (args.out / f"{c.name}.json").exists()]
    todo.sort(key=_cost, reverse=True)
    print(f"{len(cells)} cells, {len(cells) - len(todo)} done, {len(todo)} to run on {args.workers} workers")
    if not todo:
        return 0
    started = time.perf_counter()
    with Pool(
        args.workers,
        initializer=_init,
        initargs=(args.cost_surface, args.rail_graph, args.budget, str(args.out)),
    ) as pool:
        for index, (name, score, seconds) in enumerate(pool.imap_unordered(_work, todo), start=1):
            elapsed = time.perf_counter() - started
            print(f"[{index}/{len(todo)}] {name}: J={score:.4f} ({seconds:.0f} s, {elapsed / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
