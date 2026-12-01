"""Real-network experiment matrix: formulations x instances x algorithms x seeds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .baselines import ALGORITHMS
from .config import ObjectiveWeights
from .problem.instance import Instance

INSTANCES = ("poland_stations_15", "poland_stations_30")
CORRIDOR_ALPHAS = (0.6, 0.3, 0.1)
BASELINE_ALPHA = 0.3
DEFAULT_BUDGET = 20_000


@dataclass(frozen=True)
class Cell:
    formulation: str
    """``euclidean`` or ``corridor``."""
    instance: str
    algorithm: str
    seed: int
    alpha: float | None = None

    @property
    def config(self) -> str:
        """Formulation label without algorithm and seed, e.g. ``corridor_a0.3``."""
        return self.formulation if self.alpha is None else f"{self.formulation}_a{self.alpha:g}"

    @property
    def name(self) -> str:
        return f"{self.instance}__{self.config}__{self.algorithm}__s{self.seed:02d}"


def default_matrix(seeds: Iterable[int] = range(10)) -> list[Cell]:
    """FGO on every configuration; DE and random search on Euclidean and
    corridor ``alpha = 0.3``. ``alpha = 1`` is omitted because it is exactly
    the Euclidean formulation (see docs/data.md)."""
    seeds = list(seeds)
    cells = []
    for instance in INSTANCES:
        configs: list[tuple[str, float | None]] = [("euclidean", None)]
        configs += [("corridor", alpha) for alpha in CORRIDOR_ALPHAS]
        for formulation, alpha in configs:
            algorithms = ["fgo"]
            if formulation == "euclidean" or alpha == BASELINE_ALPHA:
                algorithms += ["de", "random"]
            for algorithm in algorithms:
                for seed in seeds:
                    cells.append(Cell(formulation, instance, algorithm, seed, alpha))
    return cells


def build_problem(
    cell: Cell, *, instances_dir: str | Path = "data/instances", surface: Any = None
) -> Any:
    instance = Instance.from_json(Path(instances_dir) / f"{cell.instance}.json")
    instance.project(method="epsg2180")
    K = instance.n - 2
    if cell.formulation == "euclidean":
        from .problem.decoder import NetworkProblem

        return NetworkProblem(instance, K, ObjectiveWeights())
    if cell.formulation == "corridor":
        from .problem.corridor import CorridorProblem

        if surface is None:
            raise ValueError("the corridor formulation needs a cost surface")
        return CorridorProblem(instance, K, surface, ObjectiveWeights(), alpha=float(cell.alpha))
    raise ValueError(f"unknown formulation {cell.formulation!r}")


def run_cell(
    cell: Cell,
    *,
    budget: int = DEFAULT_BUDGET,
    surface: Any = None,
    rail: Any = None,
    instances_dir: str | Path = "data/instances",
    control_count: int = 500,
) -> dict[str, Any]:
    """Optimize one cell and score its best network.

    With ``rail`` (a ``RailGraph``), the best network is also compared with
    the real network (geometric ``J``, overlap with track, ``J_real``).
    """
    problem = build_problem(cell, instances_dir=instances_dir, surface=surface)
    search = ALGORITHMS[cell.algorithm]
    result = search(problem.evaluate, problem.dimension, budget, cell.seed)
    evaluation = problem.evaluate(result.best_vector)
    record: dict[str, Any] = {
        "cell": asdict(cell),
        "name": cell.name,
        "config": cell.config,
        "budget": budget,
        **result.to_dict(),
        "metrics": evaluation.metrics,
        "theta": evaluation.extra.get("theta"),
        "evals_per_s": result.evaluations / result.runtime if result.runtime > 0 else None,
    }
    if rail is not None:
        record["comparison"] = _compare(problem, evaluation.payload, rail, control_count)
    return record


def _compare(problem: Any, decoded: Any, rail: Any, control_count: int) -> dict[str, Any]:
    from .problem.reference import compare_with_rail, network_to_km
    from .rail.graph import to_epsg2180

    instance = problem.instance
    lonlat = instance.lonlat
    terminals = to_epsg2180(lonlat[:, 0], lonlat[:, 1])
    fgo_km = network_to_km(decoded.graph, instance.projection, terminals)
    comparison = compare_with_rail(
        rail,
        terminals,
        fgo_km,
        problem.weights,
        names=instance.names,
        control_count=control_count,
    )
    data = comparison.to_dict()
    return {
        "J_geo": data["fgo"]["J"],
        "C_geo_km": data["fgo"]["C_km"],
        "D_geo": data["fgo"]["D"],
        "FT_geo": data["fgo"]["FT"],
        "J_real": data["real"]["J"],
        "overlap": data["overlap"],
        "pairs": data["pairs"],
    }


def load_cells(directory: str | Path) -> list[dict[str, Any]]:
    import json

    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(directory).glob("*.json"))
    ]


def median_iqr(values: Iterable[float]) -> tuple[float, float, float]:
    data = np.asarray(list(values), dtype=float)
    return (
        float(np.median(data)),
        float(np.percentile(data, 25)),
        float(np.percentile(data, 75)),
    )
