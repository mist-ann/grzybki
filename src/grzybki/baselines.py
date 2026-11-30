"""FGO and baseline optimizers under one evaluation budget (Phase 2F).

Every algorithm sees the objective through ``BudgetedObjective``, which counts
evaluations, stops at the budget and records the best-so-far curve, so the
comparison is fair by construction: same budget, same objective, same
``[0, 1]^d`` box.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy.optimize import differential_evolution

from .config import FGOConfig
from .fgo.optimizer import FGOOptimizer


class BudgetExhausted(Exception):
    """Raised by ``BudgetedObjective`` once the budget is used up."""


class BudgetedObjective:
    def __init__(
        self, objective: Callable[[np.ndarray], Any], budget: int, curve_every: int = 100
    ) -> None:
        if budget < 1:
            raise ValueError("budget must be positive")
        self.objective = objective
        self.budget = budget
        self.curve_every = curve_every
        self.count = 0
        self.best_score = float("inf")
        self.best_vector: np.ndarray | None = None
        self.curve: list[tuple[int, float]] = []

    def __call__(self, vector: np.ndarray) -> float:
        if self.count >= self.budget:
            raise BudgetExhausted
        vector = np.clip(np.asarray(vector, dtype=float), 0.0, 1.0)
        result = self.objective(vector)
        score = float(result.score) if hasattr(result, "score") else float(result)
        self.count += 1
        if score < self.best_score:
            self.best_score = score
            self.best_vector = vector.copy()
        if self.count % self.curve_every == 0 or self.count == self.budget:
            self.curve.append((self.count, self.best_score))
        return score


@dataclass
class SearchResult:
    algorithm: str
    best_vector: np.ndarray
    best_score: float
    evaluations: int
    runtime: float
    curve: list[tuple[int, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "best_score": self.best_score,
            "best_vector": self.best_vector.tolist(),
            "evaluations": self.evaluations,
            "runtime": self.runtime,
            "curve": [list(point) for point in self.curve],
        }


def fgo_search(
    objective: Callable[[np.ndarray], Any],
    dimension: int,
    budget: int,
    seed: int,
    *,
    population: int = 30,
    curve_every: int = 100,
    **params: Any,
) -> SearchResult:
    """FGO with the CLI defaults (M=0.6, Ep=0.7, R=0.9) unless overridden."""
    wrapped = BudgetedObjective(objective, budget, curve_every)
    config = FGOConfig(
        population_size=population,
        max_evals=budget,
        seed=seed,
        snapshot_interval=0,
        checkpoint_interval=0,
        **params,
    )
    started = time.perf_counter()
    FGOOptimizer(wrapped, dimension, config).run()
    return _result("fgo", wrapped, time.perf_counter() - started)


def de_search(
    objective: Callable[[np.ndarray], Any],
    dimension: int,
    budget: int,
    seed: int,
    *,
    population: int = 30,
    curve_every: int = 100,
    strategy: str = "best1bin",
    mutation: tuple[float, float] = (0.5, 1.0),
    recombination: float = 0.7,
) -> SearchResult:
    """SciPy differential evolution, stopped exactly at the budget.

    The population is ``population`` uniform random vectors (as for FGO), the
    SciPy defaults are kept otherwise, and polishing and early stopping are
    off so that every evaluation is spent on the search.
    """
    wrapped = BudgetedObjective(objective, budget, curve_every)
    rng = np.random.default_rng(seed)
    init = rng.random((max(population, 5), dimension))
    started = time.perf_counter()
    try:
        differential_evolution(
            wrapped,
            bounds=[(0.0, 1.0)] * dimension,
            strategy=strategy,
            maxiter=10**9,
            tol=0.0,
            atol=0.0,
            mutation=mutation,
            recombination=recombination,
            rng=rng,
            polish=False,
            init=init,
            updating="immediate",
        )
    except BudgetExhausted:
        pass
    return _result("de", wrapped, time.perf_counter() - started)


def random_search(
    objective: Callable[[np.ndarray], Any],
    dimension: int,
    budget: int,
    seed: int,
    *,
    curve_every: int = 100,
    **_: Any,
) -> SearchResult:
    """Uniform random vectors in ``[0, 1]^d``."""
    wrapped = BudgetedObjective(objective, budget, curve_every)
    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    for _ in range(budget):
        wrapped(rng.random(dimension))
    return _result("random", wrapped, time.perf_counter() - started)


ALGORITHMS: dict[str, Callable[..., SearchResult]] = {
    "fgo": fgo_search,
    "de": de_search,
    "random": random_search,
}


def _result(name: str, wrapped: BudgetedObjective, runtime: float) -> SearchResult:
    if wrapped.best_vector is None:
        raise RuntimeError(f"{name} made no evaluations")
    return SearchResult(
        algorithm=name,
        best_vector=wrapped.best_vector,
        best_score=wrapped.best_score,
        evaluations=wrapped.count,
        runtime=runtime,
        curve=wrapped.curve,
    )
