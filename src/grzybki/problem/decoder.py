from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from ..config import ObjectiveWeights
from .base import Evaluation
from .graph import NetworkGraph, build_network
from .instance import Instance
from .metrics import MSTBaseline, Metrics, compute_metrics, terminal_mst_baseline


@dataclass
class DecodedNetwork:
    vector: np.ndarray
    graph: NetworkGraph
    metrics: Metrics
    theta: float

    @property
    def score(self) -> float:
        return self.metrics.objective

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta": self.theta,
            "metrics": self.metrics.to_dict(),
            "graph": self.graph.to_dict(),
        }

    def to_evaluation(self) -> Evaluation:
        return Evaluation(
            score=self.score,
            metrics=self.metrics.to_dict(),
            payload=self,
            extra={"theta": self.theta},
        )


@dataclass
class NetworkProblem:
    """Phase 1 idealized Euclidean Steiner network (``kind="euclidean"``)."""

    kind: ClassVar[str] = "euclidean"

    instance: Instance
    K: int
    weights: ObjectiveWeights = field(default_factory=ObjectiveWeights)

    def __post_init__(self) -> None:
        if self.K < 0:
            raise ValueError("K must be non-negative")
        if not all(terminal.has_xy for terminal in self.instance.terminals):
            if all(terminal.has_lonlat for terminal in self.instance.terminals):
                self.instance.project()
            else:
                raise ValueError("instance must be projected or contain lon/lat")
        self._terminals = self.instance.xy
        self._baseline = terminal_mst_baseline(self._terminals)
        projection = self.instance.projection
        self._km_per_unit = projection.km_per_unit if projection is not None else None

    @property
    def dimension(self) -> int:
        return 2 * self.K + 1

    @property
    def terminals(self) -> np.ndarray:
        return self._terminals

    @property
    def baseline(self) -> MSTBaseline:
        return self._baseline

    @property
    def km_per_unit(self) -> float | None:
        return self._km_per_unit

    def evaluate(self, vector: np.ndarray) -> Evaluation:
        """Score ``vector``; the decoded network is in ``payload``."""
        return self.decode(vector).to_evaluation()

    def decode(self, vector: np.ndarray) -> DecodedNetwork:
        """Decode ``vector`` into a network with its metrics."""
        return decode(
            vector,
            terminals=self._terminals,
            K=self.K,
            weights=self.weights,
            baseline=self._baseline,
            km_per_unit=self._km_per_unit,
        )

    def evaluate_graph(self, graph: NetworkGraph) -> Metrics:
        return compute_metrics(
            graph, self.weights, self._baseline, km_per_unit=self._km_per_unit
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "instance": self.instance.name,
            "n": self.instance.n,
            "K": self.K,
            "dimension": self.dimension,
            "weights": self.weights.to_dict(),
            "baseline": {
                "C_mst": self._baseline.cost,
                "D_mst": self._baseline.detour,
                "C_mst_km": (
                    None
                    if self._km_per_unit is None
                    else self._baseline.cost * self._km_per_unit
                ),
            },
            "km_per_unit": self._km_per_unit,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], instance: Instance) -> "NetworkProblem":
        """Rebuild from :meth:`to_dict` output and the run's instance.

        Baselines and ``km_per_unit`` are recomputed from ``instance``. A
        missing ``K`` defaults to ``n - 2`` and missing weights to the
        defaults, as for runs that recorded neither.
        """
        kind = data.get("kind", cls.kind)
        if kind != cls.kind:
            raise ValueError(f"expected problem kind {cls.kind!r}, got {kind!r}")
        K = int(data["K"]) if data.get("K") is not None else instance.n - 2
        weights = ObjectiveWeights.from_dict(data.get("weights") or {})
        return cls(instance, K, weights)


def decode(
    vector: np.ndarray,
    terminals: np.ndarray,
    K: int,
    weights: ObjectiveWeights | None = None,
    baseline: MSTBaseline | None = None,
    km_per_unit: float | None = None,
) -> DecodedNetwork:
    vector = np.asarray(vector, dtype=float).reshape(-1)
    expected = 2 * K + 1
    if vector.size != expected:
        raise ValueError(f"expected vector of length {expected}, got {vector.size}")
    if not np.all(np.isfinite(vector)):
        raise ValueError("vector must contain only finite values")
    terminals = np.asarray(terminals, dtype=float)
    if terminals.ndim != 2 or terminals.shape[1] != 2:
        raise ValueError("terminals must have shape (n, 2)")

    if K:
        steiner = vector[: 2 * K].reshape(K, 2)
    else:
        steiner = np.empty((0, 2), dtype=float)
    points = np.vstack([terminals, steiner])
    theta = float(vector[-1])
    graph = build_network(points, terminal_count=len(terminals), theta=theta)
    metrics = compute_metrics(graph, weights, baseline, km_per_unit=km_per_unit)
    return DecodedNetwork(
        vector=vector.copy(),
        graph=graph,
        metrics=metrics,
        theta=theta,
    )
