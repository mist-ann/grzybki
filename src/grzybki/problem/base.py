"""Problem-independent interface between the optimizer and a formulation.

Every formulation (Phase 1 Euclidean Steiner network, Phase 2 corridor and
upgrade problems) maps a vector in ``[0, 1]^dimension`` to an
:class:`Evaluation`. The optimizer only reads ``Evaluation.score``; export and
visualization read the plain-dict ``metrics`` so they need not know which
metric set a formulation produces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Evaluation:
    """Result of evaluating one candidate vector.

    Attributes:
        score: objective value; lower is better.
        metrics: flat, JSON-ready metric values. Recorded in ``history.jsonl``
            as ``details.metrics``.
        payload: problem-specific decoded solution (for example a
            ``DecodedNetwork``). Kept in memory only, never serialized.
        extra: further JSON-ready fields recorded next to ``metrics`` in
            ``details`` (for example ``theta``).
    """

    score: float
    metrics: dict[str, Any] = field(default_factory=dict)
    payload: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    def details(self) -> dict[str, Any]:
        """The ``details`` record written to history and snapshots."""
        return {"metrics": dict(self.metrics), **self.extra}


@runtime_checkable
class Problem(Protocol):
    """What the CLI, export, and benchmarks need from a formulation."""

    @property
    def kind(self) -> str:
        """Formulation identifier, e.g. ``"euclidean"``."""
        ...

    @property
    def dimension(self) -> int:
        """Length of the solution vector."""
        ...

    def evaluate(self, vector: np.ndarray) -> Evaluation:
        """Decode ``vector`` and score it."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready problem parameters, including ``kind``."""
        ...
