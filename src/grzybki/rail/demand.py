"""Origin–destination demand between terminals (gravity model).

``T[i, j] = P_i * P_j / d_ij ** gamma``, symmetric with a zero diagonal and
normalized so that ``T.sum() == 1`` (each unordered pair appears twice). A
demand-weighted mean of a pair quantity ``x`` is ``(T * x).sum()``. The
unweighted mode gives every pair the same weight, matching the Euclidean
formulation's ``D``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def gravity_demand(
    populations: np.ndarray,
    distances_km: np.ndarray,
    gamma: float = 1.0,
    min_distance_km: float = 1.0,
) -> np.ndarray:
    """Normalized gravity demand matrix.

    Distances below ``min_distance_km`` are raised to it, so near-coincident
    terminals do not dominate.
    """
    populations = np.asarray(populations, dtype=float).reshape(-1)
    distances = np.asarray(distances_km, dtype=float)
    n = populations.size
    if n < 2:
        raise ValueError("at least two terminals are required")
    if distances.shape != (n, n):
        raise ValueError(f"distances must have shape ({n}, {n})")
    if np.any(~np.isfinite(populations)) or np.any(populations <= 0):
        raise ValueError("populations must be positive")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if min_distance_km <= 0:
        raise ValueError("min_distance_km must be positive")
    distances = np.maximum(distances, min_distance_km)
    demand = np.outer(populations, populations) / distances**gamma
    np.fill_diagonal(demand, 0.0)
    demand = 0.5 * (demand + demand.T)
    return demand / demand.sum()


def uniform_demand(n: int) -> np.ndarray:
    """Every unordered pair weighted equally; ``T.sum() == 1``."""
    if n < 2:
        raise ValueError("at least two terminals are required")
    demand = np.full((n, n), 1.0 / (n * (n - 1)))
    np.fill_diagonal(demand, 0.0)
    return demand


def haversine_km(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distances in km for points in degrees."""
    lon = np.radians(np.asarray(lon, dtype=float).reshape(-1))
    lat = np.radians(np.asarray(lat, dtype=float).reshape(-1))
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def instance_demand(
    instance: Any,
    *,
    weighted: bool = True,
    gamma: float = 1.0,
    min_distance_km: float = 1.0,
) -> np.ndarray:
    """Demand between an instance's terminals.

    The weighted mode reads ``instance.metadata["population"]`` (one value per
    terminal, in terminal order) and needs lon/lat terminals.
    """
    terminals = instance.terminals
    if not weighted:
        return uniform_demand(len(terminals))
    populations = (instance.metadata or {}).get("population")
    if populations is None:
        raise ValueError(f"instance {instance.name!r} has no metadata.population")
    if len(populations) != len(terminals):
        raise ValueError("metadata.population must have one value per terminal")
    if not all(terminal.has_lonlat for terminal in terminals):
        raise ValueError("gravity demand needs lon/lat terminals")
    distances = haversine_km(
        [terminal.lon for terminal in terminals], [terminal.lat for terminal in terminals]
    )
    return gravity_demand(populations, distances, gamma=gamma, min_distance_km=min_distance_km)
