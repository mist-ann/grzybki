"""Topological rail graph in EPSG:2180 (PUWG 1992) metres."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

CRS = "EPSG:2180"
FORMAT_VERSION = 1


@dataclass
class RailGraph:
    """Undirected multigraph of rail lines.

    Nodes are junctions and line ends. Each edge is one stretch of line
    between two nodes, with its drawn geometry running from ``edge_u`` to
    ``edge_v``. Parallel tracks of one line are a single edge with
    ``tracks > 1``; distinct lines between the same two nodes stay separate
    edges.
    """

    node_xy: np.ndarray
    edge_u: np.ndarray
    edge_v: np.ndarray
    length_km: np.ndarray
    maxspeed: np.ndarray
    tracks: np.ndarray
    electrified: np.ndarray
    line_refs: list[tuple[str, ...]]
    geometry: list[np.ndarray]
    metadata: dict[str, Any] = field(default_factory=dict)
    crs: str = CRS

    def __post_init__(self) -> None:
        self.node_xy = np.asarray(self.node_xy, dtype=float).reshape(-1, 2)
        self.edge_u = np.asarray(self.edge_u, dtype=np.int64).reshape(-1)
        self.edge_v = np.asarray(self.edge_v, dtype=np.int64).reshape(-1)
        self.length_km = np.asarray(self.length_km, dtype=float).reshape(-1)
        self.maxspeed = np.asarray(self.maxspeed, dtype=float).reshape(-1)
        self.tracks = np.asarray(self.tracks, dtype=np.int64).reshape(-1)
        self.electrified = np.asarray(self.electrified, dtype=bool).reshape(-1)
        self.line_refs = [tuple(refs) for refs in self.line_refs]
        self.geometry = [np.asarray(g, dtype=float).reshape(-1, 2) for g in self.geometry]
        count = self.edge_u.size
        for name in ("edge_v", "length_km", "maxspeed", "tracks", "electrified"):
            if getattr(self, name).size != count:
                raise ValueError(f"{name} must have one entry per edge")
        if len(self.line_refs) != count or len(self.geometry) != count:
            raise ValueError("line_refs and geometry must have one entry per edge")
        if count and (
            min(self.edge_u.min(), self.edge_v.min()) < 0
            or max(self.edge_u.max(), self.edge_v.max()) >= self.node_count
        ):
            raise ValueError("edge endpoints must index node_xy")
        if np.any(self.maxspeed <= 0):
            raise ValueError("maxspeed must be positive")
        self._tree: cKDTree | None = None

    @property
    def node_count(self) -> int:
        return int(self.node_xy.shape[0])

    @property
    def edge_count(self) -> int:
        return int(self.edge_u.size)

    @property
    def time_h(self) -> np.ndarray:
        """Edge travel time at line speed, in hours."""
        return self.length_km / self.maxspeed

    @property
    def total_km(self) -> float:
        return float(self.length_km.sum())

    def to_csr(self, weight: str = "length_km") -> csr_matrix:
        """Symmetric sparse weight matrix for ``scipy.sparse.csgraph``.

        ``weight`` is ``"length_km"`` or ``"time_h"``. Of several edges
        between the same two nodes, the cheapest is kept.
        """
        if weight == "length_km":
            values = self.length_km
        elif weight == "time_h":
            values = self.time_h
        else:
            raise ValueError("weight must be 'length_km' or 'time_h'")
        n = self.node_count
        if self.edge_count == 0:
            return csr_matrix((n, n), dtype=float)
        a = np.minimum(self.edge_u, self.edge_v)
        b = np.maximum(self.edge_u, self.edge_v)
        keep = a != b
        a, b, values = a[keep], b[keep], values[keep]
        order = np.lexsort((values, b, a))
        a, b, values = a[order], b[order], values[order]
        first = np.ones(a.size, dtype=bool)
        first[1:] = (a[1:] != a[:-1]) | (b[1:] != b[:-1])
        a, b, values = a[first], b[first], values[first]
        # csgraph treats explicit zeros as missing edges.
        values = np.maximum(values, 1e-12)
        return csr_matrix(
            (np.concatenate([values, values]), (np.concatenate([a, b]), np.concatenate([b, a]))),
            shape=(n, n),
        )

    def nearest_node(self, x: float, y: float) -> tuple[int, float]:
        """Index of the node nearest to ``(x, y)`` and its distance in metres."""
        if self._tree is None:
            self._tree = cKDTree(self.node_xy)
        distance, index = self._tree.query([x, y])
        return int(index), float(distance)

    def summary(self) -> dict[str, Any]:
        degree = np.bincount(
            np.concatenate([self.edge_u, self.edge_v]), minlength=self.node_count
        )
        return {
            "nodes": self.node_count,
            "edges": self.edge_count,
            "total_km": self.total_km,
            "track_km": float(np.sum(self.length_km * self.tracks)),
            "electrified_km": float(self.length_km[self.electrified].sum()),
            "multi_track_km": float(self.length_km[self.tracks > 1].sum()),
            "dead_ends": int(np.sum(degree == 1)),
        }

    def save(self, prefix: str | Path) -> tuple[Path, Path]:
        """Write ``<prefix>.npz`` (arrays) and ``<prefix>.json`` (the rest)."""
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        npz_path = prefix.with_name(prefix.name + ".npz")
        json_path = prefix.with_name(prefix.name + ".json")
        offsets = np.zeros(self.edge_count + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(g) for g in self.geometry])
        flat = (
            np.vstack(self.geometry) if self.geometry else np.empty((0, 2), dtype=float)
        )
        np.savez_compressed(
            npz_path,
            node_xy=self.node_xy,
            edge_u=self.edge_u,
            edge_v=self.edge_v,
            length_km=self.length_km,
            maxspeed=self.maxspeed,
            tracks=self.tracks,
            electrified=self.electrified,
            geometry_xy=flat,
            geometry_offsets=offsets,
        )
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "format_version": FORMAT_VERSION,
                    "crs": self.crs,
                    "line_refs": [list(refs) for refs in self.line_refs],
                    "metadata": self.metadata,
                },
                handle,
                ensure_ascii=False,
            )
            handle.write("\n")
        return npz_path, json_path

    @classmethod
    def load(cls, prefix: str | Path) -> "RailGraph":
        prefix = Path(prefix)
        npz_path = prefix.with_name(prefix.name + ".npz")
        json_path = prefix.with_name(prefix.name + ".json")
        with json_path.open("r", encoding="utf-8") as handle:
            sidecar = json.load(handle)
        if sidecar.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"unsupported rail graph format: {sidecar.get('format_version')!r}"
            )
        with np.load(npz_path, allow_pickle=False) as data:
            offsets = data["geometry_offsets"]
            flat = data["geometry_xy"]
            geometry = [flat[offsets[i] : offsets[i + 1]] for i in range(offsets.size - 1)]
            return cls(
                node_xy=data["node_xy"],
                edge_u=data["edge_u"],
                edge_v=data["edge_v"],
                length_km=data["length_km"],
                maxspeed=data["maxspeed"],
                tracks=data["tracks"],
                electrified=data["electrified"],
                line_refs=[tuple(refs) for refs in sidecar["line_refs"]],
                geometry=geometry,
                metadata=sidecar.get("metadata", {}),
                crs=sidecar.get("crs", CRS),
            )


def to_epsg2180(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Project WGS84 lon/lat (degrees) to EPSG:2180 metres, shape ``(n, 2)``."""
    try:
        from pyproj import Transformer
    except ImportError as error:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "pyproj is required for EPSG:2180; install grzybki[geo]"
        ) from error
    transformer = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    x, y = transformer.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
