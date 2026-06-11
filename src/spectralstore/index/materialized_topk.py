"""Materialized top-k candidate index for compressed Q2 queries."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

from spectralstore.compression import FactorizedTemporalStore
from spectralstore.index._persistence import read_npz_scalar

_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class MaterializedTopKIndex:
    """Precomputed factor-space top-L neighbors for every `(t, source)` row."""

    indices: np.ndarray
    scores: np.ndarray

    @classmethod
    def from_store(
        cls,
        store: FactorizedTemporalStore,
        *,
        top_l: int,
        exclude_self: bool = True,
    ) -> "MaterializedTopKIndex":
        if top_l <= 0:
            raise ValueError("top_l must be positive")
        num_steps = int(store.num_steps)
        num_nodes = int(store.num_nodes)
        limit = min(int(top_l), num_nodes)
        indices = np.empty((num_steps, num_nodes, limit), dtype=np.int32)
        scores_out = np.empty((num_steps, num_nodes, limit), dtype=np.float32)
        right_t = np.ascontiguousarray(store.right.T)
        for t in range(num_steps):
            query_matrix = store.left * store.lambdas * store.temporal[t]
            scores = query_matrix @ right_t
            if exclude_self:
                diag = np.arange(num_nodes)
                scores[diag, diag] = -np.inf
            candidate_indices = np.argpartition(-scores, limit - 1, axis=1)[:, :limit]
            candidate_scores = np.take_along_axis(scores, candidate_indices, axis=1)
            order = np.argsort(-candidate_scores, axis=1)
            ordered_indices = np.take_along_axis(candidate_indices, order, axis=1)
            ordered_scores = np.take_along_axis(candidate_scores, order, axis=1)
            indices[t] = ordered_indices.astype(np.int32, copy=False)
            scores_out[t] = ordered_scores.astype(np.float32, copy=False)
        return cls(indices=indices, scores=scores_out)

    @property
    def top_l(self) -> int:
        return int(self.indices.shape[2])

    @property
    def nbytes(self) -> int:
        return int(self.indices.nbytes + self.scores.nbytes)

    def save_npz(self, path: str | PathLike[str]) -> None:
        """Persist the materialized index as a portable NPZ artifact."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            schema_version=np.asarray([_SCHEMA_VERSION], dtype=np.int32),
            indices=self.indices,
            scores=self.scores,
        )

    @classmethod
    def load_npz(cls, path: str | PathLike[str]) -> "MaterializedTopKIndex":
        """Load a materialized top-k index saved by :meth:`save_npz`."""
        with np.load(Path(path), allow_pickle=False) as payload:
            version = read_npz_scalar(
                payload,
                "schema_version",
                artifact="materialized index",
            )
            if int(version) != _SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported materialized index schema version: {int(version)}"
                )
            indices = np.asarray(payload["indices"], dtype=np.int32)
            scores = np.asarray(payload["scores"], dtype=np.float32)

        if indices.ndim != 3:
            raise ValueError("materialized index indices must be a 3D array")
        if scores.shape != indices.shape:
            raise ValueError("materialized index scores shape must match indices shape")
        return cls(indices=indices, scores=scores)

    def search(self, u: int, t: int, k: int) -> list[tuple[int, float]]:
        if k <= 0:
            return []
        limit = min(int(k), self.top_l)
        return [
            (int(idx), float(score))
            for idx, score in zip(self.indices[t, u, :limit], self.scores[t, u, :limit])
        ]
