"""Product-quantized maximum inner product search index."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from spectralstore.compression import FactorizedTemporalStore
from spectralstore.index._persistence import read_npz_scalar

_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ProductQuantizedMIPSIndex:
    """PQ MIPS index over target embeddings.

    The index stores product-quantized codes and subspace codebooks. Search
    computes approximate inner products through query-specific lookup tables.
    Exact rerank, when needed, is handled by the query engine using the factor
    store as the source of exact right embeddings.
    """

    codebooks: tuple[np.ndarray, ...]
    codes: np.ndarray
    subspace_splits: np.ndarray
    candidate_multiplier: int = 4

    @classmethod
    def from_right_embeddings(
        cls,
        right_embeddings: np.ndarray,
        *,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> "ProductQuantizedMIPSIndex":
        embeddings = np.asarray(right_embeddings, dtype=float)
        if embeddings.ndim != 2:
            raise ValueError("right_embeddings must be a matrix")
        if num_subspaces <= 0:
            raise ValueError("num_subspaces must be positive")
        if codewords_per_subspace <= 0:
            raise ValueError("codewords_per_subspace must be positive")
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive")

        dim = int(embeddings.shape[1])
        subspaces = min(int(num_subspaces), dim)
        split_points = np.linspace(0, dim, subspaces + 1, dtype=np.int32)
        codes = np.empty((embeddings.shape[0], subspaces), dtype=np.uint16)
        codebooks: list[np.ndarray] = []
        for subspace in range(subspaces):
            start = int(split_points[subspace])
            end = int(split_points[subspace + 1])
            block = embeddings[:, start:end]
            n_clusters = min(int(codewords_per_subspace), max(1, block.shape[0]))
            if n_clusters == 1:
                centers = np.mean(block, axis=0, keepdims=True)
                labels = np.zeros(block.shape[0], dtype=np.uint16)
            else:
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    random_state=random_seed + subspace,
                    n_init=5,
                )
                labels = kmeans.fit_predict(block).astype(np.uint16, copy=False)
                centers = kmeans.cluster_centers_
            codebooks.append(np.asarray(centers, dtype=np.float32))
            codes[:, subspace] = labels

        return cls(
            codebooks=tuple(codebooks),
            codes=codes,
            subspace_splits=split_points,
            candidate_multiplier=int(candidate_multiplier),
        )

    @classmethod
    def from_store(
        cls,
        store: FactorizedTemporalStore,
        *,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> "ProductQuantizedMIPSIndex":
        return cls.from_right_embeddings(
            store.right,
            num_subspaces=num_subspaces,
            codewords_per_subspace=codewords_per_subspace,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )

    @property
    def num_vectors(self) -> int:
        return int(self.codes.shape[0])

    @property
    def num_subspaces(self) -> int:
        return int(self.codes.shape[1])

    @property
    def dim(self) -> int:
        return int(self.subspace_splits[-1])

    @property
    def nbytes(self) -> int:
        return int(
            self.codes.nbytes
            + self.subspace_splits.nbytes
            + sum(codebook.nbytes for codebook in self.codebooks)
        )

    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
        *,
        exclude: int | None = None,
    ) -> list[tuple[int, float]]:
        if k <= 0:
            return []
        query = np.asarray(query_embedding, dtype=float)
        if query.ndim != 1:
            raise ValueError("query_embedding must be a vector")
        if query.shape[0] != self.dim:
            raise ValueError("query embedding dimension does not match index")

        scores = self.approximate_scores(query)
        if exclude is not None and 0 <= exclude < scores.shape[0]:
            scores = scores.copy()
            scores[exclude] = -np.inf
        limit = min(k, scores.shape[0])
        candidate_indices = np.argpartition(-scores, limit - 1)[:limit]
        ordered = candidate_indices[np.argsort(-scores[candidate_indices])]
        return [(int(idx), float(scores[idx])) for idx in ordered]

    def batch_search(
        self,
        query_embeddings: np.ndarray,
        k: int,
        *,
        exclude: np.ndarray | list[int] | None = None,
    ) -> list[list[tuple[int, float]]]:
        """Search a batch of query embeddings with shared top-k."""
        queries = self._validate_queries(query_embeddings)
        if k <= 0:
            return [[] for _ in range(queries.shape[0])]
        excludes = _normalize_excludes(exclude, queries.shape[0])
        return [
            self.search(query, k, exclude=excludes[row])
            for row, query in enumerate(queries)
        ]

    def candidate_search(
        self,
        query_embedding: np.ndarray,
        k: int,
        *,
        exclude: int | None = None,
    ) -> list[tuple[int, float]]:
        """Return a larger PQ candidate pool for exact rerank by callers."""
        candidate_count = min(self.num_vectors, max(k, int(self.candidate_multiplier) * k))
        return self.search(query_embedding, candidate_count, exclude=exclude)

    def batch_candidate_search(
        self,
        query_embeddings: np.ndarray,
        k: int,
        *,
        exclude: np.ndarray | list[int] | None = None,
    ) -> list[list[tuple[int, float]]]:
        """Return larger PQ candidate pools for exact rerank by callers."""
        candidate_count = min(self.num_vectors, max(k, int(self.candidate_multiplier) * k))
        return self.batch_search(query_embeddings, candidate_count, exclude=exclude)

    def approximate_scores(self, query_embedding: np.ndarray) -> np.ndarray:
        query = np.asarray(query_embedding, dtype=float)
        scores = np.zeros(self.num_vectors, dtype=float)
        for subspace, codebook in enumerate(self.codebooks):
            start = int(self.subspace_splits[subspace])
            end = int(self.subspace_splits[subspace + 1])
            lookup = codebook @ query[start:end]
            scores += lookup[self.codes[:, subspace]]
        return scores

    def save_npz(self, path: str | PathLike[str]) -> None:
        """Persist the PQ MIPS index as a versioned NPZ artifact."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": np.asarray([_SCHEMA_VERSION], dtype=np.int32),
            "codes": self.codes,
            "subspace_splits": self.subspace_splits,
            "candidate_multiplier": np.asarray([self.candidate_multiplier], dtype=np.int32),
            "num_subspaces": np.asarray([self.num_subspaces], dtype=np.int32),
        }
        for index, codebook in enumerate(self.codebooks):
            payload[f"codebook_{index}"] = codebook
        np.savez_compressed(target, **payload)

    @classmethod
    def load_npz(cls, path: str | PathLike[str]) -> "ProductQuantizedMIPSIndex":
        """Load a PQ MIPS index saved by :meth:`save_npz`."""
        with np.load(Path(path), allow_pickle=False) as payload:
            version = read_npz_scalar(payload, "schema_version", artifact="PQ MIPS index")
            if int(version) != _SCHEMA_VERSION:
                raise ValueError(f"unsupported PQ MIPS index schema version: {int(version)}")
            num_subspaces = read_npz_scalar(
                payload,
                "num_subspaces",
                artifact="PQ MIPS index",
            )
            index = cls(
                codebooks=tuple(
                    np.asarray(payload[f"codebook_{subspace}"], dtype=np.float32)
                    for subspace in range(num_subspaces)
                ),
                codes=np.asarray(payload["codes"], dtype=np.uint16),
                subspace_splits=np.asarray(payload["subspace_splits"], dtype=np.int32),
                candidate_multiplier=read_npz_scalar(
                    payload,
                    "candidate_multiplier",
                    artifact="PQ MIPS index",
                ),
            )
        index._validate_shapes()
        return index

    def _validate_queries(self, query_embeddings: np.ndarray) -> np.ndarray:
        queries = np.asarray(query_embeddings, dtype=float)
        if queries.ndim != 2:
            raise ValueError("query_embeddings must be a matrix")
        if queries.shape[1] != self.dim:
            raise ValueError("query embedding dimension does not match index")
        return queries

    def _validate_shapes(self) -> None:
        if self.codes.ndim != 2:
            raise ValueError("codes must be a matrix")
        if self.subspace_splits.ndim != 1:
            raise ValueError("subspace_splits must be a vector")
        if self.subspace_splits.size != self.codes.shape[1] + 1:
            raise ValueError("subspace_splits size must equal num_subspaces + 1")
        if len(self.codebooks) != self.codes.shape[1]:
            raise ValueError("number of codebooks must match code columns")
        for subspace, codebook in enumerate(self.codebooks):
            start = int(self.subspace_splits[subspace])
            end = int(self.subspace_splits[subspace + 1])
            if codebook.ndim != 2:
                raise ValueError("each codebook must be a matrix")
            if codebook.shape[1] != end - start:
                raise ValueError("codebook dimension does not match subspace split")
            if np.max(self.codes[:, subspace], initial=0) >= codebook.shape[0]:
                raise ValueError("PQ code refers to a missing codeword")
        if self.candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive")


def _normalize_excludes(
    exclude: np.ndarray | list[int] | None,
    count: int,
) -> list[int | None]:
    if exclude is None:
        return [None] * count
    values = list(np.asarray(exclude, dtype=np.int64).reshape(-1))
    if len(values) != count:
        raise ValueError("exclude must have one entry per query")
    return [int(value) for value in values]
