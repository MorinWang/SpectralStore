"""IVF-PQ maximum inner product search index."""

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
class IVFProductQuantizedMIPSIndex:
    """Inverted-file product-quantized MIPS index.

    This is the first full IVF-PQ path in SpectralStore:
    coarse centroids prune the search space, residual PQ codes score candidates
    inside probed lists, and callers can exact/rerank candidates through the
    factor store when higher accuracy is needed.
    """

    coarse_centroids: np.ndarray
    assignments: np.ndarray
    list_offsets: np.ndarray
    list_indices: np.ndarray
    codebooks: tuple[np.ndarray, ...]
    codes: np.ndarray
    subspace_splits: np.ndarray
    nprobe: int = 4
    candidate_multiplier: int = 4

    @classmethod
    def from_right_embeddings(
        cls,
        right_embeddings: np.ndarray,
        *,
        nlist: int = 32,
        nprobe: int = 4,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> "IVFProductQuantizedMIPSIndex":
        embeddings = np.asarray(right_embeddings, dtype=float)
        if embeddings.ndim != 2:
            raise ValueError("right_embeddings must be a matrix")
        if nlist <= 0:
            raise ValueError("nlist must be positive")
        if nprobe <= 0:
            raise ValueError("nprobe must be positive")
        if num_subspaces <= 0:
            raise ValueError("num_subspaces must be positive")
        if codewords_per_subspace <= 0:
            raise ValueError("codewords_per_subspace must be positive")
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive")

        num_vectors, dim = embeddings.shape
        coarse_count = min(int(nlist), num_vectors)
        if coarse_count == 1:
            coarse_centroids = np.mean(embeddings, axis=0, keepdims=True)
            assignments = np.zeros(num_vectors, dtype=np.int32)
        else:
            coarse = KMeans(
                n_clusters=coarse_count,
                random_state=random_seed,
                n_init=5,
            )
            assignments = coarse.fit_predict(embeddings).astype(np.int32, copy=False)
            coarse_centroids = np.asarray(coarse.cluster_centers_, dtype=float)

        residuals = embeddings - coarse_centroids[assignments]
        subspaces = min(int(num_subspaces), dim)
        split_points = np.linspace(0, dim, subspaces + 1, dtype=np.int32)
        codes = np.empty((num_vectors, subspaces), dtype=np.uint16)
        codebooks: list[np.ndarray] = []
        for subspace in range(subspaces):
            start = int(split_points[subspace])
            end = int(split_points[subspace + 1])
            block = residuals[:, start:end]
            codeword_count = min(int(codewords_per_subspace), max(1, num_vectors))
            if codeword_count == 1:
                centers = np.mean(block, axis=0, keepdims=True)
                labels = np.zeros(num_vectors, dtype=np.uint16)
            else:
                pq = KMeans(
                    n_clusters=codeword_count,
                    random_state=random_seed + 7919 + subspace,
                    n_init=5,
                )
                labels = pq.fit_predict(block).astype(np.uint16, copy=False)
                centers = pq.cluster_centers_
            codebooks.append(np.asarray(centers, dtype=np.float32))
            codes[:, subspace] = labels

        list_offsets, list_indices = _build_inverted_lists(assignments, coarse_count)
        return cls(
            coarse_centroids=np.asarray(coarse_centroids, dtype=np.float32),
            assignments=assignments,
            list_offsets=list_offsets,
            list_indices=list_indices,
            codebooks=tuple(codebooks),
            codes=codes,
            subspace_splits=split_points,
            nprobe=min(int(nprobe), coarse_count),
            candidate_multiplier=int(candidate_multiplier),
        )

    @classmethod
    def from_store(
        cls,
        store: FactorizedTemporalStore,
        *,
        nlist: int = 32,
        nprobe: int = 4,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> "IVFProductQuantizedMIPSIndex":
        return cls.from_right_embeddings(
            store.right,
            nlist=nlist,
            nprobe=nprobe,
            num_subspaces=num_subspaces,
            codewords_per_subspace=codewords_per_subspace,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )

    @property
    def num_vectors(self) -> int:
        return int(self.codes.shape[0])

    @property
    def nlist(self) -> int:
        return int(self.coarse_centroids.shape[0])

    @property
    def num_subspaces(self) -> int:
        return int(self.codes.shape[1])

    @property
    def dim(self) -> int:
        return int(self.subspace_splits[-1])

    @property
    def nbytes(self) -> int:
        return int(
            self.coarse_centroids.nbytes
            + self.assignments.nbytes
            + self.list_offsets.nbytes
            + self.list_indices.nbytes
            + self.codes.nbytes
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
        query = self._validate_query(query_embedding)
        candidates = self._candidate_indices(query, exclude=exclude)
        if candidates.size == 0:
            return []
        scores = self._candidate_scores(query, candidates)
        limit = min(k, candidates.size)
        selected = np.argpartition(-scores, limit - 1)[:limit]
        ordered = selected[np.argsort(-scores[selected])]
        return [(int(candidates[idx]), float(scores[idx])) for idx in ordered]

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
        candidate_count = min(self.num_vectors, max(k, int(self.candidate_multiplier) * k))
        return self.search(query_embedding, candidate_count, exclude=exclude)

    def batch_candidate_search(
        self,
        query_embeddings: np.ndarray,
        k: int,
        *,
        exclude: np.ndarray | list[int] | None = None,
    ) -> list[list[tuple[int, float]]]:
        """Return larger IVF-PQ candidate pools for exact rerank by callers."""
        candidate_count = min(self.num_vectors, max(k, int(self.candidate_multiplier) * k))
        return self.batch_search(query_embeddings, candidate_count, exclude=exclude)

    def probed_lists(self, query_embedding: np.ndarray) -> list[int]:
        query = self._validate_query(query_embedding)
        return [int(item) for item in self._probe_lists(query)]

    def save_npz(self, path: str | PathLike[str]) -> None:
        """Persist the IVF-PQ MIPS index as a versioned NPZ artifact."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": np.asarray([_SCHEMA_VERSION], dtype=np.int32),
            "coarse_centroids": self.coarse_centroids,
            "assignments": self.assignments,
            "list_offsets": self.list_offsets,
            "list_indices": self.list_indices,
            "codes": self.codes,
            "subspace_splits": self.subspace_splits,
            "nprobe": np.asarray([self.nprobe], dtype=np.int32),
            "candidate_multiplier": np.asarray([self.candidate_multiplier], dtype=np.int32),
            "num_subspaces": np.asarray([self.num_subspaces], dtype=np.int32),
        }
        for index, codebook in enumerate(self.codebooks):
            payload[f"codebook_{index}"] = codebook
        np.savez_compressed(target, **payload)

    @classmethod
    def load_npz(cls, path: str | PathLike[str]) -> "IVFProductQuantizedMIPSIndex":
        """Load an IVF-PQ MIPS index saved by :meth:`save_npz`."""
        with np.load(Path(path), allow_pickle=False) as payload:
            version = read_npz_scalar(payload, "schema_version", artifact="IVF-PQ MIPS index")
            if int(version) != _SCHEMA_VERSION:
                raise ValueError(f"unsupported IVF-PQ MIPS schema version: {int(version)}")
            num_subspaces = read_npz_scalar(
                payload,
                "num_subspaces",
                artifact="IVF-PQ MIPS index",
            )
            index = cls(
                coarse_centroids=np.asarray(payload["coarse_centroids"], dtype=np.float32),
                assignments=np.asarray(payload["assignments"], dtype=np.int32),
                list_offsets=np.asarray(payload["list_offsets"], dtype=np.int64),
                list_indices=np.asarray(payload["list_indices"], dtype=np.int32),
                codebooks=tuple(
                    np.asarray(payload[f"codebook_{subspace}"], dtype=np.float32)
                    for subspace in range(num_subspaces)
                ),
                codes=np.asarray(payload["codes"], dtype=np.uint16),
                subspace_splits=np.asarray(payload["subspace_splits"], dtype=np.int32),
                nprobe=read_npz_scalar(payload, "nprobe", artifact="IVF-PQ MIPS index"),
                candidate_multiplier=read_npz_scalar(
                    payload,
                    "candidate_multiplier",
                    artifact="IVF-PQ MIPS index",
                ),
            )
        index._validate_shapes()
        return index

    def _validate_query(self, query_embedding: np.ndarray) -> np.ndarray:
        query = np.asarray(query_embedding, dtype=float)
        if query.ndim != 1:
            raise ValueError("query_embedding must be a vector")
        if query.shape[0] != self.dim:
            raise ValueError("query embedding dimension does not match index")
        return query

    def _validate_queries(self, query_embeddings: np.ndarray) -> np.ndarray:
        queries = np.asarray(query_embeddings, dtype=float)
        if queries.ndim != 2:
            raise ValueError("query_embeddings must be a matrix")
        if queries.shape[1] != self.dim:
            raise ValueError("query embedding dimension does not match index")
        return queries

    def _probe_lists(self, query: np.ndarray) -> np.ndarray:
        coarse_scores = self.coarse_centroids @ query
        probe_count = min(max(1, int(self.nprobe)), coarse_scores.shape[0])
        selected = np.argpartition(-coarse_scores, probe_count - 1)[:probe_count]
        return selected[np.argsort(-coarse_scores[selected])]

    def _candidate_indices(self, query: np.ndarray, *, exclude: int | None) -> np.ndarray:
        probed = self._probe_lists(query)
        chunks = [
            self.list_indices[int(self.list_offsets[list_id]): int(self.list_offsets[list_id + 1])]
            for list_id in probed
            if int(self.list_offsets[list_id]) != int(self.list_offsets[list_id + 1])
        ]
        if not chunks:
            return np.asarray([], dtype=np.int32)
        candidates = np.concatenate(chunks).astype(np.int32, copy=False)
        if exclude is not None and 0 <= exclude < self.num_vectors:
            candidates = candidates[candidates != int(exclude)]
        return candidates

    def _candidate_scores(self, query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        coarse_scores = self.coarse_centroids @ query
        scores = coarse_scores[self.assignments[candidates]].astype(float, copy=True)
        for subspace, codebook in enumerate(self.codebooks):
            start = int(self.subspace_splits[subspace])
            end = int(self.subspace_splits[subspace + 1])
            lookup = codebook @ query[start:end]
            scores += lookup[self.codes[candidates, subspace]]
        return scores

    def _validate_shapes(self) -> None:
        if self.coarse_centroids.ndim != 2:
            raise ValueError("coarse_centroids must be a matrix")
        if self.assignments.ndim != 1:
            raise ValueError("assignments must be a vector")
        if self.list_offsets.shape != (self.coarse_centroids.shape[0] + 1,):
            raise ValueError("list_offsets shape must be nlist + 1")
        if self.list_indices.ndim != 1:
            raise ValueError("list_indices must be a vector")
        if self.codes.shape[0] != self.assignments.size:
            raise ValueError("codes rows must match assignments")
        if self.subspace_splits.size != self.codes.shape[1] + 1:
            raise ValueError("subspace_splits size must equal num_subspaces + 1")
        if int(self.list_offsets[-1]) != int(self.list_indices.size):
            raise ValueError("inverted list offsets do not match list_indices")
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
                raise ValueError("IVF-PQ code refers to a missing codeword")
        if self.nprobe <= 0:
            raise ValueError("nprobe must be positive")
        if self.candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive")


def _build_inverted_lists(assignments: np.ndarray, nlist: int) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.zeros(nlist + 1, dtype=np.int64)
    chunks: list[np.ndarray] = []
    cursor = 0
    for list_id in range(nlist):
        members = np.flatnonzero(assignments == list_id).astype(np.int32, copy=False)
        chunks.append(members)
        cursor += int(members.size)
        offsets[list_id + 1] = cursor
    list_indices = (
        np.concatenate(chunks).astype(np.int32, copy=False)
        if chunks
        else np.asarray([], dtype=np.int32)
    )
    return offsets, list_indices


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
