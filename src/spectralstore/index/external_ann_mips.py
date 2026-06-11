"""Optional external ANN backends for factor-space MIPS."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from spectralstore.compression import FactorizedTemporalStore
from spectralstore.index._persistence import read_npz_scalar

_SCHEMA_VERSION = 1
_BACKENDS = {"auto", "faiss_flat_ip", "faiss_ivfpq", "hnswlib_ip", "numpy"}


@dataclass
class ExternalANNMIPSIndex:
    """MIPS adapter for optional industrial ANN libraries.

    Backends:
    - `faiss_flat_ip`: FAISS exact inner-product index.
    - `faiss_ivfpq`: FAISS IVF-PQ index.
    - `hnswlib_ip`: HNSWLIB inner-product index.
    - `numpy`: exact NumPy fallback for tests/debugging, not an industrial ANN backend.

    Persistence stores embeddings plus backend metadata and rebuilds the native
    index on load. This keeps artifacts portable across machines where native
    FAISS/HNSWLIB binary serialization may differ.
    """

    right_embeddings: np.ndarray
    backend: str = "auto"
    candidate_multiplier: int = 4
    index_params: dict[str, Any] = field(default_factory=dict)
    _native_index: Any = field(default=None, init=False, repr=False, compare=False)

    @classmethod
    def from_right_embeddings(
        cls,
        right_embeddings: np.ndarray,
        *,
        backend: str = "auto",
        candidate_multiplier: int = 4,
        **index_params: Any,
    ) -> "ExternalANNMIPSIndex":
        embeddings = np.asarray(right_embeddings, dtype=np.float32)
        if embeddings.ndim != 2:
            raise ValueError("right_embeddings must be a matrix")
        if candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive")
        index = cls(
            right_embeddings=np.ascontiguousarray(embeddings),
            backend=str(backend),
            candidate_multiplier=int(candidate_multiplier),
            index_params=dict(index_params),
        )
        index._build_native_index()
        return index

    @classmethod
    def from_store(
        cls,
        store: FactorizedTemporalStore,
        *,
        backend: str = "auto",
        candidate_multiplier: int = 4,
        **index_params: Any,
    ) -> "ExternalANNMIPSIndex":
        return cls.from_right_embeddings(
            store.right,
            backend=backend,
            candidate_multiplier=candidate_multiplier,
            **index_params,
        )

    @staticmethod
    def available_backends() -> list[str]:
        """Return external ANN backends importable in the current environment."""
        output = ["numpy"]
        if _import_faiss() is not None:
            output.extend(["faiss_flat_ip", "faiss_ivfpq"])
        if _import_hnswlib() is not None:
            output.append("hnswlib_ip")
        return output

    @property
    def num_vectors(self) -> int:
        return int(self.right_embeddings.shape[0])

    @property
    def dim(self) -> int:
        return int(self.right_embeddings.shape[1])

    @property
    def nbytes(self) -> int:
        """Estimated native index bytes used for storage trade-off reporting."""
        if self.backend == "faiss_flat_ip":
            return int(self.right_embeddings.nbytes)
        if self.backend == "faiss_ivfpq":
            nlist = min(int(self.index_params.get("nlist", 64)), self.num_vectors)
            num_subspaces = int(self.index_params.get("num_subspaces", 2))
            nbits = int(self.index_params.get("nbits", 8))
            codebook_count = 2**nbits
            code_bytes = int(np.ceil(num_subspaces * nbits / 8.0)) * self.num_vectors
            ids_bytes = 8 * self.num_vectors
            coarse_bytes = nlist * self.dim * np.dtype(np.float32).itemsize
            pq_codebook_bytes = codebook_count * self.dim * np.dtype(np.float32).itemsize
            return int(code_bytes + ids_bytes + coarse_bytes + pq_codebook_bytes)
        if self.backend == "hnswlib_ip":
            graph_m = int(self.index_params.get("m", 16))
            vector_bytes = int(self.right_embeddings.nbytes)
            edge_bytes = self.num_vectors * graph_m * np.dtype(np.int32).itemsize
            label_bytes = self.num_vectors * np.dtype(np.int64).itemsize
            return int(vector_bytes + edge_bytes + label_bytes)
        return int(self.right_embeddings.nbytes + self._params_nbytes())

    @property
    def artifact_nbytes(self) -> int:
        """Portable NPZ rebuild artifact bytes before compression."""
        return int(self.right_embeddings.nbytes + self._params_nbytes())

    @property
    def backend_description(self) -> dict[str, Any]:
        """Human-readable backend metadata for manifests and preflight logs."""
        return {
            "backend": self.backend,
            "index_kind": self.index_kind,
            "num_vectors": self.num_vectors,
            "dim": self.dim,
            "candidate_multiplier": self.candidate_multiplier,
            "index_params": dict(self.index_params),
            "native_nbytes_estimate": self.nbytes,
            "artifact_nbytes_estimate": self.artifact_nbytes,
        }

    def _params_nbytes(self) -> int:
        params_bytes = len(json.dumps(self.index_params, sort_keys=True).encode("utf-8"))
        return int(params_bytes)

    @property
    def index_kind(self) -> str:
        return f"external_ann_{self.backend}"

    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
        *,
        exclude: int | None = None,
    ) -> list[tuple[int, float]]:
        if k <= 0:
            return []
        return self.batch_search(
            np.asarray(query_embedding, dtype=np.float32).reshape(1, -1),
            k,
            exclude=None if exclude is None else [exclude],
        )[0]

    def candidate_search(
        self,
        query_embedding: np.ndarray,
        k: int,
        *,
        exclude: int | None = None,
    ) -> list[tuple[int, float]]:
        candidate_count = min(self.num_vectors, max(k, self.candidate_multiplier * k))
        return self.search(query_embedding, candidate_count, exclude=exclude)

    def batch_search(
        self,
        query_embeddings: np.ndarray,
        k: int,
        *,
        exclude: np.ndarray | list[int] | None = None,
    ) -> list[list[tuple[int, float]]]:
        queries = self._validate_queries(query_embeddings)
        if k <= 0:
            return [[] for _ in range(queries.shape[0])]
        excludes = _normalize_excludes(exclude, queries.shape[0])
        search_k = min(self.num_vectors, k + (1 if exclude is not None else 0))
        labels, scores = self._native_batch_search(queries, search_k)
        return _format_batch_results(labels, scores, k=k, excludes=excludes)

    def batch_candidate_search(
        self,
        query_embeddings: np.ndarray,
        k: int,
        *,
        exclude: np.ndarray | list[int] | None = None,
    ) -> list[list[tuple[int, float]]]:
        candidate_count = min(self.num_vectors, max(k, self.candidate_multiplier * k))
        return self.batch_search(query_embeddings, candidate_count, exclude=exclude)

    def save_npz(self, path: str | PathLike[str]) -> None:
        """Persist the external ANN adapter as a versioned portable NPZ artifact."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            schema_version=np.asarray([_SCHEMA_VERSION], dtype=np.int32),
            right_embeddings=self.right_embeddings,
            backend=np.asarray(self.backend),
            candidate_multiplier=np.asarray([self.candidate_multiplier], dtype=np.int32),
            index_params_json=np.asarray(json.dumps(self.index_params, sort_keys=True)),
        )

    @classmethod
    def load_npz(cls, path: str | PathLike[str]) -> "ExternalANNMIPSIndex":
        """Load an external ANN adapter saved by :meth:`save_npz`."""
        with np.load(Path(path), allow_pickle=False) as payload:
            version = read_npz_scalar(payload, "schema_version", artifact="external ANN index")
            if int(version) != _SCHEMA_VERSION:
                raise ValueError(f"unsupported external ANN schema version: {int(version)}")
            params = json.loads(str(np.asarray(payload["index_params_json"]).item()))
            index = cls.from_right_embeddings(
                np.asarray(payload["right_embeddings"], dtype=np.float32),
                backend=str(np.asarray(payload["backend"]).item()),
                candidate_multiplier=read_npz_scalar(
                    payload,
                    "candidate_multiplier",
                    artifact="external ANN index",
                ),
                **params,
            )
        return index

    def _validate_queries(self, query_embeddings: np.ndarray) -> np.ndarray:
        queries = np.asarray(query_embeddings, dtype=np.float32)
        if queries.ndim != 2:
            raise ValueError("query_embeddings must be a matrix")
        if queries.shape[1] != self.dim:
            raise ValueError("query embedding dimension does not match index")
        return np.ascontiguousarray(queries)

    def _build_native_index(self) -> None:
        if self.backend not in _BACKENDS:
            raise ValueError(f"unsupported external ANN backend: {self.backend}")
        if self.backend == "auto":
            self.backend = _select_auto_backend()
        if self.backend == "numpy":
            self._native_index = None
            return
        if self.backend.startswith("faiss"):
            self._native_index = self._build_faiss_index()
            return
        if self.backend == "hnswlib_ip":
            self._native_index = self._build_hnswlib_index()
            return
        raise ValueError(f"unsupported external ANN backend: {self.backend}")

    def _build_faiss_index(self) -> Any:
        faiss = _require_faiss()
        if self.backend == "faiss_flat_ip":
            index = faiss.IndexFlatIP(self.dim)
            index.add(self.right_embeddings)
            return index

        nlist = min(int(self.index_params.get("nlist", 64)), self.num_vectors)
        nprobe = max(1, min(int(self.index_params.get("nprobe", 8)), nlist))
        num_subspaces = int(self.index_params.get("num_subspaces", 2))
        nbits = int(self.index_params.get("nbits", 8))
        if self.dim % num_subspaces != 0:
            raise ValueError("FAISS IVF-PQ requires dim divisible by num_subspaces")
        quantizer = faiss.IndexFlatIP(self.dim)
        index = faiss.IndexIVFPQ(
            quantizer,
            self.dim,
            nlist,
            num_subspaces,
            nbits,
            faiss.METRIC_INNER_PRODUCT,
        )
        index.train(self.right_embeddings)
        index.add(self.right_embeddings)
        index.nprobe = nprobe
        return index

    def _build_hnswlib_index(self) -> Any:
        hnswlib = _require_hnswlib()
        index = hnswlib.Index(space="ip", dim=self.dim)
        index.init_index(
            max_elements=self.num_vectors,
            ef_construction=int(self.index_params.get("ef_construction", 200)),
            M=int(self.index_params.get("m", 16)),
        )
        index.add_items(self.right_embeddings, np.arange(self.num_vectors, dtype=np.int32))
        index.set_ef(int(self.index_params.get("ef_search", 64)))
        return index

    def _native_batch_search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.backend == "numpy":
            return self._numpy_batch_search(queries, k)
        if self.backend.startswith("faiss"):
            scores, labels = self._native_index.search(queries, min(k, self.num_vectors))
            return labels.astype(np.int64), scores.astype(float)
        if self.backend == "hnswlib_ip":
            # HNSW search may fail when the requested candidate count exceeds the
            # current ef bound. Raise ef on demand so residual-rerank searches
            # with larger candidate budgets remain executable.
            requested_k = min(k, self.num_vectors)
            ef_search = min(
                self.num_vectors,
                max(int(self.index_params.get("ef_search", 64)), int(requested_k) * 2),
            )
            self._native_index.set_ef(ef_search)
            try:
                labels, distances = self._native_index.knn_query(queries, k=requested_k)
            except RuntimeError as exc:
                if "Cannot return the results in a contiguous 2D array" not in str(exc):
                    raise
                # hnswlib can still fail for batch queries when the graph cannot
                # return k neighbors for every row. A full-ef retry preserves the
                # ANN path when possible; exact fallback keeps formal runs alive
                # and is conservative for latency because it is slower.
                self._native_index.set_ef(self.num_vectors)
                try:
                    labels, distances = self._native_index.knn_query(queries, k=requested_k)
                except RuntimeError:
                    return self._numpy_batch_search(queries, requested_k)
            return labels.astype(np.int64), (1.0 - distances).astype(float)
        raise ValueError(f"unsupported external ANN backend: {self.backend}")

    def _numpy_batch_search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = queries @ self.right_embeddings.T
        limit = min(k, self.num_vectors)
        labels = np.argpartition(-scores, limit - 1, axis=1)[:, :limit]
        selected_scores = np.take_along_axis(scores, labels, axis=1)
        order = np.argsort(-selected_scores, axis=1)
        return (
            np.take_along_axis(labels, order, axis=1).astype(np.int64),
            np.take_along_axis(selected_scores, order, axis=1).astype(float),
        )


def _format_batch_results(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    k: int,
    excludes: list[int | None],
) -> list[list[tuple[int, float]]]:
    output: list[list[tuple[int, float]]] = []
    for row, exclude in enumerate(excludes):
        result = []
        for idx, score in zip(labels[row], scores[row]):
            if idx < 0:
                continue
            if exclude is not None and int(idx) == exclude:
                continue
            result.append((int(idx), float(score)))
            if len(result) >= k:
                break
        output.append(result)
    return output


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


def _select_auto_backend() -> str:
    if _import_faiss() is not None:
        return "faiss_ivfpq"
    if _import_hnswlib() is not None:
        return "hnswlib_ip"
    raise ImportError(
        "No external ANN backend is installed. Install faiss-cpu or hnswlib, "
        "or use backend='numpy' for local fallback diagnostics."
    )


def _import_faiss() -> Any | None:
    try:
        import faiss  # type: ignore[import-not-found]
    except ImportError:
        return None
    return faiss


def _require_faiss() -> Any:
    faiss = _import_faiss()
    if faiss is None:
        raise ImportError("FAISS backend requested but faiss is not installed")
    return faiss


def _import_hnswlib() -> Any | None:
    try:
        import hnswlib  # type: ignore[import-not-found]
    except ImportError:
        return None
    return hnswlib


def _require_hnswlib() -> Any:
    hnswlib = _import_hnswlib()
    if hnswlib is None:
        raise ImportError("HNSWLIB backend requested but hnswlib is not installed")
    return hnswlib
