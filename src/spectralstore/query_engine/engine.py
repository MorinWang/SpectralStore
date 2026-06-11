"""Query engine for factorized temporal graph stores.

The engine exposes scalar query methods and batch helpers for:
- Q1 `LINK_PROB`
- Q2 `TOP_NEIGHBOR`
- Q3 `COMMUNITY`
- Q4 `TEMPORAL_TREND`
- Q5 `ANOMALY_DETECT`
"""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans

from spectralstore.compression import FactorizedTemporalStore
from spectralstore.index import (
    ExactMIPSIndex,
    ExternalANNMIPSIndex,
    IVFProductQuantizedMIPSIndex,
    MaterializedTopKIndex,
    ProductQuantizedMIPSIndex,
    RandomProjectionANNMIPSIndex,
)
from spectralstore.index import CommunityInvertedIndex, TemporalTrendIndex
from spectralstore.query_engine.index_manager import QueryIndexManager
from spectralstore.query_engine.planner import (
    Q2PathPlanner,
    Q2QualityGateDecision,
    TopNeighborQueryPlan,
)

QUERY_RESULT_SCHEMA_VERSION = 1
QUERY_RESULT_FIELDS = (
    "estimate",
    "bound",
    "used_residual",
    "method",
    "satisfied_error_tolerance",
)
LINK_QUERY_RESULT_SCHEMA: dict[str, object] = {
    "version": QUERY_RESULT_SCHEMA_VERSION,
    "fields": QUERY_RESULT_FIELDS,
}


@dataclass(frozen=True)
class BoundedQueryResult:
    """Approximate query result with an empirical absolute error bound."""

    value: float
    error_bound: float | None
    used_residual: bool | None = None
    satisfied_error_tolerance: bool | None = None
    method: str = "unknown"

    @property
    def estimate(self) -> float:
        return self.value

    @property
    def bound(self) -> float | None:
        return self.error_bound

    def as_dict(self) -> dict[str, float | bool | str | None]:
        return {
            "estimate": self.value,
            "bound": self.error_bound,
            "used_residual": self.used_residual,
            "method": self.method,
            "satisfied_error_tolerance": self.satisfied_error_tolerance,
        }


class QueryEngine:
    """Execute temporal-graph queries over a `FactorizedTemporalStore`."""

    def __init__(
        self,
        store: FactorizedTemporalStore,
        *,
        top_neighbor_index: ExactMIPSIndex | None = None,
        ann_top_neighbor_index: RandomProjectionANNMIPSIndex | None = None,
        pq_top_neighbor_index: ProductQuantizedMIPSIndex | None = None,
        ivfpq_top_neighbor_index: IVFProductQuantizedMIPSIndex | None = None,
        external_ann_top_neighbor_index: ExternalANNMIPSIndex | None = None,
        materialized_top_neighbor_index: MaterializedTopKIndex | None = None,
        community_index: CommunityInvertedIndex | None = None,
        temporal_trend_index: TemporalTrendIndex | None = None,
        raw_snapshots: list[sparse.spmatrix] | None = None,
        bound_C: float = 1.0,
        residual_rerank_multiplier: int = 4,
        method: str = "unknown",
        q2_quality_gates: dict[str, Q2QualityGateDecision] | None = None,
    ) -> None:
        self.store = store
        self.index_manager = QueryIndexManager(
            store=store,
            top_neighbor_index=top_neighbor_index,
            ann_top_neighbor_index=ann_top_neighbor_index,
            pq_top_neighbor_index=pq_top_neighbor_index,
            ivfpq_top_neighbor_index=ivfpq_top_neighbor_index,
            external_ann_top_neighbor_index=external_ann_top_neighbor_index,
            materialized_top_neighbor_index=materialized_top_neighbor_index,
            community_index=community_index,
            temporal_trend_index=temporal_trend_index,
        )
        self.q2_planner = Q2PathPlanner(self)
        self.raw_snapshots = raw_snapshots
        self.bound_C = float(bound_C)
        self.residual_rerank_multiplier = max(1, int(residual_rerank_multiplier))
        self.method = method
        self.q2_quality_gates = dict(q2_quality_gates or {})
        self._trend_cache: dict[tuple[int, int, int, int, bool], list[float]] = {}
        self._community_cache: dict[tuple[int, int, int], list[int]] = {}
        self._cache_stats = {
            "trend_hits": 0,
            "trend_misses": 0,
            "community_hits": 0,
            "community_misses": 0,
        }

    @property
    def top_neighbor_index(self) -> ExactMIPSIndex | None:
        return self.index_manager.top_neighbor_index

    @top_neighbor_index.setter
    def top_neighbor_index(self, index: ExactMIPSIndex | None) -> None:
        self.index_manager.top_neighbor_index = index

    @property
    def ann_top_neighbor_index(self) -> RandomProjectionANNMIPSIndex | None:
        return self.index_manager.ann_top_neighbor_index

    @ann_top_neighbor_index.setter
    def ann_top_neighbor_index(self, index: RandomProjectionANNMIPSIndex | None) -> None:
        self.index_manager.ann_top_neighbor_index = index

    @property
    def pq_top_neighbor_index(self) -> ProductQuantizedMIPSIndex | None:
        return self.index_manager.pq_top_neighbor_index

    @pq_top_neighbor_index.setter
    def pq_top_neighbor_index(self, index: ProductQuantizedMIPSIndex | None) -> None:
        self.index_manager.pq_top_neighbor_index = index

    @property
    def ivfpq_top_neighbor_index(self) -> IVFProductQuantizedMIPSIndex | None:
        return self.index_manager.ivfpq_top_neighbor_index

    @ivfpq_top_neighbor_index.setter
    def ivfpq_top_neighbor_index(self, index: IVFProductQuantizedMIPSIndex | None) -> None:
        self.index_manager.ivfpq_top_neighbor_index = index

    @property
    def external_ann_top_neighbor_index(self) -> ExternalANNMIPSIndex | None:
        return self.index_manager.external_ann_top_neighbor_index

    @external_ann_top_neighbor_index.setter
    def external_ann_top_neighbor_index(self, index: ExternalANNMIPSIndex | None) -> None:
        self.index_manager.external_ann_top_neighbor_index = index

    @property
    def materialized_top_neighbor_index(self) -> MaterializedTopKIndex | None:
        return self.index_manager.materialized_top_neighbor_index

    @materialized_top_neighbor_index.setter
    def materialized_top_neighbor_index(self, index: MaterializedTopKIndex | None) -> None:
        self.index_manager.materialized_top_neighbor_index = index

    @property
    def community_index(self) -> CommunityInvertedIndex | None:
        return self.index_manager.community_index

    @community_index.setter
    def community_index(self, index: CommunityInvertedIndex | None) -> None:
        self.index_manager.community_index = index

    @property
    def temporal_trend_index(self) -> TemporalTrendIndex | None:
        return self.index_manager.temporal_trend_index

    @temporal_trend_index.setter
    def temporal_trend_index(self, index: TemporalTrendIndex | None) -> None:
        self.index_manager.temporal_trend_index = index

    @classmethod
    def from_config(
        cls,
        store: FactorizedTemporalStore,
        config: dict,
        *,
        top_neighbor_index: ExactMIPSIndex | None = None,
        ann_top_neighbor_index: RandomProjectionANNMIPSIndex | None = None,
        pq_top_neighbor_index: ProductQuantizedMIPSIndex | None = None,
        ivfpq_top_neighbor_index: IVFProductQuantizedMIPSIndex | None = None,
        external_ann_top_neighbor_index: ExternalANNMIPSIndex | None = None,
        materialized_top_neighbor_index: MaterializedTopKIndex | None = None,
        community_index: CommunityInvertedIndex | None = None,
        temporal_trend_index: TemporalTrendIndex | None = None,
        raw_snapshots: list[sparse.spmatrix] | None = None,
        method: str = "unknown",
        q2_quality_gates: dict[str, Q2QualityGateDecision] | None = None,
    ) -> "QueryEngine":
        query_config = config.get("query", config)
        return cls(
            store,
            top_neighbor_index=top_neighbor_index,
            ann_top_neighbor_index=ann_top_neighbor_index,
            pq_top_neighbor_index=pq_top_neighbor_index,
            ivfpq_top_neighbor_index=ivfpq_top_neighbor_index,
            external_ann_top_neighbor_index=external_ann_top_neighbor_index,
            materialized_top_neighbor_index=materialized_top_neighbor_index,
            community_index=community_index,
            temporal_trend_index=temporal_trend_index,
            raw_snapshots=raw_snapshots,
            bound_C=float(query_config.get("bound_C", 1.0)),
            residual_rerank_multiplier=int(query_config.get("residual_rerank_multiplier", 4)),
            method=method,
            q2_quality_gates=q2_quality_gates,
        )

    def build_exact_top_neighbor_index(self) -> ExactMIPSIndex:
        """Build and cache the exact MIPS index used by indexed Q2 paths."""
        return self.index_manager.build_exact_top_neighbor_index()

    def build_ann_top_neighbor_index(
        self,
        *,
        projection_dim: int | None = None,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> RandomProjectionANNMIPSIndex:
        """Build and cache a random-projection ANN MIPS index for Q2."""
        return self.index_manager.build_ann_top_neighbor_index(
            projection_dim=projection_dim,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )

    def build_pq_top_neighbor_index(
        self,
        *,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> ProductQuantizedMIPSIndex:
        """Build and cache a product-quantized MIPS index for Q2."""
        return self.index_manager.build_pq_top_neighbor_index(
            num_subspaces=num_subspaces,
            codewords_per_subspace=codewords_per_subspace,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )

    def build_ivfpq_top_neighbor_index(
        self,
        *,
        nlist: int = 32,
        nprobe: int = 4,
        num_subspaces: int = 2,
        codewords_per_subspace: int = 16,
        candidate_multiplier: int = 4,
        random_seed: int = 0,
    ) -> IVFProductQuantizedMIPSIndex:
        """Build and cache an IVF-PQ MIPS index for Q2 candidate pruning."""
        return self.index_manager.build_ivfpq_top_neighbor_index(
            nlist=nlist,
            nprobe=nprobe,
            num_subspaces=num_subspaces,
            codewords_per_subspace=codewords_per_subspace,
            candidate_multiplier=candidate_multiplier,
            random_seed=random_seed,
        )

    def build_external_ann_top_neighbor_index(
        self,
        *,
        backend: str = "auto",
        candidate_multiplier: int = 4,
        **index_params: object,
    ) -> ExternalANNMIPSIndex:
        """Build and cache an optional external ANN MIPS index for Q2."""
        return self.index_manager.build_external_ann_top_neighbor_index(
            backend=backend,
            candidate_multiplier=candidate_multiplier,
            **index_params,
        )

    def build_materialized_top_neighbor_index(
        self,
        *,
        top_l: int,
        exclude_self: bool = True,
    ) -> MaterializedTopKIndex:
        """Build and cache precomputed factor-space Q2 top-L candidates."""
        return self.index_manager.build_materialized_top_neighbor_index(
            top_l=top_l,
            exclude_self=exclude_self,
        )

    def build_community_inverted_index(
        self,
        *,
        num_communities: int | None = None,
        random_seed: int = 0,
    ) -> CommunityInvertedIndex:
        """Build and cache Q3 community labels plus inverted membership."""
        labels = [
            self.community(
                t,
                num_communities=num_communities,
                random_seed=random_seed,
            )
            for t in range(self.store.num_steps)
        ]
        return self.index_manager.build_community_inverted_index(labels)

    def build_temporal_trend_index(self) -> TemporalTrendIndex:
        """Build and cache Q4 temporal factor weights."""
        return self.index_manager.build_temporal_trend_index()

    def attach_exact_top_neighbor_index(self, index: ExactMIPSIndex) -> None:
        """Attach a prebuilt exact Q2 index for reuse."""
        self.index_manager.attach_exact_top_neighbor_index(index)

    def attach_ann_top_neighbor_index(self, index: RandomProjectionANNMIPSIndex) -> None:
        """Attach a prebuilt ANN-prototype Q2 index for reuse."""
        self.index_manager.attach_ann_top_neighbor_index(index)

    def attach_pq_top_neighbor_index(self, index: ProductQuantizedMIPSIndex) -> None:
        """Attach a prebuilt PQ Q2 index for reuse."""
        self.index_manager.attach_pq_top_neighbor_index(index)

    def attach_ivfpq_top_neighbor_index(self, index: IVFProductQuantizedMIPSIndex) -> None:
        """Attach a prebuilt IVF-PQ Q2 index for reuse."""
        self.index_manager.attach_ivfpq_top_neighbor_index(index)

    def attach_external_ann_top_neighbor_index(self, index: ExternalANNMIPSIndex) -> None:
        """Attach a prebuilt external ANN Q2 index for reuse."""
        self.index_manager.attach_external_ann_top_neighbor_index(index)

    def attach_materialized_top_neighbor_index(self, index: MaterializedTopKIndex) -> None:
        """Attach a prebuilt materialized Q2 index for reuse."""
        self.index_manager.attach_materialized_top_neighbor_index(index)

    def attach_community_index(self, index: CommunityInvertedIndex) -> None:
        """Attach a prebuilt Q3 community inverted index for reuse."""
        self.index_manager.attach_community_index(index)

    def attach_temporal_trend_index(self, index: TemporalTrendIndex) -> None:
        """Attach a prebuilt Q4 temporal trend index for reuse."""
        self.index_manager.attach_temporal_trend_index(index)

    def save_top_neighbor_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        """Save all currently attached Q2 indexes into one artifact directory."""
        return self.index_manager.save_top_neighbor_indexes(directory)

    def load_top_neighbor_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        """Load Q2 indexes saved by :meth:`save_top_neighbor_indexes`."""
        return self.index_manager.load_top_neighbor_indexes(directory)

    def save_query_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        """Save all currently attached query indexes into one artifact directory."""
        return self.index_manager.save_query_indexes(directory)

    def load_query_indexes(self, directory: str | PathLike[str]) -> dict[str, object]:
        """Load query indexes saved by :meth:`save_query_indexes`."""
        return self.index_manager.load_query_indexes(directory)

    def link_prob(self, u: int, v: int, t: int, *, include_residual: bool = True) -> float:
        """Q1 scalar estimate for one `(u, v, t)` entry."""
        return self.store.link_score(u, v, t, include_residual=include_residual)

    def link_prob_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        include_residual: bool = True,
    ) -> list[float]:
        """Q1 batch estimate for multiple `(u, v, t)` entries."""
        return [
            self.link_prob(u, v, t, include_residual=include_residual)
            for u, v, t in queries
        ]

    def link_prob_with_error(
        self,
        u: int,
        v: int,
        t: int,
        *,
        include_residual: bool = True,
    ) -> BoundedQueryResult:
        """Q1 scalar estimate with bound metadata."""
        return BoundedQueryResult(
            value=self.store.link_score(u, v, t, include_residual=include_residual),
            error_bound=self._calibrated_entrywise_bound(
                u,
                v,
                t,
                include_residual=include_residual,
            ),
            used_residual=include_residual,
            method=self.method,
        )

    def link_prob_result(
        self,
        u: int,
        v: int,
        t: int,
        *,
        include_residual: bool = True,
    ) -> dict[str, float | bool | str | None]:
        """Return Q1 in the fixed dict schema."""
        return self.link_prob_with_error(
            u,
            v,
            t,
            include_residual=include_residual,
        ).as_dict()

    def temporal_trend_result(
        self,
        u: int,
        v: int,
        t1: int,
        t2: int,
        *,
        include_residual: bool = True,
    ) -> list[dict[str, float | bool | str | None]]:
        """Return Q4 trend in the same dict schema as Q1."""
        return [
            result.as_dict()
            for result in self.temporal_trend_with_error(
                u,
                v,
                t1,
                t2,
                include_residual=include_residual,
            )
        ]

    def temporal_trend_optimized_result(
        self,
        u: int,
        v: int,
        t1: int,
        t2: int,
        *,
        error_tolerance: float,
    ) -> list[dict[str, float | bool | str | None]]:
        """Return optimized Q4 trend with fixed dict schema."""
        return [
            result.as_dict()
            for result in self.temporal_trend_optimized(
                u,
                v,
                t1,
                t2,
                error_tolerance=error_tolerance,
            )
        ]

    def link_prob_optimized(
        self,
        u: int,
        v: int,
        t: int,
        *,
        error_tolerance: float,
    ) -> BoundedQueryResult:
        """Q1 optimized path that decides residual usage by error tolerance."""
        low_rank_bound = self._calibrated_entrywise_bound(
            u,
            v,
            t,
            include_residual=False,
        )
        if low_rank_bound is not None and low_rank_bound <= error_tolerance:
            return BoundedQueryResult(
                value=self.store.link_score(u, v, t, include_residual=False),
                error_bound=low_rank_bound,
                used_residual=False,
                satisfied_error_tolerance=True,
                method=self.method,
            )

        use_residual = bool(self.store.residuals)
        corrected_bound = self._calibrated_entrywise_bound(
            u,
            v,
            t,
            include_residual=use_residual,
        )
        return BoundedQueryResult(
            value=self.store.link_score(u, v, t, include_residual=use_residual),
            error_bound=corrected_bound,
            used_residual=use_residual,
            satisfied_error_tolerance=(
                corrected_bound is not None and corrected_bound <= error_tolerance
            ),
            method=self.method,
        )

    def _calibrated_entrywise_bound(
        self,
        u: int,
        v: int,
        t: int,
        *,
        include_residual: bool,
    ) -> float | None:
        bound = self.store.entrywise_error_bound(
            u,
            v,
            t,
            include_residual=include_residual,
        )
        if bound is None:
            return None
        if self.store.bound_sigma_max is None or self.store.bound_mu is None:
            return bound
        return float(self.bound_C * bound)

    def top_neighbor(
        self,
        u: int,
        t: int,
        k: int,
        *,
        include_residual: bool = False,
        exclude_self: bool = True,
        use_index: bool = False,
        index_mode: str = "exact",
    ) -> list[tuple[int, float]]:
        """Q2 top-k neighbors for one node and one time step."""
        if k <= 0:
            return []
        if t < 0 or t >= self.store.num_steps:
            raise IndexError("time index out of range")
        if u < 0 or u >= self.store.num_nodes:
            raise IndexError("source node index out of range")

        index = self._resolve_index(index_mode) if use_index else None
        if use_index and index is not None and (not include_residual or not self.store.residuals):
            query = self.store.left[u] * self.store.lambdas * self.store.temporal[t]
            return index.search(query, k, exclude=u if exclude_self else None)
        if use_index and index is not None and include_residual and self.store.residuals:
            return self._top_neighbor_index_with_residual_rerank(
                u,
                t,
                k,
                exclude_self=exclude_self,
                index_mode=index_mode,
            )

        scores = self._top_neighbor_row_scores(u, t, include_residual=include_residual)
        if exclude_self and 0 <= u < scores.shape[0]:
            scores[u] = -np.inf

        limit = min(k, scores.shape[0])
        candidate_indices = np.argpartition(-scores, limit - 1)[:limit]
        ordered = candidate_indices[np.argsort(-scores[candidate_indices])]
        return [(int(idx), float(scores[idx])) for idx in ordered]

    def _top_neighbor_row_scores(
        self,
        u: int,
        t: int,
        *,
        include_residual: bool,
    ) -> np.ndarray:
        query = self.store.left[u] * self.store.lambdas * self.store.temporal[t]
        scores = self.store.right @ query
        if include_residual and self.store.residuals:
            scores = scores + self.store.residual_row(t, u).toarray().reshape(-1)
        return np.asarray(scores, dtype=float)

    def top_neighbor_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        include_residual: bool = False,
        exclude_self: bool = True,
        use_index: bool = False,
        index_mode: str = "exact",
    ) -> list[list[tuple[int, float]]]:
        """Q2 batch interface for `(u, t, k)` queries."""
        return [
            self.top_neighbor(
                u,
                t,
                k,
                include_residual=include_residual,
                exclude_self=exclude_self,
                use_index=use_index,
                index_mode=index_mode,
            )
            for u, t, k in queries
        ]

    def top_neighbor_exact_index_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for exact-index factor-only paths grouped by time and k."""
        if not queries:
            return []
        index = self.top_neighbor_index or self.build_exact_top_neighbor_index()
        right_embeddings_t = np.ascontiguousarray(index.right_embeddings.T)
        results: list[list[tuple[int, float]]] = [[] for _ in queries]
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for position, (u, t, k) in enumerate(queries):
            if k <= 0:
                continue
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            groups.setdefault((t, k), []).append((position, u))

        for (t, k), items in groups.items():
            positions = [position for position, _u in items]
            sources = np.asarray([u for _position, u in items], dtype=np.int64)
            query_matrix = (
                self.store.left[sources]
                * self.store.lambdas
                * self.store.temporal[t]
            )
            score_matrix = query_matrix @ right_embeddings_t
            if exclude_self:
                score_matrix[np.arange(sources.size), sources] = -np.inf
            limit = min(k, score_matrix.shape[1])
            if limit <= 0:
                continue
            candidate_indices = np.argpartition(-score_matrix, limit - 1, axis=1)[:, :limit]
            candidate_scores = np.take_along_axis(score_matrix, candidate_indices, axis=1)
            order = np.argsort(-candidate_scores, axis=1)
            ordered_indices = np.take_along_axis(candidate_indices, order, axis=1)
            ordered_scores = np.take_along_axis(candidate_scores, order, axis=1)
            for row_index, position in enumerate(positions):
                results[position] = [
                    (int(idx), float(score))
                    for idx, score in zip(ordered_indices[row_index], ordered_scores[row_index])
                ]
        return results

    def top_neighbor_materialized_index_batch(
        self,
        queries: list[tuple[int, int, int]],
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 lookup against a materialized factor-only top-L index."""
        if not queries:
            return []
        index = self.materialized_top_neighbor_index
        if index is None:
            max_k = max((int(k) for _u, _t, k in queries), default=1)
            index = self.build_materialized_top_neighbor_index(top_l=max_k)
        results = []
        for u, t, k in queries:
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            results.append(index.search(u, t, k))
        return results

    def top_neighbor_ann_index_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for ANN factor-only paths.

        The current ANN index is a random-projection candidate pruner. Batch
        execution amortizes query construction while keeping per-query candidate
        pruning behavior identical to the scalar ANN path.
        """
        if not queries:
            return []
        index = self.ann_top_neighbor_index or self.build_ann_top_neighbor_index()
        projected_right_embeddings_t = np.ascontiguousarray(index.projected_right_embeddings.T)
        results: list[list[tuple[int, float]]] = [[] for _ in queries]
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for position, (u, t, k) in enumerate(queries):
            if k <= 0:
                continue
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            groups.setdefault((t, k), []).append((position, u))

        for (t, k), items in groups.items():
            positions = [position for position, _u in items]
            sources = np.asarray([u for _position, u in items], dtype=np.int64)
            query_matrix = (
                self.store.left[sources]
                * self.store.lambdas
                * self.store.temporal[t]
            )
            projected_queries = query_matrix @ index.projection_matrix
            coarse_scores = projected_queries @ projected_right_embeddings_t
            if exclude_self:
                coarse_scores[np.arange(sources.size), sources] = -np.inf
            candidate_count = min(
                coarse_scores.shape[1],
                max(k, int(index.candidate_multiplier) * k),
            )
            coarse_idx = np.argpartition(-coarse_scores, candidate_count - 1, axis=1)[
                :, :candidate_count
            ]
            for row_index, position in enumerate(positions):
                candidates = coarse_idx[row_index]
                fine_scores = index.right_embeddings[candidates] @ query_matrix[row_index]
                order = np.argsort(-fine_scores)[: min(k, candidates.size)]
                results[position] = [
                    (int(candidates[idx]), float(fine_scores[idx]))
                    for idx in order
                ]
        return results

    def top_neighbor_pq_index_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for product-quantized approximate MIPS paths."""
        if not queries:
            return []
        index = self.pq_top_neighbor_index or self.build_pq_top_neighbor_index()
        results: list[list[tuple[int, float]]] = [[] for _ in queries]
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for position, (u, t, k) in enumerate(queries):
            if k <= 0:
                continue
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            groups.setdefault((t, k), []).append((position, u))

        for (t, k), items in groups.items():
            positions = [position for position, _u in items]
            sources = np.asarray([u for _position, u in items], dtype=np.int64)
            query_matrix = (
                self.store.left[sources]
                * self.store.lambdas
                * self.store.temporal[t]
            )
            excludes = sources if exclude_self else None
            for position, result in zip(
                positions,
                index.batch_search(query_matrix, k, exclude=excludes),
            ):
                results[position] = result
        return results

    def top_neighbor_ann_index_residual_rerank_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for ANN candidates plus exact factor/residual rerank."""
        return self._top_neighbor_candidate_index_residual_rerank_batch(
            queries,
            index_mode="ann",
            exclude_self=exclude_self,
        )

    def top_neighbor_pq_index_residual_rerank_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for PQ candidates plus exact factor/residual rerank."""
        return self._top_neighbor_candidate_index_residual_rerank_batch(
            queries,
            index_mode="pq",
            exclude_self=exclude_self,
        )

    def top_neighbor_ivfpq_index_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for IVF-PQ approximate MIPS paths."""
        if not queries:
            return []
        index = self.ivfpq_top_neighbor_index or self.build_ivfpq_top_neighbor_index()
        results: list[list[tuple[int, float]]] = [[] for _ in queries]
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for position, (u, t, k) in enumerate(queries):
            if k <= 0:
                continue
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            groups.setdefault((t, k), []).append((position, u))

        for (t, k), items in groups.items():
            positions = [position for position, _u in items]
            sources = np.asarray([u for _position, u in items], dtype=np.int64)
            query_matrix = (
                self.store.left[sources]
                * self.store.lambdas
                * self.store.temporal[t]
            )
            excludes = sources if exclude_self else None
            for position, result in zip(
                positions,
                index.batch_search(query_matrix, k, exclude=excludes),
            ):
                results[position] = result
        return results

    def top_neighbor_ivfpq_index_residual_rerank_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for IVF-PQ candidates plus exact factor/residual rerank."""
        return self._top_neighbor_candidate_index_residual_rerank_batch(
            queries,
            index_mode="ivfpq",
            exclude_self=exclude_self,
        )

    def top_neighbor_external_ann_index_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for optional external ANN approximate MIPS paths."""
        if not queries:
            return []
        index = (
            self.external_ann_top_neighbor_index
            or self.build_external_ann_top_neighbor_index()
        )
        results: list[list[tuple[int, float]]] = [[] for _ in queries]
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for position, (u, t, k) in enumerate(queries):
            if k <= 0:
                continue
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            groups.setdefault((t, k), []).append((position, u))

        for (t, k), items in groups.items():
            positions = [position for position, _u in items]
            sources = np.asarray([u for _position, u in items], dtype=np.int64)
            query_matrix = (
                self.store.left[sources]
                * self.store.lambdas
                * self.store.temporal[t]
            )
            excludes = sources if exclude_self else None
            for position, result in zip(
                positions,
                index.batch_search(query_matrix, k, exclude=excludes),
            ):
                results[position] = result
        return results

    def top_neighbor_external_ann_index_residual_rerank_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for external ANN candidates plus exact factor/residual rerank."""
        return self._top_neighbor_candidate_index_residual_rerank_batch(
            queries,
            index_mode="external_ann",
            exclude_self=exclude_self,
        )

    def top_neighbor_exact_index_residual_rerank_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        exclude_self: bool = True,
    ) -> list[list[tuple[int, float]]]:
        """Batch Q2 for exact-index candidate generation plus residual rerank."""
        if not queries:
            return []
        index = self.top_neighbor_index or self.build_exact_top_neighbor_index()
        right_embeddings_t = np.ascontiguousarray(index.right_embeddings.T)
        results: list[list[tuple[int, float]]] = [[] for _ in queries]
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for position, (u, t, k) in enumerate(queries):
            if k <= 0:
                continue
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            groups.setdefault((t, k), []).append((position, u))

        for (t, k), items in groups.items():
            sources = np.asarray([u for _position, u in items], dtype=np.int64)
            query_matrix = (
                self.store.left[sources]
                * self.store.lambdas
                * self.store.temporal[t]
            )
            score_matrix = query_matrix @ right_embeddings_t
            if exclude_self:
                score_matrix[np.arange(sources.size), sources] = -np.inf
            residual_snapshot = self.store.residual_snapshot(t).tocsr()
            for row_index, (position, u) in enumerate(items):
                residual_row = residual_snapshot.getrow(u)
                candidate_budget = min(
                    self.store.right.shape[0],
                    max(k, self.residual_rerank_multiplier * k)
                    + residual_row.nnz
                    + (1 if exclude_self else 0),
                )
                candidate_indices = np.argpartition(
                    -score_matrix[row_index],
                    candidate_budget - 1,
                )[:candidate_budget]
                if residual_row.nnz:
                    candidate_indices = np.unique(
                        np.concatenate([candidate_indices, residual_row.indices])
                    )
                if exclude_self:
                    candidate_indices = candidate_indices[candidate_indices != u]
                scores = score_matrix[row_index, candidate_indices]
                if residual_row.nnz:
                    scores = scores + residual_row[:, candidate_indices].toarray().reshape(-1)
                order = np.argsort(-scores)[:k]
                results[position] = [
                    (int(candidate_indices[idx]), float(scores[idx]))
                    for idx in order
                ]
        return results

    def _top_neighbor_candidate_index_residual_rerank_batch(
        self,
        queries: list[tuple[int, int, int]],
        *,
        index_mode: str,
        exclude_self: bool,
    ) -> list[list[tuple[int, float]]]:
        """Batch residual rerank over candidate-pruning Q2 indexes."""
        if not queries:
            return []
        index = self._resolve_index(index_mode)
        search = getattr(index, "candidate_search", index.search)
        results: list[list[tuple[int, float]]] = [[] for _ in queries]
        groups: dict[int, list[tuple[int, int, int]]] = {}
        for position, (u, t, k) in enumerate(queries):
            if k <= 0:
                continue
            if t < 0 or t >= self.store.num_steps:
                raise IndexError("time index out of range")
            if u < 0 or u >= self.store.num_nodes:
                raise IndexError("source node index out of range")
            groups.setdefault(t, []).append((position, u, k))

        for t, items in groups.items():
            residual_snapshot = self.store.residual_snapshot(t).tocsr()
            for position, u, k in items:
                residual_row = residual_snapshot.getrow(u)
                query = self.store.left[u] * self.store.lambdas * self.store.temporal[t]
                candidate_budget = min(
                    self.store.right.shape[0],
                    max(k, self.residual_rerank_multiplier * k)
                    + residual_row.nnz
                    + (1 if exclude_self else 0),
                )
                candidates = {
                    idx
                    for idx, _score in search(
                        query,
                        candidate_budget,
                        exclude=u if exclude_self else None,
                    )
                }
                candidates.update(int(idx) for idx in residual_row.indices)
                if exclude_self:
                    candidates.discard(u)
                if not candidates:
                    continue

                candidate_array = np.fromiter(candidates, dtype=np.int64)
                scores = self.store.right[candidate_array] @ query
                if residual_row.nnz:
                    scores = scores + residual_row[:, candidate_array].toarray().reshape(-1)
                order = np.argsort(-scores)[:k]
                results[position] = [
                    (int(candidate_array[index]), float(scores[index]))
                    for index in order
                ]
        return results

    def _top_neighbor_index_with_residual_rerank(
        self,
        u: int,
        t: int,
        k: int,
        *,
        exclude_self: bool,
        index_mode: str,
    ) -> list[tuple[int, float]]:
        index = self._resolve_index(index_mode)
        if index is None:
            return self.top_neighbor(
                u,
                t,
                k,
                include_residual=True,
                exclude_self=exclude_self,
                use_index=False,
            )
        residual_row = self.store.residual_row(t, u)
        query = self.store.left[u] * self.store.lambdas * self.store.temporal[t]
        candidate_budget = min(
            self.store.right.shape[0],
            max(k, self.residual_rerank_multiplier * k)
            + residual_row.nnz
            + (1 if exclude_self else 0),
        )
        search = getattr(index, "candidate_search", index.search)
        candidates = {
            idx
            for idx, _score in search(
                query,
                candidate_budget,
                exclude=u if exclude_self else None,
            )
        }
        candidates.update(int(idx) for idx in residual_row.indices)
        if exclude_self:
            candidates.discard(u)

        if not candidates:
            return []

        candidate_array = np.fromiter(candidates, dtype=np.int64)
        scores = self.store.right[candidate_array] @ query
        if residual_row.nnz:
            residual = residual_row.tocsr()
            scores = scores + residual[:, candidate_array].toarray().reshape(-1)

        order = np.argsort(-scores)[:k]
        return [
            (int(candidate_array[index]), float(scores[index]))
            for index in order
        ]

    def temporal_trend(
        self,
        u: int,
        v: int,
        t1: int,
        t2: int,
        *,
        include_residual: bool = True,
    ) -> list[float]:
        """Q4 scalar trend values across `[t1, t2]`."""
        if t1 > t2:
            raise ValueError("t1 must be less than or equal to t2")
        if self.temporal_trend_index is None:
            return [
                self.store.link_score(u, v, t, include_residual=include_residual)
                for t in range(t1, t2 + 1)
            ]

        values = self.temporal_trend_index.trend(u, v, t1, t2)
        if include_residual and self.store.residuals:
            values = [
                value + self.store.residual_value(t, u, v)
                for value, t in zip(values, range(t1, t2 + 1))
            ]
        return values

    def temporal_trend_cached(
        self,
        u: int,
        v: int,
        t1: int,
        t2: int,
        *,
        include_residual: bool = True,
    ) -> list[float]:
        """Q4 trend path with in-memory cache."""
        key = (u, v, t1, t2, include_residual)
        cached = self._trend_cache.get(key)
        if cached is not None:
            self._cache_stats["trend_hits"] += 1
            return list(cached)
        self._cache_stats["trend_misses"] += 1
        values = self.temporal_trend(u, v, t1, t2, include_residual=include_residual)
        self._trend_cache[key] = list(values)
        return values

    def temporal_trend_with_error(
        self,
        u: int,
        v: int,
        t1: int,
        t2: int,
        *,
        include_residual: bool = True,
    ) -> list[BoundedQueryResult]:
        """Q4 trend values with bound metadata across `[t1, t2]`."""
        if t1 > t2:
            raise ValueError("t1 must be less than or equal to t2")
        return [
            self.link_prob_with_error(u, v, t, include_residual=include_residual)
            for t in range(t1, t2 + 1)
        ]

    def temporal_trend_optimized(
        self,
        u: int,
        v: int,
        t1: int,
        t2: int,
        *,
        error_tolerance: float,
    ) -> list[BoundedQueryResult]:
        """Q4 optimized trend path with per-step tolerance decisions."""
        if t1 > t2:
            raise ValueError("t1 must be less than or equal to t2")
        return [
            self.link_prob_optimized(u, v, t, error_tolerance=error_tolerance)
            for t in range(t1, t2 + 1)
        ]

    def community(
        self,
        t: int,
        *,
        num_communities: int | None = None,
        random_seed: int = 0,
    ) -> list[int]:
        """Q3 community assignment labels for one time step."""
        if t < 0 or t >= self.store.num_steps:
            raise IndexError("time index out of range")
        clusters = num_communities or self.store.rank
        if clusters <= 0:
            raise ValueError("num_communities must be positive")
        clusters = min(clusters, self.store.num_nodes)

        weights = np.sqrt(np.abs(self.store.lambdas * self.store.temporal[t]))
        embedding = np.hstack([self.store.left * weights, self.store.right * weights])
        labels = KMeans(
            n_clusters=clusters,
            random_state=random_seed,
            n_init=10,
        ).fit_predict(embedding)
        return [int(label) for label in labels]

    def community_cached(
        self,
        t: int,
        *,
        num_communities: int | None = None,
        random_seed: int = 0,
    ) -> list[int]:
        """Q3 community path with in-memory cache."""
        if self.community_index is not None:
            return self.community_index.labels(t)
        clusters = num_communities or self.store.rank
        key = (t, int(clusters), int(random_seed))
        cached = self._community_cache.get(key)
        if cached is not None:
            self._cache_stats["community_hits"] += 1
            return list(cached)
        self._cache_stats["community_misses"] += 1
        labels = self.community(t, num_communities=num_communities, random_seed=random_seed)
        self._community_cache[key] = list(labels)
        return labels

    def community_batch(
        self,
        times: list[int],
        *,
        num_communities: int | None = None,
        random_seed: int = 0,
    ) -> list[list[int]]:
        """Q3 batch interface for a list of time steps."""
        return [
            self.community_cached(
                t,
                num_communities=num_communities,
                random_seed=random_seed,
            )
            for t in times
        ]

    def community_members(self, t: int, community: int) -> list[int]:
        """Return nodes assigned to one community at time `t`."""
        if self.community_index is None:
            self.build_community_inverted_index()
        if self.community_index is None:
            return []
        return self.community_index.nodes(t, community)

    def node_community(self, t: int, node: int) -> int:
        """Return the community label for one node at time `t`."""
        if self.community_index is None:
            self.build_community_inverted_index()
        if self.community_index is None:
            raise RuntimeError("community index is unavailable")
        return self.community_index.node_community(t, node)

    def anomaly_detect(self, t: int, threshold: float) -> list[tuple[int, int, float]]:
        """Q5 anomalies for one time step and threshold."""
        if not self.store.residuals:
            return []
        matrix = self.store.residual_snapshot(t).tocoo()
        keep = np.abs(matrix.data) > threshold
        return [
            (int(row), int(col), float(value))
            for row, col, value in zip(matrix.row[keep], matrix.col[keep], matrix.data[keep])
        ]

    def anomaly_detect_batch(
        self,
        queries: list[tuple[int, float]],
    ) -> list[list[tuple[int, int, float]]]:
        """Q5 batch interface for `(t, threshold)` requests."""
        return [self.anomaly_detect(t, threshold) for t, threshold in queries]

    def top_neighbor_semantic(
        self,
        u: int,
        t: int,
        k: int,
        *,
        semantics: str,
        exclude_self: bool = True,
    ) -> TopNeighborQueryPlan:
        """Q2 query planner using explicit query semantics.

        `background`/`normal` queries use the factor layer and prefer the
        materialized top-L index. `observed`/`event` queries use the
        factor+residual layer and prefer exact candidate generation plus
        residual rerank.
        """
        return self.q2_planner.plan_semantic(
            u,
            t,
            k,
            semantics=semantics,
            exclude_self=exclude_self,
        )

    def top_neighbor_optimized(
        self,
        u: int,
        t: int,
        k: int,
        *,
        error_tolerance: float,
        exclude_self: bool = True,
        prefer_index: bool = True,
        allow_raw_fallback: bool = True,
    ) -> TopNeighborQueryPlan:
        """Q2 optimized path over factor-only/factor+residual/indexed/raw."""
        residual_row = self.store.residual_row(t, u)
        residual_bound = (
            float(np.max(np.abs(residual_row.data)))
            if residual_row.nnz > 0
            else 0.0
        )
        use_residual = residual_bound > error_tolerance and bool(self.store.residuals)
        satisfied = residual_bound <= error_tolerance or use_residual

        if allow_raw_fallback and self.raw_snapshots is not None and self.store.num_nodes <= 512:
            neighbors = self._raw_top_neighbor(u, t, k, exclude_self=exclude_self)
            return TopNeighborQueryPlan(
                neighbors=neighbors,
                path="raw_fallback",
                estimated_error_bound=0.0,
                satisfied_error_tolerance=True,
            )

        if prefer_index and k <= 64:
            if self.top_neighbor_index is not None:
                neighbors = self.top_neighbor(
                    u,
                    t,
                    k,
                    include_residual=use_residual,
                    exclude_self=exclude_self,
                    use_index=True,
                    index_mode="exact",
                )
                return TopNeighborQueryPlan(
                    neighbors=neighbors,
                    path="indexed_exact_residual" if use_residual else "indexed_exact_factor_only",
                    estimated_error_bound=residual_bound if not use_residual else 0.0,
                    satisfied_error_tolerance=satisfied,
                )
            if self.ann_top_neighbor_index is not None:
                neighbors = self.top_neighbor(
                    u,
                    t,
                    k,
                    include_residual=use_residual,
                    exclude_self=exclude_self,
                    use_index=True,
                    index_mode="ann",
                )
                return TopNeighborQueryPlan(
                    neighbors=neighbors,
                    path="indexed_ann_residual" if use_residual else "indexed_ann_factor_only",
                    estimated_error_bound=residual_bound if not use_residual else 0.0,
                    satisfied_error_tolerance=satisfied,
                )

        neighbors = self.top_neighbor(
            u,
            t,
            k,
            include_residual=use_residual,
            exclude_self=exclude_self,
            use_index=False,
        )
        return TopNeighborQueryPlan(
            neighbors=neighbors,
            path="factor_residual_scan" if use_residual else "factor_only_scan",
            estimated_error_bound=residual_bound if not use_residual else 0.0,
            satisfied_error_tolerance=satisfied,
        )

    def cache_stats(self) -> dict[str, int]:
        """Return trend/community cache hit-miss counters."""
        return {key: int(value) for key, value in self._cache_stats.items()}

    def clear_caches(self) -> None:
        """Clear query caches and reset counters."""
        self._trend_cache.clear()
        self._community_cache.clear()
        for key in self._cache_stats:
            self._cache_stats[key] = 0

    def _resolve_index(self, index_mode: str):
        return self.index_manager.resolve_top_neighbor_index(index_mode)

    def _raw_top_neighbor(
        self,
        u: int,
        t: int,
        k: int,
        *,
        exclude_self: bool,
    ) -> list[tuple[int, float]]:
        if self.raw_snapshots is None:
            raise ValueError("raw_snapshots are required for raw fallback")
        row = self.raw_snapshots[t].tocsr().getrow(u).toarray().reshape(-1)
        if exclude_self and 0 <= u < row.shape[0]:
            row[u] = -np.inf
        limit = min(k, row.shape[0])
        candidate_indices = np.argpartition(-row, limit - 1)[:limit]
        ordered = candidate_indices[np.argsort(-row[candidate_indices])]
        return [(int(idx), float(row[idx])) for idx in ordered]
