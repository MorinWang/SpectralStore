"""Query path planners for semantic Q2 execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from spectralstore.query_engine.engine import QueryEngine


@dataclass(frozen=True)
class TopNeighborQueryPlan:
    """Plan metadata and output for optimized Q2 execution."""

    neighbors: list[tuple[int, float]]
    path: str
    estimated_error_bound: float | None
    satisfied_error_tolerance: bool | None
    quality_gate_enabled: bool | None = None
    fallback_reason: str | None = None


Q2_BACKGROUND_SEMANTICS = {"background", "normal", "factor_only"}
Q2_OBSERVED_EVENT_SEMANTICS = {"observed", "event", "observed_event"}


@dataclass(frozen=True)
class Q2QualityGateConfig:
    """Thresholds for enabling optional Q2 serving paths."""

    min_event_hits_delta: float = -0.01
    min_background_recall_delta: float = -0.02
    max_total_vs_raw_sparse_ratio: float | None = 1.0


@dataclass(frozen=True)
class Q2QualityGateMetrics:
    """Validation metrics for a candidate Q2 serving path."""

    event_hits_delta: float
    background_recall_delta: float
    total_vs_raw_sparse_ratio: float


@dataclass(frozen=True)
class Q2QualityGateDecision:
    """Decision for an optional Q2 path after quality/storage validation."""

    enabled: bool
    reason: str
    diagnostics: dict[str, float | bool | None]


def decide_q2_quality_gate(
    metrics: Q2QualityGateMetrics,
    config: Q2QualityGateConfig | None = None,
) -> Q2QualityGateDecision:
    """Decide whether an optional Q2 path can replace the baseline path."""

    config = config or Q2QualityGateConfig()
    event_ok = metrics.event_hits_delta >= float(config.min_event_hits_delta)
    background_ok = metrics.background_recall_delta >= float(config.min_background_recall_delta)
    storage_ok = (
        True
        if config.max_total_vs_raw_sparse_ratio is None
        else metrics.total_vs_raw_sparse_ratio <= float(config.max_total_vs_raw_sparse_ratio)
    )
    checks = {
        "event_quality_ok": event_ok,
        "background_quality_ok": background_ok,
        "storage_ok": storage_ok,
        "event_hits_delta": float(metrics.event_hits_delta),
        "background_recall_delta": float(metrics.background_recall_delta),
        "total_vs_raw_sparse_ratio": float(metrics.total_vs_raw_sparse_ratio),
        "min_event_hits_delta": float(config.min_event_hits_delta),
        "min_background_recall_delta": float(config.min_background_recall_delta),
        "max_total_vs_raw_sparse_ratio": (
            None
            if config.max_total_vs_raw_sparse_ratio is None
            else float(config.max_total_vs_raw_sparse_ratio)
        ),
    }
    enabled = bool(event_ok and background_ok and storage_ok)
    if enabled:
        reason = "enabled"
    else:
        failed = []
        if not event_ok:
            failed.append("event_quality")
        if not background_ok:
            failed.append("background_quality")
        if not storage_ok:
            failed.append("storage")
        reason = "disabled:" + ",".join(failed)
    return Q2QualityGateDecision(enabled=enabled, reason=reason, diagnostics=checks)


class Q2PathPlanner:
    """Route Q2 requests according to query semantics and attached indexes."""

    def __init__(self, engine: QueryEngine) -> None:
        self.engine = engine

    def _gate_decision(self, path: str) -> Q2QualityGateDecision | None:
        gates = getattr(self.engine, "q2_quality_gates", {})
        return gates.get(path)

    def _gate_allows(self, path: str) -> bool:
        decision = self._gate_decision(path)
        return True if decision is None else bool(decision.enabled)

    def _fallback_reason(self, path: str) -> str | None:
        decision = self._gate_decision(path)
        return None if decision is None or decision.enabled else decision.reason

    def plan_semantic(
        self,
        u: int,
        t: int,
        k: int,
        *,
        semantics: str,
        exclude_self: bool = True,
    ) -> TopNeighborQueryPlan:
        normalized = semantics.strip().lower().replace("-", "_")
        if normalized in Q2_BACKGROUND_SEMANTICS:
            return self._background(u, t, k, exclude_self=exclude_self)
        if normalized in Q2_OBSERVED_EVENT_SEMANTICS:
            return self._observed_event(u, t, k, exclude_self=exclude_self)
        supported = sorted(Q2_BACKGROUND_SEMANTICS | Q2_OBSERVED_EVENT_SEMANTICS)
        raise ValueError(f"unsupported Q2 semantics '{semantics}'. Supported: {supported}")

    def _background(
        self,
        u: int,
        t: int,
        k: int,
        *,
        exclude_self: bool,
    ) -> TopNeighborQueryPlan:
        if (
            self.engine.materialized_top_neighbor_index is not None
            and self._gate_allows("materialized_index")
        ):
            neighbors = self.engine.top_neighbor_materialized_index_batch([(u, t, k)])[0]
            return TopNeighborQueryPlan(
                neighbors=neighbors,
                path="materialized_index",
                estimated_error_bound=None,
                satisfied_error_tolerance=None,
                quality_gate_enabled=self._gate_decision("materialized_index") is not None,
            )
        neighbors = self.engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            exclude_self=exclude_self,
            use_index=False,
        )
        return TopNeighborQueryPlan(
            neighbors=neighbors,
            path="scan_factor_only",
            estimated_error_bound=None,
            satisfied_error_tolerance=None,
            quality_gate_enabled=False
            if self._gate_decision("materialized_index") is not None
            else None,
            fallback_reason=self._fallback_reason("materialized_index"),
        )

    def _observed_event(
        self,
        u: int,
        t: int,
        k: int,
        *,
        exclude_self: bool,
    ) -> TopNeighborQueryPlan:
        path = "exact_index_residual_rerank"
        if (
            self.engine.store.residuals
            and self.engine.top_neighbor_index is not None
            and self._gate_allows(path)
        ):
            neighbors = self.engine.top_neighbor_exact_index_residual_rerank_batch(
                [(u, t, k)],
                exclude_self=exclude_self,
            )[0]
            return TopNeighborQueryPlan(
                neighbors=neighbors,
                path=path,
                estimated_error_bound=0.0,
                satisfied_error_tolerance=True,
                quality_gate_enabled=self._gate_decision(path) is not None,
            )
        neighbors = self.engine.top_neighbor(
            u,
            t,
            k,
            include_residual=bool(self.engine.store.residuals),
            exclude_self=exclude_self,
            use_index=False,
        )
        return TopNeighborQueryPlan(
            neighbors=neighbors,
            path="scan_residual" if self.engine.store.residuals else "scan_factor_only",
            estimated_error_bound=0.0 if self.engine.store.residuals else None,
            satisfied_error_tolerance=True if self.engine.store.residuals else None,
            quality_gate_enabled=False if self._gate_decision(path) is not None else None,
            fallback_reason=self._fallback_reason(path),
        )
