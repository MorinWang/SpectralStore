from spectralstore.query_engine import (
    Q2PathPlanner,
    Q2QualityGateConfig,
    Q2QualityGateMetrics,
    decide_q2_quality_gate,
)


def test_q2_quality_gate_enables_candidate_that_preserves_background_and_storage() -> None:
    decision = decide_q2_quality_gate(
        Q2QualityGateMetrics(
            event_hits_delta=0.05,
            background_recall_delta=0.01,
            total_vs_raw_sparse_ratio=0.8,
        ),
        Q2QualityGateConfig(
            min_event_hits_delta=-0.01,
            min_background_recall_delta=-0.02,
            max_total_vs_raw_sparse_ratio=1.0,
        ),
    )

    assert decision.enabled is True
    assert decision.reason == "enabled"
    assert decision.diagnostics["event_quality_ok"] is True
    assert decision.diagnostics["background_quality_ok"] is True
    assert decision.diagnostics["storage_ok"] is True


def test_q2_quality_gate_rejects_candidate_that_hurts_background() -> None:
    decision = decide_q2_quality_gate(
        Q2QualityGateMetrics(
            event_hits_delta=0.03,
            background_recall_delta=-0.58,
            total_vs_raw_sparse_ratio=0.3,
        )
    )

    assert decision.enabled is False
    assert decision.reason == "disabled:background_quality"
    assert decision.diagnostics["event_quality_ok"] is True
    assert decision.diagnostics["background_quality_ok"] is False


def test_q2_planner_falls_back_when_materialized_path_fails_quality_gate() -> None:
    decision = decide_q2_quality_gate(
        Q2QualityGateMetrics(
            event_hits_delta=0.0,
            background_recall_delta=-0.5,
            total_vs_raw_sparse_ratio=0.2,
        )
    )

    class DummyEngine:
        materialized_top_neighbor_index = object()
        q2_quality_gates = {"materialized_index": decision}

        def top_neighbor_materialized_index_batch(self, _queries):
            raise AssertionError("disabled materialized path should not be used")

        def top_neighbor(self, *_args, **_kwargs):
            return [(1, 0.5)]

    plan = Q2PathPlanner(DummyEngine()).plan_semantic(0, 0, 1, semantics="background")

    assert plan.path == "scan_factor_only"
    assert plan.quality_gate_enabled is False
    assert plan.fallback_reason == "disabled:background_quality"
