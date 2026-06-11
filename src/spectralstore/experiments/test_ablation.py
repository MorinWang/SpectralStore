import csv

import numpy as np
from scipy import sparse

from spectralstore.compression import FactorizedTemporalStore, TemporalCOOResidualStore
from spectralstore.experiments.ablation import (
    run_ablation,
    strip_residual_layer,
    write_outputs,
)


def tiny_config() -> dict:
    return {
        "random_seed": 2026,
        "seeds": [2026],
        "datasets": [
            {
                "name": "tiny_attack",
                "kind": "synthetic_attack",
                "tier": "test",
                "num_nodes": 32,
                "num_steps": 4,
                "num_communities": 4,
                "p_in": 0.30,
                "p_out": 0.04,
                "temporal_jitter": 0.08,
                "attack_kind": "sparse_spike",
                "attack_fraction": 0.01,
                "outlier_weight": 4.0,
                "corruption_magnitude": 4.0,
                "directed": True,
                "workload": {
                    "num_q1": 8,
                    "num_q2": 6,
                    "num_q3": 2,
                    "num_q4": 6,
                    "num_communities": 4,
                },
            }
        ],
        "variants": [
            "full_system",
            "no_index",
            "no_materialized_top_l",
            "no_residual_layer",
            "no_residual_rerank",
            "symmetric_backbone",
        ],
        "compressor": {
            "rank": 3,
            "random_seed": 2026,
            "robust_iterations": 1,
            "residual_threshold_mode": "quantile",
            "residual_quantile": 0.90,
            "residual_threshold_scale": 1.0,
            "residual_storage_format": "temporal_coo",
            "storage_gate_action": "diagnostic",
            "max_sparse_ratio": 1.0,
            "factor_storage_dtype_bytes": 4,
            "rank_selection_mode": "fixed",
        },
        "workload": {
            "num_q1": 8,
            "num_q2": 6,
            "num_q3": 2,
            "num_q4": 6,
            "q2_k": 4,
            "q4_window": 2,
            "q5_threshold": 0.0,
            "num_communities": 4,
        },
        "query": {"residual_rerank_multiplier": 3},
        "materialized_index": {"top_l": 8},
    }


def test_strip_residual_layer_drops_residual_storage() -> None:
    residuals = TemporalCOOResidualStore.from_csr_residuals(
        (
            sparse.csr_matrix(
                (
                    np.asarray([3.0]),
                    (np.asarray([0]), np.asarray([1])),
                ),
                shape=(3, 3),
            ),
        )
    )
    store = FactorizedTemporalStore(
        left=np.ones((3, 1)),
        right=np.ones((3, 1)),
        temporal=np.ones((1, 1)),
        lambdas=np.ones(1),
        residuals=residuals,
    )

    stripped = strip_residual_layer(store)

    assert stripped.residual_bytes() == 0
    assert not stripped.residuals
    assert stripped.link_score(0, 1, 0, include_residual=True) == stripped.link_score(
        0,
        1,
        0,
        include_residual=False,
    )


def test_ablation_variants_emit_required_paths_and_invariants(tmp_path) -> None:
    result = run_ablation(tiny_config())
    rows = result["raw_rows"]
    assert all("total_vs_raw_sparse_ratio" in row for row in rows)
    assert all("child_build_peak_rss_gib" in row for row in rows)
    assert all("memory_sampler_status" in row for row in rows)

    full_q2_paths = {
        row["path"]
        for row in rows
        if row["variant"] == "full_system" and row["query"] == "Q2"
    }
    assert "materialized_index" in full_q2_paths
    assert "exact_index_residual_rerank" in full_q2_paths

    no_index_rows = [
        row
        for row in rows
        if row["variant"] == "no_index" and row["query"] in {"Q2", "Q3", "Q4"}
    ]
    assert no_index_rows
    assert all(int(row["index_bytes"]) == 0 for row in no_index_rows)

    no_materialized_paths = {
        row["path"]
        for row in rows
        if row["variant"] == "no_materialized_top_l"
    }
    assert "materialized_index" not in no_materialized_paths

    no_residual_rows = [
        row for row in rows if row["variant"] == "no_residual_layer"
    ]
    assert no_residual_rows
    assert all(int(row["residual_bytes"]) == 0 for row in no_residual_rows)

    write_outputs(tmp_path, result)
    for filename in [
        "ablation_raw.csv",
        "ablation_summary.csv",
        "component_effects.csv",
    ]:
        path = tmp_path / filename
        assert path.exists()
        with path.open(newline="", encoding="utf-8") as handle:
            assert list(csv.DictReader(handle))
