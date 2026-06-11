"""Experiment 7 ablation runner.

The ablation system separates experiment roles that are easy to conflate:
materialized Q2 top-L is a speed path, residual rerank is an event-aware recall
path, and symmetric SVD is a backbone replacement diagnostic rather than a
single-component ablation.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.metrics import normalized_mutual_info_score

from spectralstore.compression import (
    FactorizedTemporalStore,
    create_compressor,
    spectral_config_from_mapping,
)
from spectralstore.data_loader import (
    SyntheticTemporalGraph,
    TemporalEdgeListConfig,
    load_bitcoin_alpha,
    load_bitcoin_otc,
    load_enron_temporal_edges,
    load_ogbl_collab,
    load_temporal_edge_list,
    make_synthetic_attack,
    make_temporal_sbm,
)
from spectralstore.evaluation import (
    PhaseMemorySampler,
    q5_anomaly_detection_scores,
    set_reproducibility_seed,
    storage_report,
)
from spectralstore.query_engine import QueryEngine


FIELDNAMES = [
    "dataset",
    "dataset_tier",
    "variant",
    "component_removed",
    "artifact_role",
    "method",
    "seed",
    "num_nodes",
    "num_steps",
    "query",
    "path",
    "num_queries",
    "rank",
    "effective_rank",
    "build_seconds",
    "compression_build_seconds",
    "index_build_seconds",
    "child_dataset_peak_rss_gib",
    "child_build_peak_rss_gib",
    "child_eval_peak_rss_gib",
    "child_overall_peak_rss_gib",
    "memory_sampler_status",
    "memory_sample_interval_seconds",
    "query_seconds",
    "mean_latency_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "throughput_qps",
    "index_kind",
    "index_bytes",
    "index_storage_ratio",
    "q1_rmse",
    "q1_mae",
    "q2_recall_at_k",
    "q2_mean_overlap",
    "q2_speedup_vs_scan",
    "q3_nmi",
    "q3_speedup_vs_scan",
    "q4_rmse",
    "q4_mae",
    "q4_index_speedup_vs_scan",
    "q5_precision",
    "q5_recall",
    "q5_f1",
    "factor_bytes",
    "residual_bytes",
    "metadata_bytes",
    "index_total_bytes",
    "compressed_bytes",
    "total_system_bytes",
    "raw_dense_bytes",
    "raw_sparse_bytes",
    "compressed_vs_raw_sparse_ratio",
    "core_factor_bytes",
    "core_residual_bytes",
    "core_metadata_bytes",
    "core_store_bytes",
    "core_vs_raw_dense_ratio",
    "core_vs_raw_sparse_ratio",
    "serving_index_kind",
    "serving_index_bytes",
    "serving_index_vs_raw_dense_ratio",
    "serving_index_vs_raw_sparse_ratio",
    "total_serving_bytes",
    "total_vs_raw_dense_ratio",
    "total_vs_raw_sparse_ratio",
    "factor_bytes_float32",
    "compressed_bytes_factor_float32",
    "compressed_vs_raw_dense_ratio_factor_float32",
    "compressed_vs_raw_sparse_ratio_factor_float32",
    "total_serving_bytes_factor_float32",
    "total_vs_raw_dense_ratio_factor_float32",
    "total_vs_raw_sparse_ratio_factor_float32",
    "storage_gate_action_taken",
    "storage_gate_accepted",
    "storage_gate_scope",
    "storage_gate_accepted_before_action",
    "storage_gate_accepted_after_action",
    "storage_gate_reconstruction_preserved",
    "storage_gate_reconstruction_warning",
]

SUMMARY_FIELDNAMES = [
    "dataset",
    "dataset_tier",
    "variant",
    "component_removed",
    "artifact_role",
    "method",
    "query",
    "path",
    "seeds",
    "num_nodes_mean",
    "num_steps_mean",
    "mean_latency_ms_mean",
    "mean_latency_ms_std",
    "latency_p95_ms_mean",
    "throughput_qps_mean",
    "build_seconds_mean",
    "compression_build_seconds_mean",
    "index_build_seconds_mean",
    "child_dataset_peak_rss_gib_mean",
    "child_build_peak_rss_gib_mean",
    "child_eval_peak_rss_gib_mean",
    "child_overall_peak_rss_gib_mean",
    "index_bytes_mean",
    "total_system_bytes_mean",
    "compressed_vs_raw_sparse_ratio_mean",
    "core_store_bytes_mean",
    "core_vs_raw_sparse_ratio_mean",
    "serving_index_bytes_mean",
    "serving_index_vs_raw_sparse_ratio_mean",
    "total_serving_bytes_mean",
    "total_vs_raw_sparse_ratio_mean",
    "q1_rmse_mean",
    "q1_mae_mean",
    "q2_recall_at_k_mean",
    "q2_speedup_vs_scan_mean",
    "q3_nmi_mean",
    "q3_speedup_vs_scan_mean",
    "q4_rmse_mean",
    "q4_index_speedup_vs_scan_mean",
    "q5_precision_mean",
    "q5_recall_mean",
    "q5_f1_mean",
]

COMPONENT_EFFECT_FIELDNAMES = [
    "dataset",
    "dataset_tier",
    "seed",
    "variant",
    "component_removed",
    "artifact_claim",
    "query",
    "path",
    "comparison_scope",
    "full_path",
    "variant_latency_ms",
    "full_latency_ms",
    "latency_ratio_variant_over_full",
    "variant_build_seconds",
    "full_build_seconds",
    "build_seconds_delta",
    "variant_total_system_bytes",
    "full_total_system_bytes",
    "total_system_bytes_delta",
    "variant_total_serving_bytes",
    "full_total_serving_bytes",
    "total_serving_bytes_delta",
    "variant_total_vs_raw_sparse_ratio",
    "full_total_vs_raw_sparse_ratio",
    "total_vs_raw_sparse_ratio_delta",
    "metric_name",
    "variant_metric",
    "full_metric",
    "metric_delta",
]

INDEXED_Q2_PATHS = {
    "exact_index",
    "materialized_index",
    "exact_index_residual_rerank",
}


@dataclass(frozen=True)
class AblationDatasetSpec:
    """Dataset entry in an Exp7 config."""

    name: str
    kind: str
    tier: str
    config: dict[str, Any]
    workload: dict[str, Any]

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "AblationDatasetSpec":
        data = dict(values)
        name = str(data.pop("name", data.get("kind", "dataset")))
        kind = str(data.pop("kind"))
        tier = str(data.pop("tier", "main"))
        workload = dict(data.pop("workload", {}))
        return cls(name=name, kind=kind, tier=tier, config=data, workload=workload)


@dataclass(frozen=True)
class AblationVariantSpec:
    """One Exp7 component ablation.

    `component_removed` records the experiment interpretation for the row. This
    prevents treating a backbone replacement or sensitivity sweep as a clean
    single-component removal.
    """

    name: str
    component_removed: str
    artifact_role: str
    method: str
    strip_residual: bool
    q1_paths: tuple[str, ...]
    q2_paths: tuple[str, ...]
    q3_paths: tuple[str, ...]
    q4_paths: tuple[str, ...]
    run_q5: bool
    materialized_top_l: int | None
    compressor_overrides: dict[str, Any]

    @classmethod
    def from_mapping(cls, values: str | dict[str, Any]) -> "AblationVariantSpec":
        if isinstance(values, str):
            return default_variant(values)
        raw = dict(values)
        requested_name = str(raw.get("name", "full_system"))
        template_name = str(raw.get("template", raw.get("base_variant", requested_name)))
        try:
            base = default_variant(template_name).as_dict()
        except ValueError:
            base = default_variant("full_system").as_dict()
        base["name"] = requested_name
        base.update(raw)
        return cls(
            name=str(base["name"]),
            component_removed=str(base["component_removed"]),
            artifact_role=str(base["artifact_role"]),
            method=str(base["method"]),
            strip_residual=bool(base.get("strip_residual", False)),
            q1_paths=tuple(str(path) for path in base.get("q1_paths", [])),
            q2_paths=tuple(str(path) for path in base.get("q2_paths", [])),
            q3_paths=tuple(str(path) for path in base.get("q3_paths", [])),
            q4_paths=tuple(str(path) for path in base.get("q4_paths", [])),
            run_q5=bool(base.get("run_q5", True)),
            materialized_top_l=(
                None
                if base.get("materialized_top_l") is None
                else int(base["materialized_top_l"])
            ),
            compressor_overrides=dict(base.get("compressor_overrides", {})),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "component_removed": self.component_removed,
            "artifact_role": self.artifact_role,
            "method": self.method,
            "strip_residual": self.strip_residual,
            "q1_paths": list(self.q1_paths),
            "q2_paths": list(self.q2_paths),
            "q3_paths": list(self.q3_paths),
            "q4_paths": list(self.q4_paths),
            "run_q5": self.run_q5,
            "materialized_top_l": self.materialized_top_l,
            "compressor_overrides": dict(self.compressor_overrides),
        }


def default_variant(name: str) -> AblationVariantSpec:
    """Return the controlled experiment variants used by Exp7."""

    if name == "full_system":
        return AblationVariantSpec(
            name="full_system",
            component_removed="none",
            artifact_role="main_full_system",
            method="spectralstore_unified",
            strip_residual=False,
            q1_paths=("factor_only", "factor_residual"),
            q2_paths=(
                "scan_factor_only",
                "materialized_index",
                "scan_residual",
                "exact_index_residual_rerank",
            ),
            q3_paths=("community_cached", "community_inverted_index"),
            q4_paths=("factor_only", "factor_residual", "temporal_bplus_index"),
            run_q5=True,
            materialized_top_l=None,
            compressor_overrides={},
        )
    if name == "no_index":
        return AblationVariantSpec(
            name="no_index",
            component_removed="q2_q3_q4_indexes",
            artifact_role="main_index_ablation",
            method="spectralstore_unified",
            strip_residual=False,
            q1_paths=("factor_only", "factor_residual"),
            q2_paths=("scan_factor_only", "scan_residual"),
            q3_paths=("community_cached",),
            q4_paths=("factor_only", "factor_residual"),
            run_q5=True,
            materialized_top_l=None,
            compressor_overrides={},
        )
    if name == "no_materialized_top_l":
        return AblationVariantSpec(
            name="no_materialized_top_l",
            component_removed="materialized_top_l",
            artifact_role="main_q2_speed_ablation",
            method="spectralstore_unified",
            strip_residual=False,
            q1_paths=("factor_only", "factor_residual"),
            q2_paths=("scan_factor_only", "scan_residual", "exact_index_residual_rerank"),
            q3_paths=("community_cached", "community_inverted_index"),
            q4_paths=("factor_only", "factor_residual", "temporal_bplus_index"),
            run_q5=True,
            materialized_top_l=None,
            compressor_overrides={},
        )
    if name == "no_residual_layer":
        return AblationVariantSpec(
            name="no_residual_layer",
            component_removed="residual_layer",
            artifact_role="main_residual_ablation",
            method="spectralstore_unified",
            strip_residual=True,
            q1_paths=("factor_only",),
            q2_paths=("scan_factor_only", "materialized_index", "exact_index"),
            q3_paths=("community_cached", "community_inverted_index"),
            q4_paths=("factor_only", "temporal_bplus_index"),
            run_q5=True,
            materialized_top_l=None,
            compressor_overrides={},
        )
    if name == "no_residual_rerank":
        return AblationVariantSpec(
            name="no_residual_rerank",
            component_removed="q2_residual_rerank",
            artifact_role="main_event_query_ablation",
            method="spectralstore_unified",
            strip_residual=False,
            q1_paths=("factor_only", "factor_residual"),
            q2_paths=("scan_factor_only", "materialized_index", "scan_residual", "exact_index"),
            q3_paths=("community_cached", "community_inverted_index"),
            q4_paths=("factor_only", "factor_residual", "temporal_bplus_index"),
            run_q5=True,
            materialized_top_l=None,
            compressor_overrides={},
        )
    if name == "symmetric_backbone":
        return AblationVariantSpec(
            name="symmetric_backbone",
            component_removed="asymmetric_directed_backbone",
            artifact_role="appendix_backbone_replacement",
            method="sym_svd",
            strip_residual=False,
            q1_paths=("factor_only",),
            q2_paths=("scan_factor_only", "materialized_index", "exact_index"),
            q3_paths=("community_cached", "community_inverted_index"),
            q4_paths=("factor_only", "temporal_bplus_index"),
            run_q5=True,
            materialized_top_l=None,
            compressor_overrides={},
        )
    raise ValueError(f"unsupported ablation variant: {name}")


def strip_residual_layer(store: FactorizedTemporalStore) -> FactorizedTemporalStore:
    """Clone a store with the residual layer removed.

    This intentionally isolates the query/storage value of residuals after the
    full compressor has been fit. It is not a claim about a cheaper training
    procedure without residual extraction.
    """

    diagnostics = dict(store.threshold_diagnostics or {})
    diagnostics["ablation_residual_stripped"] = True
    diagnostics["residual_nnz_after_ablation"] = 0
    return FactorizedTemporalStore(
        left=store.left.copy(),
        right=store.right.copy(),
        temporal=store.temporal.copy(),
        lambdas=store.lambdas.copy(),
        residuals=(),
        threshold_diagnostics=diagnostics,
        source_degree_scale=(
            None if store.source_degree_scale is None else store.source_degree_scale.copy()
        ),
        target_degree_scale=(
            None if store.target_degree_scale is None else store.target_degree_scale.copy()
        ),
        entrywise_bound_scale=store.entrywise_bound_scale,
        bound_sigma_max=store.bound_sigma_max,
        bound_mu=None if store.bound_mu is None else store.bound_mu.copy(),
        bound_constant=store.bound_constant,
    )


def run_ablation(config: dict[str, Any]) -> dict[str, Any]:
    """Run Exp7 and return all output tables.

    The caller is responsible for writing files. This makes the logic testable
    without invoking the CLI.
    """

    seeds = [int(seed) for seed in config.get("seeds", [config.get("random_seed", 0)])]
    datasets = [
        AblationDatasetSpec.from_mapping(item)
        for item in config.get("datasets", [])
    ]
    if not datasets:
        raise ValueError("Exp7 config requires at least one dataset.")
    variants = [
        AblationVariantSpec.from_mapping(item)
        for item in config.get(
            "variants",
            [
                "full_system",
                "no_index",
                "no_materialized_top_l",
                "no_residual_layer",
                "no_residual_rerank",
                "symmetric_backbone",
            ],
        )
    ]

    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    memory_cfg = dict(config.get("memory", {}))
    memory_sample_interval = float(memory_cfg.get("sample_interval_seconds", 0.05))
    for seed in seeds:
        set_reproducibility_seed(seed)
        for dataset_spec in datasets:
            sampler = PhaseMemorySampler(interval_seconds=memory_sample_interval)
            dataset_rows: list[dict[str, Any]] = []
            sampler.start()
            try:
                sampler.set_phase("dataset_load")
                dataset = load_ablation_dataset(dataset_spec, seed)
                dense = [snapshot.toarray() for snapshot in dataset.snapshots]
                raw_snapshots = [snapshot.tocsr() for snapshot in dataset.snapshots]
                workload = merged_workload(config.get("workload", {}), dataset_spec.workload)
                rng = np.random.default_rng(seed)
                workloads = build_workloads(dataset, dense, workload, rng)
                sampler.set_phase("build")
                shared_store, shared_seconds = fit_store(
                    "spectralstore_unified",
                    config,
                    dataset_spec.config.get("compressor", {}),
                    dataset.snapshots,
                    seed,
                    {},
                )
                store_cache: dict[str, tuple[FactorizedTemporalStore, float]] = {
                    "spectralstore_unified": (shared_store, shared_seconds)
                }
                for variant in variants_for_dataset(variants, dataset_spec):
                    if variant.method in store_cache and not variant.compressor_overrides:
                        base_store, compression_seconds = store_cache[variant.method]
                    else:
                        sampler.set_phase("build")
                        base_store, compression_seconds = fit_store(
                            variant.method,
                            config,
                            dataset_spec.config.get("compressor", {}),
                            dataset.snapshots,
                            seed,
                            variant.compressor_overrides,
                        )
                        if not variant.compressor_overrides:
                            store_cache[variant.method] = (base_store, compression_seconds)
                    store = strip_residual_layer(base_store) if variant.strip_residual else base_store
                    sampler.set_phase("evaluation")
                    dataset_rows.extend(
                        run_variant(
                            dataset_spec,
                            dataset,
                            dense,
                            raw_snapshots,
                            workloads,
                            variant,
                            store,
                            compression_seconds,
                            config,
                            seed,
                        )
                    )
            finally:
                sampler.stop()
            phase_memory = sampler.summary()
            for row in dataset_rows:
                row.update(phase_memory)
            rows.extend(dataset_rows)

    summary_rows = summarize_rows(rows)
    effect_rows = summarize_component_effects(rows)
    metrics = {
        "experiment": "exp7_ablation",
        "duration_seconds": time.perf_counter() - started,
        "num_raw_rows": len(rows),
        "num_summary_rows": len(summary_rows),
        "num_component_effect_rows": len(effect_rows),
        "datasets": sorted({row["dataset"] for row in rows}),
        "variants": sorted({row["variant"] for row in rows}),
        "queries": sorted({row["query"] for row in rows}),
        "config": config,
    }
    return {
        "raw_rows": rows,
        "summary_rows": summary_rows,
        "component_effect_rows": effect_rows,
        "metrics": metrics,
        "summary_markdown": render_summary_markdown(summary_rows, effect_rows),
    }


def variants_for_dataset(
    variants: list[AblationVariantSpec],
    dataset: AblationDatasetSpec,
) -> list[AblationVariantSpec]:
    if dataset.kind != "enron_temporal":
        return variants
    allowed = {"full_system", "no_index", "no_residual_layer", "no_materialized_top_l"}
    return [variant for variant in variants if variant.name in allowed]


def fit_store(
    method: str,
    config: dict[str, Any],
    dataset_compressor: dict[str, Any],
    snapshots: list[sparse.csr_matrix],
    seed: int,
    overrides: dict[str, Any],
) -> tuple[FactorizedTemporalStore, float]:
    compressor_values = dict(config.get("compressor", {}))
    compressor_values.update(dataset_compressor)
    compressor_values.update(overrides)
    compressor_values["random_seed"] = seed
    compressor_config = spectral_config_from_mapping(compressor_values)
    started = time.perf_counter()
    store = create_compressor(method, compressor_config).fit_transform(snapshots)
    return store, time.perf_counter() - started


def load_ablation_dataset(
    spec: AblationDatasetSpec,
    seed: int,
) -> SyntheticTemporalGraph:
    cfg = spec.config
    kind = spec.kind
    if kind == "synthetic_attack":
        return make_synthetic_attack(
            num_nodes=int(cfg["num_nodes"]),
            num_steps=int(cfg["num_steps"]),
            num_communities=int(cfg["num_communities"]),
            p_in=float(cfg["p_in"]),
            p_out=float(cfg["p_out"]),
            temporal_jitter=float(cfg.get("temporal_jitter", 0.08)),
            attack_kind=str(cfg.get("attack_kind", "sparse_spike")),
            attack_fraction=float(cfg.get("attack_fraction", 0.002)),
            outlier_weight=float(cfg.get("outlier_weight", 3.0)),
            corruption_magnitude=float(cfg.get("corruption_magnitude", 4.0)),
            directed=bool(cfg.get("directed", True)),
            random_seed=seed,
        )
    if kind == "synthetic_sbm":
        return make_temporal_sbm(
            num_nodes=int(cfg["num_nodes"]),
            num_steps=int(cfg["num_steps"]),
            num_communities=int(cfg["num_communities"]),
            p_in=float(cfg["p_in"]),
            p_out=float(cfg["p_out"]),
            temporal_jitter=float(cfg.get("temporal_jitter", 0.08)),
            directed=bool(cfg.get("directed", True)),
            random_seed=seed,
        )
    if kind == "bitcoin_otc":
        return load_bitcoin_otc(
            cfg["raw_path"],
            max_nodes=int(cfg["max_nodes"]),
            normalize_ratings=bool(cfg.get("normalize_ratings", True)),
        )
    if kind == "bitcoin_alpha":
        return load_bitcoin_alpha(
            cfg["raw_path"],
            max_nodes=int(cfg["max_nodes"]),
            normalize_ratings=bool(cfg.get("normalize_ratings", True)),
        )
    if kind == "ogbl_collab":
        return load_ogbl_collab(
            root=str(cfg.get("ogb_root", "data/ogb")),
            max_nodes=int(cfg["max_nodes"]),
        )
    if kind == "enron_temporal":
        return load_enron_temporal_edges(
            cfg["raw_path"],
            max_nodes=int(cfg.get("max_nodes", 3000)),
            time_granularity=str(cfg.get("time_granularity", "month")),
        )
    if kind == "temporal_edgelist":
        return load_temporal_edge_list(
            TemporalEdgeListConfig(
                dataset_name=str(cfg.get("dataset_name", spec.name)),
                path=cfg["raw_path"],
                source_col=cfg.get("source_col", 0),
                target_col=cfg.get("target_col", 1),
                timestamp_col=cfg.get("timestamp_col", 2),
                weight_col=cfg.get("weight_col"),
                delimiter=str(cfg.get("delimiter", ",")),
                has_header=bool(cfg.get("has_header", True)),
                timestamp_unit=str(cfg.get("timestamp_unit", "auto")),
                time_granularity=str(cfg.get("time_granularity", "month")),
                max_nodes=int(cfg.get("max_nodes", 3000)),
                directed=bool(cfg.get("directed", True)),
                normalize_weights=bool(cfg.get("normalize_weights", False)),
            )
        )
    raise ValueError(f"unsupported ablation dataset kind: {kind}")


def merged_workload(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    merged.update(override)
    return merged


def build_workloads(
    dataset: Any,
    dense: list[np.ndarray],
    workload: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    num_nodes = int(dataset.num_nodes)
    num_steps = int(dataset.num_steps)
    q4_window = int(workload.get("q4_window", 5))
    return {
        "q1": sample_link_queries(dense, int(workload.get("num_q1", 1000)), rng),
        "q2": [
            (
                int(rng.integers(num_nodes)),
                int(rng.integers(num_steps)),
                int(workload.get("q2_k", 10)),
            )
            for _ in range(int(workload.get("num_q2", 300)))
        ],
        "q3": [
            int(rng.integers(num_steps))
            for _ in range(int(workload.get("num_q3", min(num_steps, 20))))
        ],
        "q4": sample_trend_queries(
            num_nodes,
            num_steps,
            int(workload.get("num_q4", 300)),
            q4_window,
            rng,
        ),
        "q5_threshold": float(workload.get("q5_threshold", 0.0)),
        "num_communities": (
            None
            if workload.get("num_communities") is None
            else int(workload["num_communities"])
        ),
    }


def sample_link_queries(
    dense: list[np.ndarray],
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, float]]:
    if count <= 0:
        return []
    num_steps = len(dense)
    num_nodes = dense[0].shape[0]
    return [
        (
            int(rng.integers(num_nodes)),
            int(rng.integers(num_nodes)),
            int(rng.integers(num_steps)),
            0.0,
        )
        for _ in range(count)
    ]


def sample_trend_queries(
    num_nodes: int,
    num_steps: int,
    count: int,
    window: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, int]]:
    if count <= 0:
        return []
    max_window = max(1, min(window, num_steps))
    queries = []
    for _ in range(count):
        t1 = int(rng.integers(max(1, num_steps - max_window + 1)))
        t2 = min(num_steps - 1, t1 + max_window - 1)
        queries.append((int(rng.integers(num_nodes)), int(rng.integers(num_nodes)), t1, t2))
    return queries


def run_variant(
    dataset_spec: AblationDatasetSpec,
    dataset: Any,
    dense: list[np.ndarray],
    raw_snapshots: list[sparse.csr_matrix],
    workloads: dict[str, Any],
    variant: AblationVariantSpec,
    store: FactorizedTemporalStore,
    compression_seconds: float,
    config: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    engine = QueryEngine.from_config(
        store,
        {"query": config.get("query", {})},
        raw_snapshots=raw_snapshots,
        method=variant.method,
    )
    storage = storage_report(
        store,
        raw_snapshots,
        factor_dtype_bytes=config.get("compressor", {}).get("factor_storage_dtype_bytes"),
    )
    diagnostics = store.threshold_diagnostics or {}
    common = {
        "dataset": dataset_spec.name,
        "dataset_tier": dataset_spec.tier,
        "variant": variant.name,
        "component_removed": variant.component_removed,
        "artifact_role": variant.artifact_role,
        "method": variant.method,
        "seed": seed,
        "num_nodes": int(dataset.num_nodes),
        "num_steps": int(dataset.num_steps),
        "rank": int(config.get("compressor", {}).get("rank", store.rank)),
        "effective_rank": int(diagnostics.get("effective_rank", store.rank)),
        "build_seconds": float(compression_seconds),
        "compression_build_seconds": float(compression_seconds),
        "factor_bytes": int(storage["factor_bytes"]),
        "residual_bytes": int(storage["residual_bytes"]),
        "metadata_bytes": int(storage["metadata_bytes"]),
        "compressed_bytes": int(storage["compressed_bytes"]),
        "raw_dense_bytes": int(storage["raw_dense_bytes"]),
        "raw_sparse_bytes": int(storage["raw_sparse_bytes"]),
        "compressed_vs_raw_sparse_ratio": float(storage["compressed_vs_raw_sparse_ratio"]),
        "core_factor_bytes": int(storage["core_factor_bytes"]),
        "core_residual_bytes": int(storage["core_residual_bytes"]),
        "core_metadata_bytes": int(storage["core_metadata_bytes"]),
        "core_store_bytes": int(storage["core_store_bytes"]),
        "core_vs_raw_dense_ratio": float(storage["core_vs_raw_dense_ratio"]),
        "core_vs_raw_sparse_ratio": float(storage["core_vs_raw_sparse_ratio"]),
        "serving_index_kind": storage["serving_index_kind"],
        "serving_index_bytes": int(storage["serving_index_bytes"]),
        "serving_index_vs_raw_dense_ratio": float(storage["serving_index_vs_raw_dense_ratio"]),
        "serving_index_vs_raw_sparse_ratio": float(storage["serving_index_vs_raw_sparse_ratio"]),
        "total_serving_bytes": int(storage["total_serving_bytes"]),
        "total_vs_raw_dense_ratio": float(storage["total_vs_raw_dense_ratio"]),
        "total_vs_raw_sparse_ratio": float(storage["total_vs_raw_sparse_ratio"]),
        "factor_bytes_float32": storage.get("factor_bytes_float32", float("nan")),
        "compressed_bytes_factor_float32": storage.get(
            "compressed_bytes_factor_float32",
            float("nan"),
        ),
        "compressed_vs_raw_dense_ratio_factor_float32": storage.get(
            "compressed_vs_raw_dense_ratio_factor_float32",
            float("nan"),
        ),
        "compressed_vs_raw_sparse_ratio_factor_float32": storage.get(
            "compressed_vs_raw_sparse_ratio_factor_float32",
            float("nan"),
        ),
        "total_serving_bytes_factor_float32": storage.get(
            "total_serving_bytes_factor_float32",
            float("nan"),
        ),
        "total_vs_raw_dense_ratio_factor_float32": storage.get(
            "total_vs_raw_dense_ratio_factor_float32",
            float("nan"),
        ),
        "total_vs_raw_sparse_ratio_factor_float32": storage.get(
            "total_vs_raw_sparse_ratio_factor_float32",
            float("nan"),
        ),
        "storage_gate_action_taken": diagnostics.get("storage_gate_action_taken", "none"),
        "storage_gate_accepted": diagnostics.get("storage_gate_accepted", True),
        "storage_gate_scope": diagnostics.get("storage_gate_scope", "serving"),
        "storage_gate_accepted_before_action": diagnostics.get(
            "storage_gate_accepted_before_action",
            diagnostics.get("storage_gate_accepted", True),
        ),
        "storage_gate_accepted_after_action": diagnostics.get(
            "storage_gate_accepted_after_action",
            diagnostics.get("storage_gate_accepted", True),
        ),
        "storage_gate_reconstruction_preserved": diagnostics.get(
            "storage_gate_reconstruction_preserved",
            True,
        ),
        "storage_gate_reconstruction_warning": diagnostics.get(
            "storage_gate_reconstruction_warning",
            False,
        ),
    }

    rows: list[dict[str, Any]] = []
    rows.extend(run_q1(engine, dense, workloads["q1"], variant.q1_paths, common))
    rows.extend(run_q2(engine, dense, workloads["q2"], variant, common, config))
    if dataset.communities is not None and workloads["q3"] and variant.q3_paths:
        rows.extend(
            run_q3(
                engine,
                np.asarray(dataset.communities),
                workloads["q3"],
                variant.q3_paths,
                workloads.get("num_communities"),
                common,
                config,
                seed,
            )
        )
    rows.extend(run_q4(engine, dense, workloads["q4"], variant.q4_paths, common))
    if variant.run_q5 and (dataset.attack_edges or variant.name == "no_residual_layer"):
        rows.extend(
            run_q5(
                engine,
                tuple(dataset.attack_edges),
                float(workloads["q5_threshold"]),
                common,
            )
        )

    for row in rows:
        apply_total_serving_storage(row)
    return rows


def run_q1(
    engine: QueryEngine,
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int, float]],
    paths: tuple[str, ...],
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        include_residual = path == "factor_residual"
        estimates = []
        truth = []
        latencies = []
        for u, v, t, _value in queries:
            started = time.perf_counter()
            estimates.append(engine.link_prob(u, v, t, include_residual=include_residual))
            latencies.append(time.perf_counter() - started)
            truth.append(float(dense[t][u, v]))
        estimates_arr = np.asarray(estimates, dtype=float)
        truth_arr = np.asarray(truth, dtype=float)
        rows.append(
            make_row(
                common,
                query="Q1",
                path=path,
                num_queries=len(queries),
                query_seconds=float(np.sum(latencies)),
                latencies=latencies,
                q1_rmse=rmse(estimates_arr, truth_arr),
                q1_mae=mae(estimates_arr, truth_arr),
            )
        )
    return rows


def run_q2(
    engine: QueryEngine,
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int]],
    variant: AblationVariantSpec,
    common: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    paths = variant.q2_paths
    index_build_seconds, index_bytes, index_kinds = build_required_q2_indexes(
        engine,
        paths,
        config,
        variant.materialized_top_l,
    )
    truth_sets = [
        set(idx for idx, _score in raw_top_neighbor(dense[t], u, k))
        for u, t, k in queries
    ]
    for path in paths:
        results, latencies, elapsed = time_q2_path(engine, path, queries)
        recalls = []
        overlaps = []
        for truth, result in zip(truth_sets, results):
            predicted = {idx for idx, _score in result}
            overlap = len(truth & predicted)
            recalls.append(overlap / max(len(truth), 1))
            overlaps.append(overlap)
        rows.append(
            make_row(
                common,
                query="Q2",
                path=path,
                num_queries=len(queries),
                build_seconds=float(common["compression_build_seconds"])
                + float(index_build_seconds.get(path, 0.0)),
                index_build_seconds=float(index_build_seconds.get(path, 0.0)),
                query_seconds=elapsed,
                latencies=latencies,
                index_kind=index_kinds.get(path, "none"),
                index_bytes=int(index_bytes.get(path, 0)),
                index_storage_ratio=index_storage_ratio(
                    int(index_bytes.get(path, 0)),
                    int(common["raw_sparse_bytes"]),
                ),
                q2_recall_at_k=float(np.mean(recalls)) if recalls else float("nan"),
                q2_mean_overlap=float(np.mean(overlaps)) if overlaps else float("nan"),
            )
        )
    add_speedup(rows, "q2_speedup_vs_scan", "scan_factor_only")
    return rows


def build_required_q2_indexes(
    engine: QueryEngine,
    paths: tuple[str, ...],
    config: dict[str, Any],
    materialized_top_l: int | None,
) -> tuple[dict[str, float], dict[str, int], dict[str, str]]:
    build_seconds = {"scan_factor_only": 0.0, "scan_residual": 0.0}
    bytes_by_path = {"scan_factor_only": 0, "scan_residual": 0}
    kinds = {"scan_factor_only": "none", "scan_residual": "none"}
    if any(path in {"exact_index", "exact_index_residual_rerank"} for path in paths):
        started = time.perf_counter()
        index = engine.build_exact_top_neighbor_index()
        elapsed = time.perf_counter() - started
        for path in ("exact_index", "exact_index_residual_rerank"):
            build_seconds[path] = elapsed
            bytes_by_path[path] = int(index.nbytes)
        kinds["exact_index"] = "exact_mips"
        kinds["exact_index_residual_rerank"] = "exact_mips_residual_rerank"
    if "materialized_index" in paths:
        top_l = int(
            materialized_top_l
            if materialized_top_l is not None
            else config.get("materialized_index", {}).get("top_l", 10)
        )
        started = time.perf_counter()
        index = engine.build_materialized_top_neighbor_index(top_l=top_l)
        elapsed = time.perf_counter() - started
        build_seconds["materialized_index"] = elapsed
        bytes_by_path["materialized_index"] = int(index.nbytes)
        kinds["materialized_index"] = f"materialized_top_{top_l}"
    return build_seconds, bytes_by_path, kinds


def time_q2_path(
    engine: QueryEngine,
    path: str,
    queries: list[tuple[int, int, int]],
) -> tuple[list[list[tuple[int, float]]], list[float], float]:
    started = time.perf_counter()
    if path == "exact_index":
        results = engine.top_neighbor_exact_index_batch(queries)
    elif path == "exact_index_residual_rerank":
        results = engine.top_neighbor_exact_index_residual_rerank_batch(queries)
    elif path == "materialized_index":
        results = engine.top_neighbor_materialized_index_batch(queries)
    else:
        results = [
            q2_scan_path(engine, path, u, t, k)
            for u, t, k in queries
        ]
    elapsed = time.perf_counter() - started
    latencies = [elapsed / max(len(queries), 1)] * len(queries)
    return results, latencies, elapsed


def q2_scan_path(
    engine: QueryEngine,
    path: str,
    u: int,
    t: int,
    k: int,
) -> list[tuple[int, float]]:
    if path == "scan_factor_only":
        return engine.top_neighbor(u, t, k, include_residual=False, use_index=False)
    if path == "scan_residual":
        return engine.top_neighbor(u, t, k, include_residual=True, use_index=False)
    raise ValueError(f"unsupported Exp7 Q2 path: {path}")


def raw_top_neighbor(snapshot: np.ndarray, u: int, k: int) -> list[tuple[int, float]]:
    row = snapshot[u].copy()
    if 0 <= u < row.shape[0]:
        row[u] = -np.inf
    limit = min(k, row.shape[0])
    if limit <= 0:
        return []
    indices = np.argpartition(-row, limit - 1)[:limit]
    ordered = indices[np.argsort(-row[indices])]
    return [(int(idx), float(row[idx])) for idx in ordered]


def run_q3(
    engine: QueryEngine,
    truth_labels: np.ndarray,
    times: list[int],
    paths: tuple[str, ...],
    num_communities: int | None,
    common: dict[str, Any],
    config: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    latencies_by_scan: list[float] | None = None
    index_seconds = 0.0
    index_bytes = 0
    for path in paths:
        if path == "community_inverted_index" and engine.community_index is None:
            time_q3(engine, times, config, seed, num_communities)
            started = time.perf_counter()
            index = engine.build_community_inverted_index(
                num_communities=q3_num_communities(engine, num_communities),
                random_seed=seed,
            )
            index_seconds = time.perf_counter() - started
            index_bytes = int(index.nbytes)
        labels, latencies = time_q3(engine, times, config, seed, num_communities)
        if path == "community_cached":
            latencies_by_scan = latencies
            index_seconds = 0.0
            index_bytes = 0
        rows.append(
            make_row(
                common,
                query="Q3",
                path=path,
                num_queries=len(times),
                build_seconds=float(common["compression_build_seconds"]) + index_seconds,
                index_build_seconds=index_seconds,
                query_seconds=float(np.sum(latencies)),
                latencies=latencies,
                index_kind="csr_like_community_postings" if index_bytes else "none",
                index_bytes=index_bytes,
                index_storage_ratio=index_storage_ratio(index_bytes, int(common["raw_sparse_bytes"])),
                q3_nmi=mean_nmi(labels, truth_labels),
            )
        )
        if path == "community_cached":
            latencies_by_scan = latencies
    if latencies_by_scan is not None:
        add_speedup(rows, "q3_speedup_vs_scan", "community_cached")
    return rows


def time_q3(
    engine: QueryEngine,
    times: list[int],
    config: dict[str, Any],
    seed: int,
    num_communities: int | None,
) -> tuple[list[list[int]], list[float]]:
    labels = []
    latencies = []
    clusters = q3_num_communities(engine, num_communities)
    for t in times:
        started = time.perf_counter()
        labels.append(
            engine.community_cached(
                t,
                num_communities=clusters,
                random_seed=seed,
            )
        )
        latencies.append(time.perf_counter() - started)
    return labels, latencies


def q3_num_communities(engine: QueryEngine, num_communities: int | None) -> int:
    return int(num_communities or engine.store.rank)


def mean_nmi(labels_by_time: list[list[int]], truth_labels: np.ndarray) -> float:
    if not labels_by_time:
        return float("nan")
    return float(
        np.mean(
            [
                normalized_mutual_info_score(truth_labels, labels)
                for labels in labels_by_time
            ]
        )
    )


def run_q4(
    engine: QueryEngine,
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int, int]],
    paths: tuple[str, ...],
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    index_seconds = 0.0
    index_bytes = 0
    for path in paths:
        include_residual = path == "factor_residual"
        if path == "temporal_bplus_index" and engine.temporal_trend_index is None:
            started = time.perf_counter()
            index = engine.build_temporal_trend_index()
            index_seconds = time.perf_counter() - started
            index_bytes = int(index.nbytes)
            include_residual = False
        estimates, truth, latencies = time_q4(engine, dense, queries, include_residual)
        estimates_arr = np.asarray(estimates, dtype=float)
        truth_arr = np.asarray(truth, dtype=float)
        row_index_seconds = index_seconds if path == "temporal_bplus_index" else 0.0
        row_index_bytes = index_bytes if path == "temporal_bplus_index" else 0
        rows.append(
            make_row(
                common,
                query="Q4",
                path=path,
                num_queries=len(queries),
                build_seconds=float(common["compression_build_seconds"]) + row_index_seconds,
                index_build_seconds=row_index_seconds,
                query_seconds=float(np.sum(latencies)),
                latencies=latencies,
                index_kind="bplus_temporal_factor_weights" if row_index_bytes else "none",
                index_bytes=row_index_bytes,
                index_storage_ratio=index_storage_ratio(
                    row_index_bytes,
                    int(common["raw_sparse_bytes"]),
                ),
                q4_rmse=rmse(estimates_arr, truth_arr),
                q4_mae=mae(estimates_arr, truth_arr),
            )
        )
    add_speedup(rows, "q4_index_speedup_vs_scan", "factor_only")
    return rows


def time_q4(
    engine: QueryEngine,
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int, int]],
    include_residual: bool,
) -> tuple[list[float], list[float], list[float]]:
    estimates = []
    truth = []
    latencies = []
    for u, v, t1, t2 in queries:
        started = time.perf_counter()
        values = engine.temporal_trend(
            u,
            v,
            t1,
            t2,
            include_residual=include_residual,
        )
        latencies.append(time.perf_counter() - started)
        estimates.extend(values)
        truth.extend(float(dense[t][u, v]) for t in range(t1, t2 + 1))
    return estimates, truth, latencies


def run_q5(
    engine: QueryEngine,
    attack_edges: tuple[tuple[int, int, int], ...],
    threshold: float,
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    started = time.perf_counter()
    scores = q5_anomaly_detection_scores(attack_edges, engine, threshold=threshold)
    latencies = []
    for t in range(engine.store.num_steps):
        q_started = time.perf_counter()
        engine.anomaly_detect(t, threshold)
        latencies.append(time.perf_counter() - q_started)
    elapsed = time.perf_counter() - started
    precision = float(scores["q5_precision"])
    recall = float(scores["q5_recall"])
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return [
        make_row(
            common,
            query="Q5",
            path=f"residual_threshold_{threshold:g}",
            num_queries=engine.store.num_steps,
            query_seconds=elapsed,
            latencies=latencies,
            q5_precision=precision,
            q5_recall=recall,
            q5_f1=f1,
        )
    ]


def make_row(
    common: dict[str, Any],
    *,
    query: str,
    path: str,
    num_queries: int,
    query_seconds: float,
    build_seconds: float | None = None,
    index_build_seconds: float = 0.0,
    latencies: list[float] | None = None,
    index_kind: str = "none",
    index_bytes: int = 0,
    index_storage_ratio: float = 0.0,
    **metrics: Any,
) -> dict[str, Any]:
    row = {field: float("nan") for field in FIELDNAMES}
    row.update(common)
    stats = latency_percentiles_ms(latencies)
    row.update(
        {
            "query": query,
            "path": path,
            "num_queries": int(num_queries),
            "build_seconds": float(
                common["compression_build_seconds"] if build_seconds is None else build_seconds
            ),
            "index_build_seconds": float(index_build_seconds),
            "query_seconds": float(query_seconds),
            "mean_latency_ms": latency_ms(query_seconds, num_queries),
            "latency_p50_ms": stats["p50"],
            "latency_p95_ms": stats["p95"],
            "latency_p99_ms": stats["p99"],
            "throughput_qps": throughput(query_seconds, num_queries),
            "index_kind": index_kind,
            "index_bytes": int(index_bytes),
            "index_storage_ratio": float(index_storage_ratio),
        }
    )
    apply_total_serving_storage(row)
    row.update(metrics)
    return row


def apply_total_serving_storage(row: dict[str, Any]) -> None:
    index_bytes = int(row.get("index_bytes", row.get("serving_index_bytes", 0)) or 0)
    core_store_bytes = int(row.get("core_store_bytes", row.get("compressed_bytes", 0)) or 0)
    raw_dense_bytes = int(row.get("raw_dense_bytes", 0) or 0)
    raw_sparse_bytes = int(row.get("raw_sparse_bytes", 0) or 0)
    total_serving_bytes = int(core_store_bytes + index_bytes)

    row["index_total_bytes"] = index_bytes
    row["serving_index_bytes"] = index_bytes
    row["serving_index_kind"] = row.get("index_kind", "none")
    row["serving_index_vs_raw_dense_ratio"] = float(index_bytes / max(raw_dense_bytes, 1))
    row["serving_index_vs_raw_sparse_ratio"] = float(index_bytes / max(raw_sparse_bytes, 1))
    row["total_serving_bytes"] = total_serving_bytes
    row["total_system_bytes"] = total_serving_bytes
    row["total_vs_raw_dense_ratio"] = float(total_serving_bytes / max(raw_dense_bytes, 1))
    row["total_vs_raw_sparse_ratio"] = float(total_serving_bytes / max(raw_sparse_bytes, 1))

    float32_core = row.get("compressed_bytes_factor_float32", float("nan"))
    try:
        float32_core_value = float(float32_core)
    except (TypeError, ValueError):
        return
    if math.isfinite(float32_core_value):
        total_float32 = int(float32_core_value) + index_bytes
        row["total_serving_bytes_factor_float32"] = total_float32
        row["total_vs_raw_dense_ratio_factor_float32"] = float(
            total_float32 / max(raw_dense_bytes, 1)
        )
        row["total_vs_raw_sparse_ratio_factor_float32"] = float(
            total_float32 / max(raw_sparse_bytes, 1)
        )


def add_speedup(rows: list[dict[str, Any]], field: str, baseline_path: str) -> None:
    baselines = [
        row for row in rows
        if row["path"] == baseline_path and not is_nan(row["mean_latency_ms"])
    ]
    if not baselines:
        return
    baseline_ms = float(baselines[0]["mean_latency_ms"])
    if baseline_ms <= 0.0:
        return
    for row in rows:
        latency = float(row["mean_latency_ms"])
        row[field] = baseline_ms / latency if latency > 0.0 else float("nan")


def summarize_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["dataset"],
            row["dataset_tier"],
            row["variant"],
            row["component_removed"],
            row["artifact_role"],
            row["method"],
            row["query"],
            row["path"],
        )
        groups.setdefault(key, []).append(row)

    summary = []
    for key, group in sorted(groups.items()):
        (
            dataset,
            tier,
            variant,
            component_removed,
            artifact_role,
            method,
            query,
            path,
        ) = key
        item = {
            "dataset": dataset,
            "dataset_tier": tier,
            "variant": variant,
            "component_removed": component_removed,
            "artifact_role": artifact_role,
            "method": method,
            "query": query,
            "path": path,
            "seeds": len({int(row["seed"]) for row in group}),
            "num_nodes_mean": mean(group, "num_nodes"),
            "num_steps_mean": mean(group, "num_steps"),
            "mean_latency_ms_mean": mean(group, "mean_latency_ms"),
            "mean_latency_ms_std": std(group, "mean_latency_ms"),
            "latency_p95_ms_mean": mean(group, "latency_p95_ms"),
            "throughput_qps_mean": mean(group, "throughput_qps"),
            "build_seconds_mean": mean(group, "build_seconds"),
            "compression_build_seconds_mean": mean(group, "compression_build_seconds"),
            "index_build_seconds_mean": mean(group, "index_build_seconds"),
            "child_dataset_peak_rss_gib_mean": mean(group, "child_dataset_peak_rss_gib"),
            "child_build_peak_rss_gib_mean": mean(group, "child_build_peak_rss_gib"),
            "child_eval_peak_rss_gib_mean": mean(group, "child_eval_peak_rss_gib"),
            "child_overall_peak_rss_gib_mean": mean(group, "child_overall_peak_rss_gib"),
            "index_bytes_mean": mean(group, "index_bytes"),
            "total_system_bytes_mean": mean(group, "total_system_bytes"),
            "compressed_vs_raw_sparse_ratio_mean": mean(group, "compressed_vs_raw_sparse_ratio"),
            "core_store_bytes_mean": mean(group, "core_store_bytes"),
            "core_vs_raw_sparse_ratio_mean": mean(group, "core_vs_raw_sparse_ratio"),
            "serving_index_bytes_mean": mean(group, "serving_index_bytes"),
            "serving_index_vs_raw_sparse_ratio_mean": mean(
                group,
                "serving_index_vs_raw_sparse_ratio",
            ),
            "total_serving_bytes_mean": mean(group, "total_serving_bytes"),
            "total_vs_raw_sparse_ratio_mean": mean(group, "total_vs_raw_sparse_ratio"),
            "q1_rmse_mean": mean(group, "q1_rmse"),
            "q1_mae_mean": mean(group, "q1_mae"),
            "q2_recall_at_k_mean": mean(group, "q2_recall_at_k"),
            "q2_speedup_vs_scan_mean": mean(group, "q2_speedup_vs_scan"),
            "q3_nmi_mean": mean(group, "q3_nmi"),
            "q3_speedup_vs_scan_mean": mean(group, "q3_speedup_vs_scan"),
            "q4_rmse_mean": mean(group, "q4_rmse"),
            "q4_index_speedup_vs_scan_mean": mean(group, "q4_index_speedup_vs_scan"),
            "q5_precision_mean": mean(group, "q5_precision"),
            "q5_recall_mean": mean(group, "q5_recall"),
            "q5_f1_mean": mean(group, "q5_f1"),
        }
        summary.append(item)
    return summary


def summarize_component_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    full_rows = [
        row for row in rows
        if row["variant"] == "full_system"
    ]
    full_by_match = {
        (row["dataset"], int(row["seed"]), row["query"], row["path"]): row
        for row in full_rows
    }
    full_best: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in full_rows:
        key = (row["dataset"], int(row["seed"]), row["query"])
        current = full_best.get(key)
        if current is None or float(row["mean_latency_ms"]) < float(current["mean_latency_ms"]):
            full_best[key] = row

    effects = []
    for row in rows:
        if row["variant"] == "full_system":
            continue
        full, scope = select_full_comparator(row, full_by_match, full_best)
        if full is None:
            continue
        metric_name, variant_metric, full_metric = comparison_metric(row, full)
        effects.append(
            {
                "dataset": row["dataset"],
                "dataset_tier": row["dataset_tier"],
                "seed": int(row["seed"]),
                "variant": row["variant"],
                "component_removed": row["component_removed"],
                "artifact_claim": artifact_claim(row),
                "query": row["query"],
                "path": row["path"],
                "comparison_scope": scope,
                "full_path": full["path"],
                "variant_latency_ms": row["mean_latency_ms"],
                "full_latency_ms": full["mean_latency_ms"],
                "latency_ratio_variant_over_full": safe_ratio(
                    row["mean_latency_ms"],
                    full["mean_latency_ms"],
                ),
                "variant_build_seconds": row["build_seconds"],
                "full_build_seconds": full["build_seconds"],
                "build_seconds_delta": safe_delta(row["build_seconds"], full["build_seconds"]),
                "variant_total_system_bytes": row["total_system_bytes"],
                "full_total_system_bytes": full["total_system_bytes"],
                "total_system_bytes_delta": safe_delta(
                    row["total_system_bytes"],
                    full["total_system_bytes"],
                ),
                "variant_total_serving_bytes": row["total_serving_bytes"],
                "full_total_serving_bytes": full["total_serving_bytes"],
                "total_serving_bytes_delta": safe_delta(
                    row["total_serving_bytes"],
                    full["total_serving_bytes"],
                ),
                "variant_total_vs_raw_sparse_ratio": row["total_vs_raw_sparse_ratio"],
                "full_total_vs_raw_sparse_ratio": full["total_vs_raw_sparse_ratio"],
                "total_vs_raw_sparse_ratio_delta": safe_delta(
                    row["total_vs_raw_sparse_ratio"],
                    full["total_vs_raw_sparse_ratio"],
                ),
                "metric_name": metric_name,
                "variant_metric": variant_metric,
                "full_metric": full_metric,
                "metric_delta": safe_delta(variant_metric, full_metric),
            }
        )
    return effects


def select_full_comparator(
    row: dict[str, Any],
    full_by_match: dict[tuple[Any, ...], dict[str, Any]],
    full_best: dict[tuple[Any, ...], dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    key_base = (row["dataset"], int(row["seed"]), row["query"])
    variant = row["variant"]
    query = row["query"]
    path = row["path"]

    if variant == "no_index" and query in {"Q2", "Q3", "Q4"}:
        return full_best.get(key_base), "full_best_indexed_query"
    if variant == "no_materialized_top_l" and query == "Q2":
        full = full_by_match.get((*key_base, "materialized_index"))
        if full is not None:
            return full, "full_materialized_path"
    if variant == "no_residual_rerank" and query == "Q2" and path == "exact_index":
        full = full_by_match.get((*key_base, "exact_index_residual_rerank"))
        if full is not None:
            return full, "full_residual_rerank_path"
    if variant == "no_residual_layer":
        if query == "Q1":
            full = full_by_match.get((*key_base, "factor_residual"))
            if full is not None:
                return full, "full_residual_path"
        if query == "Q4":
            full = full_by_match.get((*key_base, "factor_residual"))
            if full is not None:
                return full, "full_residual_path"
        if query == "Q2":
            full = full_by_match.get((*key_base, "scan_residual"))
            if full is not None:
                return full, "full_residual_scan_path"

    matched = full_by_match.get((*key_base, path))
    if matched is not None:
        return matched, "matched_path"
    return full_best.get(key_base), "full_best_query"


def comparison_metric(row: dict[str, Any], full: dict[str, Any]) -> tuple[str, Any, Any]:
    query = row["query"]
    if query == "Q1":
        return "q1_rmse", row["q1_rmse"], full["q1_rmse"]
    if query == "Q2":
        return "q2_recall_at_k", row["q2_recall_at_k"], full["q2_recall_at_k"]
    if query == "Q3":
        return "q3_nmi", row["q3_nmi"], full["q3_nmi"]
    if query == "Q4":
        return "q4_rmse", row["q4_rmse"], full["q4_rmse"]
    if query == "Q5":
        return "q5_f1", row["q5_f1"], full["q5_f1"]
    return "none", float("nan"), float("nan")


def artifact_claim(row: dict[str, Any]) -> str:
    variant = row["variant"]
    query = row["query"]
    if variant == "no_index" and query in {"Q2", "Q3", "Q4"}:
        return "index_speed_contribution"
    if variant == "no_materialized_top_l" and query == "Q2":
        return "materialized_speed_gain_only"
    if variant == "no_residual_layer" and query in {"Q1", "Q2", "Q4", "Q5"}:
        return "residual_event_accuracy_contribution"
    if variant == "no_residual_rerank" and query == "Q2":
        return "event_recall_latency_tradeoff"
    if variant == "symmetric_backbone":
        return "backbone_replacement_diagnostic"
    return "component_tradeoff"


def render_summary_markdown(
    summary_rows: list[dict[str, Any]],
    effect_rows: list[dict[str, Any]],
) -> str:
    lines = [
        "# Exp7 Ablation Summary",
        "",
        "- Full system rows separate speed paths from event-aware residual paths.",
        "- `materialized_index` supports speed claims only; it is not a recall claim.",
        "- `symmetric_backbone` is a backbone replacement diagnostic, not a strict component removal.",
        "",
        "## Best Latency By Dataset/Variant/Query",
        "",
        "| dataset | variant | query | path | mean ms | p95 ms | key metric |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in summary_rows:
        key = (str(row["dataset"]), str(row["variant"]), str(row["query"]))
        current = best.get(key)
        if current is None or float(row["mean_latency_ms_mean"]) < float(
            current["mean_latency_ms_mean"]
        ):
            best[key] = row
    for row in sorted(best.values(), key=lambda item: (item["dataset"], item["variant"], item["query"])):
        metric = summary_key_metric(row)
        lines.append(
            f"| `{row['dataset']}` | `{row['variant']}` | {row['query']} | `{row['path']}` | "
            f"{fmt(row['mean_latency_ms_mean'])} | {fmt(row['latency_p95_ms_mean'])} | "
            f"{fmt(metric)} |"
        )

    lines.extend(
        [
            "",
            "## Component Effect Rows",
            "",
            f"- rows: {len(effect_rows)}",
            "- Use `component_effects.csv` for artifact tables that compare ablated variants with `full_system`.",
        ]
    )
    return "\n".join(lines) + "\n"


def summary_key_metric(row: dict[str, Any]) -> float:
    query = row["query"]
    if query == "Q1":
        return float(row["q1_rmse_mean"])
    if query == "Q2":
        return float(row["q2_recall_at_k_mean"])
    if query == "Q3":
        return float(row["q3_nmi_mean"])
    if query == "Q4":
        return float(row["q4_rmse_mean"])
    if query == "Q5":
        return float(row["q5_f1_mean"])
    return float("nan")


def write_outputs(out_dir: Path, result: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "ablation_raw.csv", result["raw_rows"], FIELDNAMES)
    write_csv(out_dir / "ablation_summary.csv", result["summary_rows"], SUMMARY_FIELDNAMES)
    write_csv(
        out_dir / "component_effects.csv",
        result["component_effect_rows"],
        COMPONENT_EFFECT_FIELDNAMES,
    )


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, float("nan")) for field in fieldnames})


def rmse(estimates: np.ndarray, truth: np.ndarray) -> float:
    if estimates.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((estimates - truth) ** 2)))


def mae(estimates: np.ndarray, truth: np.ndarray) -> float:
    if estimates.size == 0:
        return float("nan")
    return float(np.mean(np.abs(estimates - truth)))


def latency_ms(seconds: float, count: int) -> float:
    if count <= 0:
        return float("nan")
    return float(1000.0 * seconds / count)


def latency_percentiles_ms(latencies: list[float] | None) -> dict[str, float]:
    if not latencies:
        return {"p50": float("nan"), "p95": float("nan"), "p99": float("nan")}
    values = np.asarray(latencies, dtype=float) * 1000.0
    return {
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def throughput(seconds: float, count: int) -> float:
    if count <= 0:
        return float("nan")
    if seconds <= 0.0:
        return float("inf")
    return float(count / seconds)


def index_storage_ratio(index_bytes: int, raw_sparse_bytes: int) -> float:
    return float(index_bytes / max(raw_sparse_bytes, 1))


def mean(rows: list[dict[str, Any]], field: str) -> float:
    values = finite_values(rows, field)
    return float(np.mean(values)) if values else float("nan")


def std(rows: list[dict[str, Any]], field: str) -> float:
    values = finite_values(rows, field)
    return float(np.std(values, ddof=0)) if values else float("nan")


def finite_values(rows: list[dict[str, Any]], field: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(field)
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isnan(number):
            values.append(number)
    return values


def safe_ratio(numerator: Any, denominator: Any) -> float:
    try:
        n = float(numerator)
        d = float(denominator)
    except (TypeError, ValueError):
        return float("nan")
    if math.isnan(n) or math.isnan(d) or d == 0.0:
        return float("nan")
    return float(n / d)


def safe_delta(value: Any, baseline: Any) -> float:
    try:
        v = float(value)
        b = float(baseline)
    except (TypeError, ValueError):
        return float("nan")
    if math.isnan(v) or math.isnan(b):
        return float("nan")
    return float(v - b)


def is_nan(value: Any) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def fmt(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if math.isnan(number):
        return "nan"
    return f"{number:.6g}"


def metrics_json(result: dict[str, Any]) -> str:
    return json.dumps(result["metrics"], indent=2, ensure_ascii=False)
