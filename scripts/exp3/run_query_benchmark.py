from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spectralstore.compression import create_compressor, spectral_config_from_mapping  # noqa: E402
from spectralstore.data_loader import (  # noqa: E402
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
from spectralstore.evaluation import (  # noqa: E402
    load_experiment_config,
    q5_anomaly_detection_scores,
    set_reproducibility_seed,
    storage_report,
)
from spectralstore.query_engine import QueryEngine  # noqa: E402

FIELDNAMES = [
    "method",
    "query",
    "path",
    "num_queries",
    "rank",
    "effective_rank",
    "build_seconds",
    "compression_build_seconds",
    "index_build_seconds",
    "query_seconds",
    "mean_latency_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "throughput_qps",
    "index_kind",
    "index_bytes",
    "index_storage_ratio",
    "index_candidate_multiplier",
    "q1_rmse",
    "q1_mae",
    "q2_recall_at_k",
    "q2_mean_overlap",
    "q2_factor_fidelity_at_k",
    "q2_event_fidelity_at_k",
    "q2_speedup_vs_scan",
    "q3_nmi",
    "q4_rmse",
    "q4_mae",
    "q5_precision",
    "q5_recall",
    "q5_f1",
    "factor_bytes",
    "residual_bytes",
    "metadata_bytes",
    "compressed_bytes",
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
    "storage_gate_action_taken",
    "storage_gate_accepted",
    "storage_gate_scope",
    "storage_gate_reconstruction_preserved",
    "storage_gate_reconstruction_warning",
]

Q2_LATENCY_SAMPLE_FIELDNAMES = [
    "dataset",
    "seed",
    "method",
    "query",
    "path",
    "sample_type",
    "sample_index",
    "repeat_index",
    "query_index",
    "num_queries",
    "elapsed_seconds",
    "latency_ms",
]

EXACT_INDEX_PATHS = {
    "exact_index",
    "exact_index_residual",
    "exact_index_residual_rerank",
    "semantic_observed_event",
}
MATERIALIZED_INDEX_PATHS = {"materialized_index", "semantic_background"}
ANN_INDEX_PATHS = {
    "ann_index",
    "ann_index_residual",
    "ann_index_residual_rerank",
}
PQ_INDEX_PATHS = {
    "pq_index",
    "pq_index_residual_rerank",
}
IVFPQ_INDEX_PATHS = {
    "ivfpq_index",
    "ivfpq_index_residual_rerank",
}
EXTERNAL_ANN_INDEX_PATHS = {
    "external_ann_index",
    "external_ann_index_residual_rerank",
}
BATCH_Q2_PATHS = {
    "exact_index",
    "ann_index",
    "pq_index",
    "ivfpq_index",
    "external_ann_index",
    "exact_index_residual_rerank",
    "ann_index_residual_rerank",
    "pq_index_residual_rerank",
    "ivfpq_index_residual_rerank",
    "external_ann_index_residual_rerank",
    "materialized_index",
    "semantic_background",
    "semantic_observed_event",
}
RAW_MATERIALIZED_TOP10_PATH = "raw_materialized_top10"


@dataclass(frozen=True)
class RawMaterializedTopKCache:
    """Direct raw sparse top-L cache for every `(time, source)` row."""

    indices: np.ndarray
    scores: np.ndarray

    @property
    def top_l(self) -> int:
        if self.indices.ndim != 3:
            return 0
        return int(self.indices.shape[2])

    @property
    def nbytes(self) -> int:
        return int(self.indices.nbytes + self.scores.nbytes)

    def search(self, u: int, t: int, k: int) -> list[tuple[int, float]]:
        if k <= 0 or self.top_l <= 0:
            return []
        limit = min(int(k), self.top_l)
        return [
            (int(idx), float(score))
            for idx, score in zip(self.indices[t, u, :limit], self.scores[t, u, :limit])
        ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument(
        "--save-q2-latency-samples",
        action="store_true",
        help="Write q2_latency_samples.csv with per-query or batch-repeat timing samples.",
    )
    parser.add_argument(
        "--inherit-compressor-seed",
        action="store_true",
        help="Use top-level random_seed as compressor.random_seed for multi-seed runs.",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config, args.overrides)
    set_reproducibility_seed(config.get("random_seed"))
    out_dir = Path(args.out_dir or config.get("output_dir", "experiments/runs/manual/exp3"))
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(config)
    raw_snapshots = [snapshot.tocsr() for snapshot in dataset.snapshots]
    dense = [snapshot.toarray() for snapshot in dataset.snapshots]
    rng = np.random.default_rng(int(config.get("random_seed", 0)))
    workloads = build_workloads(dataset, dense, config, rng)

    rows: list[dict[str, Any]] = []
    q2_latency_samples: list[dict[str, Any]] = []
    sample_context = {
        "dataset": dataset.name,
        "seed": int(config.get("random_seed", 0)),
    }
    if bool(config.get("baselines", {}).get("include_raw_sparse", True)):
        raw_common = raw_sparse_common(raw_snapshots)
        rows.extend(run_raw_q1(raw_snapshots, workloads["q1"], raw_common))
        rows.extend(
            run_raw_q2(
                raw_snapshots,
                dense,
                workloads["q2"],
                raw_common,
                q2_latency_samples if args.save_q2_latency_samples else None,
                sample_context,
            )
        )
        rows.extend(run_raw_q4(raw_snapshots, workloads["q4"], raw_common))

    methods = list(config.get("methods", ["spectralstore_unified"]))
    limit_methods = config.get("run", {}).get("limit_methods")
    if limit_methods is not None:
        methods = methods[: int(limit_methods)]
    for method in methods:
        started = time.perf_counter()
        compressor_values = dict(config.get("compressor", {}))
        if args.inherit_compressor_seed or "random_seed" not in compressor_values:
            compressor_values["random_seed"] = int(config.get("random_seed", 0))
        compressor_config = spectral_config_from_mapping(compressor_values)
        store = create_compressor(method, compressor_config).fit_transform(dataset.snapshots)
        build_seconds = time.perf_counter() - started
        engine = QueryEngine.from_config(
            store,
            config,
            raw_snapshots=dataset.snapshots,
            method=method,
        )
        storage = storage_report(
            store,
            dataset.snapshots,
            factor_dtype_bytes=config.get("compressor", {}).get("factor_storage_dtype_bytes"),
        )
        diagnostics = store.threshold_diagnostics or {}
        common = {
            "method": method,
            "rank": int(config.get("compressor", {}).get("rank", store.rank)),
            "effective_rank": int(diagnostics.get("effective_rank", store.rank)),
            "build_seconds": build_seconds,
            "compression_build_seconds": build_seconds,
            "factor_bytes": storage["factor_bytes"],
            "residual_bytes": storage["residual_bytes"],
            "metadata_bytes": storage["metadata_bytes"],
            "compressed_bytes": storage["compressed_bytes"],
            "raw_dense_bytes": storage["raw_dense_bytes"],
            "raw_sparse_bytes": storage["raw_sparse_bytes"],
            "compressed_vs_raw_sparse_ratio": storage["compressed_vs_raw_sparse_ratio"],
            "core_factor_bytes": storage["core_factor_bytes"],
            "core_residual_bytes": storage["core_residual_bytes"],
            "core_metadata_bytes": storage["core_metadata_bytes"],
            "core_store_bytes": storage["core_store_bytes"],
            "core_vs_raw_dense_ratio": storage["core_vs_raw_dense_ratio"],
            "core_vs_raw_sparse_ratio": storage["core_vs_raw_sparse_ratio"],
            "serving_index_kind": storage["serving_index_kind"],
            "serving_index_bytes": storage["serving_index_bytes"],
            "serving_index_vs_raw_dense_ratio": storage["serving_index_vs_raw_dense_ratio"],
            "serving_index_vs_raw_sparse_ratio": storage["serving_index_vs_raw_sparse_ratio"],
            "total_serving_bytes": storage["total_serving_bytes"],
            "total_vs_raw_dense_ratio": storage["total_vs_raw_dense_ratio"],
            "total_vs_raw_sparse_ratio": storage["total_vs_raw_sparse_ratio"],
            "storage_gate_action_taken": diagnostics.get("storage_gate_action_taken", "none"),
            "storage_gate_accepted": diagnostics.get("storage_gate_accepted", True),
            "storage_gate_scope": diagnostics.get("storage_gate_scope", "serving"),
            "storage_gate_reconstruction_preserved": diagnostics.get(
                "storage_gate_reconstruction_preserved",
                True,
            ),
            "storage_gate_reconstruction_warning": diagnostics.get(
                "storage_gate_reconstruction_warning",
                False,
            ),
        }
        rows.extend(run_q1(engine, dense, workloads["q1"], common, config))
        rows.extend(
            run_q2(
                engine,
                raw_snapshots,
                dense,
                workloads["q2"],
                common,
                config,
                q2_latency_samples if args.save_q2_latency_samples else None,
                sample_context,
            )
        )
        rows.extend(run_q3(engine, dataset, workloads["q3"], common, config))
        rows.extend(run_q4(engine, dense, workloads["q4"], common, config))
        rows.extend(run_q5(engine, dataset, common, config))
        print(f"[exp3, method={method}] done in {build_seconds:.2f}s", flush=True)

    write_csv(out_dir / "query_records.csv", rows, FIELDNAMES)
    write_csv(out_dir / "summary.csv", rows, FIELDNAMES)
    if args.save_q2_latency_samples:
        write_csv(
            out_dir / "q2_latency_samples.csv",
            q2_latency_samples,
            Q2_LATENCY_SAMPLE_FIELDNAMES,
        )
    write_metrics(out_dir / "metrics.json", rows, config)
    write_summary(out_dir / "summary.md", rows, dataset)
    print(f"wrote {out_dir / 'query_records.csv'}")
    print(f"wrote {out_dir / 'summary.csv'}")
    if args.save_q2_latency_samples:
        print(f"wrote {out_dir / 'q2_latency_samples.csv'}")


def load_dataset(config: dict[str, Any]) -> SyntheticTemporalGraph:
    dataset_cfg = config.get("dataset", {})
    kind = dataset_cfg.get("kind", "synthetic_attack")
    if kind == "synthetic_attack":
        return make_synthetic_attack(
            num_nodes=int(dataset_cfg["num_nodes"]),
            num_steps=int(dataset_cfg["num_steps"]),
            num_communities=int(dataset_cfg["num_communities"]),
            p_in=float(dataset_cfg["p_in"]),
            p_out=float(dataset_cfg["p_out"]),
            temporal_jitter=float(dataset_cfg.get("temporal_jitter", 0.08)),
            attack_kind=str(dataset_cfg.get("attack_kind", "sparse_spike")),
            attack_fraction=float(dataset_cfg.get("attack_fraction", 0.002)),
            outlier_weight=float(dataset_cfg.get("outlier_weight", 3.0)),
            corruption_magnitude=float(dataset_cfg.get("corruption_magnitude", 4.0)),
            directed=bool(dataset_cfg.get("directed", True)),
            random_seed=int(config.get("random_seed", 0)),
        )
    if kind == "synthetic_sbm":
        return make_temporal_sbm(
            num_nodes=int(dataset_cfg["num_nodes"]),
            num_steps=int(dataset_cfg["num_steps"]),
            num_communities=int(dataset_cfg["num_communities"]),
            p_in=float(dataset_cfg["p_in"]),
            p_out=float(dataset_cfg["p_out"]),
            temporal_jitter=float(dataset_cfg.get("temporal_jitter", 0.08)),
            directed=bool(dataset_cfg.get("directed", True)),
            random_seed=int(config.get("random_seed", 0)),
        )
    if kind == "bitcoin_otc":
        return load_bitcoin_otc(
            dataset_cfg["raw_path"],
            max_nodes=int(dataset_cfg["max_nodes"]),
            normalize_ratings=bool(dataset_cfg.get("normalize_ratings", True)),
        )
    if kind == "bitcoin_alpha":
        return load_bitcoin_alpha(
            dataset_cfg["raw_path"],
            max_nodes=int(dataset_cfg["max_nodes"]),
            normalize_ratings=bool(dataset_cfg.get("normalize_ratings", True)),
        )
    if kind == "ogbl_collab":
        return load_ogbl_collab(
            root=str(dataset_cfg.get("ogb_root", "data/ogb")),
            max_nodes=int(dataset_cfg["max_nodes"]),
        )
    if kind == "enron_temporal":
        return load_enron_temporal_edges(
            dataset_cfg["raw_path"],
            max_nodes=int(dataset_cfg.get("max_nodes", 3000)),
            time_granularity=str(dataset_cfg.get("time_granularity", "month")),
        )
    if kind == "temporal_edgelist":
        return load_temporal_edge_list(
            TemporalEdgeListConfig(
                dataset_name=str(dataset_cfg.get("name", "temporal_edgelist")),
                path=dataset_cfg["raw_path"],
                source_col=dataset_cfg.get("source_col", 0),
                target_col=dataset_cfg.get("target_col", 1),
                timestamp_col=dataset_cfg.get("timestamp_col", 2),
                weight_col=dataset_cfg.get("weight_col"),
                delimiter=str(dataset_cfg.get("delimiter", ",")),
                has_header=bool(dataset_cfg.get("has_header", True)),
                timestamp_unit=str(dataset_cfg.get("timestamp_unit", "auto")),
                time_granularity=str(dataset_cfg.get("time_granularity", "month")),
                max_nodes=int(dataset_cfg.get("max_nodes", 3000)),
                directed=bool(dataset_cfg.get("directed", True)),
                normalize_weights=bool(dataset_cfg.get("normalize_weights", False)),
            )
        )
    raise ValueError(f"unsupported dataset kind: {kind}")


def raw_sparse_common(snapshots: list[Any]) -> dict[str, Any]:
    raw_bytes = raw_sparse_csr_bytes(snapshots)
    if snapshots:
        rows, cols = snapshots[0].shape
        raw_dense_bytes = int(len(snapshots) * rows * cols * 8)
    else:
        raw_dense_bytes = 0
    return {
        "method": "raw_sparse",
        "rank": 0,
        "effective_rank": 0,
        "build_seconds": 0.0,
        "compression_build_seconds": 0.0,
        "index_build_seconds": 0.0,
        "index_kind": "none",
        "index_bytes": 0,
        "index_storage_ratio": 0.0,
        "factor_bytes": 0,
        "residual_bytes": 0,
        "metadata_bytes": 0,
        "compressed_bytes": raw_bytes,
        "raw_dense_bytes": raw_dense_bytes,
        "raw_sparse_bytes": raw_bytes,
        "compressed_vs_raw_sparse_ratio": 1.0,
        "core_factor_bytes": 0,
        "core_residual_bytes": raw_bytes,
        "core_metadata_bytes": 0,
        "core_store_bytes": raw_bytes,
        "core_vs_raw_dense_ratio": float(raw_bytes / max(raw_dense_bytes, 1)),
        "core_vs_raw_sparse_ratio": 1.0,
        "serving_index_kind": "none",
        "serving_index_bytes": 0,
        "serving_index_vs_raw_dense_ratio": 0.0,
        "serving_index_vs_raw_sparse_ratio": 0.0,
        "total_serving_bytes": raw_bytes,
        "total_vs_raw_dense_ratio": float(raw_bytes / max(raw_dense_bytes, 1)),
        "total_vs_raw_sparse_ratio": 1.0,
        "storage_gate_action_taken": "none",
        "storage_gate_accepted": True,
        "storage_gate_scope": "serving",
        "storage_gate_reconstruction_preserved": True,
        "storage_gate_reconstruction_warning": False,
    }


def raw_serving_common_from_compressed_common(
    common: dict[str, Any],
    *,
    build_seconds: float,
) -> dict[str, Any]:
    raw_sparse_bytes = int(common.get("raw_sparse_bytes", 0))
    raw_dense_bytes = int(common.get("raw_dense_bytes", 0))
    return {
        "method": "raw_sparse",
        "rank": 0,
        "effective_rank": 0,
        "build_seconds": float(build_seconds),
        "compression_build_seconds": 0.0,
        "index_build_seconds": float(build_seconds),
        "index_kind": "none",
        "index_bytes": 0,
        "index_storage_ratio": 0.0,
        "factor_bytes": 0,
        "residual_bytes": 0,
        "metadata_bytes": 0,
        "compressed_bytes": raw_sparse_bytes,
        "raw_dense_bytes": raw_dense_bytes,
        "raw_sparse_bytes": raw_sparse_bytes,
        "compressed_vs_raw_sparse_ratio": 1.0,
        "core_factor_bytes": 0,
        "core_residual_bytes": raw_sparse_bytes,
        "core_metadata_bytes": 0,
        "core_store_bytes": raw_sparse_bytes,
        "core_vs_raw_dense_ratio": float(raw_sparse_bytes / max(raw_dense_bytes, 1)),
        "core_vs_raw_sparse_ratio": 1.0,
        "serving_index_kind": "none",
        "serving_index_bytes": 0,
        "serving_index_vs_raw_dense_ratio": 0.0,
        "serving_index_vs_raw_sparse_ratio": 0.0,
        "total_serving_bytes": raw_sparse_bytes,
        "total_vs_raw_dense_ratio": float(raw_sparse_bytes / max(raw_dense_bytes, 1)),
        "total_vs_raw_sparse_ratio": 1.0,
        "storage_gate_action_taken": "none",
        "storage_gate_accepted": True,
        "storage_gate_scope": "serving",
        "storage_gate_reconstruction_preserved": True,
        "storage_gate_reconstruction_warning": False,
    }


def raw_sparse_csr_bytes(snapshots: list[Any]) -> int:
    total = 0
    for snapshot in snapshots:
        csr = snapshot.tocsr()
        total += csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes
    return int(total)


def build_workloads(
    dataset: SyntheticTemporalGraph,
    dense: list[np.ndarray],
    config: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    workload = config.get("workload", {})
    num_nodes = int(dataset.num_nodes)
    num_steps = int(dataset.num_steps)
    return {
        "q1": sample_link_queries(
            dense,
            int(workload.get("num_q1", 1000)),
            rng,
        ),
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
            int(workload.get("q4_window", 5)),
            rng,
        ),
    }


def sample_link_queries(
    dense: list[np.ndarray],
    count: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, float]]:
    num_steps = len(dense)
    num_nodes = dense[0].shape[0]
    queries = []
    for _ in range(max(0, count)):
        t = int(rng.integers(num_steps))
        u = int(rng.integers(num_nodes))
        v = int(rng.integers(num_nodes))
        queries.append((u, v, t, float(dense[t][u, v])))
    return queries


def sample_trend_queries(
    num_nodes: int,
    num_steps: int,
    count: int,
    window: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, int]]:
    queries = []
    max_window = max(1, min(window, num_steps))
    for _ in range(max(0, count)):
        t1 = int(rng.integers(max(1, num_steps - max_window + 1)))
        t2 = min(num_steps - 1, t1 + max_window - 1)
        queries.append((int(rng.integers(num_nodes)), int(rng.integers(num_nodes)), t1, t2))
    return queries


def run_q1(
    engine: QueryEngine,
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int, float]],
    common: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    paths = config.get("query_paths", {}).get("q1", ["factor_only", "factor_residual"])
    for path in paths:
        include_residual = path != "factor_only"
        estimates = []
        latencies = []
        for u, v, t, _truth in queries:
            started = time.perf_counter()
            estimates.append(engine.link_prob(u, v, t, include_residual=include_residual))
            latencies.append(time.perf_counter() - started)
        elapsed = float(np.sum(latencies))
        estimates_arr = np.asarray(estimates, dtype=float)
        truth = np.asarray([truth for *_entry, truth in queries], dtype=float)
        rows.append(
            make_row(
                common,
                query="Q1",
                path=path,
                num_queries=len(queries),
                query_seconds=elapsed,
                latencies=latencies,
                q1_rmse=rmse(estimates_arr, truth),
                q1_mae=mae(estimates_arr, truth),
            )
        )
    return rows


def run_raw_q1(
    raw_snapshots: list[Any],
    queries: list[tuple[int, int, int, float]],
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    estimates = []
    latencies = []
    for u, v, t, _truth in queries:
        started = time.perf_counter()
        estimates.append(float(raw_snapshots[t][u, v]))
        latencies.append(time.perf_counter() - started)
    truth = np.asarray([truth for *_entry, truth in queries], dtype=float)
    estimates_arr = np.asarray(estimates, dtype=float)
    return [
        make_row(
            common,
            query="Q1",
            path="raw_sparse_lookup",
            num_queries=len(queries),
            query_seconds=float(np.sum(latencies)),
            latencies=latencies,
            q1_rmse=rmse(estimates_arr, truth),
            q1_mae=mae(estimates_arr, truth),
        )
    ]


def run_q2(
    engine: QueryEngine,
    raw_snapshots: list[Any],
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int]],
    common: dict[str, Any],
    config: dict[str, Any],
    sample_sink: list[dict[str, Any]] | None = None,
    sample_context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    paths = config.get("query_paths", {}).get(
        "q2",
        ["scan_factor_only", "exact_index", "ann_index"],
    )
    paths = list(paths)
    if (
        bool(config.get("baselines", {}).get("include_raw_materialized_top10", False))
        and RAW_MATERIALIZED_TOP10_PATH not in paths
    ):
        paths = [RAW_MATERIALIZED_TOP10_PATH, *paths]
    index_build_seconds = {"scan_factor_only": 0.0, "scan_residual": 0.0}
    index_bytes = {"scan_factor_only": 0, "scan_residual": 0}
    index_kinds = {"scan_factor_only": "none", "scan_residual": "none"}
    materialized_top_l = int(config.get("materialized_index", {}).get("top_l", 10))
    raw_materialized_cache: RawMaterializedTopKCache | None = None
    if RAW_MATERIALIZED_TOP10_PATH in paths:
        started = time.perf_counter()
        raw_materialized_cache = build_raw_materialized_topk_cache(
            raw_snapshots,
            top_l=materialized_top_l,
        )
        build = time.perf_counter() - started
        index_build_seconds[RAW_MATERIALIZED_TOP10_PATH] = build
        index_bytes[RAW_MATERIALIZED_TOP10_PATH] = raw_materialized_cache.nbytes
        index_kinds[RAW_MATERIALIZED_TOP10_PATH] = f"raw_materialized_top_{materialized_top_l}"
    if any(path in EXACT_INDEX_PATHS for path in paths):
        started = time.perf_counter()
        exact_index = engine.build_exact_top_neighbor_index()
        build = time.perf_counter() - started
        bytes_used = exact_index_bytes(exact_index)
        index_build_seconds["exact_index"] = build
        index_build_seconds["exact_index_residual"] = index_build_seconds["exact_index"]
        index_build_seconds["exact_index_residual_rerank"] = index_build_seconds["exact_index"]
        index_build_seconds["semantic_observed_event"] = index_build_seconds["exact_index"]
        index_bytes["exact_index"] = bytes_used
        index_bytes["exact_index_residual"] = bytes_used
        index_bytes["exact_index_residual_rerank"] = bytes_used
        index_bytes["semantic_observed_event"] = bytes_used
        index_kinds["exact_index"] = "exact_mips"
        index_kinds["exact_index_residual"] = "exact_mips_residual_rerank"
        index_kinds["exact_index_residual_rerank"] = "exact_mips_residual_rerank"
        index_kinds["semantic_observed_event"] = "semantic_exact_mips_residual_rerank"
    if any(path in MATERIALIZED_INDEX_PATHS for path in paths):
        started = time.perf_counter()
        materialized_index = engine.build_materialized_top_neighbor_index(top_l=materialized_top_l)
        build = time.perf_counter() - started
        bytes_used = int(materialized_index.nbytes)
        index_build_seconds["materialized_index"] = build
        index_build_seconds["semantic_background"] = build
        index_bytes["materialized_index"] = bytes_used
        index_bytes["semantic_background"] = bytes_used
        index_kinds["materialized_index"] = f"materialized_top_{materialized_top_l}"
        index_kinds["semantic_background"] = f"semantic_materialized_top_{materialized_top_l}"
    if any(path in ANN_INDEX_PATHS for path in paths):
        ann_cfg = config.get("ann_index", {})
        started = time.perf_counter()
        ann_index = engine.build_ann_top_neighbor_index(
            projection_dim=ann_cfg.get("projection_dim"),
            candidate_multiplier=int(ann_cfg.get("candidate_multiplier", 4)),
            random_seed=int(config.get("random_seed", 0)),
        )
        build = time.perf_counter() - started
        bytes_used = ann_index_bytes(ann_index)
        index_build_seconds["ann_index"] = build
        index_build_seconds["ann_index_residual"] = index_build_seconds["ann_index"]
        index_build_seconds["ann_index_residual_rerank"] = index_build_seconds["ann_index"]
        index_bytes["ann_index"] = bytes_used
        index_bytes["ann_index_residual"] = bytes_used
        index_bytes["ann_index_residual_rerank"] = bytes_used
        index_kinds["ann_index"] = "random_projection_ann"
        index_kinds["ann_index_residual"] = "random_projection_ann_residual_rerank"
        index_kinds["ann_index_residual_rerank"] = "random_projection_ann_residual_rerank"
    if any(path in PQ_INDEX_PATHS for path in paths):
        pq_cfg = config.get("pq_index", {})
        started = time.perf_counter()
        pq_index = engine.build_pq_top_neighbor_index(
            num_subspaces=int(pq_cfg.get("num_subspaces", 2)),
            codewords_per_subspace=int(pq_cfg.get("codewords_per_subspace", 16)),
            candidate_multiplier=int(pq_cfg.get("candidate_multiplier", 4)),
            random_seed=int(config.get("random_seed", 0)),
        )
        build = time.perf_counter() - started
        bytes_used = int(pq_index.nbytes)
        index_build_seconds["pq_index"] = build
        index_build_seconds["pq_index_residual_rerank"] = build
        index_bytes["pq_index"] = bytes_used
        index_bytes["pq_index_residual_rerank"] = bytes_used
        index_kinds["pq_index"] = "product_quantized_mips"
        index_kinds["pq_index_residual_rerank"] = "product_quantized_mips_residual_rerank"
    if any(path in IVFPQ_INDEX_PATHS for path in paths):
        ivfpq_cfg = config.get("ivfpq_index", {})
        started = time.perf_counter()
        ivfpq_index = engine.build_ivfpq_top_neighbor_index(
            nlist=int(ivfpq_cfg.get("nlist", 32)),
            nprobe=int(ivfpq_cfg.get("nprobe", 4)),
            num_subspaces=int(ivfpq_cfg.get("num_subspaces", 2)),
            codewords_per_subspace=int(ivfpq_cfg.get("codewords_per_subspace", 16)),
            candidate_multiplier=int(ivfpq_cfg.get("candidate_multiplier", 4)),
            random_seed=int(config.get("random_seed", 0)),
        )
        build = time.perf_counter() - started
        bytes_used = int(ivfpq_index.nbytes)
        index_build_seconds["ivfpq_index"] = build
        index_build_seconds["ivfpq_index_residual_rerank"] = build
        index_bytes["ivfpq_index"] = bytes_used
        index_bytes["ivfpq_index_residual_rerank"] = bytes_used
        index_kinds["ivfpq_index"] = "ivf_product_quantized_mips"
        index_kinds["ivfpq_index_residual_rerank"] = (
            "ivf_product_quantized_mips_residual_rerank"
        )
    if any(path in EXTERNAL_ANN_INDEX_PATHS for path in paths):
        external_cfg = config.get("external_ann_index", {})
        params = {
            key: value
            for key, value in external_cfg.items()
            if key not in {"backend", "candidate_multiplier"}
        }
        started = time.perf_counter()
        external_ann_index = engine.build_external_ann_top_neighbor_index(
            backend=str(external_cfg.get("backend", "auto")),
            candidate_multiplier=int(external_cfg.get("candidate_multiplier", 4)),
            **params,
        )
        build = time.perf_counter() - started
        bytes_used = int(external_ann_index.nbytes)
        index_build_seconds["external_ann_index"] = build
        index_build_seconds["external_ann_index_residual_rerank"] = build
        index_bytes["external_ann_index"] = bytes_used
        index_bytes["external_ann_index_residual_rerank"] = bytes_used
        index_kinds["external_ann_index"] = external_ann_index.index_kind
        index_kinds["external_ann_index_residual_rerank"] = (
            f"{external_ann_index.index_kind}_residual_rerank"
        )

    raw_truth_sets = [
        set(idx for idx, _score in raw_top_neighbor(dense[t], u, k))
        for u, t, k in queries
    ]
    path_results: dict[str, list[list[tuple[int, float]]]] = {}
    path_latencies: dict[str, list[float]] = {}
    path_elapsed: dict[str, float] = {}
    for path in paths:
        if path == RAW_MATERIALIZED_TOP10_PATH:
            if raw_materialized_cache is None:
                raise ValueError("raw materialized cache was not built")
            results, latencies, elapsed, samples = q2_raw_materialized_query_path(
                raw_materialized_cache,
                queries,
                config,
            )
        else:
            results, latencies, elapsed, samples = q2_query_path(engine, path, queries, config)
        path_results[path] = results
        path_latencies[path] = latencies
        path_elapsed[path] = elapsed
        if sample_sink is not None:
            append_q2_latency_samples(
                sample_sink,
                samples,
                sample_context or {},
                method=(
                    "raw_sparse"
                    if path == RAW_MATERIALIZED_TOP10_PATH
                    else str(common["method"])
                ),
                path=path,
                num_queries=len(queries),
            )

    factor_truth_sets: list[set[int]] | None = None
    if "scan_factor_only" in path_results:
        factor_truth_sets = [
            {idx for idx, _score in result}
            for result in path_results["scan_factor_only"]
        ]
    event_truth_sets: list[set[int]] | None = None
    for event_oracle_path in (
        "scan_residual",
        "exact_index_residual_rerank",
        "semantic_observed_event",
    ):
        if event_oracle_path in path_results:
            event_truth_sets = [
                {idx for idx, _score in result}
                for result in path_results[event_oracle_path]
            ]
            break

    for path in paths:
        results = path_results[path]
        latencies = path_latencies[path]
        elapsed = path_elapsed[path]
        row_common = (
            raw_serving_common_from_compressed_common(
                common,
                build_seconds=float(index_build_seconds.get(path, 0.0)),
            )
            if path == RAW_MATERIALIZED_TOP10_PATH
            else common
        )
        recalls = []
        overlaps = []
        factor_fidelities = []
        event_fidelities = []
        for index, (truth, result) in enumerate(zip(raw_truth_sets, results)):
            predicted = {idx for idx, _score in result}
            overlap = len(truth & predicted)
            recalls.append(overlap / max(len(truth), 1))
            overlaps.append(overlap)
            if factor_truth_sets is not None:
                factor_truth = factor_truth_sets[index]
                factor_overlap = len(factor_truth & predicted)
                factor_fidelities.append(factor_overlap / max(len(factor_truth), 1))
            if event_truth_sets is not None:
                event_truth = event_truth_sets[index]
                event_overlap = len(event_truth & predicted)
                event_fidelities.append(event_overlap / max(len(event_truth), 1))
        rows.append(
            make_row(
                row_common,
                query="Q2",
                path=path,
                num_queries=len(queries),
                build_seconds=(
                    float(index_build_seconds.get(path, 0.0))
                    if path == RAW_MATERIALIZED_TOP10_PATH
                    else float(common["build_seconds"])
                    + float(index_build_seconds.get(path, 0.0))
                ),
                index_build_seconds=float(index_build_seconds.get(path, 0.0)),
                query_seconds=elapsed,
                latencies=latencies,
                index_kind=index_kinds.get(path, "none"),
                index_bytes=int(index_bytes.get(path, 0)),
                index_storage_ratio=index_storage_ratio(
                    int(index_bytes.get(path, 0)),
                    int(common["raw_sparse_bytes"]),
                ),
                index_candidate_multiplier=index_candidate_multiplier(path, config),
                q2_recall_at_k=float(np.mean(recalls)) if recalls else float("nan"),
                q2_mean_overlap=float(np.mean(overlaps)) if overlaps else float("nan"),
                q2_factor_fidelity_at_k=(
                    float(np.mean(factor_fidelities))
                    if factor_fidelities
                    else float("nan")
                ),
                q2_event_fidelity_at_k=(
                    float(np.mean(event_fidelities))
                    if event_fidelities
                    else float("nan")
                ),
            )
        )
    add_q2_speedups(rows)
    return rows


def q2_query_path(
    engine: QueryEngine,
    path: str,
    queries: list[tuple[int, int, int]],
    config: dict[str, Any],
) -> tuple[list[list[tuple[int, float]]], list[float], float, list[dict[str, Any]]]:
    if path in BATCH_Q2_PATHS:
        return q2_batch_query_path(engine, path, queries, config)

    results = []
    latencies = []
    samples = []
    for query_index, (u, t, k) in enumerate(queries):
        started = time.perf_counter()
        results.append(q2_query(engine, path, u, t, k))
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        samples.append(
            {
                "sample_type": "per_query",
                "sample_index": query_index,
                "repeat_index": "",
                "query_index": query_index,
                "elapsed_seconds": elapsed,
                "latency_ms": 1000.0 * elapsed,
            }
        )
    return results, latencies, float(np.sum(latencies)), samples


def q2_batch_query_path(
    engine: QueryEngine,
    path: str,
    queries: list[tuple[int, int, int]],
    config: dict[str, Any],
) -> tuple[list[list[tuple[int, float]]], list[float], float, list[dict[str, Any]]]:
    runner = {
        "exact_index": engine.top_neighbor_exact_index_batch,
        "ann_index": engine.top_neighbor_ann_index_batch,
        "pq_index": engine.top_neighbor_pq_index_batch,
        "ivfpq_index": engine.top_neighbor_ivfpq_index_batch,
        "external_ann_index": engine.top_neighbor_external_ann_index_batch,
        "exact_index_residual_rerank": engine.top_neighbor_exact_index_residual_rerank_batch,
        "ann_index_residual_rerank": engine.top_neighbor_ann_index_residual_rerank_batch,
        "pq_index_residual_rerank": engine.top_neighbor_pq_index_residual_rerank_batch,
        "ivfpq_index_residual_rerank": engine.top_neighbor_ivfpq_index_residual_rerank_batch,
        "external_ann_index_residual_rerank": (
            engine.top_neighbor_external_ann_index_residual_rerank_batch
        ),
        "materialized_index": engine.top_neighbor_materialized_index_batch,
    }.get(path)
    if runner is None:
        return q2_semantic_batch_query_path(engine, path, queries, config)
    timing = config.get("timing", {})
    warmup_runs = int(timing.get("q2_batch_warmup_runs", 1))
    repeats = max(1, int(timing.get("q2_batch_repeats", 1)))
    for _ in range(max(0, warmup_runs)):
        runner(queries)

    best_results = []
    elapsed_values = []
    samples = []
    for repeat_index in range(repeats):
        started = time.perf_counter()
        results = runner(queries)
        elapsed = time.perf_counter() - started
        elapsed_values.append(elapsed)
        samples.append(
            {
                "sample_type": "batch_repeat",
                "sample_index": repeat_index,
                "repeat_index": repeat_index,
                "query_index": "",
                "elapsed_seconds": elapsed,
                "latency_ms": latency_ms(elapsed, len(queries)),
            }
        )
        if not best_results:
            best_results = results
    elapsed = float(np.median(elapsed_values))
    latencies = [value / max(len(queries), 1) for value in elapsed_values]
    return best_results, latencies, elapsed, samples


def q2_semantic_batch_query_path(
    engine: QueryEngine,
    path: str,
    queries: list[tuple[int, int, int]],
    config: dict[str, Any],
) -> tuple[list[list[tuple[int, float]]], list[float], float, list[dict[str, Any]]]:
    semantics_by_path = {
        "semantic_background": "background",
        "semantic_observed_event": "observed_event",
    }
    semantics = semantics_by_path[path]
    timing = config.get("timing", {})
    warmup_runs = int(timing.get("q2_batch_warmup_runs", 1))
    repeats = max(1, int(timing.get("q2_batch_repeats", 1)))

    def run_once() -> list[list[tuple[int, float]]]:
        return [
            engine.top_neighbor_semantic(u, t, k, semantics=semantics).neighbors
            for u, t, k in queries
        ]

    for _ in range(max(0, warmup_runs)):
        run_once()

    best_results = []
    elapsed_values = []
    samples = []
    for repeat_index in range(repeats):
        started = time.perf_counter()
        results = run_once()
        elapsed = time.perf_counter() - started
        elapsed_values.append(elapsed)
        samples.append(
            {
                "sample_type": "batch_repeat",
                "sample_index": repeat_index,
                "repeat_index": repeat_index,
                "query_index": "",
                "elapsed_seconds": elapsed,
                "latency_ms": latency_ms(elapsed, len(queries)),
            }
        )
        if not best_results:
            best_results = results
    elapsed = float(np.median(elapsed_values))
    latencies = [value / max(len(queries), 1) for value in elapsed_values]
    return best_results, latencies, elapsed, samples


def q2_raw_materialized_query_path(
    cache: RawMaterializedTopKCache,
    queries: list[tuple[int, int, int]],
    config: dict[str, Any],
) -> tuple[list[list[tuple[int, float]]], list[float], float, list[dict[str, Any]]]:
    timing = config.get("timing", {})
    warmup_runs = int(timing.get("q2_batch_warmup_runs", 1))
    repeats = max(1, int(timing.get("q2_batch_repeats", 1)))

    def run_once() -> list[list[tuple[int, float]]]:
        return [cache.search(u, t, k) for u, t, k in queries]

    for _ in range(max(0, warmup_runs)):
        run_once()

    best_results = []
    elapsed_values = []
    samples = []
    for repeat_index in range(repeats):
        started = time.perf_counter()
        results = run_once()
        elapsed = time.perf_counter() - started
        elapsed_values.append(elapsed)
        samples.append(
            {
                "sample_type": "batch_repeat",
                "sample_index": repeat_index,
                "repeat_index": repeat_index,
                "query_index": "",
                "elapsed_seconds": elapsed,
                "latency_ms": latency_ms(elapsed, len(queries)),
            }
        )
        if not best_results:
            best_results = results
    elapsed = float(np.median(elapsed_values))
    latencies = [value / max(len(queries), 1) for value in elapsed_values]
    return best_results, latencies, elapsed, samples


def run_raw_q2(
    raw_snapshots: list[Any],
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int]],
    common: dict[str, Any],
    sample_sink: list[dict[str, Any]] | None = None,
    sample_context: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    truth_sets = [
        set(idx for idx, _score in raw_top_neighbor(dense[t], u, k))
        for u, t, k in queries
    ]
    results = []
    latencies = []
    samples = []
    for query_index, (u, t, k) in enumerate(queries):
        started = time.perf_counter()
        results.append(raw_top_neighbor_sparse(raw_snapshots[t], u, k))
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        samples.append(
            {
                "sample_type": "per_query",
                "sample_index": query_index,
                "repeat_index": "",
                "query_index": query_index,
                "elapsed_seconds": elapsed,
                "latency_ms": 1000.0 * elapsed,
            }
        )
    if sample_sink is not None:
        append_q2_latency_samples(
            sample_sink,
            samples,
            sample_context or {},
            method="raw_sparse",
            path="raw_sparse_row_scan",
            num_queries=len(queries),
        )
    recalls = []
    overlaps = []
    for truth, result in zip(truth_sets, results):
        predicted = {idx for idx, _score in result}
        overlap = len(truth & predicted)
        recalls.append(overlap / max(len(truth), 1))
        overlaps.append(overlap)
    return [
        make_row(
            common,
            query="Q2",
            path="raw_sparse_row_scan",
            num_queries=len(queries),
            query_seconds=float(np.sum(latencies)),
            latencies=latencies,
            index_kind="none",
            index_bytes=0,
            index_storage_ratio=0.0,
            q2_recall_at_k=float(np.mean(recalls)) if recalls else float("nan"),
            q2_mean_overlap=float(np.mean(overlaps)) if overlaps else float("nan"),
            q2_speedup_vs_scan=1.0,
        )
    ]


def add_q2_speedups(rows: list[dict[str, Any]]) -> None:
    scan_rows = [
        row for row in rows
        if row.get("query") == "Q2" and row.get("path") == "scan_factor_only"
    ]
    if not scan_rows:
        return
    baseline_ms = float(scan_rows[0]["mean_latency_ms"])
    if baseline_ms <= 0 or math.isnan(baseline_ms):
        return
    for row in rows:
        if row.get("query") != "Q2":
            continue
        latency = float(row["mean_latency_ms"])
        row["q2_speedup_vs_scan"] = (
            float(baseline_ms / latency)
            if latency > 0 and not math.isnan(latency)
            else float("nan")
        )


def q2_query(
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
    if path == "exact_index":
        return engine.top_neighbor(u, t, k, include_residual=False, use_index=True)
    if path == "materialized_index":
        return engine.top_neighbor_materialized_index_batch([(u, t, k)])[0]
    if path == "semantic_background":
        return engine.top_neighbor_semantic(
            u,
            t,
            k,
            semantics="background",
        ).neighbors
    if path == "semantic_observed_event":
        return engine.top_neighbor_semantic(
            u,
            t,
            k,
            semantics="observed_event",
        ).neighbors
    if path == "exact_index_residual":
        return engine.top_neighbor(u, t, k, include_residual=True, use_index=True)
    if path == "exact_index_residual_rerank":
        return engine.top_neighbor(u, t, k, include_residual=True, use_index=True)
    if path == "ann_index":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="ann",
        )
    if path == "ann_index_residual":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=True,
            use_index=True,
            index_mode="ann",
        )
    if path == "ann_index_residual_rerank":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=True,
            use_index=True,
            index_mode="ann",
        )
    if path == "pq_index":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="pq",
        )
    if path == "pq_index_residual_rerank":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=True,
            use_index=True,
            index_mode="pq",
        )
    if path == "ivfpq_index":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="ivfpq",
        )
    if path == "ivfpq_index_residual_rerank":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=True,
            use_index=True,
            index_mode="ivfpq",
        )
    if path == "external_ann_index":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=False,
            use_index=True,
            index_mode="external_ann",
        )
    if path == "external_ann_index_residual_rerank":
        return engine.top_neighbor(
            u,
            t,
            k,
            include_residual=True,
            use_index=True,
            index_mode="external_ann",
        )
    raise ValueError(f"unsupported Q2 path: {path}")


def build_raw_materialized_topk_cache(
    raw_snapshots: list[Any],
    *,
    top_l: int,
    exclude_self: bool = True,
) -> RawMaterializedTopKCache:
    if top_l <= 0:
        raise ValueError("top_l must be positive")
    if not raw_snapshots:
        empty_indices = np.empty((0, 0, 0), dtype=np.int32)
        empty_scores = np.empty((0, 0, 0), dtype=np.float32)
        return RawMaterializedTopKCache(indices=empty_indices, scores=empty_scores)

    csr_snapshots = [snapshot.tocsr() for snapshot in raw_snapshots]
    num_steps = len(csr_snapshots)
    num_rows, num_cols = csr_snapshots[0].shape
    if any(snapshot.shape != (num_rows, num_cols) for snapshot in csr_snapshots):
        raise ValueError("raw snapshots must share one shape")
    limit = min(int(top_l), int(num_cols))
    score_dtype = raw_cache_score_dtype(csr_snapshots)
    indices = np.empty((num_steps, num_rows, limit), dtype=np.int32)
    scores = np.empty((num_steps, num_rows, limit), dtype=score_dtype)
    for t, snapshot in enumerate(csr_snapshots):
        for u in range(num_rows):
            neighbors = raw_top_neighbor_sparse_csr(
                snapshot,
                u,
                limit,
                exclude_self=exclude_self,
            )
            indices[t, u, :] = [idx for idx, _score in neighbors]
            scores[t, u, :] = [score for _idx, score in neighbors]
    return RawMaterializedTopKCache(indices=indices, scores=scores)


def raw_cache_score_dtype(snapshots: list[Any]) -> np.dtype:
    for snapshot in snapshots:
        dtype = np.dtype(snapshot.dtype)
        if np.issubdtype(dtype, np.floating):
            return dtype
    return np.dtype(np.float32)


def raw_top_neighbor(snapshot: np.ndarray, u: int, k: int) -> list[tuple[int, float]]:
    if k <= 0:
        return []
    row = snapshot[u].copy()
    row[u] = -np.inf
    limit = min(k, row.shape[0])
    if limit <= 0:
        return []
    indices = np.argpartition(-row, limit - 1)[:limit]
    ordered = indices[np.argsort(-row[indices])]
    return [(int(idx), float(row[idx])) for idx in ordered]


def raw_top_neighbor_sparse(snapshot: Any, u: int, k: int) -> list[tuple[int, float]]:
    return raw_top_neighbor_sparse_csr(snapshot.tocsr(), u, k)


def raw_top_neighbor_sparse_csr(
    snapshot: Any,
    u: int,
    k: int,
    *,
    exclude_self: bool = True,
) -> list[tuple[int, float]]:
    if k <= 0:
        return []
    row = snapshot.getrow(u).toarray().reshape(-1)
    if exclude_self and u < row.shape[0]:
        row[u] = -np.inf
    limit = min(k, row.shape[0])
    if limit <= 0:
        return []
    indices = np.argpartition(-row, limit - 1)[:limit]
    ordered = indices[np.argsort(-row[indices])]
    return [(int(idx), float(row[idx])) for idx in ordered]


def exact_index_bytes(index: Any) -> int:
    return int(index.nbytes)


def ann_index_bytes(index: Any) -> int:
    return int(index.nbytes)


def index_storage_ratio(index_bytes_value: int, raw_sparse_bytes_value: int) -> float:
    return float(index_bytes_value / max(raw_sparse_bytes_value, 1))


def index_candidate_multiplier(path: str, config: dict[str, Any]) -> float:
    if path in ANN_INDEX_PATHS:
        return float(config.get("ann_index", {}).get("candidate_multiplier", 4))
    if path in PQ_INDEX_PATHS:
        return float(config.get("pq_index", {}).get("candidate_multiplier", 4))
    if path in IVFPQ_INDEX_PATHS:
        return float(config.get("ivfpq_index", {}).get("candidate_multiplier", 4))
    if path in EXTERNAL_ANN_INDEX_PATHS:
        return float(config.get("external_ann_index", {}).get("candidate_multiplier", 4))
    if path in {"exact_index_residual_rerank", "semantic_observed_event"}:
        return float(config.get("query", {}).get("residual_rerank_multiplier", 4))
    return float("nan")


def run_q3(
    engine: QueryEngine,
    dataset: SyntheticTemporalGraph,
    times: list[int],
    common: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    if dataset.communities is None:
        return [
            make_row(
                common,
                query="Q3",
                path="community_cached",
                num_queries=0,
                query_seconds=0.0,
            )
        ]
    scores = []
    latencies = []
    for t in times:
        started = time.perf_counter()
        scores.append(
            normalized_mutual_info_score(
                dataset.communities,
                engine.community_cached(
                    t,
                    num_communities=int(
                        config.get("dataset", {}).get("num_communities", engine.store.rank)
                    ),
                    random_seed=int(config.get("random_seed", 0)),
                ),
            )
        )
        latencies.append(time.perf_counter() - started)
    elapsed = float(np.sum(latencies))
    return [
        make_row(
            common,
            query="Q3",
            path="community_cached",
            num_queries=len(times),
            query_seconds=elapsed,
            latencies=latencies,
            q3_nmi=float(np.mean(scores)) if scores else float("nan"),
        )
    ]


def run_q4(
    engine: QueryEngine,
    dense: list[np.ndarray],
    queries: list[tuple[int, int, int, int]],
    common: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    paths = config.get("query_paths", {}).get("q4", ["factor_only", "factor_residual"])
    for path in paths:
        include_residual = path != "factor_only"
        estimates = []
        truth = []
        latencies = []
        for u, v, t1, t2 in queries:
            started = time.perf_counter()
            estimates.extend(
                engine.temporal_trend(
                    u,
                    v,
                    t1,
                    t2,
                    include_residual=include_residual,
                )
            )
            latencies.append(time.perf_counter() - started)
            truth.extend(float(dense[t][u, v]) for t in range(t1, t2 + 1))
        elapsed = float(np.sum(latencies))
        estimates_arr = np.asarray(estimates, dtype=float)
        truth_arr = np.asarray(truth, dtype=float)
        rows.append(
            make_row(
                common,
                query="Q4",
                path=path,
                num_queries=len(queries),
                query_seconds=elapsed,
                latencies=latencies,
                q4_rmse=rmse(estimates_arr, truth_arr),
                q4_mae=mae(estimates_arr, truth_arr),
            )
        )
    return rows


def run_raw_q4(
    raw_snapshots: list[Any],
    queries: list[tuple[int, int, int, int]],
    common: dict[str, Any],
) -> list[dict[str, Any]]:
    estimates = []
    truth = []
    latencies = []
    for u, v, t1, t2 in queries:
        started = time.perf_counter()
        values = [float(raw_snapshots[t][u, v]) for t in range(t1, t2 + 1)]
        latencies.append(time.perf_counter() - started)
        estimates.extend(values)
        truth.extend(values)
    estimates_arr = np.asarray(estimates, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    return [
        make_row(
            common,
            query="Q4",
            path="raw_sparse_window_lookup",
            num_queries=len(queries),
            query_seconds=float(np.sum(latencies)),
            latencies=latencies,
            q4_rmse=rmse(estimates_arr, truth_arr),
            q4_mae=mae(estimates_arr, truth_arr),
        )
    ]


def run_q5(
    engine: QueryEngine,
    dataset: SyntheticTemporalGraph,
    common: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    threshold = float(config.get("workload", {}).get("q5_threshold", 0.0))
    scores = q5_anomaly_detection_scores(
        dataset.attack_edges,
        engine,
        threshold=threshold,
    )
    latencies = []
    for t in range(engine.store.num_steps):
        started = time.perf_counter()
        engine.anomaly_detect(t, threshold)
        latencies.append(time.perf_counter() - started)
    elapsed = float(np.sum(latencies))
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


def append_q2_latency_samples(
    sink: list[dict[str, Any]],
    samples: list[dict[str, Any]],
    context: dict[str, Any],
    *,
    method: str,
    path: str,
    num_queries: int,
) -> None:
    for sample in samples:
        sink.append(
            {
                "dataset": context.get("dataset", ""),
                "seed": context.get("seed", ""),
                "method": method,
                "query": "Q2",
                "path": path,
                "sample_type": sample.get("sample_type", ""),
                "sample_index": sample.get("sample_index", ""),
                "repeat_index": sample.get("repeat_index", ""),
                "query_index": sample.get("query_index", ""),
                "num_queries": int(num_queries),
                "elapsed_seconds": sample.get("elapsed_seconds", float("nan")),
                "latency_ms": sample.get("latency_ms", float("nan")),
            }
        )


def make_row(
    common: dict[str, Any],
    *,
    query: str,
    path: str,
    num_queries: int,
    query_seconds: float,
    build_seconds: float | None = None,
    latencies: list[float] | None = None,
    **metrics: Any,
) -> dict[str, Any]:
    row = {name: float("nan") for name in FIELDNAMES}
    row.update(common)
    latency_stats = latency_percentiles_ms(latencies)
    row.update(
        {
            "query": query,
            "path": path,
            "num_queries": int(num_queries),
            "build_seconds": float(common["build_seconds"] if build_seconds is None else build_seconds),
            "query_seconds": float(query_seconds),
            "mean_latency_ms": latency_ms(query_seconds, num_queries),
            "latency_p50_ms": latency_stats["p50"],
            "latency_p95_ms": latency_stats["p95"],
            "latency_p99_ms": latency_stats["p99"],
            "throughput_qps": throughput(query_seconds, num_queries),
        }
    )
    row.update(metrics)
    apply_total_serving_storage(row)
    return row


def apply_total_serving_storage(row: dict[str, Any]) -> None:
    index_bytes = safe_int(row.get("index_bytes", row.get("serving_index_bytes", 0)))
    core_store_bytes = safe_int(row.get("core_store_bytes", row.get("compressed_bytes", 0)))
    raw_dense_bytes = safe_int(row.get("raw_dense_bytes", 0))
    raw_sparse_bytes = safe_int(row.get("raw_sparse_bytes", 0))
    total_serving_bytes = int(core_store_bytes + index_bytes)

    row["serving_index_kind"] = row.get("index_kind", "none")
    row["serving_index_bytes"] = index_bytes
    row["serving_index_vs_raw_dense_ratio"] = float(index_bytes / max(raw_dense_bytes, 1))
    row["serving_index_vs_raw_sparse_ratio"] = float(index_bytes / max(raw_sparse_bytes, 1))
    row["total_serving_bytes"] = total_serving_bytes
    row["total_vs_raw_dense_ratio"] = float(total_serving_bytes / max(raw_dense_bytes, 1))
    row["total_vs_raw_sparse_ratio"] = float(total_serving_bytes / max(raw_sparse_bytes, 1))


def safe_int(value: Any, default: int = 0) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return int(number)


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
    if seconds <= 0.0:
        return float("inf")
    return float(count / seconds)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_metrics(path: Path, rows: list[dict[str, Any]], config: dict[str, Any]) -> None:
    metrics = {
        "config": config,
        "num_rows": len(rows),
        "queries": sorted({str(row["query"]) for row in rows}),
        "methods": sorted({str(row["method"]) for row in rows}),
        "best_latency_by_query": best_latency_by_query(rows),
        "q2_paths": q2_path_metrics(rows),
    }
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def best_latency_by_query(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output = {}
    for query in sorted({str(row["query"]) for row in rows}):
        candidates = [
            row for row in rows
            if row["query"] == query and not math.isnan(float(row["mean_latency_ms"]))
        ]
        if candidates:
            best = min(candidates, key=lambda row: float(row["mean_latency_ms"]))
            output[query] = {
                "method": best["method"],
                "path": best["path"],
                "mean_latency_ms": best["mean_latency_ms"],
                "latency_p95_ms": best["latency_p95_ms"],
            }
    return output


def q2_path_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        if row["query"] != "Q2":
            continue
        output.append(
            {
                "method": row["method"],
                "path": row["path"],
                "mean_latency_ms": row["mean_latency_ms"],
                "latency_p95_ms": row["latency_p95_ms"],
                "q2_recall_at_k": row["q2_recall_at_k"],
                "q2_factor_fidelity_at_k": row["q2_factor_fidelity_at_k"],
                "q2_event_fidelity_at_k": row["q2_event_fidelity_at_k"],
                "q2_speedup_vs_scan": row["q2_speedup_vs_scan"],
                "index_build_seconds": row["index_build_seconds"],
                "index_bytes": row["index_bytes"],
                "index_storage_ratio": row["index_storage_ratio"],
            }
        )
    return output


def write_summary(
    path: Path,
    rows: list[dict[str, Any]],
    dataset: SyntheticTemporalGraph,
) -> None:
    lines = [
        "# Exp3 Query and Index Benchmark Summary",
        "",
        f"- Dataset: `{dataset.name}`, nodes {dataset.num_nodes}, time steps {dataset.num_steps}",
        f"- Output rows: {len(rows)}",
        "- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.",
        "",
        "## Fastest Path by Query",
        "",
    ]
    for query, item in best_latency_by_query(rows).items():
        lines.append(
            f"- {query}: `{item['method']}` / `{item['path']}`, "
            f"mean {float(item['mean_latency_ms']):.6f} ms/query, "
            f"p95 {float(item['latency_p95_ms']):.6f} ms/query"
        )
    lines.extend(["", "## Q2 Path Matrix", ""])
    lines.append("| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        if row["query"] != "Q2":
            continue
        lines.append(
            f"| `{row['method']}` | `{row['path']}` | "
            f"{format_float(row['q2_recall_at_k'])} | "
            f"{format_float(row['q2_factor_fidelity_at_k'])} | "
            f"{format_float(row['q2_event_fidelity_at_k'])} | "
            f"{format_float(row['q2_speedup_vs_scan'])} | "
            f"{format_float(row['mean_latency_ms'])} | "
            f"{format_float(row['latency_p95_ms'])} | "
            f"{format_int(row['index_bytes'])} | "
            f"{format_float(row['index_storage_ratio'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def format_float(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if math.isnan(number):
        return "nan"
    return f"{number:.6g}"


def format_int(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if math.isnan(number):
        return "nan"
    return str(int(number))


if __name__ == "__main__":
    main()
