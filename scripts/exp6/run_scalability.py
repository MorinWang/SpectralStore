from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spectralstore.compression import create_compressor, spectral_config_from_mapping  # noqa: E402
from spectralstore.data_loader import make_temporal_sbm  # noqa: E402
from spectralstore.evaluation import (  # noqa: E402
    load_experiment_config,
    reconstruction_report,
    set_reproducibility_seed,
    storage_report,
    validate_dense_stack_memory_budget,
    write_experiment_outputs,
)
from spectralstore.query_engine import QueryEngine  # noqa: E402


RAW_FIELDNAMES = [
    "dataset",
    "scale_axis",
    "num_nodes",
    "num_steps",
    "num_edges",
    "avg_edges_per_step",
    "density",
    "rank",
    "method",
    "repeat",
    "effective_rank",
    "status",
    "error_message",
    "dataset_build_seconds",
    "compression_build_seconds",
    "compression_peak_mb",
    "q2_scan_seconds",
    "q2_scan_mean_latency_ms",
    "q2_materialized_index_build_seconds",
    "q2_materialized_index_bytes",
    "q2_materialized_index_storage_ratio",
    "q2_materialized_total_serving_bytes",
    "q2_materialized_total_vs_raw_sparse_ratio",
    "q2_materialized_seconds",
    "q2_materialized_mean_latency_ms",
    "q2_materialized_speedup_vs_scan",
    "q2_materialized_recall_at_k",
    "q3_index_build_seconds",
    "q3_index_bytes",
    "q3_cached_seconds",
    "q3_cached_mean_latency_ms",
    "q3_indexed_seconds",
    "q3_indexed_mean_latency_ms",
    "q3_indexed_speedup_vs_cached",
    "q3_nmi",
    "q4_scan_seconds",
    "q4_scan_mean_latency_ms",
    "q4_index_build_seconds",
    "q4_index_bytes",
    "q4_indexed_seconds",
    "q4_indexed_mean_latency_ms",
    "q4_indexed_speedup_vs_scan",
    "q4_rmse",
    "factor_bytes",
    "residual_bytes",
    "metadata_bytes",
    "compressed_bytes",
    "raw_sparse_bytes",
    "raw_dense_bytes",
    "compressed_vs_raw_sparse_ratio",
    "compressed_vs_raw_dense_ratio",
    "core_store_bytes",
    "core_vs_raw_sparse_ratio",
    "total_serving_bytes",
    "total_vs_raw_sparse_ratio",
    "storage_gate_accepted",
    "storage_gate_action_taken",
    "storage_gate_scope",
    "storage_gate_reconstruction_preserved",
    "storage_gate_reconstruction_warning",
    "relative_frobenius_factor",
    "relative_frobenius_with_residual",
    "max_entrywise_factor",
    "mean_entrywise_factor",
]

SUMMARY_FIELDNAMES = [
    "dataset",
    "scale_axis",
    "num_nodes",
    "num_steps",
    "rank",
    "method",
    "runs",
    "successes",
    "compression_build_seconds_mean",
    "compression_peak_mb_mean",
    "compressed_vs_raw_sparse_ratio_mean",
    "compressed_vs_raw_dense_ratio_mean",
    "q2_scan_mean_latency_ms_mean",
    "q2_materialized_index_build_seconds_mean",
    "q2_materialized_total_vs_raw_sparse_ratio_mean",
    "q2_materialized_mean_latency_ms_mean",
    "q2_materialized_speedup_vs_scan_mean",
    "q2_materialized_recall_at_k_mean",
    "q3_index_build_seconds_mean",
    "q3_indexed_mean_latency_ms_mean",
    "q3_indexed_speedup_vs_cached_mean",
    "q3_nmi_mean",
    "q4_index_build_seconds_mean",
    "q4_indexed_mean_latency_ms_mean",
    "q4_indexed_speedup_vs_scan_mean",
    "q4_rmse_mean",
    "relative_frobenius_factor_mean",
    "relative_frobenius_with_residual_mean",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to experiment YAML config.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    started_at = time.perf_counter()
    config = load_experiment_config(args.config, args.overrides)
    set_reproducibility_seed(config.get("random_seed"))
    out_dir = Path(args.out_dir or config.get("output_dir", "experiments/runs/manual/exp6/scalability"))
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = run_scalability(config)
    summary_rows = summarize(rows)
    write_csv(out_dir / "scalability_raw.csv", rows, RAW_FIELDNAMES)
    write_csv(out_dir / "scalability_summary.csv", summary_rows, SUMMARY_FIELDNAMES)
    metrics = build_metrics(rows, summary_rows, config)
    write_experiment_outputs(
        out_dir=out_dir,
        metrics=metrics,
        summary=build_summary(rows, summary_rows),
        config_path=args.config,
        config=config,
        started_at=started_at,
    )
    print(f"wrote {out_dir / 'scalability_raw.csv'}")
    print(f"wrote {out_dir / 'scalability_summary.csv'}")


def run_scalability(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_seed = int(config.get("random_seed", 0))
    repeats = int(config.get("num_repeats", 1))
    dataset_cfg = config.get("dataset", {})
    methods = list(config.get("methods", ["spectralstore_unified"]))
    rank_values = [int(value) for value in config.get("rank_values", [8])]
    dense_limit_gb = float(config.get("run", {}).get("dense_memory_limit_gb", 8.0))

    for scale_index, scale in enumerate(config.get("scales", [])):
        validate_scale(scale, scale_index)
        scale_axis = str(scale.get("axis", "n"))
        num_nodes = int(scale.get("num_nodes", dataset_cfg.get("num_nodes", 1000)))
        num_steps = int(scale.get("num_steps", dataset_cfg.get("num_steps", 20)))
        validate_dense_stack_memory_budget(
            num_nodes,
            num_steps,
            limit_gb=dense_limit_gb,
            label=f"Exp6 scale axis={scale_axis} n={num_nodes} T={num_steps}",
        )

        for repeat in range(repeats):
            seed = base_seed + 10_000 * scale_index + repeat
            dataset_started = time.perf_counter()
            dataset = make_temporal_sbm(
                num_nodes=num_nodes,
                num_steps=num_steps,
                num_communities=int(dataset_cfg.get("num_communities", 5)),
                p_in=float(dataset_cfg.get("p_in", 0.25)),
                p_out=float(dataset_cfg.get("p_out", 0.04)),
                temporal_jitter=float(dataset_cfg.get("temporal_jitter", 0.08)),
                directed=bool(dataset_cfg.get("directed", True)),
                random_seed=seed,
            )
            snapshots = [snapshot.tocsr() for snapshot in dataset.snapshots]
            expected = dataset.expected_snapshots
            dataset_build_seconds = time.perf_counter() - dataset_started
            graph_stats = graph_statistics(snapshots)
            workloads = build_workloads(
                num_nodes=num_nodes,
                num_steps=num_steps,
                config=config,
                seed=seed,
            )

            for rank in rank_values:
                for method in methods:
                    row_base = {
                        "dataset": dataset.name,
                        "scale_axis": scale_axis,
                        "num_nodes": num_nodes,
                        "num_steps": num_steps,
                        "rank": rank,
                        "method": method,
                        "repeat": repeat,
                        "dataset_build_seconds": dataset_build_seconds,
                        **graph_stats,
                    }
                    try:
                        row = run_one_method(
                            row_base,
                            method=method,
                            rank=rank,
                            snapshots=snapshots,
                            expected_snapshots=expected,
                            communities=dataset.communities,
                            workloads=workloads,
                            config=config,
                            seed=seed,
                        )
                    except Exception as exc:  # noqa: BLE001 - preserve failed scale rows.
                        row = empty_row(row_base)
                        row.update(
                            {
                                "status": "failed",
                                "error_message": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    rows.append(row)
                    print(
                        "[exp6] "
                        f"axis={scale_axis} n={num_nodes} T={num_steps} "
                        f"rank={rank} method={method} status={row['status']}",
                        flush=True,
                    )
    return rows


def run_one_method(
    row_base: dict[str, Any],
    *,
    method: str,
    rank: int,
    snapshots: list[Any],
    expected_snapshots: list[np.ndarray] | None,
    communities: np.ndarray | None,
    workloads: dict[str, Any],
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    compressor_cfg = dict(config.get("compressor", {}))
    compressor_cfg["rank"] = rank
    compressor_cfg["random_seed"] = seed

    tracemalloc.start()
    compression_started = time.perf_counter()
    store = create_compressor(
        method,
        spectral_config_from_mapping(compressor_cfg),
    ).fit_transform(snapshots)
    compression_build_seconds = time.perf_counter() - compression_started
    _current, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    storage = storage_report(
        store,
        snapshots,
        factor_dtype_bytes=compressor_cfg.get("factor_storage_dtype_bytes"),
    )
    diagnostics = store.threshold_diagnostics or {}
    engine = QueryEngine.from_config(
        store,
        config,
        raw_snapshots=snapshots,
        method=method,
    )

    q2 = measure_q2(engine, snapshots, workloads["q2"], storage, config)
    q3 = measure_q3(engine, communities, workloads["q3"], config)
    q4 = measure_q4(engine, expected_snapshots, workloads["q4"])
    reconstruction = measure_reconstruction(snapshots, expected_snapshots, store)

    row = empty_row(row_base)
    row.update(
        {
            "status": "success",
            "error_message": "",
            "effective_rank": int(diagnostics.get("effective_rank", store.rank)),
            "compression_build_seconds": compression_build_seconds,
            "compression_peak_mb": peak_bytes / (1024**2),
            "factor_bytes": storage["factor_bytes"],
            "residual_bytes": storage["residual_bytes"],
            "metadata_bytes": storage["metadata_bytes"],
            "compressed_bytes": storage["compressed_bytes"],
            "raw_sparse_bytes": storage["raw_sparse_bytes"],
            "raw_dense_bytes": storage["raw_dense_bytes"],
            "compressed_vs_raw_sparse_ratio": storage["compressed_vs_raw_sparse_ratio"],
            "compressed_vs_raw_dense_ratio": storage["compressed_vs_raw_dense_ratio"],
            "core_store_bytes": storage["core_store_bytes"],
            "core_vs_raw_sparse_ratio": storage["core_vs_raw_sparse_ratio"],
            "total_serving_bytes": storage["total_serving_bytes"],
            "total_vs_raw_sparse_ratio": storage["total_vs_raw_sparse_ratio"],
            "storage_gate_accepted": bool(diagnostics.get("storage_gate_accepted", True)),
            "storage_gate_action_taken": diagnostics.get("storage_gate_action_taken", "none"),
            "storage_gate_scope": diagnostics.get("storage_gate_scope", "serving"),
            "storage_gate_reconstruction_preserved": diagnostics.get(
                "storage_gate_reconstruction_preserved",
                True,
            ),
            "storage_gate_reconstruction_warning": diagnostics.get(
                "storage_gate_reconstruction_warning",
                False,
            ),
            **q2,
            **q3,
            **q4,
            **reconstruction,
        }
    )
    return row


def validate_scale(scale: Any, index: int) -> None:
    if not isinstance(scale, dict):
        raise TypeError(f"scales[{index}] must be a mapping")
    required = {"axis", "num_nodes", "num_steps"}
    missing = sorted(required - set(scale))
    if missing:
        raise ValueError(
            f"scales[{index}] is missing {missing}. "
            "When overriding from PowerShell, include spaces inside the OmegaConf "
            "dict literal, e.g. --set \"scales=[{axis: n, num_nodes: 40, num_steps: 4}]\"."
        )
    unknown_colon_keys = [key for key in scale if ":" in str(key)]
    if unknown_colon_keys:
        raise ValueError(
            f"scales[{index}] has malformed keys {unknown_colon_keys}. "
            "Use `axis: n`, not `axis:n`, inside inline OmegaConf dicts."
        )


def graph_statistics(snapshots: list[Any]) -> dict[str, float | int]:
    num_edges = int(sum(snapshot.nnz for snapshot in snapshots))
    num_steps = len(snapshots)
    n_rows, n_cols = snapshots[0].shape
    total_possible = max(num_steps * n_rows * n_cols, 1)
    return {
        "num_edges": num_edges,
        "avg_edges_per_step": float(num_edges / max(num_steps, 1)),
        "density": float(num_edges / total_possible),
    }


def build_workloads(
    *,
    num_nodes: int,
    num_steps: int,
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 40_000)
    workload = config.get("workload", {})
    q2_k = int(workload.get("q2_k", 10))
    q4_window = max(1, min(int(workload.get("q4_window", 6)), num_steps))
    return {
        "q2": [
            (
                int(rng.integers(num_nodes)),
                int(rng.integers(num_steps)),
                q2_k,
            )
            for _ in range(int(workload.get("num_q2", 200)))
        ],
        "q3": [
            int(rng.integers(num_steps))
            for _ in range(int(workload.get("num_q3", min(num_steps, 10))))
        ],
        "q4": [
            sample_trend_query(num_nodes, num_steps, q4_window, rng)
            for _ in range(int(workload.get("num_q4", 200)))
        ],
    }


def sample_trend_query(
    num_nodes: int,
    num_steps: int,
    window: int,
    rng: np.random.Generator,
) -> tuple[int, int, int, int]:
    max_start = max(1, num_steps - window + 1)
    t1 = int(rng.integers(max_start))
    t2 = min(num_steps - 1, t1 + window - 1)
    return int(rng.integers(num_nodes)), int(rng.integers(num_nodes)), t1, t2


def measure_q2(
    engine: QueryEngine,
    snapshots: list[Any],
    queries: list[tuple[int, int, int]],
    storage: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    timing = config.get("timing", {})
    repeats = max(1, int(timing.get("q2_repeats", 1)))
    warmup = max(0, int(timing.get("q2_warmup_runs", 1)))
    top_l = int(config.get("materialized_index", {}).get("top_l", 10))

    scan_results, scan_seconds = time_repeated(
        lambda: engine.top_neighbor_batch(
            queries,
            include_residual=False,
            use_index=False,
        ),
        repeats=repeats,
        warmup=warmup,
    )

    started = time.perf_counter()
    materialized = engine.build_materialized_top_neighbor_index(top_l=top_l)
    index_build_seconds = time.perf_counter() - started
    materialized_results, materialized_seconds = time_repeated(
        lambda: engine.top_neighbor_materialized_index_batch(queries),
        repeats=repeats,
        warmup=warmup,
    )
    recall = topk_recall(scan_results, materialized_results)
    scan_latency = mean_latency_ms(scan_seconds, len(queries))
    materialized_latency = mean_latency_ms(materialized_seconds, len(queries))
    return {
        "q2_scan_seconds": scan_seconds,
        "q2_scan_mean_latency_ms": scan_latency,
        "q2_materialized_index_build_seconds": index_build_seconds,
        "q2_materialized_index_bytes": int(materialized.nbytes),
        "q2_materialized_index_storage_ratio": float(
            int(materialized.nbytes) / max(int(storage["raw_sparse_bytes"]), 1)
        ),
        "q2_materialized_total_serving_bytes": int(
            int(storage["core_store_bytes"]) + int(materialized.nbytes)
        ),
        "q2_materialized_total_vs_raw_sparse_ratio": float(
            (int(storage["core_store_bytes"]) + int(materialized.nbytes))
            / max(int(storage["raw_sparse_bytes"]), 1)
        ),
        "q2_materialized_seconds": materialized_seconds,
        "q2_materialized_mean_latency_ms": materialized_latency,
        "q2_materialized_speedup_vs_scan": safe_ratio(scan_latency, materialized_latency),
        "q2_materialized_recall_at_k": recall,
    }


def measure_q3(
    engine: QueryEngine,
    communities: np.ndarray | None,
    times: list[int],
    config: dict[str, Any],
) -> dict[str, Any]:
    if not times:
        return {}
    random_seed = int(config.get("random_seed", 0))
    clusters = int(config.get("dataset", {}).get("num_communities", engine.store.rank))

    cached_results, cached_seconds = time_once(
        lambda: [
            engine.community_cached(t, num_communities=clusters, random_seed=random_seed)
            for t in times
        ]
    )
    started = time.perf_counter()
    q3_index = engine.build_community_inverted_index(
        num_communities=clusters,
        random_seed=random_seed,
    )
    index_build_seconds = time.perf_counter() - started
    indexed_results, indexed_seconds = time_once(
        lambda: [engine.community_cached(t, num_communities=clusters, random_seed=random_seed) for t in times]
    )
    if communities is None:
        q3_nmi = float("nan")
    else:
        q3_nmi = float(
            np.mean(
                [
                    normalized_mutual_info_score(communities, labels)
                    for labels in indexed_results
                ]
            )
        )
    cached_latency = mean_latency_ms(cached_seconds, len(times))
    indexed_latency = mean_latency_ms(indexed_seconds, len(times))
    return {
        "q3_index_build_seconds": index_build_seconds,
        "q3_index_bytes": int(q3_index.nbytes),
        "q3_cached_seconds": cached_seconds,
        "q3_cached_mean_latency_ms": cached_latency,
        "q3_indexed_seconds": indexed_seconds,
        "q3_indexed_mean_latency_ms": indexed_latency,
        "q3_indexed_speedup_vs_cached": safe_ratio(cached_latency, indexed_latency),
        "q3_nmi": q3_nmi,
    }


def measure_q4(
    engine: QueryEngine,
    expected_snapshots: list[np.ndarray] | None,
    queries: list[tuple[int, int, int, int]],
) -> dict[str, Any]:
    if not queries:
        return {}
    scan_values, scan_seconds = time_once(
        lambda: [
            engine.temporal_trend(u, v, t1, t2, include_residual=False)
            for u, v, t1, t2 in queries
        ]
    )
    started = time.perf_counter()
    q4_index = engine.build_temporal_trend_index()
    index_build_seconds = time.perf_counter() - started
    indexed_values, indexed_seconds = time_once(
        lambda: [
            engine.temporal_trend(u, v, t1, t2, include_residual=False)
            for u, v, t1, t2 in queries
        ]
    )
    truth: list[float] = []
    if expected_snapshots is not None:
        for u, v, t1, t2 in queries:
            truth.extend(float(expected_snapshots[t][u, v]) for t in range(t1, t2 + 1))
    estimates = [value for values in indexed_values for value in values]
    scan_latency = mean_latency_ms(scan_seconds, len(queries))
    indexed_latency = mean_latency_ms(indexed_seconds, len(queries))
    return {
        "q4_scan_seconds": scan_seconds,
        "q4_scan_mean_latency_ms": scan_latency,
        "q4_index_build_seconds": index_build_seconds,
        "q4_index_bytes": int(q4_index.nbytes),
        "q4_indexed_seconds": indexed_seconds,
        "q4_indexed_mean_latency_ms": indexed_latency,
        "q4_indexed_speedup_vs_scan": safe_ratio(scan_latency, indexed_latency),
        "q4_rmse": rmse(np.asarray(estimates), np.asarray(truth)) if truth else float("nan"),
    }


def measure_reconstruction(
    snapshots: list[Any],
    expected_snapshots: list[np.ndarray] | None,
    store: Any,
) -> dict[str, float]:
    factor = reconstruction_report(
        snapshots,
        store,
        include_residual=False,
        expected_snapshots=expected_snapshots,
    )
    with_residual = reconstruction_report(
        snapshots,
        store,
        include_residual=True,
        expected_snapshots=expected_snapshots,
    )
    return {
        "relative_frobenius_factor": float(factor["relative_frobenius_error"]),
        "relative_frobenius_with_residual": float(with_residual["relative_frobenius_error"]),
        "max_entrywise_factor": float(factor.get("max_entrywise_error", float("nan"))),
        "mean_entrywise_factor": float(factor.get("mean_entrywise_error", float("nan"))),
    }


def time_once(func):
    started = time.perf_counter()
    result = func()
    return result, time.perf_counter() - started


def time_repeated(func, *, repeats: int, warmup: int):
    for _ in range(warmup):
        func()
    best_result = None
    elapsed_values = []
    for _ in range(repeats):
        result, elapsed = time_once(func)
        if best_result is None:
            best_result = result
        elapsed_values.append(elapsed)
    return best_result, float(np.median(elapsed_values))


def topk_recall(
    truth: list[list[tuple[int, float]]] | None,
    predicted: list[list[tuple[int, float]]] | None,
) -> float:
    if not truth or not predicted:
        return float("nan")
    recalls = []
    for truth_items, predicted_items in zip(truth, predicted):
        truth_set = {int(idx) for idx, _score in truth_items}
        predicted_set = {int(idx) for idx, _score in predicted_items}
        recalls.append(len(truth_set & predicted_set) / max(len(truth_set), 1))
    return float(np.mean(recalls)) if recalls else float("nan")


def mean_latency_ms(seconds: float, count: int) -> float:
    if count <= 0:
        return float("nan")
    return float(1000.0 * seconds / count)


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0.0 or math.isnan(denominator):
        return float("nan")
    return float(numerator / denominator)


def rmse(estimates: np.ndarray, truth: np.ndarray) -> float:
    if estimates.size == 0 or truth.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((estimates - truth) ** 2)))


def empty_row(base: dict[str, Any]) -> dict[str, Any]:
    row = {field: float("nan") for field in RAW_FIELDNAMES}
    row.update(base)
    row.setdefault("status", "not_run")
    row.setdefault("error_message", "")
    return row


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                row["dataset"],
                row["scale_axis"],
                int(row["num_nodes"]),
                int(row["num_steps"]),
                int(row["rank"]),
                row["method"],
            )
        ].append(row)

    output: list[dict[str, Any]] = []
    for key, values in sorted(grouped.items()):
        dataset, scale_axis, num_nodes, num_steps, rank, method = key
        successes = [row for row in values if row.get("status") == "success"]
        item = {
            "dataset": dataset,
            "scale_axis": scale_axis,
            "num_nodes": num_nodes,
            "num_steps": num_steps,
            "rank": rank,
            "method": method,
            "runs": len(values),
            "successes": len(successes),
        }
        for field in SUMMARY_FIELDNAMES:
            if field.endswith("_mean"):
                source = field[: -len("_mean")]
                item[field] = mean(successes, source)
        output.append(item)
    return output


def mean(rows: list[dict[str, Any]], key: str) -> float:
    values = []
    for row in rows:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isnan(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def build_metrics(
    rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment": "Exp6 scalability",
        "purpose": "batch/offline scalability for compression, storage, query latency, and indexes",
        "config": config,
        "num_raw_rows": len(rows),
        "num_summary_rows": len(summary_rows),
        "status_counts": status_counts(rows),
        "best_q2_speedups": best_by_scale(summary_rows, "q2_materialized_speedup_vs_scan_mean"),
        "largest_successful_scale": largest_successful_scale(summary_rows),
    }


def status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row.get("status", "unknown"))] += 1
    return dict(sorted(counts.items()))


def best_by_scale(rows: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    output = []
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["num_nodes"]), int(row["num_steps"]))].append(row)
    for (num_nodes, num_steps), values in sorted(grouped.items()):
        candidates = [
            row for row in values
            if not math.isnan(float(row.get(metric, float("nan"))))
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: float(row[metric]))
        output.append(
            {
                "num_nodes": num_nodes,
                "num_steps": num_steps,
                "method": best["method"],
                metric: best[metric],
            }
        )
    return output


def largest_successful_scale(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    successes = [row for row in rows if int(row.get("successes", 0)) > 0]
    if not successes:
        return None
    best = max(successes, key=lambda row: int(row["num_nodes"]) * int(row["num_steps"]))
    return {
        "num_nodes": best["num_nodes"],
        "num_steps": best["num_steps"],
        "rank": best["rank"],
        "method": best["method"],
    }


def build_summary(rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Exp6 Scalability Summary",
        "",
        "This experiment measures batch/offline scalability. It is not a full online incremental update experiment.",
        "",
        f"- Raw rows: {len(rows)}",
        f"- Summary rows: {len(summary_rows)}",
        f"- Status counts: {json.dumps(status_counts(rows), ensure_ascii=False)}",
        "",
        "## Summary",
        "",
        "| n | T | rank | method | comp s | peak MB | sparse ratio | Q2 speedup | Q3 NMI | Q4 speedup |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['num_nodes']} | {row['num_steps']} | {row['rank']} | `{row['method']}` | "
            f"{fmt(row['compression_build_seconds_mean'])} | "
            f"{fmt(row['compression_peak_mb_mean'])} | "
            f"{fmt(row['compressed_vs_raw_sparse_ratio_mean'])} | "
            f"{fmt(row['q2_materialized_speedup_vs_scan_mean'])} | "
            f"{fmt(row['q3_nmi_mean'])} | "
            f"{fmt(row['q4_indexed_speedup_vs_scan_mean'])} |"
        )
    failed = [row for row in rows if row.get("status") != "success"]
    if failed:
        lines.extend(["", "## Failed Runs", ""])
        for row in failed:
            lines.append(
                f"- n={row['num_nodes']} T={row['num_steps']} rank={row['rank']} "
                f"method={row['method']}: {row.get('error_message', '')}"
            )
    return "\n".join(lines) + "\n"


def fmt(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if math.isnan(number):
        return "nan"
    return f"{number:.6g}"


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
