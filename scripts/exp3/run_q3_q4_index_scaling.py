from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spectralstore.compression import create_compressor, spectral_config_from_mapping  # noqa: E402
from spectralstore.data_loader import make_temporal_sbm  # noqa: E402
from spectralstore.evaluation import load_experiment_config, set_reproducibility_seed  # noqa: E402
from spectralstore.query_engine import QueryEngine  # noqa: E402

FIELDNAMES = [
    "seed",
    "num_nodes",
    "num_steps",
    "rank",
    "query",
    "path",
    "num_queries",
    "build_seconds",
    "index_build_seconds",
    "index_kind",
    "index_bytes",
    "query_seconds",
    "mean_latency_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "throughput_qps",
    "q3_nmi",
    "q4_rmse_vs_scan",
    "q4_max_abs_error_vs_scan",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to Q3/Q4 scaling YAML config.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    config = load_experiment_config(args.config, args.overrides)
    set_reproducibility_seed(config.get("random_seed"))
    out_dir = Path(
        args.out_dir
        or config.get("output_dir", "experiments/runs/manual/exp3/q3_q4_index_scaling")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    seeds = list(config["scaling"].get("seeds", [config.get("random_seed", 0)]))
    for seed in seeds:
        for num_nodes in config["scaling"]["num_nodes"]:
            rows.extend(run_one_scale(config, int(num_nodes), int(seed)))

    write_csv(out_dir / "q3_q4_index_scaling.csv", rows)
    write_aggregate_csv(out_dir / "q3_q4_index_scaling_aggregate.csv", rows)
    write_summary(out_dir / "summary.md", rows)
    print(f"wrote {out_dir / 'q3_q4_index_scaling.csv'}")
    print(f"wrote {out_dir / 'q3_q4_index_scaling_aggregate.csv'}")
    print(f"wrote {out_dir / 'summary.md'}")


def run_one_scale(config: dict[str, Any], num_nodes: int, seed: int) -> list[dict[str, Any]]:
    scaling = config["scaling"]
    dataset = make_temporal_sbm(
        num_nodes=num_nodes,
        num_steps=int(scaling["num_steps"]),
        num_communities=int(scaling["num_communities"]),
        p_in=float(scaling.get("p_in", 0.25)),
        p_out=float(scaling.get("p_out", 0.04)),
        temporal_jitter=float(scaling.get("temporal_jitter", 0.08)),
        directed=bool(scaling.get("directed", True)),
        random_seed=seed,
    )

    compressor_config = spectral_config_from_mapping(config.get("compressor", {}))
    started = time.perf_counter()
    store = create_compressor(
        str(config.get("method", "spectralstore_unified")),
        compressor_config,
    ).fit_transform(dataset.snapshots)
    compression_seconds = time.perf_counter() - started

    rng = np.random.default_rng(seed)
    q3_times = [
        int(rng.integers(store.num_steps))
        for _ in range(int(scaling.get("num_q3", store.num_steps)))
    ]
    q4_queries = sample_trend_queries(
        store.num_nodes,
        store.num_steps,
        int(scaling.get("num_q4", 300)),
        int(scaling.get("q4_window", 5)),
        rng,
    )
    rows: list[dict[str, Any]] = []

    rows.extend(
        run_q3_paths(
            store,
            dataset.communities,
            q3_times,
            compression_seconds,
            config,
            num_nodes,
            seed,
        )
    )
    rows.extend(
        run_q4_paths(
            store,
            q4_queries,
            compression_seconds,
            config,
            num_nodes,
            seed,
        )
    )
    print(f"[q3/q4 index scaling] seed={seed} n={num_nodes} done", flush=True)
    return rows


def sample_trend_queries(
    num_nodes: int,
    num_steps: int,
    count: int,
    window: int,
    rng: np.random.Generator,
) -> list[tuple[int, int, int, int]]:
    max_window = max(1, min(window, num_steps))
    queries = []
    for _ in range(max(0, count)):
        t1 = int(rng.integers(max(1, num_steps - max_window + 1)))
        t2 = min(num_steps - 1, t1 + max_window - 1)
        queries.append((int(rng.integers(num_nodes)), int(rng.integers(num_nodes)), t1, t2))
    return queries


def run_q3_paths(
    store: Any,
    truth_labels: list[int] | np.ndarray | None,
    times: list[int],
    compression_seconds: float,
    config: dict[str, Any],
    num_nodes: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    num_communities = int(config["scaling"]["num_communities"])
    rank = int(config["compressor"]["rank"])

    scan_engine = QueryEngine(store)
    scan_labels, scan_latencies = time_q3(
        scan_engine,
        times,
        num_communities=num_communities,
        random_seed=seed,
    )
    rows.append(
        make_row(
            config,
            seed,
            num_nodes,
            query="Q3",
            path="community_cached",
            num_queries=len(times),
            rank=rank,
            build_seconds=compression_seconds,
            index_build_seconds=0.0,
            index_kind="none",
            index_bytes=0,
            latencies=scan_latencies,
            q3_nmi=mean_nmi(scan_labels, truth_labels),
        )
    )

    indexed_engine = QueryEngine(store)
    started = time.perf_counter()
    index = indexed_engine.build_community_inverted_index(
        num_communities=num_communities,
        random_seed=seed,
    )
    index_build_seconds = time.perf_counter() - started
    labels, latencies = time_q3(
        indexed_engine,
        times,
        num_communities=num_communities,
        random_seed=seed,
    )
    rows.append(
        make_row(
            config,
            seed,
            num_nodes,
            query="Q3",
            path="community_inverted_index",
            num_queries=len(times),
            rank=rank,
            build_seconds=compression_seconds + index_build_seconds,
            index_build_seconds=index_build_seconds,
            index_kind="csr_like_community_postings",
            index_bytes=index.nbytes,
            latencies=latencies,
            q3_nmi=mean_nmi(labels, truth_labels),
        )
    )
    return rows


def time_q3(
    engine: QueryEngine,
    times: list[int],
    *,
    num_communities: int,
    random_seed: int,
) -> tuple[list[list[int]], list[float]]:
    outputs = []
    latencies = []
    for t in times:
        started = time.perf_counter()
        outputs.append(
            engine.community_cached(
                t,
                num_communities=num_communities,
                random_seed=random_seed,
            )
        )
        latencies.append(time.perf_counter() - started)
    return outputs, latencies


def run_q4_paths(
    store: Any,
    queries: list[tuple[int, int, int, int]],
    compression_seconds: float,
    config: dict[str, Any],
    num_nodes: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    rank = int(config["compressor"]["rank"])
    scan_engine = QueryEngine(store)
    scan_values, scan_latencies = time_q4(scan_engine, queries)
    rows.append(
        make_row(
            config,
            seed,
            num_nodes,
            query="Q4",
            path="trend_scan_factor",
            num_queries=len(queries),
            rank=rank,
            build_seconds=compression_seconds,
            index_build_seconds=0.0,
            index_kind="none",
            index_bytes=0,
            latencies=scan_latencies,
            q4_rmse_vs_scan=0.0,
            q4_max_abs_error_vs_scan=0.0,
        )
    )

    indexed_engine = QueryEngine(store)
    started = time.perf_counter()
    index = indexed_engine.build_temporal_trend_index()
    index_build_seconds = time.perf_counter() - started
    indexed_values, indexed_latencies = time_q4(indexed_engine, queries)
    diff = np.asarray(flatten(indexed_values)) - np.asarray(flatten(scan_values))
    rows.append(
        make_row(
            config,
            seed,
            num_nodes,
            query="Q4",
            path="temporal_bplus_index",
            num_queries=len(queries),
            rank=rank,
            build_seconds=compression_seconds + index_build_seconds,
            index_build_seconds=index_build_seconds,
            index_kind="bplus_temporal_factor_weights",
            index_bytes=index.nbytes,
            latencies=indexed_latencies,
            q4_rmse_vs_scan=float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
            q4_max_abs_error_vs_scan=float(np.max(np.abs(diff))) if diff.size else 0.0,
        )
    )
    return rows


def time_q4(
    engine: QueryEngine,
    queries: list[tuple[int, int, int, int]],
) -> tuple[list[list[float]], list[float]]:
    outputs = []
    latencies = []
    for u, v, t1, t2 in queries:
        started = time.perf_counter()
        outputs.append(
            engine.temporal_trend(
                u,
                v,
                t1,
                t2,
                include_residual=False,
            )
        )
        latencies.append(time.perf_counter() - started)
    return outputs, latencies


def mean_nmi(
    labels_by_query: list[list[int]],
    truth_labels: list[int] | np.ndarray | None,
) -> float:
    if truth_labels is None or not labels_by_query:
        return float("nan")
    truth = np.asarray(truth_labels)
    return float(
        np.mean(
            [
                normalized_mutual_info_score(truth, np.asarray(labels))
                for labels in labels_by_query
            ]
        )
    )


def flatten(values: list[list[float]]) -> list[float]:
    return [item for row in values for item in row]


def make_row(
    config: dict[str, Any],
    seed: int,
    num_nodes: int,
    *,
    query: str,
    path: str,
    num_queries: int,
    rank: int,
    build_seconds: float,
    index_build_seconds: float,
    index_kind: str,
    index_bytes: int,
    latencies: list[float],
    q3_nmi: float = float("nan"),
    q4_rmse_vs_scan: float = float("nan"),
    q4_max_abs_error_vs_scan: float = float("nan"),
) -> dict[str, Any]:
    query_seconds = float(np.sum(latencies))
    return {
        "seed": int(seed),
        "num_nodes": int(num_nodes),
        "num_steps": int(config["scaling"]["num_steps"]),
        "rank": int(rank),
        "query": query,
        "path": path,
        "num_queries": int(num_queries),
        "build_seconds": float(build_seconds),
        "index_build_seconds": float(index_build_seconds),
        "index_kind": index_kind,
        "index_bytes": int(index_bytes),
        "query_seconds": query_seconds,
        "mean_latency_ms": latency_mean_ms(latencies),
        "latency_p50_ms": latency_percentile_ms(latencies, 50),
        "latency_p95_ms": latency_percentile_ms(latencies, 95),
        "latency_p99_ms": latency_percentile_ms(latencies, 99),
        "throughput_qps": float(num_queries / query_seconds) if query_seconds > 0 else float("nan"),
        "q3_nmi": q3_nmi,
        "q4_rmse_vs_scan": q4_rmse_vs_scan,
        "q4_max_abs_error_vs_scan": q4_max_abs_error_vs_scan,
    }


def latency_mean_ms(latencies: list[float]) -> float:
    return float(np.mean(latencies) * 1000.0) if latencies else float("nan")


def latency_percentile_ms(latencies: list[float], percentile: float) -> float:
    return float(np.percentile(latencies, percentile) * 1000.0) if latencies else float("nan")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_aggregate_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    aggregate = aggregate_rows(rows)
    fieldnames = [
        "num_nodes",
        "query",
        "path",
        "num_seeds",
        "mean_latency_ms_mean",
        "mean_latency_ms_std",
        "latency_p95_ms_mean",
        "index_build_seconds_mean",
        "index_bytes_mean",
        "speedup_vs_scan_mean",
        "q3_nmi_mean",
        "q4_rmse_vs_scan_mean",
        "q4_max_abs_error_vs_scan_mean",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(aggregate)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Exp3 Q3/Q4 Index Scaling",
        "",
        "This summary evaluates Q3 community index and Q4 temporal index scaling on controlled synthetic graphs.",
        "It does not include Q2 MIPS/PQ serving results.",
        "",
        "| n | query | path | seeds | latency ms | p95 ms | speedup | build s | index bytes | NMI | Q4 RMSE |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate_rows(rows):
        lines.append(
            f"| {row['num_nodes']} | {row['query']} | `{row['path']}` | "
            f"{row['num_seeds']} | {fmt(row['mean_latency_ms_mean'])} | "
            f"{fmt(row['latency_p95_ms_mean'])} | "
            f"{fmt(row['speedup_vs_scan_mean'])}x | "
            f"{fmt(row['index_build_seconds_mean'])} | "
            f"{fmt(row['index_bytes_mean'])} | "
            f"{fmt(row['q3_nmi_mean'])} | "
            f"{fmt(row['q4_rmse_vs_scan_mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `community_inverted_index` uses CSR-like postings instead of scanning labels at query time.",
            "- `temporal_bplus_index` uses leaf range scans over factor temporal weights.",
            "- Q4 RMSE compares indexed factor-only execution against factor-only scanning.",
            "- These rows are included in the artifact package only when selected by the suite.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(
            (int(row["num_nodes"]), str(row["query"]), str(row["path"])),
            [],
        ).append(row)

    output = []
    for (num_nodes, query, path), items in sorted(groups.items()):
        baseline = baseline_latency(rows, num_nodes, query)
        latency = mean_float(items, "mean_latency_ms")
        output.append(
            {
                "num_nodes": num_nodes,
                "query": query,
                "path": path,
                "num_seeds": len({int(item["seed"]) for item in items}),
                "mean_latency_ms_mean": latency,
                "mean_latency_ms_std": std_float(items, "mean_latency_ms"),
                "latency_p95_ms_mean": mean_float(items, "latency_p95_ms"),
                "index_build_seconds_mean": mean_float(items, "index_build_seconds"),
                "index_bytes_mean": mean_float(items, "index_bytes"),
                "speedup_vs_scan_mean": baseline / latency if latency > 0 else float("nan"),
                "q3_nmi_mean": mean_float(items, "q3_nmi"),
                "q4_rmse_vs_scan_mean": mean_float(items, "q4_rmse_vs_scan"),
                "q4_max_abs_error_vs_scan_mean": mean_float(
                    items,
                    "q4_max_abs_error_vs_scan",
                ),
            }
        )
    return output


def baseline_latency(rows: list[dict[str, Any]], num_nodes: int, query: str) -> float:
    baseline_path = "community_cached" if query == "Q3" else "trend_scan_factor"
    values = [
        float(row["mean_latency_ms"])
        for row in rows
        if int(row["num_nodes"]) == num_nodes
        and str(row["query"]) == query
        and str(row["path"]) == baseline_path
    ]
    return float(np.mean(values)) if values else float("nan")


def mean_float(rows: list[dict[str, Any]], key: str) -> float:
    values = [
        float(row[key])
        for row in rows
        if not np.isnan(float(row[key]))
    ]
    return float(np.mean(values)) if values else float("nan")


def std_float(rows: list[dict[str, Any]], key: str) -> float:
    values = [
        float(row[key])
        for row in rows
        if not np.isnan(float(row[key]))
    ]
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def fmt(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(number):
        return "nan"
    if abs(number) >= 1000:
        return f"{number:.1f}"
    return f"{number:.4f}"


if __name__ == "__main__":
    main()
