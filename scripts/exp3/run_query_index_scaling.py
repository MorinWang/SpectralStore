from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spectralstore.evaluation import load_experiment_config  # noqa: E402

FIELDNAMES = [
    "seed",
    "num_nodes",
    "num_steps",
    "num_q2",
    "q2_k",
    "rank",
    "method",
    "path",
    "q2_recall_at_k",
    "q2_mean_overlap",
    "q2_factor_fidelity_at_k",
    "q2_speedup_vs_scan",
    "mean_latency_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "index_build_seconds",
    "index_kind",
    "index_bytes",
    "index_storage_ratio",
    "compressed_vs_raw_sparse_ratio",
    "core_vs_raw_sparse_ratio",
    "total_vs_raw_sparse_ratio",
    "storage_gate_accepted",
    "run_dir",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to scaling YAML config.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    parser.add_argument(
        "--from-existing",
        action="store_true",
        help="Regenerate aggregate, artifact tables, and plots from existing q2_index_scaling.csv.",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config, args.overrides)
    out_dir = Path(args.out_dir or config.get("output_dir", "experiments/runs/manual/exp3/query_index_scaling"))
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_existing:
        rows = read_q2_scaling_csv(out_dir / "q2_index_scaling.csv")
    else:
        rows = []
        seeds = list(config["scaling"].get("seeds", [config.get("random_seed", 0)]))
        for seed in seeds:
            for num_nodes in config["scaling"]["num_nodes"]:
                run_dir = out_dir / f"seed{int(seed)}" / f"n{int(num_nodes)}"
                run_exp3_for_scale(config, run_dir, int(num_nodes), int(seed))
                rows.extend(load_q2_rows(config, run_dir, int(num_nodes), int(seed)))
        write_csv(out_dir / "q2_index_scaling.csv", rows)

    write_aggregate_csv(out_dir / "q2_index_scaling_aggregate.csv", rows)
    write_summary(out_dir / "summary.md", rows)
    write_artifact_table(out_dir / "artifact_table.md", rows)
    write_artifact_query_paths(out_dir / "artifact_query_paths.md", rows)
    write_artifact_query_paths_csv(out_dir / "artifact_query_paths.csv", rows)
    write_plots(out_dir, rows)
    print(f"wrote {out_dir / 'q2_index_scaling.csv'}")
    print(f"wrote {out_dir / 'q2_index_scaling_aggregate.csv'}")
    print(f"wrote {out_dir / 'summary.md'}")
    print(f"wrote {out_dir / 'artifact_table.md'}")
    print(f"wrote {out_dir / 'artifact_query_paths.md'}")
    print(f"wrote {out_dir / 'artifact_query_paths.csv'}")


def run_exp3_for_scale(
    config: dict[str, Any],
    run_dir: Path,
    num_nodes: int,
    seed: int,
) -> None:
    scaling = config["scaling"]
    base_config = str(
        config.get("base_config", "experiments/configs/exp3/query_index_scaling_topl_final_base.yaml")
    )
    command = [
        sys.executable,
        "scripts/exp3/run_query_benchmark.py",
        "--config",
        base_config,
        "--out-dir",
        str(run_dir),
        "--set",
        f"random_seed={seed}",
        "--set",
        f"dataset.num_nodes={num_nodes}",
        "--set",
        f"dataset.num_steps={int(scaling['num_steps'])}",
        "--set",
        f"dataset.num_communities={int(scaling['num_communities'])}",
        "--set",
        "workload.num_q1=0",
        "--set",
        f"workload.num_q2={int(scaling['num_q2'])}",
        "--set",
        "workload.num_q3=0",
        "--set",
        "workload.num_q4=0",
        "--set",
        f"workload.q2_k={int(scaling['q2_k'])}",
        "--set",
        f"compressor.rank={int(scaling['rank'])}",
        "--set",
        f"compressor.robust_iterations={int(scaling['robust_iterations'])}",
        "--set",
        f"query.residual_rerank_multiplier={int(scaling['residual_rerank_multiplier'])}",
    ]
    if "materialized_top_l" in scaling:
        command.extend(
            [
                "--set",
                f"materialized_index.top_l={int(scaling['materialized_top_l'])}",
            ]
        )
    for section in ["ann_index", "pq_index", "ivfpq_index", "external_ann_index"]:
        for key, value in config.get(section, {}).items():
            command.extend(["--set", f"{section}.{key}={value}"])
    methods = list(config.get("run", {}).get("include_methods", []))
    for index, method in enumerate(methods):
        command.extend(["--set", f"methods.{index}={method}"])
    if methods:
        command.extend(["--set", f"run.limit_methods={len(methods)}"])
    subprocess.run(command, check=True, cwd=ROOT)


def load_q2_rows(
    config: dict[str, Any],
    run_dir: Path,
    num_nodes: int,
    seed: int,
) -> list[dict[str, Any]]:
    scaling = config["scaling"]
    source = run_dir / "query_records.csv"
    output = []
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["query"] != "Q2":
                continue
            output.append(
                {
                    "seed": int(seed),
                    "num_nodes": int(num_nodes),
                    "num_steps": int(scaling["num_steps"]),
                    "num_q2": int(scaling["num_q2"]),
                    "q2_k": int(scaling["q2_k"]),
                    "rank": int(scaling["rank"]),
                    "method": row["method"],
                    "path": row["path"],
                    "q2_recall_at_k": row["q2_recall_at_k"],
                    "q2_mean_overlap": row["q2_mean_overlap"],
                    "q2_factor_fidelity_at_k": row.get("q2_factor_fidelity_at_k", ""),
                    "q2_speedup_vs_scan": row["q2_speedup_vs_scan"],
                    "mean_latency_ms": row["mean_latency_ms"],
                    "latency_p50_ms": row["latency_p50_ms"],
                    "latency_p95_ms": row["latency_p95_ms"],
                    "latency_p99_ms": row["latency_p99_ms"],
                    "index_build_seconds": row["index_build_seconds"],
                    "index_kind": row["index_kind"],
                    "index_bytes": row["index_bytes"],
                    "index_storage_ratio": row["index_storage_ratio"],
                    "compressed_vs_raw_sparse_ratio": row["compressed_vs_raw_sparse_ratio"],
                    "core_vs_raw_sparse_ratio": row.get(
                        "core_vs_raw_sparse_ratio",
                        row["compressed_vs_raw_sparse_ratio"],
                    ),
                    "total_vs_raw_sparse_ratio": row.get(
                        "total_vs_raw_sparse_ratio",
                        row["compressed_vs_raw_sparse_ratio"],
                    ),
                    "storage_gate_accepted": row["storage_gate_accepted"],
                    "run_dir": str(run_dir),
                }
            )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_q2_scaling_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_aggregate_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    aggregate_rows = aggregate_by_n_method_path(rows)
    fieldnames = [
        "num_nodes",
        "method",
        "path",
        "num_seeds",
        "q2_recall_at_k_mean",
        "q2_recall_at_k_std",
        "q2_factor_fidelity_at_k_mean",
        "q2_factor_fidelity_at_k_std",
        "q2_speedup_vs_scan_mean",
        "q2_speedup_vs_scan_std",
        "q2_speedup_vs_scan_median",
        "mean_latency_ms_mean",
        "mean_latency_ms_std",
        "mean_latency_ms_median",
        "latency_p95_ms_mean",
        "latency_p95_ms_std",
        "latency_p95_ms_median",
        "index_storage_ratio_mean",
        "total_vs_raw_sparse_ratio_mean",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in aggregate_rows:
            writer.writerow(row)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Exp3 Q2 Index Scaling",
        "",
        "## Aggregate",
        "",
        "| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate_by_n_method_path(rows):
        lines.append(
            f"| {row['num_nodes']} | `{row['method']}` | `{row['path']}` | "
            f"{row['num_seeds']} | {fmt(row['q2_recall_at_k_mean'])} | "
            f"{fmt(row['q2_factor_fidelity_at_k_mean'])} | "
            f"{fmt(row['q2_speedup_vs_scan_mean'])} | "
            f"{fmt(row['q2_speedup_vs_scan_std'])} | "
            f"{fmt(row['mean_latency_ms_mean'])} | "
            f"{fmt(row['latency_p95_ms_mean'])} | "
            f"{fmt(row['index_storage_ratio_mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Raw Runs",
            "",
        "| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['num_nodes']} | `{row['method']}` | `{row['path']}` | "
            f"{fmt(row['q2_recall_at_k'])} | {fmt(row.get('q2_factor_fidelity_at_k', ''))} | "
            f"{fmt(row['q2_speedup_vs_scan'])} | "
            f"{fmt(row['mean_latency_ms'])} | {fmt(row['latency_p95_ms'])} | "
            f"{fmt(row['index_storage_ratio'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_artifact_query_paths(path: Path, rows: list[dict[str, Any]]) -> None:
    aggregate = {
        (int(row["num_nodes"]), str(row["path"])): row
        for row in aggregate_by_n_method_path(rows)
        if str(row["method"]) == "spectralstore_unified"
    }
    blocks = [
        (
            "Speed path",
            "factor-only top-k semantics",
            "scan_factor_only",
            [
                ("scan_factor_only", "Factor scan"),
                ("materialized_index", "Materialized top-L"),
            ],
            "Materialized top-L is a factor-layer speed path. Its agreement should be interpreted against factor-space top-k results.",
        ),
        (
            "Event-aware path",
            "observed/event top-k semantics",
            "scan_residual",
            [
                ("scan_residual", "Factor+residual scan"),
                ("exact_index_residual_rerank", "Exact candidate + residual rerank"),
            ],
            "Residual reranking avoids a full residual scan while retaining event-aware candidates in this diagnostic.",
        ),
    ]

    lines = [
        "# Exp3 Q2 Query Path Summary",
        "",
        "This file summarizes the query-path roles used by the scaling diagnostic.",
        "",
    ]
    for title, semantics, comparator_path, selected_paths, note in blocks:
        lines.extend(
            [
                f"## {title}",
                "",
                f"- Query semantics: {semantics}.",
                f"- Interpretation boundary: {note}",
                "",
                "| n | path | raw recall@k | factor fidelity@k | latency ms | p95 ms | speedup vs group scan | index/raw | seeds |",
                "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for num_nodes in sorted({key[0] for key in aggregate}):
            comparator = aggregate.get((num_nodes, comparator_path))
            comparator_latency = (
                float(comparator["mean_latency_ms_mean"])
                if comparator is not None
                else float("nan")
            )
            for path_name, label in selected_paths:
                row = aggregate.get((num_nodes, path_name))
                if row is None:
                    continue
                row_latency = float(row["mean_latency_ms_mean"])
                group_speedup = comparator_latency / row_latency if row_latency > 0 else float("nan")
                lines.append(
                    f"| {num_nodes} | {label} | "
                    f"{fmt(row['q2_recall_at_k_mean'])} | "
                    f"{fmt(row['q2_factor_fidelity_at_k_mean'])} | "
                    f"{fmt(row['mean_latency_ms_mean'])} | "
                    f"{fmt(row['latency_p95_ms_mean'])} | "
                    f"{fmt(group_speedup)}x | "
                    f"{fmt(row['index_storage_ratio_mean'])} | "
                    f"{row['num_seeds']} |"
                )
        lines.append("")

    lines.extend(
        [
            "## Safe Interpretation",
            "",
            "- Use this table for Q2 speed, agreement, and storage trade-off diagnostics.",
            "- Treat `materialized_index` as a factor-layer speed path, not an event-aware high-recall path.",
            "- Treat `exact_index_residual_rerank` as an event-aware accuracy-latency trade-off path.",
            "- Do not claim universal speedup over raw sparse baselines from this diagnostic alone.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_artifact_query_paths_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    aggregate = [
        row
        for row in aggregate_by_n_method_path(rows)
        if row["method"] == "spectralstore_unified"
        and row["path"]
        in {
            "scan_factor_only",
            "materialized_index",
            "scan_residual",
            "exact_index_residual_rerank",
        }
    ]
    section_by_path = {
        "scan_factor_only": "speed_path",
        "materialized_index": "speed_path",
        "scan_residual": "event_aware_path",
        "exact_index_residual_rerank": "event_aware_path",
    }
    section_order = {
        "speed_path": 0,
        "event_aware_path": 1,
    }
    fieldnames = [
        "section",
        "num_nodes",
        "path",
        "comparator_path",
        "num_seeds",
        "q2_recall_at_k_mean",
        "q2_factor_fidelity_at_k_mean",
        "mean_latency_ms_mean",
        "latency_p95_ms_mean",
        "speedup_vs_group_scan_mean",
        "q2_speedup_vs_scan_mean",
        "q2_speedup_vs_scan_median",
        "index_storage_ratio_mean",
    ]
    aggregate_by_key = {
        (int(row["num_nodes"]), str(row["path"])): row
        for row in aggregate_by_n_method_path(rows)
        if row["method"] == "spectralstore_unified"
    }
    comparator_by_section = {
        "speed_path": "scan_factor_only",
        "event_aware_path": "scan_residual",
    }
    path_order = {
        "scan_factor_only": 0,
        "materialized_index": 1,
        "scan_residual": 0,
        "exact_index_residual_rerank": 1,
    }
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(
            aggregate,
            key=lambda item: (
                section_order[section_by_path[item["path"]]],
                item["num_nodes"],
                path_order[item["path"]],
            ),
        ):
            section = section_by_path[row["path"]]
            comparator_path = comparator_by_section[section]
            comparator = aggregate_by_key.get((int(row["num_nodes"]), comparator_path))
            comparator_latency = (
                float(comparator["mean_latency_ms_mean"])
                if comparator is not None
                else float("nan")
            )
            row_latency = float(row["mean_latency_ms_mean"])
            writer.writerow(
                {
                    "section": section,
                    "num_nodes": row["num_nodes"],
                    "path": row["path"],
                    "comparator_path": comparator_path,
                    "num_seeds": row["num_seeds"],
                    "q2_recall_at_k_mean": row["q2_recall_at_k_mean"],
                    "q2_factor_fidelity_at_k_mean": row["q2_factor_fidelity_at_k_mean"],
                    "mean_latency_ms_mean": row["mean_latency_ms_mean"],
                    "latency_p95_ms_mean": row["latency_p95_ms_mean"],
                    "speedup_vs_group_scan_mean": (
                        comparator_latency / row_latency if row_latency > 0 else float("nan")
                    ),
                    "q2_speedup_vs_scan_mean": row["q2_speedup_vs_scan_mean"],
                    "q2_speedup_vs_scan_median": row["q2_speedup_vs_scan_median"],
                    "index_storage_ratio_mean": row["index_storage_ratio_mean"],
                }
            )


def write_artifact_table(path: Path, rows: list[dict[str, Any]]) -> None:
    selected_paths = [
        "scan_factor_only",
        "exact_index",
        "materialized_index",
        "ann_index",
        "pq_index",
        "ivfpq_index",
        "external_ann_index",
        "scan_residual",
        "exact_index_residual_rerank",
        "ann_index_residual_rerank",
        "pq_index_residual_rerank",
        "ivfpq_index_residual_rerank",
        "external_ann_index_residual_rerank",
    ]
    labels = path_labels()
    lines = [
        "# Exp3 Q2 Index Table",
        "",
        "Median latency and speedup are computed across seeds. This diagnostic table is included only when the suite requests it.",
        "",
        "| n | path | raw recall@k mean | factor fidelity@k mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate_by_n_method_path(rows):
        if row["path"] not in selected_paths:
            continue
        lines.append(
            f"| {row['num_nodes']} | {labels.get(row['path'], row['path'])} | "
            f"{fmt(row['q2_recall_at_k_mean'])} | "
            f"{fmt(row['q2_factor_fidelity_at_k_mean'])} | "
            f"{fmt(row['q2_speedup_vs_scan_median'])} | "
            f"{fmt(row['q2_speedup_vs_scan_mean'])}+/-{fmt(row['q2_speedup_vs_scan_std'])} | "
            f"{fmt(row['mean_latency_ms_median'])} | "
            f"{fmt(row['latency_p95_ms_median'])} | "
            f"{fmt(row['index_storage_ratio_mean'])} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "- `Materialized top-L` is the speed-oriented compressed-domain index path; its storage cost depends on top-L.",
            "- `Exact index` is the no-materialization factor-space MIPS baseline.",
            "- ANN is a random-projection prototype; PQ is the product-quantized MIPS prototype.",
            "- Residual rerank should be interpreted as an accuracy-latency trade-off, not a pure speedup path.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plots(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update(
            {
                "font.family": "Times New Roman",
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "axes.unicode_minus": False,
            }
        )
    except Exception as exc:  # pragma: no cover - optional plotting dependency
        (out_dir / "plot_skipped.txt").write_text(
            f"matplotlib plot generation skipped: {exc}\n",
            encoding="utf-8",
        )
        return

    aggregate = aggregate_by_n_method_path(rows)
    plot_rows = [
        row
        for row in aggregate
        if row["path"]
        in {
            "scan_factor_only",
            "exact_index",
            "materialized_index",
            "ann_index",
            "pq_index",
            "ivfpq_index",
            "external_ann_index",
            "scan_residual",
            "exact_index_residual_rerank",
            "ann_index_residual_rerank",
            "pq_index_residual_rerank",
            "ivfpq_index_residual_rerank",
            "external_ann_index_residual_rerank",
        }
    ]
    if not plot_rows:
        return

    labels = path_labels()
    plot_metric(
        plt,
        plot_rows,
        out_dir / "q2_speedup_vs_n.pdf",
        y_key="q2_speedup_vs_scan_median",
        title="Q2 Speedup vs. Graph Size",
        ylabel="Speedup vs factor scan (median)",
        labels=labels,
        baseline_y=1.0,
    )
    plot_metric(
        plt,
        plot_rows,
        out_dir / "q2_latency_vs_n.pdf",
        y_key="mean_latency_ms_median",
        title="Q2 Latency vs. Graph Size",
        ylabel="Mean latency ms/query (median)",
        labels=labels,
        log_y=True,
    )
    plot_metric(
        plt,
        plot_rows,
        out_dir / "q2_index_storage_vs_n.pdf",
        y_key="index_storage_ratio_mean",
        title="Q2 Index Storage vs. Graph Size",
        ylabel="Index bytes / raw sparse bytes",
        labels=labels,
    )


def plot_metric(
    plt: Any,
    rows: list[dict[str, Any]],
    path: Path,
    *,
    y_key: str,
    title: str,
    ylabel: str,
    labels: dict[str, str],
    baseline_y: float | None = None,
    log_y: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for query_path in sorted({str(row["path"]) for row in rows}):
        path_rows = sorted(
            [row for row in rows if row["path"] == query_path],
            key=lambda row: int(row["num_nodes"]),
        )
        xs = [int(row["num_nodes"]) for row in path_rows]
        ys = [float(row[y_key]) for row in path_rows]
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=labels.get(query_path, query_path))
    if baseline_y is not None:
        ax.axhline(
            baseline_y,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label="Factor scan baseline",
        )
    ax.set_xlabel("Number of nodes")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Query path", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def path_labels() -> dict[str, str]:
    return {
        "scan_factor_only": "Factor scan",
        "exact_index": "Exact index",
        "materialized_index": "Materialized top-L",
        "ann_index": "ANN prototype",
        "pq_index": "PQ-MIPS",
        "ivfpq_index": "IVF-PQ MIPS",
        "external_ann_index": "External ANN",
        "scan_residual": "Factor+residual scan",
        "exact_index_residual_rerank": "Exact+residual rerank",
        "ann_index_residual_rerank": "ANN+residual rerank",
        "pq_index_residual_rerank": "PQ+residual rerank",
        "ivfpq_index_residual_rerank": "IVF-PQ+residual rerank",
        "external_ann_index_residual_rerank": "External ANN+residual rerank",
    }


def aggregate_by_n_method_path(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (int(row["num_nodes"]), str(row["method"]), str(row["path"]))
        groups.setdefault(key, []).append(row)

    output = []
    for key in sorted(groups):
        num_nodes, method, path = key
        group = groups[key]
        output.append(
            {
                "num_nodes": num_nodes,
                "method": method,
                "path": path,
                "num_seeds": len({int(row["seed"]) for row in group}),
                "q2_recall_at_k_mean": mean(group, "q2_recall_at_k"),
                "q2_recall_at_k_std": std(group, "q2_recall_at_k"),
                "q2_factor_fidelity_at_k_mean": mean(group, "q2_factor_fidelity_at_k"),
                "q2_factor_fidelity_at_k_std": std(group, "q2_factor_fidelity_at_k"),
                "q2_speedup_vs_scan_mean": mean(group, "q2_speedup_vs_scan"),
                "q2_speedup_vs_scan_std": std(group, "q2_speedup_vs_scan"),
                "q2_speedup_vs_scan_median": median(group, "q2_speedup_vs_scan"),
                "mean_latency_ms_mean": mean(group, "mean_latency_ms"),
                "mean_latency_ms_std": std(group, "mean_latency_ms"),
                "mean_latency_ms_median": median(group, "mean_latency_ms"),
                "latency_p95_ms_mean": mean(group, "latency_p95_ms"),
                "latency_p95_ms_std": std(group, "latency_p95_ms"),
                "latency_p95_ms_median": median(group, "latency_p95_ms"),
                "index_storage_ratio_mean": mean(group, "index_storage_ratio"),
                "total_vs_raw_sparse_ratio_mean": mean(group, "total_vs_raw_sparse_ratio"),
            }
        )
    return output


def mean(rows: list[dict[str, Any]], key: str) -> float:
    values = finite_values(rows, key)
    return sum(values) / len(values) if values else float("nan")


def std(rows: list[dict[str, Any]], key: str) -> float:
    values = finite_values(rows, key)
    if len(values) <= 1:
        return 0.0
    mu = sum(values) / len(values)
    return (sum((value - mu) ** 2 for value in values) / (len(values) - 1)) ** 0.5


def median(rows: list[dict[str, Any]], key: str) -> float:
    values = sorted(finite_values(rows, key))
    if not values:
        return float("nan")
    midpoint = len(values) // 2
    if len(values) % 2:
        return values[midpoint]
    return 0.5 * (values[midpoint - 1] + values[midpoint])


def finite_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        try:
            value = float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
        if not value != value:
            values.append(value)
    return values


def fmt(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    return f"{number:.6g}"


if __name__ == "__main__":
    main()
