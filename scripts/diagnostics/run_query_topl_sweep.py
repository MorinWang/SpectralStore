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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to top-L sweep YAML config.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    config = load_experiment_config(args.config, args.overrides)
    out_dir = Path(args.out_dir or config.get("output_dir", "experiments/runs/manual/exp3/query_topl_sweep"))
    out_dir.mkdir(parents=True, exist_ok=True)

    top_l_values = [int(value) for value in config["sweep"]["top_l_values"]]
    rows: list[dict[str, Any]] = []
    for top_l in top_l_values:
        run_dir = out_dir / f"top_l_{top_l}"
        run_scaling(config, run_dir, top_l)
        rows.extend(load_materialized_rows(run_dir, top_l))

    write_csv(out_dir / "topl_sweep_materialized.csv", rows)
    write_summary(out_dir / "summary.md", rows)
    write_plots(out_dir, rows)
    print(f"wrote {out_dir / 'topl_sweep_materialized.csv'}")
    print(f"wrote {out_dir / 'summary.md'}")


def run_scaling(config: dict[str, Any], run_dir: Path, top_l: int) -> None:
    command = [
        sys.executable,
        "scripts/exp3/run_query_index_scaling.py",
        "--config",
        str(config.get("base_config", "experiments/configs/exp3/query_index_scaling_topl_sweep_local.yaml")),
        "--out-dir",
        str(run_dir),
        "--set",
        f"scaling.materialized_top_l={top_l}",
    ]
    for override in config.get("scaling_overrides", []):
        command.extend(["--set", str(override)])
    subprocess.run(command, check=True, cwd=ROOT)


def load_materialized_rows(run_dir: Path, top_l: int) -> list[dict[str, Any]]:
    path = run_dir / "q2_index_scaling_aggregate.csv"
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["path"] != "materialized_index":
                continue
            rows.append(
                {
                    "top_l": top_l,
                    "num_nodes": int(row["num_nodes"]),
                    "num_seeds": int(row["num_seeds"]),
                    "recall_mean": float(row["q2_recall_at_k_mean"]),
                    "factor_fidelity_mean": safe_float(row.get("q2_factor_fidelity_at_k_mean")),
                    "speedup_median": float(row["q2_speedup_vs_scan_median"]),
                    "speedup_mean": float(row["q2_speedup_vs_scan_mean"]),
                    "speedup_std": float(row["q2_speedup_vs_scan_std"]),
                    "latency_ms_median": float(row["mean_latency_ms_median"]),
                    "latency_p95_ms_median": float(row["latency_p95_ms_median"]),
                    "index_storage_ratio": float(row["index_storage_ratio_mean"]),
                    "run_dir": str(run_dir),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "top_l",
        "num_nodes",
        "num_seeds",
        "recall_mean",
        "factor_fidelity_mean",
        "speedup_median",
        "speedup_mean",
        "speedup_std",
        "latency_ms_median",
        "latency_p95_ms_median",
        "index_storage_ratio",
        "run_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Exp3 Q2 Materialized Top-L Sweep",
        "",
        "This table summarizes the storage-latency trade-off for materialized Top-L choices.",
        "",
        "| top-L | n | seeds | raw recall mean | factor fidelity mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(rows, key=lambda item: (int(item["num_nodes"]), int(item["top_l"]))):
        lines.append(
            f"| {row['top_l']} | {row['num_nodes']} | {row['num_seeds']} | "
            f"{fmt(row['recall_mean'])} | {fmt(row['factor_fidelity_mean'])} | "
            f"{fmt(row['speedup_median'])} | "
            f"{fmt(row['speedup_mean'])}+/-{fmt(row['speedup_std'])} | "
            f"{fmt(row['latency_ms_median'])} | {fmt(row['latency_p95_ms_median'])} | "
            f"{fmt(row['index_storage_ratio'])} |"
        )
    lines.extend(
        [
            "",
            "Interpretation rule:",
            "- Use this table to choose the smallest top-L that gives stable Q2 speedup and factor fidelity while keeping index/raw under control.",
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
    except Exception as exc:  # pragma: no cover
        (out_dir / "plot_skipped.txt").write_text(
            f"matplotlib plot generation skipped: {exc}\n",
            encoding="utf-8",
        )
        return

    plot_by_n(
        plt,
        rows,
        out_dir / "topl_speedup_vs_storage.pdf",
        x_key="index_storage_ratio",
        y_key="speedup_median",
        title="Materialized Top-L Speedup vs. Storage",
        xlabel="Index bytes / raw sparse bytes",
        ylabel="Speedup vs factor scan (median)",
    )
    plot_by_n(
        plt,
        rows,
        out_dir / "topl_latency_vs_storage.pdf",
        x_key="index_storage_ratio",
        y_key="latency_ms_median",
        title="Materialized Top-L Latency vs. Storage",
        xlabel="Index bytes / raw sparse bytes",
        ylabel="Latency ms/query (median)",
        log_y=True,
    )


def plot_by_n(
    plt: Any,
    rows: list[dict[str, Any]],
    path: Path,
    *,
    x_key: str,
    y_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    log_y: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for num_nodes in sorted({int(row["num_nodes"]) for row in rows}):
        selected = sorted(
            [row for row in rows if int(row["num_nodes"]) == num_nodes],
            key=lambda row: int(row["top_l"]),
        )
        xs = [float(row[x_key]) for row in selected]
        ys = [float(row[y_key]) for row in selected]
        labels = [str(row["top_l"]) for row in selected]
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=f"n={num_nodes}")
        for x, y, label in zip(xs, ys, labels):
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if log_y:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend(title="Graph size", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fmt(value: Any) -> str:
    return f"{float(value):.6g}"


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


if __name__ == "__main__":
    main()
