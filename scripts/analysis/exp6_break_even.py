from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Exp6 offline/online break-even summaries.")
    parser.add_argument("--input", required=True, help="Path to scalability_summary.csv.")
    parser.add_argument("--out-dir", required=True, help="Output directory for break-even artifacts.")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    summary = build_break_even_summary(df)
    summary.to_csv(out_dir / "exp6_break_even_summary.csv", index=False)
    write_markdown(out_dir / "summary.md", summary, input_path)
    write_plot(out_dir / "exp6_break_even.pdf", summary)
    print(f"wrote {out_dir / 'exp6_break_even_summary.csv'}")
    print(f"wrote {out_dir / 'summary.md'}")


def build_break_even_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        scale_axis = str(row.get("scale_axis", ""))
        scale_value = int(row["num_nodes"]) if scale_axis == "n" else int(row["num_steps"])
        q3_cached_ms = as_float(row["q3_indexed_mean_latency_ms_mean"]) * as_float(
            row["q3_indexed_speedup_vs_cached_mean"]
        )
        q4_scan_ms = as_float(row["q4_indexed_mean_latency_ms_mean"]) * as_float(
            row["q4_indexed_speedup_vs_scan_mean"]
        )
        rows.append(
            {
                "scale_axis": scale_axis,
                "scale_value": scale_value,
                "num_nodes": int(row["num_nodes"]),
                "num_steps": int(row["num_steps"]),
                "method": row["method"],
                "compression_build_seconds": as_float(row["compression_build_seconds_mean"]),
                "compression_peak_mb": as_float(row["compression_peak_mb_mean"]),
                "compressed_vs_raw_sparse_ratio": as_float(
                    row["compressed_vs_raw_sparse_ratio_mean"]
                ),
                "q2_scan_ms": as_float(row["q2_scan_mean_latency_ms_mean"]),
                "q2_materialized_ms": as_float(row["q2_materialized_mean_latency_ms_mean"]),
                "q2_index_build_seconds": as_float(
                    row["q2_materialized_index_build_seconds_mean"]
                ),
                "q2_break_even_queries": break_even_queries(
                    row["q2_materialized_index_build_seconds_mean"],
                    row["q2_scan_mean_latency_ms_mean"],
                    row["q2_materialized_mean_latency_ms_mean"],
                ),
                "q3_cached_ms": q3_cached_ms,
                "q3_indexed_ms": as_float(row["q3_indexed_mean_latency_ms_mean"]),
                "q3_index_build_seconds": as_float(row["q3_index_build_seconds_mean"]),
                "q3_break_even_queries": break_even_queries(
                    row["q3_index_build_seconds_mean"],
                    q3_cached_ms,
                    row["q3_indexed_mean_latency_ms_mean"],
                ),
                "q4_scan_ms": q4_scan_ms,
                "q4_indexed_ms": as_float(row["q4_indexed_mean_latency_ms_mean"]),
                "q4_index_build_seconds": as_float(row["q4_index_build_seconds_mean"]),
                "q4_break_even_queries": break_even_queries(
                    row["q4_index_build_seconds_mean"],
                    q4_scan_ms,
                    row["q4_indexed_mean_latency_ms_mean"],
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["scale_axis", "scale_value", "method"])


def break_even_queries(index_build_seconds: Any, baseline_ms: Any, accelerated_ms: Any) -> float:
    build = as_float(index_build_seconds)
    saved_seconds = (as_float(baseline_ms) - as_float(accelerated_ms)) / 1000.0
    if not math.isfinite(build) or not math.isfinite(saved_seconds) or saved_seconds <= 0:
        return float("nan")
    return build / saved_seconds


def write_markdown(path: Path, df: pd.DataFrame, source: Path) -> None:
    lines = [
        "# Exp6 break-even summary",
        "",
        f"Source: `{source.as_posix()}`",
        "",
        "Interpretation:",
        "- Build time is an offline cost and should not be presented as online latency.",
        "- Break-even queries estimate how many repeated online queries are needed to amortize an index build.",
        "- `nan` means the accelerated path does not save latency over its baseline.",
        "",
        "| axis | scale | method | build s | peak MB | q2 break-even | q3 break-even | q4 break-even | storage/raw |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"| {row['scale_axis']} | {int(row['scale_value'])} | `{row['method']}` | "
            f"{fmt(row['compression_build_seconds'])} | "
            f"{fmt(row['compression_peak_mb'])} | "
            f"{fmt(row['q2_break_even_queries'])} | "
            f"{fmt(row['q3_break_even_queries'])} | "
            f"{fmt(row['q4_break_even_queries'])} | "
            f"{fmt(row['compressed_vs_raw_sparse_ratio'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_plot(path: Path, df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, axis_name, xlabel in [
        (axes[0], "n", "Number of nodes"),
        (axes[1], "T", "Number of snapshots"),
    ]:
        subset = df[(df["scale_axis"] == axis_name) & (df["method"] == "spectralstore_unified")]
        if subset.empty:
            ax.set_axis_off()
            continue
        subset = subset.sort_values("scale_value")
        for metric, label, marker in [
            ("q2_break_even_queries", "Q2 top-k", "o"),
            ("q3_break_even_queries", "Q3 community", "s"),
            ("q4_break_even_queries", "Q4 trend", "^"),
        ]:
            ax.plot(subset["scale_value"], subset[metric], marker=marker, linewidth=1.8, label=label)
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("Queries to amortize index build")
    axes[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def fmt(value: Any) -> str:
    number = as_float(value)
    if not math.isfinite(number):
        return "nan"
    if abs(number) >= 1000:
        return f"{number:.3g}"
    return f"{number:.4g}"


if __name__ == "__main__":
    main()
