from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUDGETS = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
BACKGROUND_PATH_ORDER = [
    "raw_sparse_row_scan",
    "raw_materialized_top10",
    "scan_factor_only",
    "exact_index",
    "materialized_index",
]
EVENT_PATH_ORDER = [
    "scan_factor_only",
    "scan_residual",
    "materialized_index",
    "exact_index_residual_rerank",
    "semantic_observed_event",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build budgeted serving frontier pilot tables.")
    parser.add_argument("--background-run", required=True, help="Run directory with summary.csv/metrics.json.")
    parser.add_argument(
        "--event-run",
        action="append",
        default=[],
        dest="event_runs",
        help="Event-sensitive run directory. Repeat once per rerank budget.",
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--budgets", default="1,2,5,10,20,50")
    parser.add_argument("--background-min-factor-agreement", type=float, default=0.99)
    parser.add_argument("--event-min-agreement", type=float, default=0.80)
    return parser.parse_args()


def resolve(path: str) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def read_summary(run_dir: Path) -> pd.DataFrame:
    summary = run_dir / "summary.csv"
    if not summary.exists():
        raise FileNotFoundError(summary)
    return pd.read_csv(summary)


def read_metrics(run_dir: Path) -> dict[str, Any]:
    metrics = run_dir / "metrics.json"
    if not metrics.exists():
        raise FileNotFoundError(metrics)
    return json.loads(metrics.read_text(encoding="utf-8"))


def numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def fmt(value: object, digits: int = 4) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    if abs(number) >= 1000:
        return f"{number:,.0f}"
    if abs(number) >= 100:
        return f"{number:.1f}"
    return f"{number:.{digits}f}"


def fmt_x(value: object, digits: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}x"


def path_priority(path: str, order: list[str]) -> int:
    try:
        return order.index(path)
    except ValueError:
        return len(order)


def build_background_table(df: pd.DataFrame) -> pd.DataFrame:
    subset = df[(df["query"] == "Q2") & (df["path"].isin(BACKGROUND_PATH_ORDER))].copy()
    subset["path_order"] = subset["path"].map(lambda x: path_priority(str(x), BACKGROUND_PATH_ORDER))
    subset = subset.sort_values(["path_order", "mean_latency_ms"])
    return subset[
        [
            "path",
            "mean_latency_ms",
            "latency_p95_ms",
            "q2_recall_at_k",
            "q2_factor_fidelity_at_k",
            "q2_event_fidelity_at_k",
            "index_build_seconds",
            "index_bytes",
            "index_storage_ratio",
            "total_vs_raw_sparse_ratio",
        ]
    ]


def build_storage_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    subset = df[df["query"] == "Q2"].copy()
    if subset.empty:
        return pd.DataFrame()
    raw_rows = subset[subset["path"] == "raw_sparse_row_scan"].copy()
    if raw_rows.empty:
        return pd.DataFrame()
    raw_row = raw_rows.sort_values(["mean_latency_ms"]).iloc[0]
    raw_sparse_bytes = float(raw_row["raw_sparse_bytes"])

    compressed_preferred_paths = [
        "scan_factor_only",
        "exact_index",
        "materialized_index",
    ]
    chosen = subset[subset["path"].isin(compressed_preferred_paths)].copy()
    chosen["path_order"] = chosen["path"].map(
        lambda x: path_priority(str(x), compressed_preferred_paths)
    )
    chosen = chosen.sort_values(["path_order", "mean_latency_ms"])
    if chosen.empty:
        return pd.DataFrame()
    compressed_row = chosen.iloc[0]
    factor_bytes = float(compressed_row["core_factor_bytes"])
    residual_bytes = float(compressed_row["core_residual_bytes"])
    metadata_bytes = float(compressed_row["core_metadata_bytes"])
    exact_index_bytes = float(
        subset[subset["path"] == "exact_index"]["index_bytes"].iloc[0]
        if not subset[subset["path"] == "exact_index"].empty
        else float("nan")
    )
    materialized_index_bytes = float(
        subset[subset["path"] == "materialized_index"]["index_bytes"].iloc[0]
        if not subset[subset["path"] == "materialized_index"].empty
        else float("nan")
    )
    full_serving_bytes = float(compressed_row["total_serving_bytes"])
    rows = [
        {
            "component": "raw_sparse_footprint",
            "bytes": raw_sparse_bytes,
            "vs_raw_sparse_ratio": 1.0,
        },
        {
            "component": "factor_backbone_only",
            "bytes": factor_bytes + metadata_bytes,
            "vs_raw_sparse_ratio": (factor_bytes + metadata_bytes) / max(raw_sparse_bytes, 1.0),
        },
        {
            "component": "residual_layer",
            "bytes": residual_bytes,
            "vs_raw_sparse_ratio": residual_bytes / max(raw_sparse_bytes, 1.0),
        },
        {
            "component": "exact_index",
            "bytes": exact_index_bytes,
            "vs_raw_sparse_ratio": exact_index_bytes / max(raw_sparse_bytes, 1.0),
        },
        {
            "component": "materialized_top_l",
            "bytes": materialized_index_bytes,
            "vs_raw_sparse_ratio": materialized_index_bytes / max(raw_sparse_bytes, 1.0),
        },
        {
            "component": "full_serving_state",
            "bytes": full_serving_bytes,
            "vs_raw_sparse_ratio": full_serving_bytes / max(raw_sparse_bytes, 1.0),
        },
    ]
    return pd.DataFrame(rows)


def build_event_table(event_frames: list[pd.DataFrame], event_k_values: list[int]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for frame, q2_k in zip(event_frames, event_k_values):
        subset = frame[(frame["query"] == "Q2") & (frame["path"].isin(EVENT_PATH_ORDER))].copy()
        if subset.empty:
            continue
        subset["candidate_budget"] = subset["index_candidate_multiplier"] * q2_k
        subset["path_order"] = subset["path"].map(lambda x: path_priority(str(x), EVENT_PATH_ORDER))
        rows.append(subset)
    if not rows:
        return pd.DataFrame()
    combined = pd.concat(rows, ignore_index=True)
    combined = combined.sort_values(["candidate_budget", "path_order", "mean_latency_ms"])
    return combined[
        [
            "candidate_budget",
            "path",
            "mean_latency_ms",
            "latency_p95_ms",
            "q2_recall_at_k",
            "q2_factor_fidelity_at_k",
            "q2_event_fidelity_at_k",
            "index_build_seconds",
            "index_bytes",
            "index_storage_ratio",
            "total_vs_raw_sparse_ratio",
        ]
    ]


def pick_budget_frontier(df: pd.DataFrame, budgets: list[float], quality_column: str) -> pd.DataFrame:
    return pick_budget_frontier_with_threshold(df, budgets, quality_column, min_quality=float("-inf"))


def pick_budget_frontier_with_threshold(
    df: pd.DataFrame,
    budgets: list[float],
    quality_column: str,
    min_quality: float,
) -> pd.DataFrame:
    rows = []
    subset = df.copy()
    for budget in budgets:
        feasible = subset[subset["total_vs_raw_sparse_ratio"] <= budget].copy()
        feasible = feasible[feasible[quality_column] >= min_quality].copy()
        if feasible.empty:
            rows.append(
                {
                    "budget_raw_sparse_ratio": budget,
                    "selected_path": "none",
                    "mean_latency_ms": float("nan"),
                    "latency_p95_ms": float("nan"),
                    quality_column: float("nan"),
                    "total_vs_raw_sparse_ratio": float("nan"),
                    "index_build_seconds": float("nan"),
                    "break_even_queries": float("nan"),
                }
            )
            continue
        best = feasible.sort_values(["mean_latency_ms", quality_column], ascending=[True, False]).iloc[0]
        rows.append(
            {
                "budget_raw_sparse_ratio": budget,
                "selected_path": best["path"],
                "mean_latency_ms": float(best["mean_latency_ms"]),
                "latency_p95_ms": float(best["latency_p95_ms"]),
                quality_column: float(best[quality_column]),
                "total_vs_raw_sparse_ratio": float(best["total_vs_raw_sparse_ratio"]),
                "index_build_seconds": float(best["index_build_seconds"]),
                "break_even_queries": float("nan"),
            }
        )
    return pd.DataFrame(rows)


def add_break_even(frontier: pd.DataFrame, baseline_ms: float) -> pd.DataFrame:
    out = frontier.copy()
    values = []
    for _, row in out.iterrows():
        latency_ms = float(row["mean_latency_ms"])
        build_seconds = float(row["index_build_seconds"])
        if not math.isfinite(latency_ms) or latency_ms >= baseline_ms or not math.isfinite(build_seconds):
            values.append(float("nan"))
            continue
        gain_seconds = (baseline_ms - latency_ms) / 1000.0
        if gain_seconds <= 0:
            values.append(float("nan"))
            continue
        values.append(math.ceil(build_seconds / gain_seconds))
    out["break_even_queries"] = values
    return out


def write_markdown(
    out_dir: Path,
    storage_decomposition: pd.DataFrame,
    background: pd.DataFrame,
    event: pd.DataFrame,
    budget_background: pd.DataFrame,
    budget_event: pd.DataFrame,
) -> None:
    lines = [
        "# Serving Frontier Pilot",
        "",
        "## Storage Decomposition",
        "",
        "| component | bytes | vs raw sparse |",
        "| --- | ---: | ---: |",
    ]
    for _, row in storage_decomposition.iterrows():
        lines.append(
            f"| `{row['component']}` | {fmt(row['bytes'], 0)} | {fmt_x(row['vs_raw_sparse_ratio'])} |"
        )
    lines.extend(
        [
            "",
        "## Background Serving Frontier",
        "",
        "| path | mean ms | p95 ms | raw agree@10 | factor agree@10 | event agree@10 | total/raw | index/raw |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in background.iterrows():
        lines.append(
            f"| `{row['path']}` | {fmt(row['mean_latency_ms'])} | {fmt(row['latency_p95_ms'])} | "
            f"{fmt(row['q2_recall_at_k'])} | {fmt(row['q2_factor_fidelity_at_k'])} | "
            f"{fmt(row['q2_event_fidelity_at_k'])} | {fmt_x(row['total_vs_raw_sparse_ratio'])} | "
            f"{fmt_x(row['index_storage_ratio'])} |"
        )
    lines.extend(
        [
            "",
            "## Event-Sensitive Rerank Sweep",
            "",
            "| B | path | mean ms | p95 ms | event agree@10 | factor agree@10 | total/raw |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in event.iterrows():
        lines.append(
            f"| {fmt(row['candidate_budget'], 0)} | `{row['path']}` | {fmt(row['mean_latency_ms'])} | "
            f"{fmt(row['latency_p95_ms'])} | {fmt(row['q2_event_fidelity_at_k'])} | "
            f"{fmt(row['q2_factor_fidelity_at_k'])} | {fmt_x(row['total_vs_raw_sparse_ratio'])} |"
        )
    lines.extend(
        [
            "",
            "## Budgeted Background Frontier",
            "",
            "| budget | path | mean ms | p95 ms | factor agree@10 | total/raw | break-even queries |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in budget_background.iterrows():
        lines.append(
            f"| {fmt_x(row['budget_raw_sparse_ratio'])} | `{row['selected_path']}` | {fmt(row['mean_latency_ms'])} | "
            f"{fmt(row['latency_p95_ms'])} | {fmt(row['q2_factor_fidelity_at_k'])} | "
            f"{fmt_x(row['total_vs_raw_sparse_ratio'])} | {fmt(row['break_even_queries'], 0)} |"
        )
    lines.extend(
        [
            "",
            "## Budgeted Event Frontier",
            "",
            "| budget | path | mean ms | p95 ms | event agree@10 | total/raw | break-even queries |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in budget_event.iterrows():
        lines.append(
            f"| {fmt_x(row['budget_raw_sparse_ratio'])} | `{row['selected_path']}` | {fmt(row['mean_latency_ms'])} | "
            f"{fmt(row['latency_p95_ms'])} | {fmt(row['q2_event_fidelity_at_k'])} | "
            f"{fmt_x(row['total_vs_raw_sparse_ratio'])} | {fmt(row['break_even_queries'], 0)} |"
        )
    (out_dir / "serving_frontier_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    background_run = resolve(args.background_run)
    event_runs = [resolve(value) for value in args.event_runs]
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    budgets = [float(item) for item in args.budgets.split(",") if item.strip()]

    background_df = numeric(
        read_summary(background_run),
        [
            "mean_latency_ms",
            "latency_p95_ms",
            "q2_recall_at_k",
            "q2_factor_fidelity_at_k",
            "q2_event_fidelity_at_k",
            "index_build_seconds",
            "index_bytes",
            "index_storage_ratio",
            "total_vs_raw_sparse_ratio",
            "index_candidate_multiplier",
        ],
    )
    background_metrics = read_metrics(background_run)
    background_k = int(background_metrics.get("config", {}).get("workload", {}).get("q2_k", 10))

    event_frames = []
    event_k_values = []
    for run_dir in event_runs:
        frame = numeric(
            read_summary(run_dir),
            [
                "mean_latency_ms",
                "latency_p95_ms",
                "q2_recall_at_k",
                "q2_factor_fidelity_at_k",
                "q2_event_fidelity_at_k",
                "index_build_seconds",
                "index_bytes",
                "index_storage_ratio",
                "total_vs_raw_sparse_ratio",
                "index_candidate_multiplier",
            ],
        )
        event_frames.append(frame)
        event_metrics = read_metrics(run_dir)
        event_k_values.append(int(event_metrics.get("config", {}).get("workload", {}).get("q2_k", 10)))

    background_table = build_background_table(background_df)
    storage_decomposition = build_storage_decomposition(background_df)
    event_table = build_event_table(event_frames, event_k_values)
    background_budget = add_break_even(
        pick_budget_frontier_with_threshold(
            background_table,
            budgets,
            "q2_factor_fidelity_at_k",
            min_quality=float(args.background_min_factor_agreement),
        ),
        baseline_ms=float(
            background_table[background_table["path"] == "scan_factor_only"]["mean_latency_ms"].iloc[0]
        ),
    )
    event_baseline = event_table[event_table["path"] == "scan_factor_only"]["mean_latency_ms"]
    event_baseline_ms = float(event_baseline.iloc[0]) if not event_baseline.empty else float("nan")
    event_budget = add_break_even(
        pick_budget_frontier_with_threshold(
            event_table,
            budgets,
            "q2_event_fidelity_at_k",
            min_quality=float(args.event_min_agreement),
        ),
        baseline_ms=event_baseline_ms,
    )

    storage_decomposition.to_csv(out_dir / "storage_decomposition.csv", index=False)
    background_table.to_csv(out_dir / "background_frontier.csv", index=False)
    event_table.to_csv(out_dir / "event_frontier.csv", index=False)
    background_budget.to_csv(out_dir / "budget_selector_background.csv", index=False)
    event_budget.to_csv(out_dir / "budget_selector_event.csv", index=False)
    write_markdown(
        out_dir,
        storage_decomposition,
        background_table,
        event_table,
        background_budget,
        event_budget,
    )

    manifest = {
        "background_run": str(background_run),
        "event_runs": [str(path) for path in event_runs],
        "budgets": budgets,
        "background_min_factor_agreement": float(args.background_min_factor_agreement),
        "event_min_agreement": float(args.event_min_agreement),
        "background_q2_k": background_k,
        "event_q2_k_values": event_k_values,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote serving frontier report to {out_dir}")


if __name__ == "__main__":
    main()
