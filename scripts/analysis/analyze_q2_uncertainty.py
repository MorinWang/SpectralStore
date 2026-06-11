from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


MAIN_PATHS = [
    "raw_sparse_row_scan",
    "scan_factor_only",
    "exact_index",
    "materialized_index",
]

PATH_LABELS = {
    "raw_sparse_row_scan": "Raw sparse",
    "scan_factor_only": "Factor scan",
    "exact_index": "Exact index",
    "materialized_index": "Materialized Top-L=10",
    "ann_index": "ANN",
    "pq_index": "PQ",
    "ivfpq_index": "IVF-PQ",
    "exact_index_residual_rerank": "Exact + residual rerank",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate multi-seed Q2 latency uncertainty and paired tests."
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--main-paths",
        nargs="*",
        default=MAIN_PATHS,
        help="Paths to include in the main uncertainty table.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Two-sided test alpha. Output always reports p-values.",
    )
    return parser.parse_args()


def read_csvs(run_root: Path, name: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(run_root.rglob(name)):
        frame = pd.read_csv(path)
        frame["source_file"] = path.as_posix()
        if "dataset" not in frame.columns:
            frame["dataset"] = infer_dataset(path)
        if "seed" not in frame.columns:
            frame["seed"] = infer_seed(path)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No {name} found under {run_root}")
    return pd.concat(frames, ignore_index=True)


def infer_dataset(path: Path) -> str:
    parts = list(path.parts)
    for index, part in enumerate(parts):
        if part.startswith("q2_uncertainty") and index + 1 < len(parts):
            return parts[index + 1]
    for part in reversed(parts):
        if part in {"bitcoin_alpha", "bitcoin_otc", "enron_temporal", "ogbl_collab"}:
            return part
    return path.parent.name


def infer_seed(path: Path) -> int | str:
    for part in reversed(path.parts):
        if part.startswith("seed"):
            try:
                return int(part.replace("seed", "", 1))
            except ValueError:
                return part
    return ""


def numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def ci95(values: pd.Series) -> tuple[float, float, float]:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, float("nan"), float("nan")
    std = float(np.std(arr, ddof=1))
    sem = std / math.sqrt(arr.size)
    tcrit = t_critical_975(arr.size - 1)
    return mean, mean - tcrit * sem, mean + tcrit * sem


def t_critical_975(df: int) -> float:
    try:
        from scipy.stats import t  # type: ignore

        return float(t.ppf(0.975, df))
    except Exception:
        table = {
            1: 12.706,
            2: 4.303,
            3: 3.182,
            4: 2.776,
            5: 2.571,
            6: 2.447,
            7: 2.365,
            8: 2.306,
            9: 2.262,
            10: 2.228,
        }
        return table.get(df, 1.96)


def paired_ttest(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if a.size != b.size or a.size < 2:
        return float("nan"), float("nan")
    try:
        from scipy.stats import ttest_rel  # type: ignore

        result = ttest_rel(a, b, nan_policy="omit")
        return float(result.statistic), float(result.pvalue)
    except Exception:
        diff = a - b
        diff = diff[np.isfinite(diff)]
        if diff.size < 2:
            return float("nan"), float("nan")
        mean = float(np.mean(diff))
        std = float(np.std(diff, ddof=1))
        if std == 0:
            return float("inf") if mean > 0 else float("-inf"), 0.0
        stat = mean / (std / math.sqrt(diff.size))
        return stat, float("nan")


def summarize_paths(summary: pd.DataFrame, main_paths: list[str]) -> pd.DataFrame:
    q2 = summary[summary["query"].astype(str).eq("Q2")].copy()
    q2 = keep_primary_methods(q2)
    q2 = q2[q2["path"].astype(str).isin(main_paths)].copy()
    q2 = numeric(
        q2,
        [
            "seed",
            "mean_latency_ms",
            "latency_p95_ms",
            "q2_factor_fidelity_at_k",
            "q2_recall_at_k",
        ],
    )
    rows: list[dict[str, Any]] = []
    for (dataset, path), group in q2.groupby(["dataset", "path"], sort=True):
        mean, low, high = ci95(group["mean_latency_ms"])
        p95_mean, p95_low, p95_high = ci95(group["latency_p95_ms"])
        fidelity, fidelity_low, fidelity_high = ci95(group["q2_factor_fidelity_at_k"])
        recall, recall_low, recall_high = ci95(group["q2_recall_at_k"])
        rows.append(
            {
                "dataset": dataset,
                "path": path,
                "path_label": PATH_LABELS.get(str(path), str(path)),
                "num_seeds": int(group["seed"].nunique()),
                "mean_latency_ms": mean,
                "mean_latency_ci95_low": low,
                "mean_latency_ci95_high": high,
                "p95_latency_ms": p95_mean,
                "p95_latency_ci95_low": p95_low,
                "p95_latency_ci95_high": p95_high,
                "factor_fidelity_at_10": fidelity,
                "factor_fidelity_ci95_low": fidelity_low,
                "factor_fidelity_ci95_high": fidelity_high,
                "observed_recall_at_10": recall,
                "observed_recall_ci95_low": recall_low,
                "observed_recall_ci95_high": recall_high,
            }
        )
    out = pd.DataFrame(rows)
    order = {path: index for index, path in enumerate(main_paths)}
    out["path_order"] = out["path"].map(order).fillna(99)
    return out.sort_values(["dataset", "path_order"]).drop(columns=["path_order"])


def paired_tests(summary: pd.DataFrame, alpha: float) -> pd.DataFrame:
    q2 = summary[summary["query"].astype(str).eq("Q2")].copy()
    q2 = keep_primary_methods(q2)
    q2 = numeric(q2, ["seed", "mean_latency_ms", "q2_factor_fidelity_at_k"])
    rows: list[dict[str, Any]] = []
    for dataset, group in q2.groupby("dataset", sort=True):
        materialized = group[group["path"].astype(str).eq("materialized_index")]
        comparators = group[
            group["path"].astype(str).isin(["scan_factor_only", "exact_index"])
            & (group["q2_factor_fidelity_at_k"].fillna(0.0) >= 0.999)
        ]
        best_rows = []
        for seed, seed_group in comparators.groupby("seed"):
            best_rows.append(seed_group.sort_values("mean_latency_ms").iloc[0])
        if not best_rows or materialized.empty:
            continue
        best = pd.DataFrame(best_rows)
        paired = materialized[["seed", "mean_latency_ms"]].merge(
            best[["seed", "path", "mean_latency_ms"]],
            on="seed",
            suffixes=("_materialized", "_comparator"),
        )
        if paired.empty:
            continue
        mat = paired["mean_latency_ms_materialized"].to_numpy(dtype=float)
        comp = paired["mean_latency_ms_comparator"].to_numpy(dtype=float)
        stat, pvalue = paired_ttest(comp, mat)
        ratios = comp / mat
        rows.append(
            {
                "dataset": dataset,
                "num_pairs": int(len(paired)),
                "comparator_paths": ", ".join(sorted(set(paired["path"].astype(str)))),
                "mean_materialized_ms": float(np.mean(mat)),
                "mean_comparator_ms": float(np.mean(comp)),
                "mean_speedup_vs_comparator": float(np.mean(ratios)),
                "speedup_ci95_low": ci95(pd.Series(ratios))[1],
                "speedup_ci95_high": ci95(pd.Series(ratios))[2],
                "paired_t_stat": stat,
                "paired_p_value": pvalue,
                "significant_at_alpha": bool(math.isfinite(pvalue) and pvalue < alpha),
            }
        )
    return pd.DataFrame(rows)


def keep_primary_methods(q2: pd.DataFrame) -> pd.DataFrame:
    method = q2["method"].astype(str)
    path = q2["path"].astype(str)
    return q2[
        (method.eq("raw_sparse") & path.eq("raw_sparse_row_scan"))
        | method.eq("spectralstore_unified")
    ].copy()


def fmt(value: Any, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(number):
        return "-"
    if abs(number) >= 100:
        return f"{number:.1f}"
    if abs(number) >= 10:
        return f"{number:.2f}"
    return f"{number:.{digits}f}"


def write_markdown(df: pd.DataFrame, path: Path) -> None:
    lines = ["| " + " | ".join(df.columns) + " |"]
    lines.append("| " + " | ".join("---" for _ in df.columns) + " |")
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in df.columns) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    def esc(value: Any) -> str:
        text = str(value)
        replacements = {
            "\\": r"\textbackslash{}",
            "&": r"\&",
            "%": r"\%",
            "$": r"\$",
            "#": r"\#",
            "_": r"\_",
            "{": r"\{",
            "}": r"\}",
            "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
            "<": r"$<$",
            ">": r"$>$",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    cols = "l" * len(df.columns)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{esc(caption)}}}",
        rf"\label{{{esc(label)}}}",
        rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}",
        r"\toprule",
        " & ".join(esc(col) for col in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(esc(row[col]) for col in df.columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def display_uncertainty(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Dataset": df["dataset"],
            "Path": df["path_label"],
            "Seeds": df["num_seeds"],
            "Mean ms (95% CI)": [
                f"{fmt(row.mean_latency_ms, 4)} [{fmt(row.mean_latency_ci95_low, 4)}, {fmt(row.mean_latency_ci95_high, 4)}]"
                for row in df.itertuples(index=False)
            ],
            "Factor fidelity@10": df["factor_fidelity_at_10"].map(lambda x: fmt(x, 3)),
            "Observed recall@10": df["observed_recall_at_10"].map(lambda x: fmt(x, 3)),
        }
    )


def display_tests(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Dataset": df["dataset"],
            "Pairs": df["num_pairs"],
            "Comparator": df["comparator_paths"].map(
                lambda x: ", ".join(PATH_LABELS.get(part, part) for part in str(x).split(", "))
            ),
            "Mat. ms": df["mean_materialized_ms"].map(lambda x: fmt(x, 4)),
            "Comp. ms": df["mean_comparator_ms"].map(lambda x: fmt(x, 4)),
            "Speedup": df["mean_speedup_vs_comparator"].map(lambda x: f"{fmt(x, 2)}x"),
            "Speedup 95% CI": [
                f"[{fmt(row.speedup_ci95_low, 2)}, {fmt(row.speedup_ci95_high, 2)}]"
                for row in df.itertuples(index=False)
            ],
            "p-value": df["paired_p_value"].map(lambda x: fmt(x, 4)),
            "p<0.05": df["significant_at_alpha"].map(lambda x: "yes" if bool(x) else "no"),
        }
    )


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = read_csvs(args.run_root, "summary.csv")
    samples = read_csvs(args.run_root, "q2_latency_samples.csv")
    summary.to_csv(args.out_dir / "q2_uncertainty_summary_raw.csv", index=False)
    samples.to_csv(args.out_dir / "q2_latency_samples_all.csv", index=False)

    uncertainty = summarize_paths(summary, args.main_paths)
    tests = paired_tests(summary, args.alpha)
    uncertainty.to_csv(args.out_dir / "q2_uncertainty_by_path.csv", index=False)
    tests.to_csv(args.out_dir / "q2_uncertainty_paired_tests.csv", index=False)

    display_u = display_uncertainty(uncertainty)
    display_t = display_tests(tests)
    write_markdown(display_u, args.out_dir / "q2_uncertainty_by_path.md")
    write_markdown(display_t, args.out_dir / "q2_uncertainty_paired_tests.md")
    write_tex(
        display_u,
        args.out_dir / "q2_uncertainty_by_path.tex",
        "Q2 latency uncertainty across seeds. Intervals are 95% confidence intervals over seed-level mean latencies; storage is reported in the main Q2 serving table.",
        "tab:q2-uncertainty",
    )
    write_tex(
        display_t,
        args.out_dir / "q2_uncertainty_paired_tests.tex",
        "Paired Q2 latency tests comparing Materialized Top-L=10 with the best fidelity-preserving non-materialized path.",
        "tab:q2-paired-tests",
    )

    lines = [
        "# Q2 Uncertainty Analysis",
        "",
        f"- Run root: `{args.run_root}`",
        f"- Summary files: {summary['source_file'].nunique()}",
        f"- Latency sample rows: {len(samples)}",
        f"- Datasets: {', '.join(sorted(str(x) for x in summary['dataset'].dropna().unique()))}",
        "",
        "## Paired Tests",
        "",
    ]
    if display_t.empty:
        lines.append("No paired tests were available.")
    else:
        lines.extend((args.out_dir / "q2_uncertainty_paired_tests.md").read_text(encoding="utf-8").splitlines())
    (args.out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
