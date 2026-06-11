from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter, NullLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FINAL_RESULTS_ROOT = ROOT / "experiments" / "results" / "artifact_final" / "topl10"
MAIN_RUN = FINAL_RESULTS_ROOT
TOPL10_RUN = FINAL_RESULTS_ROOT
Q2_UNCERTAINTY_RUN = FINAL_RESULTS_ROOT
Q2_RAW_CACHE_RUN = FINAL_RESULTS_ROOT
RESULTS_DIR = ROOT / "experiments" / "results"
OUT_DIR = ROOT / "experiments" / "artifact_package_final"

DATASETS = {
    "bitcoin_alpha": ("Bitcoin-Alpha", "B-Alpha"),
    "bitcoin_otc": ("Bitcoin-OTC", "B-OTC"),
    "enron_temporal": ("Enron", "Enron"),
    "ogbl_collab": ("OGBL-Collab", "Collab"),
}

PATH_LABELS = {
    "raw_sparse_row_scan": "Raw sparse",
    "scan_factor_only": "Factor scan",
    "exact_index": "Exact index",
    "ann_index": "ANN",
    "pq_index": "PQ",
    "ivfpq_index": "IVF-PQ",
    "raw_materialized_top10": "Raw Top-10 cache",
    "materialized_index": "Materialized Top-L=10",
    "exact_index_residual_rerank": "Exact + residual rerank",
}

MAIN_Q2_PATHS = [
    "raw_sparse_row_scan",
    "raw_materialized_top10",
    "scan_factor_only",
    "exact_index",
    "materialized_index",
]

APPENDIX_Q2_PATHS = [
    "raw_sparse_row_scan",
    "raw_materialized_top10",
    "scan_factor_only",
    "exact_index",
    "ann_index",
    "pq_index",
    "ivfpq_index",
    "materialized_index",
    "exact_index_residual_rerank",
]

ATTACK_LABELS = {
    "block_sparse_spike": "Block sparse spike",
    "signed_spike": "Signed spike",
    "sparse_spike": "Sparse spike",
    "targeted_cross_community": "Targeted cross-community",
}

METHOD_LABELS = {
    "spectralstore_unified": "SpectralStore",
    "direct_svd": "Direct SVD",
    "sym_svd": "SymSVD",
}

APPENDIX_METHOD_LABELS = {
    "spectralstore_unified": "SpectralStore",
    "direct_svd": "Direct SVD",
    "sym_svd": "SymSVD",
    "tensor_unfolding_svd": "Tensor SVD",
    "cp_als": "CP-ALS",
    "tucker_hosvd": "Tucker-HOSVD",
}

ABLATION_LABELS = {
    "full_system": "Full system",
    "no_index": "No serving index",
    "no_materialized_top_l": "No materialized top-L",
    "no_residual_rerank": "No residual rerank",
    "no_residual_layer": "No residual layer",
    "symmetric_backbone": "Symmetric backbone",
}

SHORT_PATH_LABELS = {
    "raw_sparse_lookup": "Raw Lookup",
    "raw_sparse_row_scan": "Raw Scan",
    "raw_materialized_top10": "Raw Top-10",
    "raw_sparse_window_lookup": "Raw Window",
    "factor_only": "Factor",
    "factor_residual": "Factor + Residual",
    "scan_factor_only": "Factor Scan",
    "scan_residual": "Residual Scan",
    "exact_index": "Exact MIPS",
    "ann_index": "ANN",
    "pq_index": "PQ",
    "ivfpq_index": "IVF-PQ",
    "materialized_index": "Materialized",
    "exact_index_residual_rerank": "Exact + Residual",
    "temporal_bplus_index": "Temporal index",
}

DATASET_COLORS = {
    "Bitcoin-Alpha": "#1f77b4",
    "Bitcoin-OTC": "#ff7f0e",
    "Enron": "#2ca02c",
    "OGBL-Collab": "#9467bd",
}

ARTIFACT_BODY_FONT_PT = 10


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": ARTIFACT_BODY_FONT_PT,
            "axes.labelsize": ARTIFACT_BODY_FONT_PT,
            "axes.titlesize": ARTIFACT_BODY_FONT_PT,
            "xtick.labelsize": ARTIFACT_BODY_FONT_PT,
            "ytick.labelsize": ARTIFACT_BODY_FONT_PT,
            "legend.fontsize": ARTIFACT_BODY_FONT_PT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.7,
            "axes.unicode_minus": False,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def ensure_clean_dir(path: Path) -> None:
    path = path.resolve()
    experiments = (ROOT / "experiments").resolve()
    if experiments not in path.parents:
        raise ValueError(f"Refusing to clean path outside experiments/: {path}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def numeric(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def fmt(value: object, digits: int = 3) -> str:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(fval):
        return "-"
    if abs(fval) >= 1000:
        return f"{fval:,.0f}"
    if abs(fval) >= 100:
        return f"{fval:.1f}"
    if abs(fval) >= 10:
        return f"{fval:.2f}"
    return f"{fval:.{digits}f}"


def fmt_ms(value: object) -> str:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(fval):
        return "-"
    if fval < 0.01:
        return f"{fval:.4f}"
    return f"{fval:.3f}"


def fmt_x(value: object, digits: int = 2) -> str:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(fval):
        return "-"
    return f"{fval:.{digits}f}x"


def fmt_int(value: object) -> str:
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return "-"
    if not math.isfinite(fval):
        return "-"
    return f"{fval:,.0f}"


def escape_tex(text: object) -> str:
    repl = {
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
    }
    out = str(text)
    for src, dst in repl.items():
        out = out.replace(src, dst)
    return out


def write_text(path: Path, text: str) -> None:
    mkdir(path.parent)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_table(
    df: pd.DataFrame,
    table_dir: Path,
    stem: str,
    caption: str,
    label: str,
) -> None:
    mkdir(table_dir)
    csv_path = table_dir / f"{stem}.csv"
    tex_path = table_dir / f"{stem}.tex"
    md_path = table_dir / f"{stem}.md"
    df.to_csv(csv_path, index=False)
    write_markdown_table(df, md_path)
    env = "table*" if len(df.columns) > 6 else "table"
    align = "l" * len(df.columns)
    lines = [
        rf"\begin{{{env}}}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{escape_tex(caption)}}}",
        rf"\label{{{escape_tex(label)}}}",
        rf"\begin{{tabular}}{{@{{}}{align}@{{}}}}",
        r"\toprule",
        " & ".join(escape_tex(col) for col in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(escape_tex(row[col]) for col in df.columns) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""])
    write_text(tex_path, "\n".join(lines))


def write_markdown_table(df: pd.DataFrame, path: Path) -> None:
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        values = [str(row[col]) for col in df.columns]
        lines.append("| " + " | ".join(values) + " |")
    write_text(path, "\n".join(lines) + "\n")


def save_fig(
    fig: plt.Figure,
    path: Path,
    rect: tuple[float, float, float, float] | None = None,
) -> None:
    mkdir(path.parent)
    if rect is None:
        fig.tight_layout()
    else:
        fig.tight_layout(rect=rect)
    fig.savefig(path)
    plt.close(fig)


def add_ratio_colorbar(
    fig: plt.Figure,
    image,
    ax,
    label: str,
    ticks: list[float],
) -> None:
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_label(label)
    cbar.set_ticks([math.log10(tick) for tick in ticks])
    cbar.set_ticklabels([fmt_x(tick, 1) if tick != 1 else "1x" for tick in ticks])


def annotate_heatmap(
    ax,
    values: np.ndarray,
    labels: list[list[str]],
    log_values: np.ndarray,
    threshold: float = 0.58,
) -> None:
    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            value = values[row_idx, col_idx]
            if not math.isfinite(float(value)):
                continue
            log_value = float(log_values[row_idx, col_idx])
            ax.text(
                col_idx,
                row_idx,
                labels[row_idx][col_idx],
                ha="center",
                va="center",
                color="white" if log_value >= threshold else "#222222",
            )


def load_q2_summary_block(run_root: Path, relative_block: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for key, (label, short) in DATASETS.items():
        path = run_root / "cpu" / "exp3" / relative_block / key / "summary.csv"
        df = read_csv(path)
        df["dataset_key"] = key
        df["dataset"] = label
        df["dataset_short"] = short
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def maybe_load_q2_raw_cache(run_root: Path) -> pd.DataFrame:
    if not run_root.exists():
        return pd.DataFrame()
    present = [
        key
        for key in DATASETS
        if (run_root / "cpu" / "exp3" / "q2_raw_cache" / key / "summary.csv").exists()
    ]
    if not present:
        return pd.DataFrame()
    missing = [
        key
        for key in DATASETS
        if not (run_root / "cpu" / "exp3" / "q2_raw_cache" / key / "summary.csv").exists()
    ]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(f"incomplete Q2 raw-cache run under {run_root}: {joined}")
    return load_q2_summary_block(run_root, "q2_raw_cache")


def load_q2_real(
    topl10_run: Path,
    q2_raw_cache_run: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    q2_serving_present = all(
        (topl10_run / "cpu" / "exp3" / "q2_serving" / key / "summary.csv").exists()
        for key in DATASETS
    )
    if q2_serving_present:
        raw = load_q2_summary_block(topl10_run, "q2_serving")
    else:
        fallback_raw = load_q2_summary_block(topl10_run, "q2_fidelity_topl10")
        raw_cache = (
            maybe_load_q2_raw_cache(q2_raw_cache_run)
            if q2_raw_cache_run is not None
            else pd.DataFrame()
        )
        if raw_cache.empty:
            raw = fallback_raw
        else:
            fallback_keep = fallback_raw[
                ~(
                    fallback_raw["query"].astype(str).eq("Q2")
                    & fallback_raw["path"].astype(str).isin(MAIN_Q2_PATHS)
                )
            ]
            raw_cache_main = raw_cache[
                raw_cache["query"].astype(str).eq("Q2")
                & raw_cache["path"].astype(str).isin(MAIN_Q2_PATHS)
            ]
            raw = pd.concat([fallback_keep, raw_cache_main], ignore_index=True)
    q2 = raw[raw["query"].astype(str).eq("Q2")].copy()
    q2 = numeric(
        q2,
        [
            "mean_latency_ms",
            "latency_p95_ms",
            "index_build_seconds",
            "index_bytes",
            "q2_recall_at_k",
            "q2_factor_fidelity_at_k",
            "total_serving_bytes",
            "total_vs_raw_sparse_ratio",
            "serving_index_vs_raw_sparse_ratio",
        ],
    )
    raw_latency = (
        q2[q2["path"].eq("raw_sparse_row_scan")]
        .set_index("dataset_key")["mean_latency_ms"]
        .to_dict()
    )
    q2["speedup_vs_raw_sparse"] = q2.apply(
        lambda row: raw_latency.get(row["dataset_key"], np.nan) / row["mean_latency_ms"],
        axis=1,
    )
    q2["path_label"] = q2["path"].map(PATH_LABELS).fillna(q2["path"])
    q2["rank_order"] = q2["path"].apply(
        lambda value: APPENDIX_Q2_PATHS.index(value) if value in APPENDIX_Q2_PATHS else 99
    )
    q2 = q2.sort_values(["dataset_key", "rank_order"])
    return raw, q2


def q2_display(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Dataset": df["dataset"],
            "Path": df["path_label"],
            "Latency (ms)": df["mean_latency_ms"].map(fmt_ms),
            "P95 (ms)": df["latency_p95_ms"].map(fmt_ms),
            "Speedup vs raw": df["speedup_vs_raw_sparse"].map(fmt_x),
            "Raw agreement@10": df["q2_recall_at_k"].map(lambda x: fmt(x, 3)),
            "Factor agreement@10": df["q2_factor_fidelity_at_k"].map(lambda x: fmt(x, 3)),
            "Total/raw": df["total_vs_raw_sparse_ratio"].map(fmt_x),
            "Index/raw": df["serving_index_vs_raw_sparse_ratio"].map(fmt_x),
        }
    )


def q2_raw_cache_display(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dataset, group in df.groupby("dataset"):
        by_path = group.set_index("path")
        if not {"raw_materialized_top10", "materialized_index"}.issubset(by_path.index):
            continue
        raw_cache = by_path.loc["raw_materialized_top10"]
        materialized = by_path.loc["materialized_index"]
        rows.append(
            {
                "Dataset": dataset,
                "Raw cache ms": fmt_ms(raw_cache["mean_latency_ms"]),
                "Mat. ms": fmt_ms(materialized["mean_latency_ms"]),
                "Mat./raw latency": fmt(
                    float(materialized["mean_latency_ms"])
                    / max(float(raw_cache["mean_latency_ms"]), 1e-12),
                    3,
                ),
                "Raw cache total/raw": fmt_x(raw_cache["total_vs_raw_sparse_ratio"]),
                "Mat. total/raw": fmt_x(materialized["total_vs_raw_sparse_ratio"]),
                "Raw cache build s": fmt(raw_cache.get("index_build_seconds", np.nan), 3),
                "Raw cache factor agreement@10": fmt(
                    raw_cache.get("q2_factor_fidelity_at_k", np.nan),
                    3,
                ),
            }
        )
    return pd.DataFrame(rows)


def load_q2_uncertainty(run_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    analysis_dir = run_root / "analysis" / "q2_uncertainty"
    uncertainty = read_csv(analysis_dir / "q2_uncertainty_by_path.csv")
    paired = read_csv(analysis_dir / "q2_uncertainty_paired_tests.csv")
    seed_summary = read_csv(analysis_dir / "q2_uncertainty_summary_raw.csv")
    uncertainty = numeric(
        uncertainty,
        [
            "num_seeds",
            "mean_latency_ms",
            "mean_latency_ci95_low",
            "mean_latency_ci95_high",
            "factor_fidelity_at_10",
            "observed_recall_at_10",
            "total_vs_raw_sparse_ratio",
        ],
    )
    paired = numeric(
        paired,
        [
            "num_pairs",
            "mean_materialized_ms",
            "mean_comparator_ms",
            "mean_speedup_vs_comparator",
            "speedup_ci95_low",
            "speedup_ci95_high",
            "paired_p_value",
        ],
    )
    return uncertainty, paired, seed_summary


def q2_uncertainty_display(df: pd.DataFrame) -> pd.DataFrame:
    main = df[df["path"].isin(MAIN_Q2_PATHS)].copy()
    main["dataset_label"] = main["dataset"].map(lambda key: DATASETS.get(str(key), (str(key), str(key)))[0])
    main["path_label"] = main["path"].map(PATH_LABELS).fillna(main["path"])
    main["path_order"] = main["path"].apply(
        lambda value: MAIN_Q2_PATHS.index(value) if value in MAIN_Q2_PATHS else 99
    )
    main = main.sort_values(["dataset_label", "path_order"])
    return pd.DataFrame(
        {
            "Dataset": main["dataset_label"],
            "Path": main["path_label"],
            "Seeds": main["num_seeds"].map(fmt_int),
            "Mean latency ms (95% CI)": [
                f"{fmt_ms(row.mean_latency_ms)} [{fmt_ms(row.mean_latency_ci95_low)}, {fmt_ms(row.mean_latency_ci95_high)}]"
                for row in main.itertuples(index=False)
            ],
            "Factor agreement@10": main["factor_fidelity_at_10"].map(lambda x: fmt(x, 3)),
        }
    )


def label_path_list(value: object) -> str:
    return ", ".join(PATH_LABELS.get(part, part) for part in str(value).split(", "))


def q2_paired_display(df: pd.DataFrame) -> pd.DataFrame:
    paired = df.copy()
    paired["dataset_label"] = paired["dataset"].map(lambda key: DATASETS.get(str(key), (str(key), str(key)))[0])
    paired = paired.sort_values("dataset_label")
    return pd.DataFrame(
        {
            "Dataset": paired["dataset_label"],
            "Pairs": paired["num_pairs"].map(fmt_int),
            "Best non-materialized comparator": paired["comparator_paths"].map(label_path_list),
            "Mat. ms": paired["mean_materialized_ms"].map(fmt_ms),
            "Comp. ms": paired["mean_comparator_ms"].map(fmt_ms),
            "Speedup (95% CI)": [
                f"{fmt_x(row.mean_speedup_vs_comparator)} [{fmt_x(row.speedup_ci95_low)}, {fmt_x(row.speedup_ci95_high)}]"
                for row in paired.itertuples(index=False)
            ],
            "p-value": paired["paired_p_value"].map(lambda x: "<1e-8" if float(x) < 1e-8 else fmt(x, 4)),
        }
    )


def build_q2_uncertainty(
    out_dir: Path,
    trace_dir: Path,
    uncertainty: pd.DataFrame,
    paired: pd.DataFrame,
    seed_summary: pd.DataFrame,
) -> dict[str, float]:
    section = out_dir / "01_main_q2_serving"
    tables = section / "tables"
    uncertainty.drop(columns=["total_vs_raw_sparse_ratio"], errors="ignore").to_csv(
        trace_dir / "q2_uncertainty_by_path.csv",
        index=False,
    )
    paired.to_csv(trace_dir / "q2_uncertainty_paired_tests.csv", index=False)
    seed_summary.drop(columns=["source_file"], errors="ignore").to_csv(
        trace_dir / "q2_uncertainty_seed_summaries.csv",
        index=False,
    )

    write_table(
        q2_paired_display(paired),
        tables,
        "q2_paired_latency_tests",
        "Paired latency comparison against non-materialized serving.",
        "tab:q2-paired-latency-tests",
    )
    return {
        "q2_paired_min_speedup": float(paired["mean_speedup_vs_comparator"].min()),
        "q2_paired_max_speedup": float(paired["mean_speedup_vs_comparator"].max()),
        "q2_paired_max_p_value": float(paired["paired_p_value"].max()),
        "q2_paired_min_pairs": float(paired["num_pairs"].min()),
    }


def build_q2_raw_cache_note(section: Path, tables: Path, q2: pd.DataFrame) -> dict[str, float]:
    raw_cache_rows = q2[q2["path"].eq("raw_materialized_top10")].copy()
    materialized_rows = q2[q2["path"].eq("materialized_index")].copy()
    if raw_cache_rows.empty or materialized_rows.empty:
        return {
            "q2_raw_cache_present": 0.0,
            "q2_mat_vs_raw_cache_min_latency_ratio": float("nan"),
            "q2_mat_vs_raw_cache_max_latency_ratio": float("nan"),
        }

    display = q2_raw_cache_display(q2)
    write_table(
        display,
        tables,
        "q2_raw_cache_baseline",
        "Comparison with a raw Top-10 cache baseline.",
        "tab:q2-raw-cache-baseline",
    )
    ratios = []
    storage_ratios = []
    for dataset, group in q2.groupby("dataset"):
        by_path = group.set_index("path")
        if not {"raw_materialized_top10", "materialized_index"}.issubset(by_path.index):
            continue
        raw_cache = by_path.loc["raw_materialized_top10"]
        materialized = by_path.loc["materialized_index"]
        ratios.append(
            float(materialized["mean_latency_ms"])
            / max(float(raw_cache["mean_latency_ms"]), 1e-12)
        )
        storage_ratios.append(
            float(materialized["total_vs_raw_sparse_ratio"])
            / max(float(raw_cache["total_vs_raw_sparse_ratio"]), 1e-12)
        )
    min_ratio = float(np.nanmin(ratios)) if ratios else float("nan")
    max_ratio = float(np.nanmax(ratios)) if ratios else float("nan")
    min_storage = float(np.nanmin(storage_ratios)) if storage_ratios else float("nan")
    max_storage = float(np.nanmax(storage_ratios)) if storage_ratios else float("nan")
    return {
        "q2_raw_cache_present": 1.0,
        "q2_mat_vs_raw_cache_min_latency_ratio": min_ratio,
        "q2_mat_vs_raw_cache_max_latency_ratio": max_ratio,
        "q2_mat_vs_raw_cache_min_storage_ratio": min_storage,
        "q2_mat_vs_raw_cache_max_storage_ratio": max_storage,
    }


def build_main_q2(out_dir: Path, trace_dir: Path, q2: pd.DataFrame) -> dict[str, float]:
    section = out_dir / "01_main_q2_serving"
    tables = section / "tables"
    figures = section / "figures"

    trace_cols = [
        "dataset_key",
        "dataset",
        "dataset_short",
        "method",
        "path",
        "path_label",
        "mean_latency_ms",
        "latency_p95_ms",
        "speedup_vs_raw_sparse",
        "index_build_seconds",
        "index_bytes",
        "q2_recall_at_k",
        "q2_factor_fidelity_at_k",
        "total_serving_bytes",
        "total_vs_raw_sparse_ratio",
        "serving_index_vs_raw_sparse_ratio",
    ]
    q2[trace_cols].to_csv(trace_dir / "q2_real_serving_all_paths.csv", index=False)

    main = q2[q2["path"].isin(MAIN_Q2_PATHS)].copy()
    write_table(
        q2_display(main),
        tables,
        "q2_main_serving_paths",
        "Latency-storage trade-offs on real temporal graphs.",
        "tab:q2-main-serving-paths",
    )
    raw_cache_metrics = build_q2_raw_cache_note(section, tables, q2)

    plot_paths = [
        "raw_sparse_row_scan",
        "raw_materialized_top10",
        "scan_factor_only",
        "exact_index",
        "materialized_index",
    ]
    plot = main[main["path"].isin(plot_paths)].copy()
    dataset_keys = list(DATASETS.keys())
    dataset_labels = [DATASETS[key][0] for key in dataset_keys]
    path_labels = ["Raw\nscan", "Raw\ncache", "Factor\nscan", "Exact\nindex", "Mat.\nTop-L"]

    speed = np.full((len(dataset_keys), len(plot_paths)), np.nan)
    storage = np.full_like(speed, np.nan)
    for row_idx, dataset_key in enumerate(dataset_keys):
        rows = plot[plot["dataset_key"].eq(dataset_key)].set_index("path")
        for col_idx, path_name in enumerate(plot_paths):
            if path_name not in rows.index:
                continue
            speed[row_idx, col_idx] = float(rows.loc[path_name, "speedup_vs_raw_sparse"])
            storage[row_idx, col_idx] = float(rows.loc[path_name, "total_vs_raw_sparse_ratio"])

    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.55), sharey=True)
    panels = [
        (
            axes[0],
            speed,
            "YlGnBu",
            "Latency speedup vs raw sparse scan",
            "Speedup",
            [1, 2, 4, 8, 16, 32, 64],
        ),
        (
            axes[1],
            storage,
            "OrRd",
            "Total serving storage vs raw sparse",
            "Storage ratio",
            [0.3, 0.5, 1, 2, 5, 10, 20],
        ),
    ]
    for ax, values, cmap, title, cbar_label, ticks in panels:
        log_min = math.log10(min(ticks))
        log_max = math.log10(max(ticks))
        log_values = np.log10(np.clip(values, min(ticks), max(ticks)))
        image = ax.imshow(
            log_values,
            cmap=cmap,
            vmin=log_min,
            vmax=log_max,
            aspect="auto",
        )
        ax.set_title(title, pad=10, fontsize=ARTIFACT_BODY_FONT_PT)
        ax.set_xticks(np.arange(len(plot_paths)))
        ax.set_xticklabels(path_labels)
        ax.set_yticks(np.arange(len(dataset_labels)))
        ax.set_yticklabels(dataset_labels)
        ax.axvline(1.5, color="white", linewidth=2.4)
        ax.axvline(1.5, color="#555555", linewidth=0.8)
        ax.set_xticks(np.arange(-0.5, len(plot_paths), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(dataset_labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.9)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="x", pad=5)
        for row_idx in range(values.shape[0]):
            for col_idx in range(values.shape[1]):
                value = values[row_idx, col_idx]
                if not math.isfinite(float(value)):
                    continue
                log_value = math.log10(max(float(value), min(ticks)))
                text_color = "white" if log_value > (log_min + log_max) / 2 else "#222222"
                ax.text(
                    col_idx,
                    row_idx,
                    fmt_x(value, 1) if float(value) != 1.0 else "1x",
                    ha="center",
                    va="center",
                    fontsize=ARTIFACT_BODY_FONT_PT - 1,
                    color=text_color,
                )
        cbar = fig.colorbar(image, ax=ax, fraction=0.036, pad=0.018)
        cbar.set_label(cbar_label, fontsize=ARTIFACT_BODY_FONT_PT - 1)
        cbar.set_ticks([math.log10(tick) for tick in ticks])
        cbar.set_ticklabels([fmt_x(tick, 1) if tick != 1 else "1x" for tick in ticks])
        cbar.ax.tick_params(labelsize=ARTIFACT_BODY_FONT_PT - 1)
    axes[0].set_ylabel("Dataset")
    axes[1].tick_params(labelleft=False)
    mkdir(figures)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.86, bottom=0.18, wspace=0.25)
    fig.savefig(figures / "q2_latency_storage_tradeoff.pdf")
    plt.close(fig)

    materialized = plot[plot["path"].eq("materialized_index")]
    exact = plot[plot["path"].eq("exact_index")]
    metrics = {
        "q2_materialized_min_speedup": float(materialized["speedup_vs_raw_sparse"].min()),
        "q2_materialized_max_speedup": float(materialized["speedup_vs_raw_sparse"].max()),
        "q2_materialized_min_total_raw": float(materialized["total_vs_raw_sparse_ratio"].min()),
        "q2_materialized_max_total_raw": float(materialized["total_vs_raw_sparse_ratio"].max()),
        "q2_exact_min_total_raw": float(exact["total_vs_raw_sparse_ratio"].min()),
        "q2_exact_max_total_raw": float(exact["total_vs_raw_sparse_ratio"].max()),
    }
    metrics.update(raw_cache_metrics)
    return metrics


def build_topl(out_dir: Path, trace_dir: Path, main_run: Path) -> dict[str, float]:
    source = main_run / "cpu" / "exp3" / "q2_topl_sweep" / "topl_sweep_materialized.csv"
    df = read_csv(source).drop(columns=["run_dir"], errors="ignore")
    df = numeric(
        df,
        [
            "top_l",
            "num_nodes",
            "recall_mean",
            "factor_fidelity_mean",
            "speedup_median",
            "latency_ms_median",
            "index_storage_ratio",
        ],
    ).sort_values(["top_l", "num_nodes"])
    df.to_csv(trace_dir / "q2_topl_sweep_materialized.csv", index=False)

    section = out_dir / "02_topl_choice"
    tables = section / "tables"
    figures = section / "figures"
    display = pd.DataFrame(
        {
            "Top-L": df["top_l"].map(fmt_int),
            "Nodes": df["num_nodes"].map(fmt_int),
            "Factor agreement": df["factor_fidelity_mean"].map(lambda x: fmt(x, 3)),
            "Raw agreement": df["recall_mean"].map(lambda x: fmt(x, 4)),
            "Speedup vs factor scan": df["speedup_median"].map(fmt_x),
            "Latency (ms)": df["latency_ms_median"].map(fmt_ms),
            "Index/raw": df["index_storage_ratio"].map(fmt_x),
        }
    )
    write_table(
        display,
        tables,
        "topl_knee_sweep",
        "Effect of the materialized Top-L budget.",
        "tab:topl-knee-sweep",
    )

    agg = (
        df.groupby("top_l", as_index=False)
        .agg(
            fidelity_mean=("factor_fidelity_mean", "mean"),
            fidelity_min=("factor_fidelity_mean", "min"),
            fidelity_max=("factor_fidelity_mean", "max"),
            index_mean=("index_storage_ratio", "mean"),
            index_min=("index_storage_ratio", "min"),
            index_max=("index_storage_ratio", "max"),
        )
        .sort_values("top_l")
    )
    top_values = list(agg["top_l"].astype(int))
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(6.6, 4.05),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.35], "hspace": 0.18},
    )
    agreement_ax, footprint_ax = axes
    valid = agg["fidelity_min"].ge(1.0 - 1e-9)
    agreement_colors = ["#1f77b4" if bool(flag) else "#d62728" for flag in valid]
    agreement_ax.plot(
        agg["top_l"],
        agg["fidelity_mean"],
        color="#555555",
        marker="o",
        linewidth=1.6,
        zorder=1,
    )
    agreement_ax.scatter(
        agg["top_l"],
        agg["fidelity_mean"],
        s=72,
        color=agreement_colors,
        edgecolor="black",
        linewidth=0.35,
        zorder=2,
    )
    agreement_ax.axhline(1.0, color="#777777", linestyle=":", linewidth=1.0)
    agreement_ax.axvline(10, color="#555555", linestyle="--", linewidth=1.0)
    agreement_ax.annotate(
        "below target",
        xy=(5, 0.5),
        xytext=(6.8, 0.49),
        textcoords="data",
        ha="left",
        va="center",
        color="#d62728",
        fontsize=ARTIFACT_BODY_FONT_PT - 1,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.2},
    )
    agreement_ax.text(
        11.5,
        0.82,
        "Top-L=10: first full agreement",
        ha="left",
        va="center",
        color="#1f77b4",
        fontsize=ARTIFACT_BODY_FONT_PT - 1,
    )
    agreement_ax.text(
        67,
        1.02,
        "target",
        ha="left",
        va="bottom",
        color="#555555",
        fontsize=ARTIFACT_BODY_FONT_PT - 1,
    )
    agreement_ax.set_ylabel("Factor agreement@10")
    agreement_ax.set_ylim(0.42, 1.08)
    agreement_ax.set_yticks([0.5, 0.75, 1.0])
    agreement_ax.grid(True, alpha=0.25, linewidth=0.5)

    node_colors = {
        1000: "#1f77b4",
        2000: "#ff7f0e",
        5000: "#2ca02c",
    }
    for nodes, rows in df.sort_values(["num_nodes", "top_l"]).groupby("num_nodes"):
        footprint_ax.plot(
            rows["top_l"],
            rows["index_storage_ratio"],
            marker="o",
            color=node_colors.get(int(nodes), "#555555"),
            label=fmt_int(nodes),
        )
    footprint_ax.axvline(10, color="#555555", linestyle="--", linewidth=1.0)
    footprint_ax.set_yscale("log")
    footprint_ax.set_xlabel("Materialized Top-L")
    footprint_ax.set_ylabel("Index/raw storage")
    footprint_ax.grid(True, alpha=0.25, linewidth=0.5)
    footprint_ax.set_xticks(top_values)
    footprint_ax.xaxis.set_major_locator(FixedLocator(top_values))
    footprint_ax.xaxis.set_major_formatter(FixedFormatter([str(value) for value in top_values]))
    footprint_ax.xaxis.set_minor_locator(NullLocator())
    footprint_ax.xaxis.set_minor_formatter(NullFormatter())
    legend = footprint_ax.legend(
        title="Nodes",
        frameon=True,
        loc="lower right",
        borderaxespad=0.45,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("none")
    legend.get_frame().set_alpha(0.92)
    mkdir(figures)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.96, bottom=0.13)
    fig.savefig(figures / "topl_knee.pdf")
    plt.close(fig)

    topl10 = df[df["top_l"].eq(10)]
    topl5 = df[df["top_l"].eq(5)]
    return {
        "topl10_min_factor_fidelity": float(topl10["factor_fidelity_mean"].min()),
        "topl10_max_index_raw": float(topl10["index_storage_ratio"].max()),
        "topl5_factor_fidelity": float(topl5["factor_fidelity_mean"].mean()),
    }


def build_controlled_indexing(out_dir: Path, trace_dir: Path, main_run: Path) -> dict[str, float]:
    source = (
        main_run
        / "cpu"
        / "exp3"
        / "q3_controlled_community"
        / "q3_q4_index_scaling_aggregate.csv"
    )
    df = read_csv(source)
    df = numeric(
        df,
        [
            "num_nodes",
            "mean_latency_ms_mean",
            "latency_p95_ms_mean",
            "index_build_seconds_mean",
            "index_bytes_mean",
            "speedup_vs_scan_mean",
            "q3_nmi_mean",
            "q4_rmse_vs_scan_mean",
        ],
    )
    df.to_csv(trace_dir / "q3_q4_controlled_indexing.csv", index=False)

    section = out_dir / "03_controlled_indexing"
    tables = section / "tables"
    figures = section / "figures"
    q3_rows: list[dict[str, str]] = []
    q4_rows: list[dict[str, str]] = []
    q3_plot_rows = []
    for n in sorted(df["num_nodes"].dropna().unique()):
        rows = df[df["num_nodes"].eq(n)]
        q3_cached = rows[(rows["query"].eq("Q3")) & (rows["path"].eq("community_cached"))].iloc[0]
        q3_indexed = rows[
            (rows["query"].eq("Q3")) & (rows["path"].eq("community_inverted_index"))
        ].iloc[0]
        q3_rows.append(
            {
                "Nodes": fmt_int(n),
                "Cached latency (ms)": fmt_ms(q3_cached["mean_latency_ms_mean"]),
                "Indexed latency (ms)": fmt_ms(q3_indexed["mean_latency_ms_mean"]),
                "Speedup": fmt_x(q3_indexed["speedup_vs_scan_mean"]),
                "NMI": fmt(q3_indexed["q3_nmi_mean"], 3),
                "Index build (s)": fmt(q3_indexed["index_build_seconds_mean"], 3),
                "Index MB": fmt(float(q3_indexed["index_bytes_mean"]) / 1_000_000, 3),
            }
        )
        q3_plot_rows.append(
            {
                "nodes": n,
                "cached_ms": q3_cached["mean_latency_ms_mean"],
                "indexed_ms": q3_indexed["mean_latency_ms_mean"],
                "speedup": q3_indexed["speedup_vs_scan_mean"],
            }
        )
        q4_scan = rows[(rows["query"].eq("Q4")) & (rows["path"].eq("trend_scan_factor"))].iloc[0]
        q4_indexed = rows[(rows["query"].eq("Q4")) & (rows["path"].eq("temporal_bplus_index"))].iloc[0]
        q4_rows.append(
            {
                "Nodes": fmt_int(n),
                "Scan latency (ms)": fmt_ms(q4_scan["mean_latency_ms_mean"]),
                "Indexed latency (ms)": fmt_ms(q4_indexed["mean_latency_ms_mean"]),
                "Speedup": fmt_x(q4_indexed["speedup_vs_scan_mean"]),
                "RMSE vs scan": fmt(q4_indexed["q4_rmse_vs_scan_mean"], 4),
                "Index build (s)": fmt(q4_indexed["index_build_seconds_mean"], 5),
                "Index MB": fmt(float(q4_indexed["index_bytes_mean"]) / 1_000_000, 3),
            }
        )
    write_table(
        pd.DataFrame(q3_rows),
        tables,
        "q3_controlled_community",
        "Controlled community lookup performance.",
        "tab:q3-controlled-community",
    )
    q3_plot = pd.DataFrame(q3_plot_rows).sort_values("nodes")
    y = np.arange(len(q3_plot))
    height = 0.34
    fig, ax = plt.subplots(figsize=(5.8, 2.65))
    ax.barh(
        y - height / 2,
        q3_plot["cached_ms"],
        height=height,
        color="#9e9e9e",
        label="Cached scan",
    )
    ax.barh(
        y + height / 2,
        q3_plot["indexed_ms"],
        height=height,
        color="#1f77b4",
        label="Inverted index",
    )
    ax.set_yticks(y)
    ax.set_yticklabels([fmt_int(v) for v in q3_plot["nodes"]])
    ax.set_xlabel("Mean latency (ms)")
    ax.set_ylabel("Nodes")
    ratio_x = max(1.78, float(q3_plot[["cached_ms", "indexed_ms"]].to_numpy().max()) * 1.18)
    ax.set_xlim(0, ratio_x + 0.28)
    ax.axvline(ratio_x - 0.14, color="#999999", linewidth=0.7)
    ax.text(
        ratio_x,
        len(q3_plot) - 0.42,
        "Speedup",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=ARTIFACT_BODY_FONT_PT - 1,
    )
    for idx, speedup in enumerate(q3_plot["speedup"]):
        ax.text(
            ratio_x,
            idx,
            fmt_x(speedup, 2),
            ha="center",
            va="center",
            fontsize=ARTIFACT_BODY_FONT_PT,
        )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.42, 1.01),
        ncol=2,
        frameon=False,
        borderaxespad=0.0,
    )
    ax.grid(axis="y", alpha=0.0)
    save_fig(fig, figures / "q3_controlled_latency_dumbbell.pdf")

    return {
        "q3_min_speedup": float(q3_plot["speedup"].min()),
        "q3_max_speedup": float(q3_plot["speedup"].max()),
    }


def build_residual_diagnostic(out_dir: Path, trace_dir: Path, main_run: Path) -> dict[str, float]:
    source = main_run / "cpu" / "exp4_v2" / "q5_threshold_sweep" / "summary.csv"
    df = read_csv(source)
    df = numeric(
        df,
        [
            "attack_fraction",
            "q5_threshold",
            "q5_precision_mean",
            "q5_recall_mean",
            "q5_f1_mean",
            "q1_clean_rmse_improvement_mean",
            "q1_observed_rmse_improvement_mean",
            "total_vs_raw_sparse_ratio_mean",
        ],
    )
    df["attack_label"] = df["attack_kind"].map(ATTACK_LABELS).fillna(df["attack_kind"])
    df.to_csv(trace_dir / "q5_threshold_sweep.csv", index=False)

    section = out_dir / "04_residual_diagnostic"
    tables = section / "tables"
    figures = section / "figures"
    idx = (
        df.sort_values(["attack_kind", "attack_fraction", "q5_f1_mean", "q5_precision_mean"])
        .groupby(["attack_kind", "attack_fraction"], as_index=False)
        .tail(1)
        .sort_values(["attack_kind", "attack_fraction"])
    )
    family = (
        idx.groupby(["attack_kind", "attack_label"], as_index=False)
        .agg(
            best_f1_mean=("q5_f1_mean", "mean"),
            best_f1_min=("q5_f1_mean", "min"),
            best_f1_max=("q5_f1_mean", "max"),
            precision_mean=("q5_precision_mean", "mean"),
            recall_mean=("q5_recall_mean", "mean"),
            clean_delta_mean=("q1_clean_rmse_improvement_mean", "mean"),
        )
        .sort_values("best_f1_mean", ascending=False)
    )
    family_display = pd.DataFrame(
        {
            "Attack": family["attack_label"],
            "Mean best F1": family["best_f1_mean"].map(lambda x: fmt(x, 3)),
            "F1 range": family.apply(
                lambda r: f"{fmt(r['best_f1_min'], 3)}-{fmt(r['best_f1_max'], 3)}",
                axis=1,
            ),
            "Mean precision": family["precision_mean"].map(lambda x: fmt(x, 3)),
            "Mean recall": family["recall_mean"].map(lambda x: fmt(x, 3)),
            "Mean clean RMSE delta": family["clean_delta_mean"].map(lambda x: fmt(x, 2)),
        }
    )
    write_table(
        family_display,
        tables,
        "q5_attack_family_summary",
        "Residual diagnostic results by perturbation family.",
        "tab:q5-attack-family-summary",
    )

    family_order = {
        "sparse_spike": 0,
        "signed_spike": 1,
        "block_sparse_spike": 2,
        "targeted_cross_community": 3,
    }
    family["plot_order"] = family["attack_kind"].map(family_order).fillna(99)
    family = family.sort_values("plot_order").reset_index(drop=True)
    plot_labels = {
        "sparse_spike": "Sparse",
        "signed_spike": "Signed",
        "block_sparse_spike": "Block sparse",
        "targeted_cross_community": "Cross-community",
    }
    family["plot_label"] = family["attack_kind"].map(plot_labels).fillna(family["attack_label"])
    colors = [
        "#d62728" if kind == "targeted_cross_community" else "#1f77b4"
        for kind in family["attack_kind"]
    ]
    xerr = np.vstack(
        [
            family["best_f1_mean"] - family["best_f1_min"],
            family["best_f1_max"] - family["best_f1_mean"],
        ]
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.55, 2.85),
        sharey=True,
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.12},
    )
    ypos = np.arange(len(family))
    boundary_rows = np.where(family["attack_kind"].eq("targeted_cross_community"))[0]
    for ax in axes:
        for row_idx in boundary_rows:
            ax.axhspan(row_idx - 0.48, row_idx + 0.48, color="#f8e9e9", zorder=0)
    axes[0].errorbar(
        family["best_f1_mean"],
        ypos,
        xerr=xerr,
        fmt="none",
        ecolor="#333333",
        elinewidth=1.1,
        capsize=3,
        zorder=1,
    )
    axes[0].scatter(
        family["best_f1_mean"],
        ypos,
        s=58,
        color=colors,
        edgecolor="black",
        linewidth=0.35,
        zorder=2,
    )
    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(family["plot_label"])
    axes[0].set_xlabel("Best F1 over thresholds")
    axes[0].set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axes[0].invert_yaxis()
    axes[0].grid(axis="y", alpha=0.08)

    height = 0.30
    axes[1].barh(
        ypos - height / 2,
        family["precision_mean"],
        height=height,
        color="#6baed6",
        label="Precision",
    )
    axes[1].barh(
        ypos + height / 2,
        family["recall_mean"],
        height=height,
        color="#fd8d3c",
        label="Recall",
    )
    axes[1].set_xlim(0.0, 1.05)
    axes[1].set_xlabel("Precision / recall")
    axes[1].set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    axes[1].legend(loc="lower right", frameon=False, handlelength=1.4)
    axes[1].grid(axis="y", alpha=0.0)
    mkdir(figures)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.22)
    fig.savefig(figures / "q5_diagnostic_boundary.pdf")
    plt.close(fig)

    simple = family[~family["attack_kind"].eq("targeted_cross_community")]
    targeted_mean = float(
        family[family["attack_kind"].eq("targeted_cross_community")]["best_f1_mean"].iloc[0]
    )
    return {
        "q5_simple_mean_best_f1": float(simple["best_f1_mean"].mean()),
        "q5_targeted_best_f1": targeted_mean,
        "q5_min_clean_rmse_delta": float(idx["q1_clean_rmse_improvement_mean"].min()),
    }


def build_amortization(out_dir: Path, trace_dir: Path, main_run: Path) -> dict[str, float]:
    break_even = read_csv(main_run / "cpu" / "exp6" / "break_even" / "exp6_break_even_summary.csv")
    scalability = read_csv(main_run / "cpu" / "exp6" / "scalability" / "scalability_summary.csv")
    break_even = numeric(
        break_even,
        [
            "num_nodes",
            "num_steps",
            "compression_build_seconds",
            "compression_peak_mb",
            "compressed_vs_raw_sparse_ratio",
            "q2_break_even_queries",
            "q3_break_even_queries",
            "q4_break_even_queries",
            "q2_scan_ms",
            "q2_materialized_ms",
            "q3_cached_ms",
            "q3_indexed_ms",
            "q4_scan_ms",
            "q4_indexed_ms",
        ],
    )
    scalability = numeric(
        scalability,
        [
            "num_nodes",
            "num_steps",
            "compression_build_seconds_mean",
            "compression_peak_mb_mean",
            "compressed_vs_raw_sparse_ratio_mean",
            "q2_materialized_speedup_vs_scan_mean",
            "q3_indexed_speedup_vs_cached_mean",
            "q4_indexed_speedup_vs_scan_mean",
        ],
    )
    break_even.to_csv(trace_dir / "exp6_break_even_summary.csv", index=False)
    scalability.to_csv(trace_dir / "exp6_scalability_summary.csv", index=False)

    section = out_dir / "05_build_amortization"
    tables = section / "tables"
    figures = section / "figures"
    ss = break_even[break_even["method"].eq("spectralstore_unified")].copy()
    ss_n = ss[ss["scale_axis"].eq("n")].sort_values("num_nodes")
    ss_t = ss[ss["scale_axis"].eq("T")].sort_values("num_steps")

    def display(df: pd.DataFrame, scale_col: str, scale_label: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                scale_label: df[scale_col].map(fmt_int),
                "Build (s)": df["compression_build_seconds"].map(lambda x: fmt(x, 2)),
                "Peak MB": df["compression_peak_mb"].map(lambda x: fmt(x, 1)),
                "Core/raw": df["compressed_vs_raw_sparse_ratio"].map(fmt_x),
                "Q2 break-even": df["q2_break_even_queries"].map(fmt_int),
                "Q3 break-even": df["q3_break_even_queries"].map(fmt_int),
                "Q4 break-even": df["q4_break_even_queries"].map(fmt_int),
                "Q2 latency gain": (df["q2_scan_ms"] / df["q2_materialized_ms"]).map(fmt_x),
                "Q3 latency gain": (df["q3_cached_ms"] / df["q3_indexed_ms"]).map(fmt_x),
                "Q4 latency gain": (df["q4_scan_ms"] / df["q4_indexed_ms"]).map(fmt_x),
            }
        )

    write_table(
        display(ss_n, "num_nodes", "Nodes"),
        tables,
        "spectralstore_n_scale_amortization",
        "Scalability and amortization of offline construction.",
        "tab:spectralstore-n-scale-amortization",
    )

    n_rows = break_even[break_even["scale_axis"].eq("n")].copy()
    base = (
        n_rows[n_rows["method"].isin(["direct_svd", "sym_svd"])]
        .groupby("num_nodes")["compression_build_seconds"]
        .min()
        .rename("best_svd_build")
    )
    ss_build = (
        n_rows[n_rows["method"].eq("spectralstore_unified")]
        .set_index("num_nodes")
        .join(base)
        .reset_index()
        .sort_values("num_nodes")
    )
    ss_build["build_overhead"] = ss_build["compression_build_seconds"] / ss_build["best_svd_build"]

    fig = plt.figure(figsize=(7.05, 3.05))
    grid = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.45, 0.055], wspace=0.32)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    cax = fig.add_subplot(grid[0, 2])
    x_labels = [fmt_int(value) for value in ss_build["num_nodes"]]
    axes[0].bar(
        x_labels,
        ss_build["compression_build_seconds"],
        color="#1f77b4",
        alpha=0.9,
    )
    axes[0].set_xlabel("Nodes")
    axes[0].set_ylabel("Offline build time (s)")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1, float(ss_build["compression_build_seconds"].max()) * 1.8)
    axes[0].grid(axis="x", alpha=0.0)
    for idx, value in enumerate(ss_build["compression_build_seconds"]):
        axes[0].text(
            idx,
            float(value) * 1.16,
            fmt(value, 1),
            ha="center",
            va="bottom",
            fontsize=ARTIFACT_BODY_FONT_PT,
        )

    be_specs = [
        ("q2_break_even_queries", "Q2 mat."),
        ("q3_break_even_queries", "Q3 comm."),
        ("q4_break_even_queries", "Q4 temp."),
    ]
    node_values = list(ss_n["num_nodes"].astype(int))
    be_matrix = np.array(
        [
            [float(ss_n[ss_n["num_nodes"].eq(nodes)][col].iloc[0]) for nodes in node_values]
            for col, _label in be_specs
        ],
        dtype=float,
    )
    be_log = np.log10(np.clip(be_matrix, 10.0, np.nanmax(be_matrix)))
    image = axes[1].imshow(be_log, cmap="YlOrBr", aspect="auto", vmin=1.0, vmax=float(np.nanmax(be_log)))
    axes[1].set_xticks(np.arange(len(node_values)))
    axes[1].set_xticklabels([fmt_int(value) for value in node_values])
    axes[1].set_yticks(np.arange(len(be_specs)))
    axes[1].set_yticklabels([label for _col, label in be_specs])
    axes[1].set_xlabel("Nodes")
    axes[1].tick_params(axis="y", pad=3)
    for row_idx in range(be_matrix.shape[0]):
        for col_idx in range(be_matrix.shape[1]):
            value = be_matrix[row_idx, col_idx]
            axes[1].text(
                col_idx,
                row_idx,
                fmt_int(value),
                ha="center",
                va="center",
                fontsize=ARTIFACT_BODY_FONT_PT,
                color="white" if be_log[row_idx, col_idx] > 4.2 else "#222222",
            )
    axes[1].set_xticks(np.arange(-0.5, len(node_values), 1), minor=True)
    axes[1].set_yticks(np.arange(-0.5, len(be_specs), 1), minor=True)
    axes[1].grid(which="minor", color="white", linewidth=1.0)
    axes[1].tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(image, cax=cax)
    query_ticks = [10, 100, 1000, 10000, 100000]
    cbar.set_label("Break-even queries")
    cbar.set_ticks([math.log10(value) for value in query_ticks])
    cbar.set_ticklabels([fmt_int(value) for value in query_ticks])
    mkdir(figures)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.96, bottom=0.18)
    fig.savefig(figures / "exp6_offline_amortization.pdf")
    plt.close(fig)

    metric_nodes = 5000 if ss_n["num_nodes"].eq(5000).any() else int(ss_n["num_nodes"].max())
    metric_row = ss_n[ss_n["num_nodes"].eq(metric_nodes)].iloc[0]
    return {
        "exp6_metric_num_nodes": float(metric_nodes),
        "exp6_ss_n5000_build_seconds": float(metric_row["compression_build_seconds"]),
        "exp6_ss_n5000_q2_break_even": float(metric_row["q2_break_even_queries"]),
        "exp6_ss_n5000_q3_break_even": float(metric_row["q3_break_even_queries"]),
    }


def first_matching(rows: pd.DataFrame, paths: list[str]) -> pd.Series | None:
    for path in paths:
        match = rows[rows["path"].eq(path)]
        if not match.empty:
            return match.iloc[0]
    if rows.empty:
        return None
    return rows.iloc[0]


def build_ablation_diagnostic_figure(plot_df: pd.DataFrame, figures: Path) -> None:
    if plot_df.empty:
        return
    full_rows = plot_df[plot_df["Variant"].eq("Full system")]
    if full_rows.empty:
        return
    full = full_rows.iloc[0]
    metrics = [
        ("Q2 latency\n(lower)", "q2_latency_ms"),
        ("Q1 RMSE\n(lower)", "q1_rmse"),
        ("Q2 recall\n(higher)", "q2_recall_at_k"),
        ("Storage\n(lower)", "storage_ratio"),
    ]
    variants = list(plot_df["Variant"])
    ratio_matrix: list[list[float]] = []
    labels_matrix: list[list[str]] = []
    for _idx, row in plot_df.iterrows():
        ratios: list[float] = []
        labels: list[str] = []
        for _label, column in metrics:
            base = float(full[column])
            ratio = float(row[column]) / base if base > 0 else float("nan")
            ratios.append(ratio)
            labels.append(fmt_x(ratio, 2))
        ratio_matrix.append(ratios)
        labels_matrix.append(labels)
    ratios_np = np.array(ratio_matrix, dtype=float)
    log_ratios = np.log10(np.clip(ratios_np, 1e-3, 1e3))
    vmin = math.log10(0.1)
    vmax = math.log10(40.0)
    log_ratios = np.clip(log_ratios, vmin, vmax)

    fig, ax = plt.subplots(figsize=(6.6, 3.75))
    im = ax.imshow(log_ratios, cmap="coolwarm", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels([label for label, _column in metrics], fontsize=ARTIFACT_BODY_FONT_PT - 1)
    ax.set_yticks(np.arange(len(variants)))
    ax.set_yticklabels(variants, fontsize=ARTIFACT_BODY_FONT_PT - 1)
    ax.tick_params(axis="x", pad=5)
    for row_idx in range(len(variants)):
        for col_idx in range(len(metrics)):
            value = log_ratios[row_idx, col_idx]
            ax.text(
                col_idx,
                row_idx,
                labels_matrix[row_idx][col_idx],
                ha="center",
                va="center",
                fontsize=ARTIFACT_BODY_FONT_PT - 1,
                color="white" if abs(value) > 0.55 else "#222222",
            )
    ax.set_xticks(np.arange(-0.5, len(metrics), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(variants), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.018)
    ratio_ticks = [0.1, 0.3, 1.0, 3.0, 10.0, 40.0]
    cbar.set_label("Ratio to full system", fontsize=ARTIFACT_BODY_FONT_PT - 1)
    cbar.set_ticks([math.log10(value) for value in ratio_ticks])
    cbar.set_ticklabels(["0.1x", "0.3x", "1x", "3x", "10x", "40x"])
    cbar.ax.tick_params(labelsize=ARTIFACT_BODY_FONT_PT - 1)
    save_fig(fig, figures / "appendix_exp7_ablation_diagnostic.pdf")


def build_appendix_exp7(tables: Path, trace_dir: Path, final_results_root: Path) -> None:
    figures = mkdir(tables.parent / "figures")
    source = final_results_root / "cpu" / "exp7" / "ablation_main" / "ablation_summary.csv"
    df = read_csv(source)
    df.to_csv(trace_dir / "appendix_exp7_ablation_raw.csv", index=False)
    df = numeric(
        df,
        [
            "mean_latency_ms_mean",
            "q1_rmse_mean",
            "q2_recall_at_k_mean",
            "q4_rmse_mean",
            "total_vs_raw_sparse_ratio_mean",
        ],
    )
    rows: list[dict[str, str]] = []
    plot_rows: list[dict[str, object]] = []
    for variant, label in ABLATION_LABELS.items():
        group = df[df["variant"].eq(variant)]
        if group.empty:
            continue
        q1 = first_matching(
            group[group["query"].eq("Q1")],
            ["factor_residual", "factor_only"],
        )
        q2 = first_matching(
            group[group["query"].eq("Q2")],
            ["materialized_index", "exact_index", "scan_factor_only"],
        )
        q4 = first_matching(
            group[group["query"].eq("Q4")],
            ["temporal_bplus_index", "factor_residual", "factor_only"],
        )
        if q1 is not None and q2 is not None and q4 is not None:
            plot_rows.append(
                {
                    "Variant": label,
                    "q1_rmse": float(q1["q1_rmse_mean"]),
                    "q2_latency_ms": float(q2["mean_latency_ms_mean"]),
                    "q2_recall_at_k": float(q2["q2_recall_at_k_mean"]),
                    "q4_rmse": float(q4["q4_rmse_mean"]),
                    "storage_ratio": float(q2["total_vs_raw_sparse_ratio_mean"]),
                }
            )
        rows.append(
            {
                "Variant": label,
                "Q1 RMSE": fmt(q1["q1_rmse_mean"], 4) if q1 is not None else "-",
                "Q2 path": SHORT_PATH_LABELS.get(str(q2["path"]), str(q2["path"]))
                if q2 is not None
                else "-",
                "Q2 latency ms": fmt_ms(q2["mean_latency_ms_mean"]) if q2 is not None else "-",
                "Q2 Recall@k": fmt(q2["q2_recall_at_k_mean"], 4) if q2 is not None else "-",
                "Q4 RMSE": fmt(q4["q4_rmse_mean"], 4) if q4 is not None else "-",
                "Storage ratio": fmt(q2["total_vs_raw_sparse_ratio_mean"], 4)
                if q2 is not None
                else "-",
            }
        )
    write_table(
        pd.DataFrame(rows),
        tables,
        "appendix_exp7_ablation",
        "Component sensitivity analysis.",
        "tab:appendix-exp7-ablation",
    )
    build_ablation_diagnostic_figure(pd.DataFrame(plot_rows), figures)


def build_appendix(out_dir: Path, trace_dir: Path, final_results_root: Path) -> None:
    section = out_dir / "06_appendix_sanity"
    tables = section / "tables"
    mkdir(section / "figures")
    build_appendix_exp7(tables, trace_dir, final_results_root)


def write_latex(out_dir: Path, metrics: dict[str, float]) -> None:
    raw_cache_line = (
        r"\input{01_main_q2_serving/tables/q2_raw_cache_baseline.tex}" + "\n"
        if float(metrics.get("q2_raw_cache_present", 0.0)) > 0.0
        else ""
    )
    text = (
        r"""% Tables and figures generated by the artifact package builder.
\input{01_main_q2_serving/tables/q2_main_serving_paths.tex}
"""
        + raw_cache_line
        + r"""\input{01_main_q2_serving/tables/q2_paired_latency_tests.tex}
\includegraphics[width=\linewidth]{01_main_q2_serving/figures/q2_latency_storage_tradeoff.pdf}

% Q2 uncertainty detail.
\includegraphics[width=\linewidth]{01_main_q2_serving/figures/q2_paired_speedup_ci.pdf}
\input{01_main_q2_serving/tables/q2_latency_uncertainty_by_path.tex}

\input{02_topl_choice/tables/topl_knee_sweep.tex}
\includegraphics[width=\linewidth]{02_topl_choice/figures/topl_knee.pdf}

\input{03_controlled_indexing/tables/q3_controlled_community.tex}
\includegraphics[width=\linewidth]{03_controlled_indexing/figures/q3_controlled_latency_dumbbell.pdf}
\input{03_controlled_indexing/tables/q4_temporal_index_diagnostic.tex}

\input{04_residual_diagnostic/tables/q5_attack_family_summary.tex}
\includegraphics[width=\linewidth]{04_residual_diagnostic/figures/q5_diagnostic_boundary.pdf}

\input{05_build_amortization/tables/spectralstore_n_scale_amortization.tex}
\includegraphics[width=\linewidth]{05_build_amortization/figures/exp6_offline_amortization.pdf}

% Appendix component diagnostic.
\input{06_appendix_sanity/tables/appendix_exp7_ablation.tex}
\includegraphics[width=\linewidth]{06_appendix_sanity/figures/appendix_exp7_ablation_diagnostic.pdf}
"""
    )
    write_text(out_dir / "latex" / "figures_and_tables.tex", text)


def write_compact_readme(out_dir: Path, metrics: dict[str, float]) -> None:
    raw_cache_status = "included" if float(metrics.get("q2_raw_cache_present", 0.0)) > 0.0 else "not included"
    text = f"""# SpectralStore Artifact Package

This directory contains generated figures, tables, LaTeX snippets, and trace CSV
files for the final experiment suite.

## Contents

- `01_main_q2_serving`: Q2 serving latency, storage, and paired latency tables.
- `02_topl_choice`: Top-L sweep table and figure.
- `03_controlled_indexing`: controlled Q3 indexing table and figure.
- `04_residual_diagnostic`: Q5 residual diagnostic table and figure.
- `05_build_amortization`: offline build cost and break-even table and figure.
- `06_appendix_sanity`: component sensitivity table and figure.
- `trace`: CSV files used to generate the tables and figures.
- `latex`: LaTeX input snippets for the generated tables and figures.

## Generated Summary

- Q2 Materialized Top-L=10 speedup versus raw sparse scan:
  {fmt_x(metrics['q2_materialized_min_speedup'])}-{fmt_x(metrics['q2_materialized_max_speedup'])}.
- Q2 Materialized Top-L=10 total/raw serving storage:
  {fmt_x(metrics['q2_materialized_min_total_raw'])}-{fmt_x(metrics['q2_materialized_max_total_raw'])}.
- Q2 raw Top-10 cache baseline: {raw_cache_status}.
- Q2 paired latency table minimum pairs per dataset:
  {fmt_int(metrics['q2_paired_min_pairs'])}.
- Exp6 reference build setting: n={fmt_int(metrics['exp6_metric_num_nodes'])}.
"""
    write_text(out_dir / "README.md", text)


def write_compact_section_readmes(out_dir: Path, metrics: dict[str, float]) -> None:
    q2 = """# Q2 Serving

This section contains Q2 serving results on temporal graph datasets.

## Files

- `figures/q2_latency_storage_tradeoff.pdf`: latency and storage heatmaps.
- `figures/q2_paired_speedup_ci.pdf`: paired latency speedup intervals.
- `tables/q2_main_serving_paths.*`: serving path table.
- `tables/q2_raw_cache_baseline.*`: raw Top-10 cache baseline table.
- `tables/q2_paired_latency_tests.*`: paired latency test table.
- `tables/q2_latency_uncertainty_by_path.*`: multi-seed latency summary.
"""
    write_text(out_dir / "01_main_q2_serving" / "README.md", q2)

    topl = """# Top-L Sweep

This section contains the Materialized Top-L sweep.

## Files

- `figures/topl_knee.pdf`: Top-L agreement and storage figure.
- `tables/topl_knee_sweep.*`: Top-L sweep table.
"""
    write_text(out_dir / "02_topl_choice" / "README.md", topl)

    controlled = """# Controlled Indexing

This section contains controlled Q3 indexing results.

## Files

- `figures/q3_controlled_latency_dumbbell.pdf`: controlled Q3 latency figure.
- `tables/q3_controlled_community.*`: controlled Q3 table.
"""
    write_text(out_dir / "03_controlled_indexing" / "README.md", controlled)

    residual = """# Residual Diagnostic

This section contains Q5 residual diagnostic results.

## Files

- `figures/q5_diagnostic_boundary.pdf`: residual diagnostic figure.
- `tables/q5_attack_family_summary.*`: residual diagnostic table.
"""
    write_text(out_dir / "04_residual_diagnostic" / "README.md", residual)

    exp6 = f"""# Build Cost and Amortization

This section contains offline build cost and query break-even results.

## Files

- `figures/exp6_offline_amortization.pdf`: build cost and break-even figure.
- `tables/spectralstore_n_scale_amortization.*`: n-scale amortization table.

Reference setting: n={fmt_int(metrics['exp6_metric_num_nodes'])},
build time={fmt(metrics['exp6_ss_n5000_build_seconds'], 1)} seconds,
Q2 break-even={fmt_int(metrics['exp6_ss_n5000_q2_break_even'])} queries.
"""
    write_text(out_dir / "05_build_amortization" / "README.md", exp6)

    appendix = """# Component Sensitivity

This section contains the component sensitivity table and figure.

## Files

- `figures/appendix_exp7_ablation_diagnostic.pdf`: sensitivity figure.
- `tables/appendix_exp7_ablation.*`: sensitivity table.
"""
    write_text(out_dir / "06_appendix_sanity" / "README.md", appendix)

    trace = """# Trace CSV Files

This directory contains CSV snapshots used to generate the package tables and
figures.
"""
    write_text(out_dir / "trace" / "README.md", trace)

    latex = """# LaTeX Snippets

`figures_and_tables.tex` contains LaTeX inputs for the generated tables and
figures.
"""
    write_text(out_dir / "latex" / "README.md", latex)


def build(
    main_run: Path,
    topl10_run: Path,
    q2_uncertainty_run: Path,
    q2_raw_cache_run: Path,
    out_dir: Path,
) -> None:
    configure_style()
    ensure_clean_dir(out_dir)
    trace_dir = mkdir(out_dir / "trace")
    q2_raw, q2 = load_q2_real(topl10_run, q2_raw_cache_run)
    uncertainty, paired, seed_summary = load_q2_uncertainty(q2_uncertainty_run)
    for dataset in DATASETS:
        rows = q2_raw[q2_raw["dataset_key"].eq(dataset)].drop(
            columns=["dataset_key", "dataset", "dataset_short"]
        )
        rows.to_csv(trace_dir / f"q2_real_{dataset}_summary.csv", index=False)

    metrics: dict[str, float] = {}
    metrics.update(build_main_q2(out_dir, trace_dir, q2))
    metrics.update(build_q2_uncertainty(out_dir, trace_dir, uncertainty, paired, seed_summary))
    metrics.update(build_topl(out_dir, trace_dir, main_run))
    metrics.update(build_controlled_indexing(out_dir, trace_dir, main_run))
    metrics.update(build_residual_diagnostic(out_dir, trace_dir, main_run))
    metrics.update(build_amortization(out_dir, trace_dir, main_run))
    build_appendix(out_dir, trace_dir, main_run)
    write_compact_readme(out_dir, metrics)
    write_compact_section_readmes(out_dir, metrics)
    write_latex(out_dir, metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the final artifact experiment package.")
    parser.add_argument("--final-results-root", type=Path, default=FINAL_RESULTS_ROOT)
    parser.add_argument("--main-run", type=Path, default=None)
    parser.add_argument("--topl10-run", type=Path, default=None)
    parser.add_argument("--q2-uncertainty-run", type=Path, default=None)
    parser.add_argument("--q2-raw-cache-run", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    final_root = args.final_results_root
    build(
        args.main_run or final_root,
        args.topl10_run or final_root,
        args.q2_uncertainty_run or final_root,
        args.q2_raw_cache_run or final_root,
        args.out_dir,
    )
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
