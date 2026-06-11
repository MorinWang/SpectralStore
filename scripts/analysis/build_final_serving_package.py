from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.analysis import build_final_artifact_package as base  # noqa: E402

DEFAULT_RUN_ROOT = ROOT / "experiments" / "runs" / "final" / "artifact_package_final_serving"
DEFAULT_OUT_DIR = ROOT / "experiments" / "artifact_package_final"
DEFAULT_PAPER_OUT_DIR = ROOT / "temp" / "writing_package_final"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the clean final serving package from one run root.")
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--paper-out-dir", type=Path, default=DEFAULT_PAPER_OUT_DIR)
    return parser.parse_args()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def add_row_highlights(tex_path: Path, tokens: list[str], color: str = "black!8") -> None:
    text = tex_path.read_text(encoding="utf-8")
    lines = []
    for line in text.splitlines():
        if any(token in line for token in tokens):
            lines.append(rf"\rowcolor{{{color}}}")
        lines.append(line)
    write_text(tex_path, "\n".join(lines) + "\n")


def widen_q2_main_table(tex_path: Path) -> None:
    text = tex_path.read_text(encoding="utf-8")
    text = text.replace(r"\begin{table}[t]", r"\begin{table*}[t]", 1)
    text = text.replace(r"\end{table}", r"\end{table*}", 1)
    text = text.replace(
        r"\begin{tabular}{@{}lllll@{}}",
        (
            r"{\setlength{\tabcolsep}{4pt}" "\n"
            r"\begin{tabular}{@{}"
            r"p{0.18\textwidth}"
            r"p{0.28\textwidth}"
            r"p{0.16\textwidth}"
            r"p{0.13\textwidth}"
            r"p{0.13\textwidth}@{}}"
        ),
        1,
    )
    text = text.replace(r"\end{tabular}", r"\end{tabular}" "\n" r"}", 1)
    write_text(tex_path, text)


def copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        for path in sorted(dst.rglob("*"), reverse=True):
            try:
                path.chmod(0o666 if path.is_file() else 0o777)
            except OSError:
                pass
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def load_task_status(run_root: Path, task_ids: list[str]) -> pd.DataFrame:
    status_path = run_root / "status.csv"
    if not status_path.exists():
        return pd.DataFrame()
    status = pd.read_csv(status_path)
    return status[status["task_id"].isin(task_ids)].copy()


def row_ratio(storage: pd.DataFrame, component: str) -> float:
    rows = storage[storage["component"].eq(component)]
    if rows.empty:
        return float("nan")
    return float(rows["vs_raw_sparse_ratio"].iloc[0])


def plot_q2_paired_speedup(out_dir: Path, paired: pd.DataFrame) -> None:
    figures = out_dir / "01_main_q2_serving" / "figures"
    base.mkdir(figures)
    plot = paired.copy()
    plot["dataset_label"] = plot["dataset"].map(
        lambda key: base.DATASETS.get(str(key), (str(key), str(key)))[1]
    )
    plot = plot.sort_values("dataset_label")
    labels = plot["dataset_label"].tolist()
    speedup = plot["mean_speedup_vs_comparator"].astype(float).to_numpy()
    low = plot["speedup_ci95_low"].astype(float).to_numpy()
    high = plot["speedup_ci95_high"].astype(float).to_numpy()
    yerr = np.vstack([speedup - low, high - speedup])

    fig, ax = plt.subplots(figsize=(4.0, 2.1))
    x = np.arange(len(labels))
    ax.bar(x, speedup, color="#72b7b2", width=0.62)
    ax.errorbar(x, speedup, yerr=yerr, fmt="none", color="#333333", capsize=3, linewidth=0.9)
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Speedup vs comparator")
    ax.set_ylim(0, max(float(np.nanmax(high)) * 1.15, 1.2))
    for idx, value in enumerate(speedup):
        ax.text(idx, value * 1.03, base.fmt_x(value), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "q2_paired_speedup_ci.pdf")
    plt.close(fig)


def write_q2_main_overview(out_dir: Path, q2: pd.DataFrame, uncertainty: pd.DataFrame) -> None:
    tables = out_dir / "01_main_q2_serving" / "tables"
    main = q2[q2["path"].isin(base.MAIN_Q2_PATHS)].copy()
    unc = uncertainty.set_index(["dataset", "path"])
    rows = []
    for row in main.itertuples(index=False):
        key = (row.dataset_key, row.path)
        latency = float(row.mean_latency_ms)
        factor_fidelity = row.q2_factor_fidelity_at_k
        if key in unc.index:
            latency = float(unc.loc[key, "mean_latency_ms"])
            factor_fidelity = unc.loc[key, "factor_fidelity_at_10"]
        rows.append(
            {
                "Dataset": row.dataset,
                "Path": row.path_label,
                "Latency (ms)": base.fmt_ms(latency),
                "Fac. agr.": base.fmt(factor_fidelity, 3),
                "Total/raw": base.fmt_x(row.total_vs_raw_sparse_ratio),
            }
        )
    base.write_table(
        pd.DataFrame(rows),
        tables,
        "q2_main_serving_paths",
        "Q2 serving-path overview.",
        "tab:q2-main-serving-paths",
    )
    q2_tex = tables / "q2_main_serving_paths.tex"
    widen_q2_main_table(q2_tex)
    add_row_highlights(q2_tex, ["Materialized Top-L=10"], "black!8")


def q2_uncertainty_display_compact(uncertainty: pd.DataFrame) -> pd.DataFrame:
    display = base.q2_uncertainty_display(uncertainty)
    return display.rename(
        columns={
            "Mean latency ms (95% CI)": "Mean ms (95% CI)",
            "Factor agreement@10": "Fac. agr.",
        }
    )


def tight_ratio_ticks(values: np.ndarray, base_ticks: list[float]) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return base_ticks
    max_value = float(np.nanmax(finite))
    ticks = [tick for tick in base_ticks if tick <= max_value * 1.02]
    upper_candidates = [tick for tick in base_ticks if tick >= max_value]
    upper = upper_candidates[0] if upper_candidates else max_value
    if not ticks or ticks[-1] < upper:
        ticks.append(upper)
    return ticks


def plot_q2_latency_storage_tradeoff_tight(out_dir: Path, q2: pd.DataFrame) -> None:
    figures = out_dir / "01_main_q2_serving" / "figures"
    base.mkdir(figures)
    plot_paths = [
        "raw_sparse_row_scan",
        "raw_materialized_top10",
        "scan_factor_only",
        "exact_index",
        "materialized_index",
    ]
    plot = q2[q2["path"].isin(plot_paths)].copy()
    dataset_keys = list(base.DATASETS.keys())
    dataset_labels = [base.DATASETS[key][0] for key in dataset_keys]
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
            tight_ratio_ticks(speed, [1, 2, 4, 8, 16, 24, 32, 64]),
        ),
        (
            axes[1],
            storage,
            "OrRd",
            "Total serving storage vs raw sparse",
            "Storage ratio",
            tight_ratio_ticks(storage, [0.3, 0.5, 1, 2, 5, 10, 16, 24, 32]),
        ),
    ]
    for ax, values, cmap, title, cbar_label, ticks in panels:
        log_min = math.log10(min(ticks))
        log_max = math.log10(max(ticks))
        log_values = np.log10(np.clip(values, min(ticks), max(ticks)))
        image = ax.imshow(log_values, cmap=cmap, vmin=log_min, vmax=log_max, aspect="auto")
        ax.set_title(title, pad=10, fontsize=base.ARTIFACT_BODY_FONT_PT)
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
        ax.tick_params(axis="x", rotation=0, pad=5)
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
                    base.fmt_x(value, 1) if float(value) != 1.0 else "1x",
                    ha="center",
                    va="center",
                    fontsize=base.ARTIFACT_BODY_FONT_PT - 1,
                    color=text_color,
                )
        cbar = fig.colorbar(image, ax=ax, fraction=0.036, pad=0.018)
        cbar.set_label(cbar_label, fontsize=base.ARTIFACT_BODY_FONT_PT - 1)
        cbar.set_ticks([math.log10(tick) for tick in ticks])
        cbar.set_ticklabels([base.fmt_x(tick, 1) if tick != 1 else "1x" for tick in ticks])
        cbar.ax.tick_params(labelsize=base.ARTIFACT_BODY_FONT_PT - 1)
    axes[0].set_ylabel("Dataset")
    axes[1].tick_params(labelleft=False)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.86, bottom=0.18, wspace=0.25)
    fig.savefig(figures / "q2_latency_storage_tradeoff.pdf")
    plt.close(fig)


def fmt_p_value(value: object) -> str:
    p_value = float(value)
    if p_value < 1e-8:
        return "<1e-8"
    if p_value < 1e-4:
        return "<1e-4"
    return base.fmt(p_value, 4)


def fmt_small_nonnegative(value: object, digits: int = 4) -> str:
    numeric = float(value)
    threshold = 10 ** (-digits)
    if 0.0 <= numeric < threshold:
        return f"<1e-{digits}"
    return base.fmt(numeric, digits)


def q2_paired_display_compact(paired: pd.DataFrame) -> pd.DataFrame:
    display = base.q2_paired_display(paired)
    display["p-value"] = paired.sort_values("dataset")["paired_p_value"].map(fmt_p_value).to_list()
    return display


def rewrite_q2_supporting_tables(out_dir: Path, q2: pd.DataFrame, paired: pd.DataFrame) -> None:
    tables = out_dir / "01_main_q2_serving" / "tables"
    base.write_table(
        base.q2_raw_cache_display(q2),
        tables,
        "q2_raw_cache_baseline",
        "Raw Top-10 cache baseline.",
        "tab:q2-raw-cache-baseline",
    )
    base.write_table(
        q2_paired_display_compact(paired),
        tables,
        "q2_paired_latency_tests",
        "Paired Q2 latency comparison.",
        "tab:q2-paired-latency-tests",
    )


def rewrite_topl_table(out_dir: Path, trace_dir: Path) -> None:
    source = trace_dir / "q2_topl_sweep_materialized.csv"
    df = pd.read_csv(source)
    display = pd.DataFrame(
        {
            "Top-L": df["top_l"].map(base.fmt_int),
            "Nodes": df["num_nodes"].map(base.fmt_int),
            "Factor agreement": df["factor_fidelity_mean"].map(lambda x: base.fmt(x, 3)),
            "Raw agreement": df["recall_mean"].map(lambda x: base.fmt(x, 4)),
            "Speedup vs factor scan": df["speedup_median"].map(base.fmt_x),
            "Latency (ms)": df["latency_ms_median"].map(base.fmt_ms),
            "Index/raw": df["index_storage_ratio"].map(base.fmt_x),
        }
    )
    base.write_table(
        display,
        out_dir / "02_topl_choice" / "tables",
        "topl_knee_sweep",
        "Materialized Top-L budget.",
        "tab:topl-knee-sweep",
    )


def build_frontier_section(out_dir: Path, trace_dir: Path, run_root: Path) -> dict[str, float]:
    section = out_dir / "03_serving_scope_frontier"
    tables = section / "tables"
    base.mkdir(tables)

    frontier_dir = run_root / "analysis" / "serving_frontier"
    storage = pd.read_csv(frontier_dir / "storage_decomposition.csv")
    background = pd.read_csv(frontier_dir / "background_frontier.csv")
    event = pd.read_csv(frontier_dir / "event_frontier.csv")
    bg_budget = pd.read_csv(frontier_dir / "budget_selector_background.csv")
    ev_budget = pd.read_csv(frontier_dir / "budget_selector_event.csv")

    storage.to_csv(trace_dir / "frontier_storage_decomposition.csv", index=False)
    background.to_csv(trace_dir / "frontier_background_full.csv", index=False)
    event.to_csv(trace_dir / "frontier_event_full.csv", index=False)
    bg_budget.to_csv(trace_dir / "frontier_budget_background.csv", index=False)
    ev_budget.to_csv(trace_dir / "frontier_budget_event.csv", index=False)
    frontier_status = load_task_status(
        run_root,
        ["frontier_background_ogbl10k", "frontier_event_b50_ogbl10k"],
    )
    if not frontier_status.empty:
        frontier_status.to_csv(trace_dir / "frontier_cost_boundary_status.csv", index=False)

    storage_primary = storage[~storage["component"].eq("ann_index")].copy()
    interpretation = {
        "raw_sparse_footprint": "raw sparse reference footprint",
        "factor_backbone_only": "compact background state",
        "exact_index": "small serving index",
        "materialized_top_l": "low-latency background endpoint",
        "residual_layer": "expensive event-sensitive retention",
        "full_serving_state": "boundary, not default serving claim",
    }
    component_labels = {
        "raw_sparse_footprint": "Raw sparse reference",
        "factor_backbone_only": "Factor backbone",
        "exact_index": "Exact index",
        "materialized_top_l": "Materialized Top-L",
        "residual_layer": "Residual layer",
        "full_serving_state": "Full retained state",
    }
    storage_order = [
        "factor_backbone_only",
        "exact_index",
        "materialized_top_l",
        "residual_layer",
        "full_serving_state",
        "raw_sparse_footprint",
    ]
    storage_primary["component_order"] = storage_primary["component"].map(
        {name: index for index, name in enumerate(storage_order)}
    ).fillna(99)
    storage_primary = storage_primary.sort_values("component_order")
    storage_display = pd.DataFrame(
        {
            "Component": storage_primary["component"].map(component_labels).fillna(storage_primary["component"]),
            "vs raw": storage_primary["vs_raw_sparse_ratio"].map(base.fmt_x),
            "Interpretation": storage_primary["component"].map(interpretation).fillna("serving component"),
        }
    )
    base.write_table(
        storage_display,
        tables,
        "frontier_storage_decomposition",
        "Serving-scope storage decomposition.",
        "tab:frontier-storage-decomposition",
    )
    add_row_highlights(
        tables / "frontier_storage_decomposition.tex",
        ["Factor backbone", "Residual layer"],
        "black!8",
    )

    factor_ratio = row_ratio(storage, "factor_backbone_only")
    exact_ratio = row_ratio(storage, "exact_index")
    materialized_ratio = row_ratio(storage, "materialized_top_l")
    bg_scope_ratio = {
        "raw_sparse_row_scan": 1.0,
        "scan_factor_only": factor_ratio,
        "exact_index": factor_ratio + exact_ratio,
        "materialized_index": factor_ratio + materialized_ratio,
    }
    bg_keep = background[
        background["path"].isin(
            ["raw_sparse_row_scan", "scan_factor_only", "exact_index", "materialized_index"]
        )
    ].copy()
    bg_keep["Path"] = bg_keep["path"].map(base.PATH_LABELS).fillna(bg_keep["path"])
    bg_keep["serving_scope_ratio"] = bg_keep["path"].map(bg_scope_ratio)
    bg_display = pd.DataFrame(
        {
            "Path": bg_keep["Path"],
            "Latency (ms)": bg_keep["mean_latency_ms"].map(base.fmt_ms),
            "P95 (ms)": bg_keep["latency_p95_ms"].map(base.fmt_ms),
            "Fac. agr.": bg_keep["q2_factor_fidelity_at_k"].map(lambda x: base.fmt(x, 3)),
            "Scope/raw": bg_keep["serving_scope_ratio"].map(base.fmt_x),
            "Index/raw": bg_keep["index_storage_ratio"].map(base.fmt_x),
        }
    )
    base.write_table(
        bg_display,
        tables,
        "frontier_background_main",
        "Background serving frontier.",
        "tab:frontier-background-main",
    )
    add_row_highlights(tables / "frontier_background_main.tex", ["Materialized Top-L"], "black!8")

    event_roles = {
        "scan_factor_only": "background path",
        "materialized_index": "background endpoint",
        "exact_index_residual_rerank": "event endpoint",
        "scan_residual": "oracle",
    }
    event_order = ["scan_factor_only", "materialized_index", "exact_index_residual_rerank", "scan_residual"]
    ev_keep = event[event["path"].isin(event_order)].copy()
    ev_keep["path_order"] = ev_keep["path"].map({name: index for index, name in enumerate(event_order)})
    ev_keep = ev_keep.sort_values("path_order")
    event_labels = {
        "scan_residual": "Full residual scan",
    }
    ev_keep["Path"] = ev_keep["path"].map(event_labels).fillna(
        ev_keep["path"].map(base.PATH_LABELS).fillna(ev_keep["path"])
    )
    ev_display = pd.DataFrame(
        {
            "Path": ev_keep["Path"],
            "Latency (ms)": ev_keep["mean_latency_ms"].map(base.fmt_ms),
            "Evt. agr.": ev_keep["q2_event_fidelity_at_k"].map(lambda x: base.fmt(x, 3)),
            "Role": ev_keep["path"].map(event_roles),
        }
    )
    base.write_table(
        ev_display,
        tables,
        "frontier_event_main",
        "Event-sensitive serving endpoints.",
        "tab:frontier-event-main",
    )
    add_row_highlights(tables / "frontier_event_main.tex", ["Exact + residual rerank"], "black!8")

    factor = storage[storage["component"].eq("factor_backbone_only")].iloc[0]
    residual = storage[storage["component"].eq("residual_layer")].iloc[0]
    materialized = storage[storage["component"].eq("materialized_top_l")].iloc[0]
    full_state = storage[storage["component"].eq("full_serving_state")].iloc[0]

    bg_factor = background[background["path"].eq("scan_factor_only")].iloc[0]
    bg_materialized = background[background["path"].eq("materialized_index")].iloc[0]
    bg_raw = background[background["path"].eq("raw_sparse_row_scan")].iloc[0]

    ev_scan = event[event["path"].eq("scan_residual")].iloc[0]
    ev_exact = event[event["path"].eq("exact_index_residual_rerank")].iloc[0]
    ev_materialized = event[event["path"].eq("materialized_index")].iloc[0]
    status_notes = []
    for _, row in frontier_status.iterrows():
        status_notes.append(
            f"- {row['task_id']}: duration {base.fmt(row.get('duration_seconds'), 1)} s, "
            f"peak RSS {base.fmt(row.get('peak_rss_gib'), 2)} GiB."
        )
    status_block = "\n".join(status_notes) if status_notes else "- Status telemetry is unavailable for this run."

    readme = f"""# Serving-Scope Frontier

This section contains the new 10K OGBL-Collab serving-scope evidence.

## Headline findings

- Factor backbone only: {float(factor['vs_raw_sparse_ratio']):.2f}x raw.
- Residual layer: {float(residual['vs_raw_sparse_ratio']):.2f}x raw.
- Materialized Top-L storage: {float(materialized['vs_raw_sparse_ratio']):.2f}x raw.
- Full serving state: {float(full_state['vs_raw_sparse_ratio']):.2f}x raw.

- Raw sparse scan: {float(bg_raw['mean_latency_ms']):.4f} ms.
- Factor scan: {float(bg_factor['mean_latency_ms']):.4f} ms, factor agreement@10={float(bg_factor['q2_factor_fidelity_at_k']):.3f}.
- Materialized background serving: {float(bg_materialized['mean_latency_ms']):.4f} ms, factor agreement@10={float(bg_materialized['q2_factor_fidelity_at_k']):.3f}.

- Full residual scan oracle: {float(ev_scan['mean_latency_ms']):.4f} ms, event agreement@10={float(ev_scan['q2_event_fidelity_at_k']):.3f}.
- Exact residual rerank: {float(ev_exact['mean_latency_ms']):.4f} ms, event agreement@10={float(ev_exact['q2_event_fidelity_at_k']):.3f}.
- Materialized path under event semantics: event agreement@10={float(ev_materialized['q2_event_fidelity_at_k']):.3f}.

## Boundary notes

- The compact part is the factor backbone; the dominant storage overhead comes from retained residuals.
- Materialization is the low-latency endpoint for background factor semantics.
- Exact residual reranking recovers event-sensitive rankings much faster than full residual scan.

## Cost boundary telemetry

These rows are retained for systems transparency, not as a scale-up victory claim.

{status_block}
"""
    write_text(section / "README.md", readme)

    return {
        "frontier_factor_backbone_ratio": float(factor["vs_raw_sparse_ratio"]),
        "frontier_residual_ratio": float(residual["vs_raw_sparse_ratio"]),
        "frontier_full_state_ratio": float(full_state["vs_raw_sparse_ratio"]),
        "frontier_background_materialized_ms": float(bg_materialized["mean_latency_ms"]),
        "frontier_event_exact_rerank_ms": float(ev_exact["mean_latency_ms"]),
        "frontier_event_exact_rerank_agreement": float(ev_exact["q2_event_fidelity_at_k"]),
    }


def build_non_q2_diagnostics(out_dir: Path, trace_dir: Path, run_root: Path) -> dict[str, float]:
    section = out_dir / "04_non_q2_diagnostics"
    tables = section / "tables"
    base.mkdir(tables)

    q3q4 = pd.read_csv(
        run_root
        / "cpu"
        / "exp3"
        / "q3_controlled_community"
        / "q3_q4_index_scaling_aggregate.csv"
    )
    q5 = pd.read_csv(run_root / "cpu" / "exp4_v2" / "q5_threshold_sweep" / "summary.csv")
    q3q4.to_csv(trace_dir / "non_q2_q3_q4_controlled_indexing.csv", index=False)
    q5.to_csv(trace_dir / "non_q2_q5_threshold_sweep.csv", index=False)

    q3q4 = base.numeric(
        q3q4,
        [
            "num_nodes",
            "mean_latency_ms_mean",
            "latency_p95_ms_mean",
            "speedup_vs_scan_mean",
            "q3_nmi_mean",
            "q4_rmse_vs_scan_mean",
        ],
    )
    q5 = base.numeric(
        q5,
        [
            "attack_fraction",
            "q5_threshold",
            "q5_precision_mean",
            "q5_recall_mean",
            "q5_f1_mean",
            "q1_clean_rmse_factor_only_mean",
            "q1_clean_rmse_factor_residual_mean",
            "q1_clean_rmse_improvement_mean",
        ],
    )

    max_nodes = int(q3q4["num_nodes"].max())
    q3_rows = q3q4[q3q4["num_nodes"].eq(max_nodes)]
    q3_indexed = q3_rows[
        (q3_rows["query"].eq("Q3")) & (q3_rows["path"].eq("community_inverted_index"))
    ].iloc[0]
    q4_indexed = q3_rows[
        (q3_rows["query"].eq("Q4")) & (q3_rows["path"].eq("temporal_bplus_index"))
    ].iloc[0]

    q5_best = (
        q5.sort_values(["attack_kind", "attack_fraction", "q5_f1_mean", "q5_precision_mean"])
        .groupby(["attack_kind", "attack_fraction"], as_index=False)
        .tail(1)
    )
    q5_f1 = float(q5_best["q5_f1_mean"].mean())
    q5_precision = float(q5_best["q5_precision_mean"].mean())
    q5_recall = float(q5_best["q5_recall_mean"].mean())

    rows = pd.DataFrame(
        [
            {
                "Query": "Q3",
                "Diagnostic": "community lookup",
                "Result": f"{base.fmt_x(q3_indexed['speedup_vs_scan_mean'])}, NMI {base.fmt(q3_indexed['q3_nmi_mean'], 3)}",
                "Scope note": "index check",
            },
            {
                "Query": "Q4",
                "Diagnostic": "trend index",
                "Result": f"{base.fmt_x(q4_indexed['speedup_vs_scan_mean'])}, RMSE {fmt_small_nonnegative(q4_indexed['q4_rmse_vs_scan_mean'])}",
                "Scope note": "correctness check",
            },
            {
                "Query": "Q5",
                "Diagnostic": "residual injection",
                "Result": f"F1 {base.fmt(q5_f1, 3)}, Prec. {base.fmt(q5_precision, 3)}, Rec. {base.fmt(q5_recall, 3)}",
                "Scope note": "diagnostic only",
            },
        ]
    )
    base.write_table(
        rows,
        tables,
        "non_q2_scope_diagnostics",
        "Non-Q2 scope diagnostics.",
        "tab:non-q2-scope-diagnostics",
    )

    readme = """# Scope Diagnostics for Non-Q2 Query Paths

This section is deliberately compact. These diagnostics confirm that the retained
state supports the remaining query paths and clarify their current scope. They
are not the main performance claim of the paper.

- Q3 uses a controlled community lookup diagnostic.
- Q4 uses a controlled temporal-index diagnostic.
- Q5 uses controlled residual injections and best-threshold F1 from the residual-threshold suite.
"""
    write_text(section / "README.md", readme)
    return {
        "non_q2_q3_speedup": float(q3_indexed["speedup_vs_scan_mean"]),
        "non_q2_q4_speedup": float(q4_indexed["speedup_vs_scan_mean"]),
        "non_q2_q5_f1": q5_f1,
    }


def write_clean_readme(out_dir: Path, metrics: dict[str, float]) -> None:
    text = f"""# SpectralStore Final Serving Package

This is the clean final experiment package for the current ICDE draft.

## Included sections

1. `01_main_q2_serving`: multi-dataset background serving results.
2. `02_topl_choice`: Top-L operating-point analysis.
3. `03_serving_scope_frontier`: 10K OGBL-Collab serving-scope frontier.
4. `04_non_q2_diagnostics`: scope diagnostics for Q3/Q4/Q5.

## Main story

- Materialized Top-L=10 is the low-latency endpoint for background factor semantics.
- The factor backbone itself is compact: {base.fmt_x(metrics['frontier_factor_backbone_ratio'])} raw.
- Retained residuals dominate full-state storage: {base.fmt_x(metrics['frontier_residual_ratio'])} raw.
- Exact residual reranking restores event-sensitive rankings with agreement@10={base.fmt(metrics['frontier_event_exact_rerank_agreement'], 3)} at {base.fmt_ms(metrics['frontier_event_exact_rerank_ms'])} ms.
- Non-Q2 diagnostics are retained as scope checks, not broad superiority claims.

Excluded from this final package:

- Exp6 amortization,
- Exp7 appendix sensitivity.
"""
    write_text(out_dir / "README.md", text)


def write_clean_latex(out_dir: Path, metrics: dict[str, float]) -> None:
    text = r"""% Clean final serving package.
\input{01_main_q2_serving/tables/q2_main_serving_paths.tex}
\includegraphics[width=\linewidth]{01_main_q2_serving/figures/q2_paired_speedup_ci.pdf}

\includegraphics[width=\linewidth]{02_topl_choice/figures/topl_knee.pdf}

\input{03_serving_scope_frontier/tables/frontier_storage_decomposition.tex}
\input{03_serving_scope_frontier/tables/frontier_background_main.tex}
\input{03_serving_scope_frontier/tables/frontier_event_main.tex}

\input{04_non_q2_diagnostics/tables/non_q2_scope_diagnostics.tex}
"""
    write_text(out_dir / "latex" / "figures_and_tables.tex", text)


def build_paper_package(artifact_dir: Path, paper_out_dir: Path) -> None:
    preserved_pdfs = []
    if paper_out_dir.exists():
        for path in sorted(paper_out_dir.glob("Pipeline*.pdf")):
            preserved_pdfs.append((path.name, path.read_bytes()))
    copy_tree(artifact_dir, paper_out_dir)
    for name, data in preserved_pdfs:
        (paper_out_dir / name).write_bytes(data)
    top = """# Paper Package Final

This directory mirrors the clean final artifact package, but is organized for manuscript writing.

- `01_main_q2_serving`: multi-dataset background serving results.
- `02_topl_choice`: Top-L operating-point analysis.
- `03_serving_scope_frontier`: storage decomposition and 10K serving-scope frontier.
- `04_non_q2_diagnostics`: scope diagnostics for Q3/Q4/Q5.

Pipeline figure copies are included at the package root for manuscript asset handoff; the paper source uses `Paper/Figure/`.
"""
    write_text(paper_out_dir / "README.md", top)


def main() -> None:
    args = parse_args()
    run_root = args.run_root.resolve()
    out_dir = args.out_dir.resolve()
    paper_out_dir = args.paper_out_dir.resolve()

    base.configure_style()
    base.ensure_clean_dir(out_dir)
    trace_dir = base.mkdir(out_dir / "trace")

    q2_raw, q2 = base.load_q2_real(run_root)
    uncertainty, paired, seed_summary = base.load_q2_uncertainty(run_root)

    for dataset in base.DATASETS:
        rows = q2_raw[q2_raw["dataset_key"].eq(dataset)].drop(
            columns=["dataset_key", "dataset", "dataset_short"]
        )
        rows.to_csv(trace_dir / f"q2_real_{dataset}_summary.csv", index=False)

    metrics: dict[str, float] = {}
    metrics.update(base.build_main_q2(out_dir, trace_dir, q2))
    plot_q2_latency_storage_tradeoff_tight(out_dir, q2)
    metrics.update(base.build_q2_uncertainty(out_dir, trace_dir, uncertainty, paired, seed_summary))
    write_q2_main_overview(out_dir, q2, uncertainty)
    rewrite_q2_supporting_tables(out_dir, q2, paired)
    plot_q2_paired_speedup(out_dir, paired)
    base.write_table(
        q2_uncertainty_display_compact(uncertainty),
        out_dir / "01_main_q2_serving" / "tables",
        "q2_latency_uncertainty_by_path",
        "Q2 latency uncertainty.",
        "tab:q2-latency-uncertainty",
    )
    metrics.update(base.build_topl(out_dir, trace_dir, run_root))
    rewrite_topl_table(out_dir, trace_dir)
    metrics.update(build_frontier_section(out_dir, trace_dir, run_root))
    metrics.update(build_non_q2_diagnostics(out_dir, trace_dir, run_root))

    write_clean_readme(out_dir, metrics)
    write_clean_latex(out_dir, metrics)
    build_paper_package(out_dir, paper_out_dir)

    print(f"wrote {out_dir}")
    print(f"wrote {paper_out_dir}")


if __name__ == "__main__":
    main()
