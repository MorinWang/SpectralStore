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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_final_artifact_package import (  # noqa: E402
    ARTIFACT_BODY_FONT_PT,
    configure_style,
    fmt,
    fmt_int,
    mkdir,
)


Q5_PDF = "q5_diagnostic_boundary.pdf"
EXP6_PDF = "exp6_offline_amortization.pdf"


def save_and_copy(fig: plt.Figure, primary: Path, copies: list[Path]) -> None:
    mkdir(primary.parent)
    fig.savefig(primary)
    plt.close(fig)
    for dst in copies:
        mkdir(dst.parent)
        shutil.copy2(primary, dst)


def redraw_q5(trace_dir: Path, package_dir: Path, copy_dirs: list[Path]) -> None:
    df = pd.read_csv(trace_dir / "q5_threshold_sweep.csv")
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
        )
    )
    family_order = {
        "sparse_spike": 0,
        "signed_spike": 1,
        "block_sparse_spike": 2,
        "targeted_cross_community": 3,
    }
    plot_labels = {
        "sparse_spike": "Sparse",
        "signed_spike": "Signed",
        "block_sparse_spike": "Block sparse",
        "targeted_cross_community": "Cross-community",
    }
    family["plot_order"] = family["attack_kind"].map(family_order).fillna(99)
    family["plot_label"] = family["attack_kind"].map(plot_labels).fillna(family["attack_label"])
    family = family.sort_values("plot_order").reset_index(drop=True)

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
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.22)

    primary = package_dir / "04_residual_diagnostic" / "figures" / Q5_PDF
    copies = [copy_dir / Q5_PDF for copy_dir in copy_dirs]
    save_and_copy(fig, primary, copies)


def redraw_exp6(trace_dir: Path, package_dir: Path, copy_dirs: list[Path]) -> None:
    break_even = pd.read_csv(trace_dir / "exp6_break_even_summary.csv")
    ss = break_even[break_even["method"].eq("spectralstore_unified")].copy()
    ss_n = ss[ss["scale_axis"].eq("n")].sort_values("num_nodes")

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
    image = axes[1].imshow(
        be_log,
        cmap="YlOrBr",
        aspect="auto",
        vmin=1.0,
        vmax=float(np.nanmax(be_log)),
    )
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
    fig.subplots_adjust(left=0.08, right=0.985, top=0.96, bottom=0.18)

    primary = package_dir / "05_build_amortization" / "figures" / EXP6_PDF
    copies = [copy_dir / EXP6_PDF for copy_dir in copy_dirs]
    save_and_copy(fig, primary, copies)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Redraw the Q5 and Exp6 paper figures from trace CSVs.")
    parser.add_argument("--trace-dir", type=Path, default=ROOT / "temp" / "writing_package_final" / "trace")
    parser.add_argument("--package-dir", type=Path, default=ROOT / "temp" / "writing_package_final")
    parser.add_argument(
        "--copy-dir",
        type=Path,
        action="append",
        default=[],
        help="Additional directory that should receive both generated PDFs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_style()
    redraw_q5(args.trace_dir, args.package_dir, args.copy_dir)
    redraw_exp6(args.trace_dir, args.package_dir, args.copy_dir)
    print(f"redrew {Q5_PDF} and {EXP6_PDF}")


if __name__ == "__main__":
    main()
