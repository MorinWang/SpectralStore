from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_PACKAGE = ROOT / "experiments" / "artifact_package_final"
DEFAULT_FRONTIER_ANALYSIS = (
    ROOT / "experiments" / "runs" / "pilot" / "frontier_signal_10k_001" / "analysis" / "serving_frontier"
)
DEFAULT_OUT_DIR = ROOT / "experiments" / "artifact_package_final_clean"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a clean serving-focused artifact package.")
    parser.add_argument("--base-package-dir", type=Path, default=DEFAULT_BASE_PACKAGE)
    parser.add_argument("--frontier-analysis-dir", type=Path, default=DEFAULT_FRONTIER_ANALYSIS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser.parse_args()


def ensure_clean_dir(path: Path) -> None:
    path = path.resolve()
    experiments = (ROOT / "experiments").resolve()
    if experiments not in path.parents:
        raise ValueError(f"Refusing to clean path outside experiments/: {path}")
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    shutil.copytree(src, dst)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def write_markdown_table(csv_path: Path, md_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in df.columns) + " |")
    write_text(md_path, "\n".join(lines) + "\n")
    return df


def first_row(df: pd.DataFrame, column: str, value: str) -> pd.Series:
    match = df[df[column].astype(str) == value]
    if match.empty:
        raise KeyError(f"missing row where {column}={value}")
    return match.iloc[0]


def build_frontier_section(frontier_dir: Path, out_dir: Path) -> None:
    section = out_dir / "03_serving_scope_frontier"
    tables = section / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    storage = write_markdown_table(
        frontier_dir / "storage_decomposition.csv",
        tables / "storage_decomposition.md",
    )
    shutil.copy2(frontier_dir / "storage_decomposition.csv", tables / "storage_decomposition.csv")

    background = write_markdown_table(
        frontier_dir / "background_frontier.csv",
        tables / "background_frontier.md",
    )
    shutil.copy2(frontier_dir / "background_frontier.csv", tables / "background_frontier.csv")

    event = write_markdown_table(
        frontier_dir / "event_frontier.csv",
        tables / "event_frontier.md",
    )
    shutil.copy2(frontier_dir / "event_frontier.csv", tables / "event_frontier.csv")

    bg_budget = write_markdown_table(
        frontier_dir / "budget_selector_background.csv",
        tables / "budget_selector_background.md",
    )
    shutil.copy2(frontier_dir / "budget_selector_background.csv", tables / "budget_selector_background.csv")

    ev_budget = write_markdown_table(
        frontier_dir / "budget_selector_event.csv",
        tables / "budget_selector_event.md",
    )
    shutil.copy2(frontier_dir / "budget_selector_event.csv", tables / "budget_selector_event.csv")

    factor = first_row(storage, "component", "factor_backbone_only")
    residual = first_row(storage, "component", "residual_layer")
    materialized = first_row(storage, "component", "materialized_top_l")
    full_state = first_row(storage, "component", "full_serving_state")

    bg_factor = first_row(background, "path", "scan_factor_only")
    bg_materialized = first_row(background, "path", "materialized_index")
    bg_raw = first_row(background, "path", "raw_sparse_row_scan")

    ev_scan = first_row(event, "path", "scan_residual")
    ev_exact = first_row(event, "path", "exact_index_residual_rerank")
    ev_materialized = first_row(event, "path", "materialized_index")

    selected_bg = bg_budget[bg_budget["selected_path"].astype(str) != "none"]
    selected_ev = ev_budget[ev_budget["selected_path"].astype(str) != "none"]
    bg_budget_note = (
        f"Background selector first activates at {selected_bg.iloc[0]['budget_raw_sparse_ratio']}x raw."
        if not selected_bg.empty
        else "Background selector does not activate under the current quality threshold."
    )
    ev_budget_note = (
        f"Event selector first activates at {selected_ev.iloc[0]['budget_raw_sparse_ratio']}x raw."
        if not selected_ev.empty
        else "Event selector does not activate under the current quality threshold."
    )

    readme = f"""# Serving-Scope Frontier (10K OGBL-Collab)

This section keeps only the new experiments that materially change the paper's story.

## Headline findings

- Factor backbone only: {float(factor['vs_raw_sparse_ratio']):.2f}x raw.
- Residual layer: {float(residual['vs_raw_sparse_ratio']):.2f}x raw.
- Materialized Top-L storage: {float(materialized['vs_raw_sparse_ratio']):.2f}x raw.
- Full serving state: {float(full_state['vs_raw_sparse_ratio']):.2f}x raw.

- Raw sparse background scan: {float(bg_raw['mean_latency_ms']):.4f} ms.
- Factor scan: {float(bg_factor['mean_latency_ms']):.4f} ms with factor agreement@10={float(bg_factor['q2_factor_fidelity_at_k']):.4f}.
- Materialized background serving: {float(bg_materialized['mean_latency_ms']):.4f} ms with factor agreement@10={float(bg_materialized['q2_factor_fidelity_at_k']):.4f}.

- Residual scan event oracle: {float(ev_scan['mean_latency_ms']):.4f} ms with event agreement@10={float(ev_scan['q2_event_fidelity_at_k']):.4f}.
- Exact residual rerank: {float(ev_exact['mean_latency_ms']):.4f} ms with event agreement@10={float(ev_exact['q2_event_fidelity_at_k']):.4f}.
- Materialized path under event semantics: event agreement@10={float(ev_materialized['q2_event_fidelity_at_k']):.4f}.

## Boundary notes

- The compact part is the factor backbone; the dominant storage overhead comes from retained residuals.
- Materialization is the strongest low-latency endpoint for background factor semantics.
- Exact residual reranking recovers event-sensitive rankings much faster than full residual scan.
- ANN remains a speed-oriented but low-fidelity point under the current setting; it is not primary evidence yet.
- {bg_budget_note}
- {ev_budget_note}
"""
    write_text(section / "README.md", readme)


def main() -> None:
    args = parse_args()
    base_package = args.base_package_dir.resolve()
    frontier_dir = args.frontier_analysis_dir.resolve()
    out_dir = args.out_dir.resolve()

    ensure_clean_dir(out_dir)

    copy_tree(base_package / "01_main_q2_serving", out_dir / "01_main_q2_serving")
    copy_tree(base_package / "02_topl_choice", out_dir / "02_topl_choice")
    build_frontier_section(frontier_dir, out_dir)
    copy_tree(base_package / "latex", out_dir / "latex")
    copy_tree(base_package / "trace", out_dir / "trace_legacy")

    top_readme = """# Clean Serving-Focused Artifact Package

This package keeps only the experiments that remain on the paper's main line:

1. Q2 background serving on the real datasets.
2. Top-L operating-point analysis.
3. 10K OGBL-Collab serving-scope frontier:
   - storage decomposition,
   - background serving frontier,
   - event-sensitive exact residual rerank.

Omitted from this clean package:

- Q3/Q4 controlled indexing diagnostics,
- Q5 residual-diagnostic stress study,
- Exp6 amortization,
- Exp7 appendix-style sensitivity.

These omitted experiments may still be useful as backup material, but they are not
part of the current primary claim set.
"""
    write_text(out_dir / "README.md", top_readme)

    print(f"wrote clean package to {out_dir}")


if __name__ == "__main__":
    main()
