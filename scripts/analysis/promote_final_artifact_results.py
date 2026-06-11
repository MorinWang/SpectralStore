from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = ROOT / "experiments" / "results" / "artifact_final" / "topl10"

REQUIRED_RUN_DIRS = [
    ("cpu/exp3/q2_serving", "cpu/exp3/q2_serving"),
    ("cpu/exp3/q2_topl_sweep", "cpu/exp3/q2_topl_sweep"),
    ("cpu/exp3/q3_controlled_community", "cpu/exp3/q3_controlled_community"),
    ("cpu/exp4_v2/q5_threshold_sweep", "cpu/exp4_v2/q5_threshold_sweep"),
    ("cpu/exp6/scalability", "cpu/exp6/scalability"),
    ("cpu/exp6/break_even", "cpu/exp6/break_even"),
    ("cpu/exp7/ablation_main", "cpu/exp7/ablation_main"),
]

REQUIRED_FILES = [
    "cpu/exp6/scalability/scalability_summary.csv",
    "cpu/exp6/break_even/exp6_break_even_summary.csv",
    "cpu/exp7/ablation_main/ablation_summary.csv",
]

FORBIDDEN_MARKERS = [
    "Top-L" + "=64",
    "top_l" + ": 64",
    "top_l" + "=64",
    "superseded " + "Top-L" + "=64",
    "materialized_top" + "_64",
    "semantic_materialized_top" + "_64",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Promote audited artifact-final raw run outputs into canonical result inputs."
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Artifact final run root, e.g. experiments/runs/final/<run_id>.",
    )
    parser.add_argument(
        "--q2-uncertainty-run",
        type=Path,
        default=None,
        help="Optional run root containing analysis/q2_uncertainty. Defaults to --run-root.",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def ensure_inside(path: Path, parent: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(parent.resolve())
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside {parent}: {resolved}") from exc


def copy_tree(src: Path, dst: Path, overwrite: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"{dst} exists; pass --overwrite to replace it")
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("logs", "*.log"))


def scan_forbidden(root: Path) -> list[str]:
    hits: list[str] = []
    suffixes = {".csv", ".md", ".tex", ".yaml", ".yml", ".json", ".txt"}
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in FORBIDDEN_MARKERS:
            if marker in text:
                hits.append(f"{path.relative_to(root)}: {marker}")
    return hits


def drop_csv_columns(path: Path, columns: set[str]) -> None:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return
        keep = [name for name in reader.fieldnames if name not in columns]
        rows = [{name: row.get(name, "") for name in keep} for row in reader]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keep)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    run_root = resolve_path(args.run_root)
    uncertainty_root = resolve_path(args.q2_uncertainty_run or args.run_root)
    out_root = resolve_path(args.out_root)
    ensure_inside(out_root, ROOT / "experiments" / "results")

    for rel in REQUIRED_FILES:
        if not (run_root / rel).exists():
            raise FileNotFoundError(run_root / rel)

    if out_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_root} exists; pass --overwrite to replace it")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for src_rel, dst_rel in REQUIRED_RUN_DIRS:
        copy_tree(run_root / src_rel, out_root / dst_rel, overwrite=True)

    q2_analysis = uncertainty_root / "analysis" / "q2_uncertainty"
    if not q2_analysis.exists():
        raise FileNotFoundError(q2_analysis)
    copy_tree(q2_analysis, out_root / "analysis" / "q2_uncertainty", overwrite=True)
    drop_csv_columns(
        out_root / "analysis" / "q2_uncertainty" / "q2_uncertainty_summary_raw.csv",
        {"source_file"},
    )

    hits = scan_forbidden(out_root)
    if hits:
        joined = "\n".join(hits[:50])
        raise RuntimeError(f"Forbidden superseded Top-L markers found after promotion:\n{joined}")

    print(f"promoted final artifact results to {out_root}")


if __name__ == "__main__":
    main()
