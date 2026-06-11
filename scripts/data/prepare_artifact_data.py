from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.data.download_dataset import DATASETS, download_with_retries  # noqa: E402


@dataclass(frozen=True)
class DataStatus:
    name: str
    path: Path
    present: bool
    action: str


BITCOIN_ALPHA = ROOT / DATASETS["bitcoin_alpha"]["path"]
BITCOIN_OTC = ROOT / DATASETS["bitcoin_otc"]["path"]
ENRON_TEMPORAL = ROOT / "data" / "raw" / "enron_temporal_edges.csv"
ENRON_EMAILS = ROOT / "data" / "raw" / "enron" / "emails.csv"
OGB_COLLAB = ROOT / "data" / "ogb" / "ogbl_collab"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare datasets for the final artifact suite.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Report missing data without downloading or converting anything.",
    )
    parser.add_argument(
        "--skip-ogb-download",
        action="store_true",
        help="Do not trigger the OGB loader if ogbl-collab is missing.",
    )
    return parser.parse_args()


def status_rows() -> list[DataStatus]:
    return [
        DataStatus(
            "bitcoin_alpha",
            BITCOIN_ALPHA,
            BITCOIN_ALPHA.exists(),
            "auto-download from SNAP when missing",
        ),
        DataStatus(
            "bitcoin_otc",
            BITCOIN_OTC,
            BITCOIN_OTC.exists(),
            "auto-download from SNAP when missing",
        ),
        DataStatus(
            "enron_temporal",
            ENRON_TEMPORAL,
            ENRON_TEMPORAL.exists(),
            "use temporal edges, or convert data/raw/enron/emails.csv",
        ),
        DataStatus(
            "ogbl_collab",
            OGB_COLLAB,
            OGB_COLLAB.exists(),
            "auto-download through the official ogb package when missing",
        ),
    ]


def print_status(rows: list[DataStatus]) -> None:
    print("Artifact data status:")
    for row in rows:
        state = "present" if row.present else "missing"
        print(f"- {row.name}: {state} ({row.path.relative_to(ROOT)})")
        if not row.present:
            print(f"  action: {row.action}")


def download_snap(dataset: str) -> None:
    spec = DATASETS[dataset]
    output_path = ROOT / spec["path"]
    if output_path.exists():
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[data] downloading {dataset}: {spec['url']} -> {output_path.relative_to(ROOT)}")
    download_with_retries(str(spec["url"]), output_path)


def prepare_enron() -> None:
    if ENRON_TEMPORAL.exists():
        return
    if not ENRON_EMAILS.exists():
        raise FileNotFoundError(
            "Missing Enron temporal edges. Provide data/raw/enron_temporal_edges.csv, "
            "or place Enron emails.csv at data/raw/enron/emails.csv and rerun. "
            "See experiments/DATA.md."
        )
    print("[data] converting Enron emails.csv to data/raw/enron_temporal_edges.csv")
    subprocess.run(
        [
            sys.executable,
            "scripts/data/build_enron_temporal_edges_from_emails.py",
            "--input",
            str(ENRON_EMAILS.relative_to(ROOT)),
            "--output",
            str(ENRON_TEMPORAL.relative_to(ROOT)),
        ],
        cwd=ROOT,
        check=True,
    )


def prepare_ogb() -> None:
    if OGB_COLLAB.exists():
        return
    print("[data] downloading ogbl-collab through the official OGB loader")
    try:
        from spectralstore.data_loader.ogb import load_ogbl_collab
    except ImportError as exc:
        raise ImportError(
            "OGB-Collab is missing and the ogb package is not importable. "
            "Install experiment dependencies first, then rerun."
        ) from exc
    load_ogbl_collab(root=ROOT / "data" / "ogb", max_nodes=10)


def main() -> int:
    args = parse_args()
    rows = status_rows()
    print_status(rows)
    missing = [row.name for row in rows if not row.present]
    if args.check_only:
        return 1 if missing else 0

    download_snap("bitcoin_alpha")
    download_snap("bitcoin_otc")
    prepare_enron()
    if args.skip_ogb_download:
        if not OGB_COLLAB.exists():
            raise FileNotFoundError(
                "OGBL-Collab is missing and --skip-ogb-download was passed. "
                "See experiments/DATA.md."
            )
    else:
        prepare_ogb()

    final_rows = status_rows()
    print_status(final_rows)
    final_missing = [row.name for row in final_rows if not row.present]
    if final_missing:
        print(f"[data] still missing: {', '.join(final_missing)}")
        return 1
    print("[data] all artifact datasets are present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
