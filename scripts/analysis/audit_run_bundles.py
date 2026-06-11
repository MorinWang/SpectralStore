from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit raw experiment run bundles.")
    parser.add_argument("--runs-dir", required=True, help="Directory containing run-id folders.")
    parser.add_argument("--require", nargs="*", default=[], help="Run ids that must exist and pass.")
    parser.add_argument("--report", default="", help="Optional JSON report path.")
    parser.add_argument(
        "--allow-dry-run",
        action="store_true",
        help="Accept dry-run task statuses as non-failures.",
    )
    return parser.parse_args()


def read_status(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def audit_run(run_root: Path, allow_dry_run: bool) -> dict[str, Any]:
    status_path = run_root / "status.csv"
    manifest_path = run_root / "suite_manifest.json"
    commands_path = run_root / "commands.jsonl"
    problems: list[str] = []

    if not run_root.exists():
        return {"run_root": str(run_root), "ok": False, "problems": ["missing run directory"]}
    if not status_path.exists():
        problems.append("missing status.csv")
        rows: list[dict[str, str]] = []
    else:
        rows = read_status(status_path)
    if not manifest_path.exists():
        problems.append("missing suite_manifest.json")
    if not commands_path.exists():
        problems.append("missing commands.jsonl")

    failed_rows = []
    for row in rows:
        status = row.get("status", "")
        if status == "success":
            continue
        if allow_dry_run and status == "dry-run":
            continue
        if status.startswith("skipped:filtered") or status.startswith("skipped:disabled"):
            continue
        failed_rows.append({"task_id": row.get("task_id", ""), "status": status})
    if failed_rows:
        problems.append("non-success task statuses")

    return {
        "run_root": str(run_root),
        "ok": not problems,
        "problems": problems,
        "task_count": len(rows),
        "failed_tasks": failed_rows,
    }


def main() -> int:
    args = parse_args()
    runs_dir = (ROOT / args.runs_dir).resolve()
    run_ids = args.require
    if not run_ids and runs_dir.exists():
        run_ids = sorted(path.name for path in runs_dir.iterdir() if path.is_dir())

    audits = [audit_run(runs_dir / run_id, args.allow_dry_run) for run_id in run_ids]
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runs_dir": str(runs_dir),
        "required": run_ids,
        "audits": audits,
    }

    report_path = Path(args.report) if args.report else runs_dir / "audit_report.json"
    if not report_path.is_absolute():
        report_path = ROOT / report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failed = [audit for audit in audits if not audit["ok"]]
    print(f"[audit] report={report_path}")
    for audit in audits:
        state = "ok" if audit["ok"] else "failed"
        print(f"[audit] {Path(audit['run_root']).name}: {state} tasks={audit['task_count']}")
        for problem in audit["problems"]:
            print(f"[audit]   problem: {problem}")
        for task in audit["failed_tasks"][:10]:
            print(f"[audit]   task: {task['task_id']} status={task['status']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
