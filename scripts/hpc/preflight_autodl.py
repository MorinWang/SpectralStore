from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]

REQUIRED_PATHS = [
    "scripts/autodl_setup.sh",
    "scripts/hpc/preflight_autodl.py",
    "scripts/hpc/run_autodl_smoke.sh",
    "scripts/run_experiment_suite.py",
    "scripts/analysis/audit_run_bundles.py",
    "experiments/suites/autodl_smoke.yaml",
    "data/DATA_MANIFEST.md",
]

REQUIRED_IMPORTS = [
    "numpy",
    "scipy",
    "sklearn",
    "matplotlib",
    "omegaconf",
    "yaml",
    "pandas",
    "psutil",
    "tensorly",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate AutoDL/HPC readiness.")
    parser.add_argument("--suite", default="experiments/suites/autodl_smoke.yaml")
    parser.add_argument("--report", default="experiments/runs/preflight/autodl_preflight.json")
    parser.add_argument("--strict-cuda", action="store_true")
    parser.add_argument(
        "--skip-data-check",
        action="store_true",
        help="Skip scripts/data/prepare_artifact_data.py --check-only.",
    )
    return parser.parse_args()


def run_command(command: list[str]) -> dict[str, Any]:
    proc = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return {
        "command": command,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def check_imports() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in REQUIRED_IMPORTS:
        try:
            module = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 - report import failure verbatim.
            rows.append({"name": name, "ok": False, "error": repr(exc)})
            continue
        rows.append({"name": name, "ok": True, "version": getattr(module, "__version__", "")})
    return rows


def load_suite(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        suite = yaml.safe_load(handle)
    if not isinstance(suite, dict) or not isinstance(suite.get("tasks"), list):
        raise ValueError(f"Invalid suite shape: {path}")
    return suite


def main() -> int:
    args = parse_args()
    suite_path = ROOT / args.suite
    report_path = ROOT / args.report

    missing_paths = [path for path in REQUIRED_PATHS if not (ROOT / path).exists()]
    imports = check_imports()
    failed_imports = [row for row in imports if not row["ok"]]

    suite_error = ""
    suite_task_count = 0
    try:
        suite = load_suite(suite_path)
        suite_task_count = len(suite["tasks"])
    except Exception as exc:  # noqa: BLE001 - report validation failure.
        suite_error = repr(exc)

    data_check = None
    if not args.skip_data_check:
        data_check = run_command([sys.executable, "scripts/data/prepare_artifact_data.py", "--check-only"])

    cuda_check = None
    if args.strict_cuda:
        cuda_check = run_command(
            [
                sys.executable,
                "-c",
                "import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)",
            ]
        )

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo_root": str(ROOT),
        "python": sys.version,
        "platform": platform.platform(),
        "suite": str(suite_path),
        "suite_task_count": suite_task_count,
        "missing_paths": missing_paths,
        "imports": imports,
        "suite_error": suite_error,
        "data_check": data_check,
        "cuda_check": cuda_check,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failures = []
    if missing_paths:
        failures.append(f"missing paths: {', '.join(missing_paths)}")
    if failed_imports:
        failures.append("failed imports: " + ", ".join(row["name"] for row in failed_imports))
    if suite_error:
        failures.append(f"suite error: {suite_error}")
    if data_check is not None and data_check["returncode"] != 0:
        failures.append("data check failed")
    if cuda_check is not None and cuda_check["returncode"] != 0:
        failures.append("CUDA check failed")

    print(f"[preflight] report={report_path}")
    if failures:
        for failure in failures:
            print(f"[preflight] {failure}")
        return 1
    print("[preflight] passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
