from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

try:
    import psutil
except ImportError:  # pragma: no cover - depends on optional experiment extras.
    psutil = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]
SMOKE_SUITE = "experiments/suites/artifact_package_smoke_cpu.yaml"
FINAL_SUITE = "experiments/suites/artifact_package_final_cpu.yaml"


@dataclass(frozen=True)
class ResourcePlan:
    cores: int
    available_ram_gib: float
    usable_ram_gib: float
    workers: int
    threads_per_job: int
    safety_factor: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the smoke-first final artifact package pipeline.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--threads-per-job", type=int, default=0)
    parser.add_argument("--ram-limit-gib", type=float, default=0.0)
    parser.add_argument("--ram-safety-factor", type=float, default=0.75)
    parser.add_argument("--strict-resources", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument(
        "--run-specific-package",
        action="store_true",
        help="Write the final package to experiments/artifact_package_repro/<run_id> instead of experiments/artifact_package_final.",
    )
    parser.add_argument("--memory-sample-interval", type=float, default=1.0)
    parser.add_argument("--skip-data-prepare", action="store_true")
    return parser.parse_args()


def available_ram_gib() -> float:
    if psutil is None:
        return 0.0
    return float(psutil.virtual_memory().available / (1024**3))


def _positive_int(value: object) -> int | None:
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _sched_affinity_cores() -> int | None:
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        return _positive_int(len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    except OSError:
        return None


def _nproc_cores() -> int | None:
    try:
        proc = subprocess.run(
            ["nproc"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except (OSError, ValueError):
        return None
    if proc.returncode != 0:
        return None
    return _positive_int(proc.stdout.strip())


def _cgroup_v2_quota_cores() -> int | None:
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    if not cpu_max.exists():
        return None
    try:
        quota_text, period_text = cpu_max.read_text(encoding="utf-8").strip().split()[:2]
    except (OSError, ValueError):
        return None
    if quota_text == "max":
        return None
    quota = _positive_int(quota_text)
    period = _positive_int(period_text)
    if quota is None or period is None:
        return None
    return max(1, int(math.floor(quota / period)))


def _cgroup_v1_quota_cores() -> int | None:
    quota_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period_path = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    if not quota_path.exists() or not period_path.exists():
        return None
    try:
        quota = _positive_int(quota_path.read_text(encoding="utf-8").strip())
        period = _positive_int(period_path.read_text(encoding="utf-8").strip())
    except OSError:
        return None
    if quota is None or period is None:
        return None
    return max(1, int(math.floor(quota / period)))


def detect_cores() -> int:
    candidates = [
        _sched_affinity_cores(),
        _nproc_cores(),
        _cgroup_v2_quota_cores(),
        _cgroup_v1_quota_cores(),
        _positive_int(os.cpu_count()),
    ]
    usable = [value for value in candidates if value is not None and value > 0]
    return max(1, min(usable) if usable else 1)


def cpu_detection_summary() -> str:
    items = {
        "affinity": _sched_affinity_cores(),
        "nproc": _nproc_cores(),
        "cgroup_v2": _cgroup_v2_quota_cores(),
        "cgroup_v1": _cgroup_v1_quota_cores(),
        "os_cpu_count": _positive_int(os.cpu_count()),
    }
    return ", ".join(f"{key}={value if value is not None else 'n/a'}" for key, value in items.items())


def suite_ram_budgets(suite_path: str) -> list[float]:
    with (ROOT / suite_path).open("r", encoding="utf-8") as handle:
        suite = yaml.safe_load(handle)
    return [float(task.get("ram_gib", 1.0)) for task in suite.get("tasks", [])]


def choose_resources(args: argparse.Namespace, suite_path: str) -> ResourcePlan:
    cores = detect_cores()
    available = float(args.ram_limit_gib) if args.ram_limit_gib > 0 else available_ram_gib()
    usable = available * max(0.1, min(float(args.ram_safety_factor), 1.0)) if available else 0.0
    budgets = suite_ram_budgets(suite_path)
    min_budget = max(1.0, min(budgets) if budgets else 1.0)

    if args.workers > 0:
        workers = args.workers
    elif args.threads_per_job > 0:
        workers = max(1, min(4, cores // max(1, args.threads_per_job)))
    else:
        workers = min(4, cores)

    if args.threads_per_job > 0:
        threads = args.threads_per_job
    else:
        threads = max(1, cores // max(1, workers))

    if workers * threads > cores:
        if args.strict_resources:
            raise RuntimeError(
                f"Requested workers*threads_per_job={workers * threads} exceeds cores={cores}."
            )
        workers = max(1, cores // max(1, threads))

    if usable > 0 and workers * min_budget > usable:
        if args.strict_resources:
            raise RuntimeError(
                f"Requested workers={workers} with min task budget {min_budget:.2f} GiB "
                f"exceeds usable RAM {usable:.2f} GiB."
            )
        workers = max(1, int(math.floor(usable / min_budget)))

    return ResourcePlan(
        cores=cores,
        available_ram_gib=available,
        usable_ram_gib=usable,
        workers=max(1, workers),
        threads_per_job=max(1, threads),
        safety_factor=float(args.ram_safety_factor),
    )


def print_resource_plan(label: str, plan: ResourcePlan, suite_path: str) -> None:
    budgets = suite_ram_budgets(suite_path)
    print(f"=== Resource plan: {label} ===", flush=True)
    print(f"cores: {plan.cores}", flush=True)
    print(f"core_detection: {cpu_detection_summary()}", flush=True)
    print(f"available_ram_gib: {plan.available_ram_gib:.2f}", flush=True)
    print(
        f"usable_ram_gib: {plan.usable_ram_gib:.2f} "
        f"(safety_factor={plan.safety_factor:.2f})",
        flush=True,
    )
    print(f"workers: {plan.workers}", flush=True)
    print(f"threads_per_job: {plan.threads_per_job}", flush=True)
    if budgets:
        print(
            "task_ram_gib: "
            f"min={min(budgets):.2f} max={max(budgets):.2f} sum={sum(budgets):.2f}",
            flush=True,
        )


def run_command(command: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> int:
    print("$ " + subprocess.list2cmdline(command), flush=True)
    proc = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if check and proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return int(proc.returncode)


def suite_command(
    *,
    suite_path: str,
    run_id: str,
    plan: ResourcePlan,
    args: argparse.Namespace,
    final_results_root: str | None = None,
    package_out: str | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/run_experiment_suite.py",
        "--suite",
        suite_path,
        "--run-id",
        run_id,
        "--machine",
        "cpu",
        "--workers",
        str(plan.workers),
        "--threads-per-job",
        str(plan.threads_per_job),
        "--ram-limit-gib",
        f"{plan.usable_ram_gib:.3f}",
        "--memory-sample-interval",
        str(args.memory_sample_interval),
    ]
    if args.strict_resources:
        command.append("--strict-resources")
    if args.dry_run:
        command.append("--dry-run")
    if final_results_root is not None:
        command.extend(["--final-results-root", final_results_root])
    if package_out is not None:
        command.extend(["--package-out", package_out])
    return command


def resource_env(plan: ResourcePlan) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = str(plan.threads_per_job)
    env.setdefault("OMP_DYNAMIC", "FALSE")
    env.setdefault("MKL_DYNAMIC", "FALSE")
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    env.setdefault("MALLOC_ARENA_MAX", "2")
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def main() -> int:
    args = parse_args()
    if args.skip_smoke and args.smoke_only:
        raise ValueError("--skip-smoke and --smoke-only cannot both be used.")
    run_id = args.run_id or "artifact_package_final_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    plan = choose_resources(args, FINAL_SUITE)
    print_resource_plan("final", plan, FINAL_SUITE)
    print_resource_plan("smoke", plan, SMOKE_SUITE)
    env = resource_env(plan)

    if not args.skip_data_prepare:
        data_cmd = [sys.executable, "scripts/data/prepare_artifact_data.py"]
        if args.dry_run:
            data_cmd.append("--check-only")
            run_command(data_cmd, env=env, check=False)
        else:
            run_command(data_cmd, env=env, check=True)

    if not args.skip_smoke:
        smoke_cmd = suite_command(
            suite_path=SMOKE_SUITE,
            run_id=run_id,
            plan=plan,
            args=args,
        )
        run_command(smoke_cmd, env=env, check=True)

    if args.smoke_only:
        return 0

    final_package = None
    if not args.run_specific_package:
        final_package = "experiments/artifact_package_final"
    final_cmd = suite_command(
        suite_path=FINAL_SUITE,
        run_id=run_id,
        plan=plan,
        args=args,
        package_out=final_package,
    )
    run_command(final_cmd, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
