"""Run reproducible experiment suites without touching curated results.

The suite layer is intentionally thin: existing experiment scripts keep their
own config parsing and metrics, while this runner standardizes output roots,
logs, status files, and machine/tag-based selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

try:
    import psutil
except ImportError:  # pragma: no cover - exercised only when psutil is absent.
    psutil = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[1]
CURATED_RESULTS = (REPO_ROOT / "experiments" / "results").resolve()
DEFAULT_RUN_ROOT = REPO_ROOT / "experiments" / "runs"


@dataclass(frozen=True)
class Task:
    id: str
    script: Path | None
    config: Path | None
    output_subdir: Path
    tags: set[str]
    enabled: bool
    command: list[str] | None
    args: list[str]
    set_overrides: list[str]
    depends_on: list[str]
    note: str
    env: dict[str, str]
    ram_gib: float
    ram_hard_gib: float | None


@dataclass
class TaskResult:
    task_id: str
    status: str
    command: list[str]
    output_dir: Path
    log_file: Path
    started_at: str | None
    finished_at: str | None
    duration_seconds: float
    returncode: int | None
    peak_rss_bytes: int | None = None
    peak_rss_gib: float | None = None
    rss_samples: int = 0
    memory_monitor: str = "not-run"
    note: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a YAML-defined SpectralStore experiment suite."
    )
    parser.add_argument("--suite", required=True, help="Path to suite YAML.")
    parser.add_argument(
        "--run-id",
        default=None,
        help="Run id under the suite output root. Defaults to UTC timestamp.",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override suite output_root. Must not be experiments/results.",
    )
    parser.add_argument(
        "--include-tags",
        default="",
        help="Comma-separated tags. A task runs if it has any included tag.",
    )
    parser.add_argument(
        "--require-tags",
        default="",
        help="Comma-separated tags. A task runs only if it has all required tags.",
    )
    parser.add_argument(
        "--exclude-tags",
        default="",
        help="Comma-separated tags. A task is skipped if it has any excluded tag.",
    )
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        dest="task_ids",
        help="Run a specific task id. Can be repeated.",
    )
    parser.add_argument(
        "--machine",
        default="",
        help="Shortcut for include tag machine:<value>, e.g. cpu or gpu.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Local parallel workers.")
    parser.add_argument("--dry-run", action="store_true", help="Print/write plan only.")
    parser.add_argument(
        "--allow-results-output",
        action="store_true",
        help="Allow output_root under experiments/results. Not recommended.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining tasks after a failure. Always true when workers > 1.",
    )
    parser.add_argument(
        "--memory-sample-interval",
        type=float,
        default=0.25,
        help="Seconds between child-process RSS samples for status.csv telemetry.",
    )
    parser.add_argument(
        "--threads-per-job",
        type=int,
        default=1,
        help="BLAS/OpenMP thread count assigned to each child process.",
    )
    parser.add_argument(
        "--ram-limit-gib",
        type=float,
        default=0.0,
        help="Usable RAM budget for concurrently running tasks. 0 disables RAM scheduling.",
    )
    parser.add_argument(
        "--strict-resources",
        action="store_true",
        help="Fail if a task's RAM budget cannot fit within --ram-limit-gib.",
    )
    parser.add_argument(
        "--final-results-root",
        default=None,
        help="Override suite final_results_root placeholder value.",
    )
    parser.add_argument(
        "--package-out",
        default=None,
        help="Override suite package_out placeholder value.",
    )
    return parser.parse_args()


def load_suite(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        suite = yaml.safe_load(handle)
    if not isinstance(suite, dict):
        raise ValueError(f"Suite must be a YAML mapping: {path}")
    if "tasks" not in suite or not isinstance(suite["tasks"], list):
        raise ValueError("Suite YAML must contain a task list.")
    return suite


def split_tags(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def as_env(value: Any) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"env must be a mapping, got: {value!r}")
    return {str(key): str(item) for key, item in value.items()}


def resolve_optional_path(value: Any) -> Path | None:
    if value is None:
        return None
    return Path(str(value))


def load_tasks(suite: dict[str, Any]) -> list[Task]:
    tasks: list[Task] = []
    seen_ids: set[str] = set()
    for raw in suite["tasks"]:
        if not isinstance(raw, dict):
            raise ValueError(f"Task must be a mapping: {raw!r}")
        task_id = str(raw.get("id", "")).strip()
        if not task_id:
            raise ValueError("Every task needs a non-empty id.")
        if task_id in seen_ids:
            raise ValueError(f"Duplicate task id: {task_id}")
        seen_ids.add(task_id)

        output_subdir = raw.get("output_subdir") or task_id
        command = raw.get("command")
        if command is not None and not isinstance(command, list):
            raise ValueError(f"{task_id}: command must be a list.")

        tasks.append(
            Task(
                id=task_id,
                script=resolve_optional_path(raw.get("script")),
                config=resolve_optional_path(raw.get("config")),
                output_subdir=Path(str(output_subdir)),
                tags={str(tag) for tag in raw.get("tags", [])},
                enabled=bool(raw.get("enabled", True)),
                command=[str(part) for part in command] if command is not None else None,
                args=as_list(raw.get("args")),
                set_overrides=as_list(raw.get("set")),
                depends_on=as_list(raw.get("depends_on")),
                note=str(raw.get("note", "")),
                env=as_env(raw.get("env")),
                ram_gib=float(raw.get("ram_gib", 1.0)),
                ram_hard_gib=(
                    None if raw.get("ram_hard_gib") is None else float(raw.get("ram_hard_gib"))
                ),
            )
        )
    return tasks


def resolve_repo_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def ensure_safe_output_root(path: Path, allow_results_output: bool) -> Path:
    resolved = path.resolve()
    if not allow_results_output:
        try:
            resolved.relative_to(CURATED_RESULTS)
        except ValueError:
            pass
        else:
            raise ValueError(
                "Refusing to run a suite under experiments/results. "
                "Use experiments/runs or pass --allow-results-output explicitly."
            )
        if resolved == CURATED_RESULTS:
            raise ValueError(
                "Refusing to use experiments/results as suite output root. "
                "Use experiments/runs instead."
            )
    return resolved


def select_tasks(
    tasks: list[Task],
    include_tags: set[str],
    require_tags: set[str],
    exclude_tags: set[str],
    task_ids: set[str],
    machine: str,
) -> tuple[list[Task], list[TaskResult]]:
    if machine:
        require_tags = set(require_tags)
        require_tags.add(f"machine:{machine}")

    by_id = {task.id: task for task in tasks}
    selected_ids: set[str] = set()
    skip_reasons: dict[str, str] = {}
    dependency_notes: dict[str, str] = {}

    skipped: list[TaskResult] = []
    for task in tasks:
        reason = ""
        if not task.enabled:
            reason = "disabled"
        elif task_ids and task.id not in task_ids:
            reason = "task-filter"
        elif include_tags and not (task.tags & include_tags):
            reason = "include-tags"
        elif require_tags and not require_tags.issubset(task.tags):
            reason = "require-tags"
        elif exclude_tags and (task.tags & exclude_tags):
            reason = "exclude-tags"
        elif task.script is None and task.command is None:
            reason = "no-script-or-command"

        if reason:
            skip_reasons[task.id] = reason
        else:
            selected_ids.add(task.id)

    queue = list(selected_ids)
    while queue:
        task_id = queue.pop(0)
        task = by_id[task_id]
        for dep_id in task.depends_on:
            dep = by_id.get(dep_id)
            if dep is None:
                raise ValueError(f"{task.id}: dependency not found: {dep_id}")
            if not dep.enabled:
                raise ValueError(f"{task.id}: dependency is disabled: {dep_id}")
            if dep.script is None and dep.command is None:
                raise ValueError(f"{task.id}: dependency has no script/command: {dep_id}")
            if dep_id not in selected_ids:
                selected_ids.add(dep_id)
                dependency_notes[dep_id] = f"selected as dependency for {task.id}"
                queue.append(dep_id)

    selected = topo_sort([task for task in tasks if task.id in selected_ids])

    for task in tasks:
        if task.id in selected_ids:
            continue
        reason = skip_reasons.get(task.id, "not-selected")
        skipped.append(
            TaskResult(
                task_id=task.id,
                status=f"skipped:{reason}",
                command=[],
                output_dir=Path(),
                log_file=Path(),
                started_at=None,
                finished_at=None,
                duration_seconds=0.0,
                returncode=None,
                note=task.note,
            )
        )

    return selected, skipped


def topo_sort(tasks: list[Task]) -> list[Task]:
    by_id = {task.id: task for task in tasks}
    selected_ids = set(by_id)
    remaining = set(by_id)
    ordered: list[Task] = []

    while remaining:
        ready = [
            task_id
            for task_id in remaining
            if all(dep not in selected_ids or dep not in remaining for dep in by_id[task_id].depends_on)
        ]
        if not ready:
            cycle = ", ".join(sorted(remaining))
            raise ValueError(f"Dependency cycle or unresolved dependency among: {cycle}")
        for task in tasks:
            if task.id in ready:
                ordered.append(task)
                remaining.remove(task.id)
    return ordered


def topo_levels(tasks: list[Task]) -> list[list[Task]]:
    by_id = {task.id: task for task in tasks}
    selected_ids = set(by_id)
    remaining = set(by_id)
    levels: list[list[Task]] = []

    while remaining:
        ready_ids = [
            task_id
            for task_id in remaining
            if all(dep not in selected_ids or dep not in remaining for dep in by_id[task_id].depends_on)
        ]
        if not ready_ids:
            cycle = ", ".join(sorted(remaining))
            raise ValueError(f"Dependency cycle or unresolved dependency among: {cycle}")
        level = [task for task in tasks if task.id in ready_ids]
        levels.append(level)
        for task in level:
            remaining.remove(task.id)
    return levels


def format_context_value(value: Any, context: dict[str, str]) -> str:
    return str(value).format(**context)


def build_command(
    task: Task,
    suite: dict[str, Any],
    output_dir: Path,
    context: dict[str, str],
) -> list[str]:
    task_context = dict(context)
    task_context["output_dir"] = str(output_dir)
    if task.command is not None:
        command = [format_context_value(part, task_context) for part in task.command]
        command.extend(format_context_value(part, task_context) for part in task.args)
        return command

    script = resolve_repo_path(task.script)
    config = resolve_repo_path(task.config)
    if script is None or config is None:
        raise ValueError(f"{task.id}: script and config are required when command is omitted.")
    if not script.exists():
        raise FileNotFoundError(f"{task.id}: script not found: {script}")
    # Let the experiment script report a missing generated config at run time
    # instead of blocking dry-runs and manifests.

    python_cmd = str(suite.get("python", sys.executable))
    command = [
        python_cmd,
        str(script.relative_to(REPO_ROOT) if script.is_relative_to(REPO_ROOT) else script),
        "--config",
        str(config.relative_to(REPO_ROOT) if config.is_relative_to(REPO_ROOT) else config),
        "--out-dir",
        str(output_dir),
    ]
    for override in task.set_overrides:
        command.extend(["--set", format_context_value(override, task_context)])
    command.extend(format_context_value(part, task_context) for part in task.args)
    return command


def command_for_display(command: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(command)
    return " ".join(shlex.quote(part) for part in command)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def append_jsonl(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False) + "\n")


def run_task(
    task: Task,
    suite: dict[str, Any],
    run_root: Path,
    context: dict[str, str],
    dry_run: bool,
    memory_sample_interval: float,
) -> TaskResult:
    output_dir = run_root / task.output_subdir
    log_file = run_root / "logs" / f"{task.id}.log"
    command = build_command(task, suite, output_dir, context)
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()

    if dry_run:
        return TaskResult(
            task_id=task.id,
            status="dry-run",
            command=command,
            output_dir=output_dir,
            log_file=log_file,
            started_at=started,
            finished_at=started,
            duration_seconds=0.0,
            returncode=None,
            memory_monitor="dry-run",
            note=task.note,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    threads_per_job = max(1, int(context.get("threads_per_job", "1")))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = str(threads_per_job)
    env.setdefault("OMP_DYNAMIC", "FALSE")
    env.setdefault("MKL_DYNAMIC", "FALSE")
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    env.setdefault("MALLOC_ARENA_MAX", "2")
    task_context = dict(context)
    task_context["output_dir"] = str(output_dir)
    for key, value in task.env.items():
        env[key] = format_context_value(value, task_context)

    peak_rss_bytes: int | None = None
    rss_samples = 0
    memory_monitor = "unavailable:psutil"
    returncode: int

    with log_file.open("w", encoding="utf-8", newline="") as log:
        log.write(f"$ {command_for_display(command)}\n\n")
        log.flush()
        if psutil is None:
            proc = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            returncode = proc.returncode
        else:
            proc = subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
            peak_rss_bytes, rss_samples, memory_monitor = monitor_process_tree_peak_rss(
                proc,
                sample_interval_seconds=memory_sample_interval,
            )
            returncode = int(proc.returncode or 0)

    finished = datetime.now().isoformat(timespec="seconds")
    duration = time.perf_counter() - t0
    status = "success" if returncode == 0 else "failed"
    note = task.note
    peak_rss_gib = None if peak_rss_bytes is None else float(peak_rss_bytes / (1024**3))
    if status == "success" and peak_rss_gib is not None:
        if task.ram_hard_gib is not None and peak_rss_gib > task.ram_hard_gib:
            status = "failed:ram-hard-limit"
            suffix = (
                f"peak_rss_gib={peak_rss_gib:.3f} exceeded "
                f"ram_hard_gib={task.ram_hard_gib:.3f}"
            )
            note = f"{note}; {suffix}" if note else suffix
        elif peak_rss_gib > task.ram_gib:
            suffix = (
                f"ram warning: peak_rss_gib={peak_rss_gib:.3f} exceeded "
                f"ram_gib={task.ram_gib:.3f}"
            )
            note = f"{note}; {suffix}" if note else suffix

    return TaskResult(
        task_id=task.id,
        status=status,
        command=command,
        output_dir=output_dir,
        log_file=log_file,
        started_at=started,
        finished_at=finished,
        duration_seconds=duration,
        returncode=returncode,
        peak_rss_bytes=peak_rss_bytes,
        peak_rss_gib=peak_rss_gib,
        rss_samples=rss_samples,
        memory_monitor=memory_monitor,
        note=note,
    )


def monitor_process_tree_peak_rss(
    proc: subprocess.Popen[str],
    *,
    sample_interval_seconds: float,
) -> tuple[int | None, int, str]:
    if psutil is None:
        return None, 0, "unavailable:psutil"
    interval = max(float(sample_interval_seconds), 0.05)
    try:
        root = psutil.Process(proc.pid)
    except psutil.Error:
        proc.wait()
        return None, 0, "unavailable:process"

    peak = 0
    samples = 0
    monitor_status = "ok"
    while proc.poll() is None:
        rss = process_tree_rss(root)
        if rss is None:
            monitor_status = "partial:process-ended"
        else:
            peak = max(peak, rss)
            samples += 1
        time.sleep(interval)

    final_rss = process_tree_rss(root)
    if final_rss is not None:
        peak = max(peak, final_rss)
        samples += 1
    return int(peak), int(samples), monitor_status


def process_tree_rss(root: Any) -> int | None:
    if psutil is None:
        return None
    try:
        processes = [root, *root.children(recursive=True)]
    except psutil.Error:
        processes = [root]

    total = 0
    seen: set[int] = set()
    sampled = False
    for process in processes:
        try:
            pid = int(process.pid)
            if pid in seen:
                continue
            seen.add(pid)
            total += int(process.memory_info().rss)
            sampled = True
        except psutil.Error:
            continue
    return total if sampled else None


def result_to_row(result: TaskResult) -> dict[str, Any]:
    return {
        "task_id": result.task_id,
        "status": result.status,
        "returncode": "" if result.returncode is None else result.returncode,
        "duration_seconds": f"{result.duration_seconds:.3f}",
        "peak_rss_gib": (
            "" if result.peak_rss_gib is None else f"{result.peak_rss_gib:.6f}"
        ),
        "peak_rss_bytes": "" if result.peak_rss_bytes is None else result.peak_rss_bytes,
        "rss_samples": result.rss_samples,
        "memory_monitor": result.memory_monitor,
        "started_at": result.started_at or "",
        "finished_at": result.finished_at or "",
        "output_dir": str(result.output_dir) if result.output_dir != Path() else "",
        "log_file": str(result.log_file) if result.log_file != Path() else "",
        "note": result.note,
        "command": command_for_display(result.command) if result.command else "",
    }


def write_status_csv(path: Path, results: list[TaskResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "task_id",
        "status",
        "returncode",
        "duration_seconds",
        "peak_rss_gib",
        "peak_rss_bytes",
        "rss_samples",
        "memory_monitor",
        "started_at",
        "finished_at",
        "output_dir",
        "log_file",
        "note",
        "command",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow(result_to_row(result))


def resolve_templated_path(value: str | Path, context: dict[str, str]) -> Path:
    formatted = format_context_value(str(value), context)
    path = Path(formatted)
    return path if path.is_absolute() else REPO_ROOT / path


def build_run_context(
    *,
    suite: dict[str, Any],
    args: argparse.Namespace,
    run_id: str,
    output_root: Path,
    run_root: Path,
) -> dict[str, str]:
    context = {
        "run_id": run_id,
        "output_root": str(output_root),
        "run_root": str(run_root),
        "workers": str(args.workers),
        "threads_per_job": str(max(1, args.threads_per_job)),
        "ram_limit_gib": f"{max(0.0, args.ram_limit_gib):.3f}",
    }
    final_template = (
        args.final_results_root
        or suite.get("final_results_root")
        or "experiments/results/artifact_final/{run_id}"
    )
    package_template = (
        args.package_out
        or suite.get("package_out")
        or "experiments/artifact_package_repro/{run_id}"
    )
    final_results_root = resolve_templated_path(str(final_template), context)
    package_out = resolve_templated_path(str(package_template), context)
    context["final_results_root"] = str(final_results_root)
    context["package_out"] = str(package_out)
    return context


def is_failed(result: TaskResult) -> bool:
    return result.status.startswith("failed")


def runnable_ram_gib(task: Task) -> float:
    return max(0.0, float(task.ram_gib))


def run_level_resource_aware(
    *,
    level: list[Task],
    suite: dict[str, Any],
    run_root: Path,
    context: dict[str, str],
    dry_run: bool,
    memory_sample_interval: float,
    workers: int,
    ram_limit_gib: float,
    strict_resources: bool,
) -> list[TaskResult]:
    pending = list(level)
    results: list[TaskResult] = []
    active: dict[Any, tuple[Task, float]] = {}
    active_ram = 0.0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        while pending or active:
            submitted = False
            for task in list(pending):
                if len(active) >= workers:
                    break
                task_ram = runnable_ram_gib(task)
                if ram_limit_gib > 0 and task_ram > ram_limit_gib and strict_resources:
                    raise MemoryError(
                        f"{task.id}: ram_gib={task_ram:.3f} exceeds "
                        f"ram_limit_gib={ram_limit_gib:.3f}"
                    )
                would_exceed = ram_limit_gib > 0 and active and active_ram + task_ram > ram_limit_gib
                if would_exceed:
                    continue
                future = executor.submit(
                    run_task,
                    task,
                    suite,
                    run_root,
                    context,
                    dry_run,
                    memory_sample_interval,
                )
                active[future] = (task, task_ram)
                active_ram += task_ram
                pending.remove(task)
                submitted = True

            if not active and pending:
                task = pending.pop(0)
                task_ram = runnable_ram_gib(task)
                future = executor.submit(
                    run_task,
                    task,
                    suite,
                    run_root,
                    context,
                    dry_run,
                    memory_sample_interval,
                )
                active[future] = (task, task_ram)
                active_ram += task_ram
                submitted = True

            if submitted and (len(active) < workers or not pending):
                continue

            done, _pending_futures = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                task, task_ram = active.pop(future)
                active_ram -= task_ram
                result = future.result()
                results.append(result)
    return results


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    if args.threads_per_job < 1:
        raise ValueError("--threads-per-job must be >= 1")
    suite_path = resolve_repo_path(Path(args.suite))
    assert suite_path is not None
    suite = load_suite(suite_path)
    suite_name = str(suite.get("name") or suite_path.stem)
    run_id = args.run_id or datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    configured_root = args.output_root or suite.get("output_root") or DEFAULT_RUN_ROOT / suite_name
    output_root = resolve_repo_path(Path(str(configured_root)))
    assert output_root is not None
    output_root = ensure_safe_output_root(output_root, args.allow_results_output)
    run_root = output_root / run_id
    context = build_run_context(
        suite=suite,
        args=args,
        run_id=run_id,
        output_root=output_root,
        run_root=run_root,
    )

    tasks = load_tasks(suite)
    selected, skipped = select_tasks(
        tasks=tasks,
        include_tags=split_tags(args.include_tags),
        require_tags=split_tags(args.require_tags),
        exclude_tags=split_tags(args.exclude_tags),
        task_ids=set(args.task_ids),
        machine=args.machine,
    )

    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "suite": suite_name,
        "suite_path": str(suite_path),
        "run_id": run_id,
        "run_root": str(run_root),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dry_run": args.dry_run,
        "workers": args.workers,
        "threads_per_job": args.threads_per_job,
        "ram_limit_gib": args.ram_limit_gib,
        "strict_resources": args.strict_resources,
        "memory_sample_interval": args.memory_sample_interval,
        "final_results_root": context["final_results_root"],
        "package_out": context["package_out"],
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "selected_tasks": [task.id for task in selected],
        "skipped_tasks": [result_to_row(result) for result in skipped],
    }
    write_json(run_root / "suite_manifest.json", manifest)

    commands_path = run_root / "commands.jsonl"
    results: list[TaskResult] = []
    for task in selected:
        command = build_command(task, suite, run_root / task.output_subdir, context)
        append_jsonl(
            commands_path,
            {
                "task_id": task.id,
                "tags": sorted(task.tags),
                "ram_gib": task.ram_gib,
                "ram_hard_gib": task.ram_hard_gib,
                "output_dir": str(run_root / task.output_subdir),
                "log_file": str(run_root / "logs" / f"{task.id}.log"),
                "command": command,
                "display": command_for_display(command),
            },
        )
        print(f"[suite] {task.id}: {command_for_display(command)}")

    print(
        "[suite] resources: "
        f"workers={args.workers} threads_per_job={args.threads_per_job} "
        f"ram_limit_gib={args.ram_limit_gib:.3f} strict={args.strict_resources}"
    )

    stop_after_failure = not args.continue_on_error and args.workers == 1
    if args.workers == 1:
        for task in selected:
            result = run_task(
                task,
                suite,
                run_root,
                context,
                args.dry_run,
                args.memory_sample_interval,
            )
            results.append(result)
            print(f"[{result.status}] {result.task_id}")
            write_status_csv(run_root / "status.csv", skipped + results)
            if stop_after_failure and is_failed(result):
                break
    else:
        failed_task_ids: set[str] = set()
        for level in topo_levels(selected):
            runnable = [
                task
                for task in level
                if not any(dep_id in failed_task_ids for dep_id in task.depends_on)
            ]
            blocked = [task for task in level if task not in runnable]
            for task in blocked:
                result = TaskResult(
                    task_id=task.id,
                    status="skipped:failed-dependency",
                    command=[],
                    output_dir=run_root / task.output_subdir,
                    log_file=run_root / "logs" / f"{task.id}.log",
                    started_at=None,
                    finished_at=None,
                    duration_seconds=0.0,
                    returncode=None,
                    note=task.note,
                )
                results.append(result)
                failed_task_ids.add(task.id)
                print(f"[{result.status}] {result.task_id}")

            level_results = run_level_resource_aware(
                level=runnable,
                suite=suite,
                run_root=run_root,
                context=context,
                dry_run=args.dry_run,
                memory_sample_interval=args.memory_sample_interval,
                workers=args.workers,
                ram_limit_gib=max(0.0, args.ram_limit_gib),
                strict_resources=args.strict_resources,
            )
            for result in level_results:
                results.append(result)
                if is_failed(result):
                    failed_task_ids.add(result.task_id)
                print(f"[{result.status}] {result.task_id}")
                write_status_csv(run_root / "status.csv", skipped + results)

    write_status_csv(run_root / "status.csv", skipped + results)
    failed = [result for result in results if is_failed(result)]
    print(f"[suite] run_root={run_root}")
    print(f"[suite] selected={len(selected)} skipped={len(skipped)} failed={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
