from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET_CONFIGS = {
    "bitcoin_alpha": "experiments/configs/exp3/query_benchmark_bitcoin_alpha.yaml",
    "bitcoin_otc": "experiments/configs/exp3/query_benchmark_bitcoin_otc.yaml",
    "enron_temporal": "experiments/configs/exp3/query_benchmark_enron_temporal.yaml",
    "ogbl_collab": "experiments/configs/exp3/query_benchmark_ogbl_collab.yaml",
}

DEFAULT_Q2_PATHS = "scan_factor_only,exact_index,materialized_index"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-seed Q2 uncertainty support.")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(DATASET_CONFIGS))
    parser.add_argument("--seeds", default="2026,2027,2028,2029,2030,2031,2032,2033,2034,2035")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-job", type=int, default=1)
    parser.add_argument("--num-q2", type=int, default=1000)
    parser.add_argument("--q2-repeats", type=int, default=50)
    parser.add_argument("--q2-warmup", type=int, default=3)
    parser.add_argument(
        "--q2-paths",
        default=DEFAULT_Q2_PATHS,
        help="Comma-separated Q2 serving paths for the uncertainty runs.",
    )
    parser.add_argument("--max-nodes", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def format_q2_paths(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        return stripped
    return "[" + ",".join(split_csv(stripped)) + "]"


def build_command(
    *,
    dataset: str,
    config: str,
    seed: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "scripts/exp3/run_query_benchmark.py",
        "--config",
        config,
        "--out-dir",
        str(out_dir),
        "--save-q2-latency-samples",
        "--inherit-compressor-seed",
        "--set",
        f"random_seed={seed}",
        "--set",
        "materialized_index.top_l=10",
        "--set",
        "workload.num_q1=0",
        "--set",
        f"workload.num_q2={args.num_q2}",
        "--set",
        "workload.num_q3=0",
        "--set",
        "workload.num_q4=0",
        "--set",
        "query_paths.q1=[]",
        "--set",
        f"query_paths.q2={format_q2_paths(args.q2_paths)}",
        "--set",
        "query_paths.q4=[]",
        "--set",
        f"timing.q2_batch_warmup_runs={args.q2_warmup}",
        "--set",
        f"timing.q2_batch_repeats={args.q2_repeats}",
    ]
    if args.max_nodes > 0:
        command.extend(["--set", f"dataset.max_nodes={args.max_nodes}"])
    if args.rank > 0:
        command.extend(["--set", f"compressor.rank={args.rank}"])
    return command


def run_one(dataset: str, seed: int, args: argparse.Namespace) -> int:
    config = DATASET_CONFIGS[dataset]
    run_root = resolve_path(args.run_root)
    out_dir = run_root / "cpu" / "exp3" / "q2_uncertainty" / dataset / f"seed{seed}"
    log_dir = run_root / "logs"
    log_file = log_dir / f"q2_uncertainty_{dataset}_seed{seed}.log"
    command = build_command(dataset=dataset, config=config, seed=seed, out_dir=out_dir, args=args)
    display = subprocess.list2cmdline(command) if os.name == "nt" else " ".join(command)
    print(f"[q2-uncertainty] {dataset} seed={seed}: {display}")
    if args.dry_run:
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = str(max(1, args.threads_per_job))
    env.setdefault("OMP_DYNAMIC", "FALSE")
    env.setdefault("MKL_DYNAMIC", "FALSE")
    env.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    env.setdefault("MALLOC_ARENA_MAX", "2")
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    with log_file.open("w", encoding="utf-8", newline="") as log:
        log.write(f"$ {display}\n\n")
        log.flush()
        proc = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    return int(proc.returncode)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be >= 1")
    datasets = split_csv(args.datasets)
    unknown = sorted(set(datasets) - set(DATASET_CONFIGS))
    if unknown:
        raise ValueError(f"unknown dataset(s): {', '.join(unknown)}")
    seeds = [int(seed) for seed in split_csv(args.seeds)]

    failures: list[tuple[str, int, int]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_one, dataset, seed, args): (dataset, seed)
            for seed in seeds
            for dataset in datasets
        }
        for future in as_completed(futures):
            dataset, seed = futures[future]
            returncode = future.result()
            if returncode != 0:
                failures.append((dataset, seed, returncode))

    if failures:
        for dataset, seed, returncode in failures:
            print(f"[q2-uncertainty][failed] {dataset} seed={seed} returncode={returncode}")
        return 1

    if args.dry_run:
        print("[q2-uncertainty] dry-run: analysis skipped")
        return 0

    analysis_dir = resolve_path(args.run_root) / "analysis" / "q2_uncertainty"
    subprocess.run(
        [
            sys.executable,
            "scripts/analysis/analyze_q2_uncertainty.py",
            "--run-root",
            str(resolve_path(args.run_root) / "cpu" / "exp3" / "q2_uncertainty"),
            "--out-dir",
            str(analysis_dir),
        ],
        cwd=ROOT,
        check=True,
    )
    print(f"[q2-uncertainty] analysis: {analysis_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
