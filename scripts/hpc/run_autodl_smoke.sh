#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

RUN_ID="${RUN_ID:-autodl_smoke_$(date -u +%Y%m%dT%H%M%SZ)}"
WORKERS="${WORKERS:-1}"
THREADS_PER_JOB="${THREADS_PER_JOB:-1}"
RAM_LIMIT_GIB="${RAM_LIMIT_GIB:-0}"

python scripts/hpc/preflight_autodl.py \
  --suite experiments/suites/autodl_smoke.yaml \
  --report "experiments/runs/preflight/${RUN_ID}.json"

python scripts/run_experiment_suite.py \
  --suite experiments/suites/autodl_smoke.yaml \
  --run-id "$RUN_ID" \
  --machine cpu \
  --workers "$WORKERS" \
  --threads-per-job "$THREADS_PER_JOB" \
  --ram-limit-gib "$RAM_LIMIT_GIB"

python scripts/analysis/audit_run_bundles.py \
  --runs-dir experiments/runs/autodl_smoke \
  --require "$RUN_ID"
