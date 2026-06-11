# SpectralStore

SpectralStore is a research prototype for compressed temporal graph storage and
query serving. This repository contains the implementation, experiment
configurations, and reproducibility scripts needed to regenerate the artifact
figures, tables, trace CSV files, and LaTeX snippets from source.

The artifact workflow is smoke-first. A small smoke suite checks the full
pipeline before the final suite is run.

## 1. Install Dependencies

Reference environment:

```text
Ubuntu 22.04
Python 3.12
PyTorch 2.8.0
CUDA 12.8
```

The artifact suites run on CPU. PyTorch is required by OGB data loading, but it
is intentionally not installed by `requirements.txt`; use an existing PyTorch
installation or install the PyTorch build appropriate for the target machine.
The reproduction wrapper disables GPU use by default.

Use any Python 3.12 environment managed by the target system, such as a system
Python, Conda environment, container image, or site-managed environment. Then
install the non-PyTorch artifact dependencies from the repository root:

```bash
python --version
python - <<'PY'
import torch
print(torch.__version__)
print(torch.version.cuda)
PY
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

For a reference Linux environment without PyTorch already installed, install the
PyTorch 2.8.0 CUDA 12.8 wheels from the official PyTorch index before running
the commands above. For CPU-only local smoke checks, install a CPU-compatible
PyTorch build for the active environment instead.

For local Windows smoke checks, use an existing Python 3.12 environment and run:

```powershell
python --version
python -c "import torch; print(torch.__version__); print(torch.version.cuda)"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## 2. Check Dataset Status

Run a check-only pass first:

```bash
python scripts/data/prepare_artifact_data.py --check-only
```

The command reports whether each required dataset is present and what action is
needed for missing inputs.

Expected local paths:

```text
data/raw/soc-sign-bitcoinalpha.csv.gz
data/raw/soc-sign-bitcoinotc.csv.gz
data/raw/enron_temporal_edges.csv
data/ogb/ogbl_collab/
```

## 3. Download Automatically Available Datasets

Run:

```bash
python scripts/data/prepare_artifact_data.py
```

The script checks existing files before downloading. It downloads only missing
datasets that are available through programmatic public sources:

```text
SNAP Bitcoin-Alpha  -> data/raw/soc-sign-bitcoinalpha.csv.gz
SNAP Bitcoin-OTC    -> data/raw/soc-sign-bitcoinotc.csv.gz
OGBL-Collab         -> data/ogb/ogbl_collab/
```

The SNAP files are fetched from:

```text
https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz
https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz
```

OGBL-Collab is fetched through the official `ogb` package. The dataset is listed
on the Open Graph Benchmark link-prediction page:

```text
https://ogb.stanford.edu/docs/linkprop/#ogbl-collab
```

## 4. Manual Dataset Acquisition When Network Access Is Restricted

If automated access to a public dataset source is unavailable because of local
network policy, firewall rules, or service-side access limits, download the data
manually on a machine with access and place it at the expected path.

Manual placement paths:

```text
SNAP Bitcoin-Alpha:
  data/raw/soc-sign-bitcoinalpha.csv.gz

SNAP Bitcoin-OTC:
  data/raw/soc-sign-bitcoinotc.csv.gz

OGBL-Collab:
  data/ogb/ogbl_collab/
```

For OGBL-Collab, the safest manual route is to run the official OGB loader on a
network-enabled machine, then copy the generated `ogbl_collab` directory into
`data/ogb/`.

The Enron input is not force-downloaded by the script. Provide either a prepared
temporal edge file:

```text
data/raw/enron_temporal_edges.csv
```

or an Enron email CSV:

```text
data/raw/enron/emails.csv
```

The conversion script expects the Enron CSV to contain `file` and `message`
columns. A common public CSV distribution is the Kaggle Enron Email Dataset:

```text
https://www.kaggle.com/datasets/wcukierski/enron-email-dataset
```

The original CMU Enron corpus page is:

```text
https://www.cs.cmu.edu/~enron/
```

If using another public Enron distribution, convert it to either
`data/raw/enron/emails.csv` with compatible `file,message` columns or directly to
the temporal edge schema below.

## 5. Process Data

After manual placement or automatic download, run:

```bash
python scripts/data/prepare_artifact_data.py
```

If `data/raw/enron_temporal_edges.csv` already exists, it is used directly. If
`data/raw/enron/emails.csv` exists, the script converts it to temporal edges.

The expected temporal edge schema is:

```csv
source,target,timestamp,weight
```

The Enron conversion can also be run explicitly:

```bash
python scripts/data/build_enron_temporal_edges_from_emails.py \
  --input data/raw/enron/emails.csv \
  --output data/raw/enron_temporal_edges.csv
```

Re-run the check-only command after processing:

```bash
python scripts/data/prepare_artifact_data.py --check-only
```

## 6. Inspect the Experiment Plan

Before running experiments, inspect the complete execution plan:

```bash
python scripts/reproduce_artifact_package.py --dry-run
```

The dry run prints the resource plan and the commands that would be executed.

## 7. Run the Smoke Pipeline

Run:

```bash
python scripts/reproduce_artifact_package.py --smoke-only --run-id smoke_check_001
```

The smoke pipeline runs small versions of all artifact modules and exercises the
same result-promotion and package-generation path as the final pipeline.

Smoke outputs:

```text
experiments/runs/smoke/smoke_check_001/
experiments/results/artifact_smoke/smoke_check_001/
experiments/artifact_package_smoke/smoke_check_001/
```

Proceed to the final suite only after the smoke run succeeds.

## 8. Run the Final Pipeline

Run the full final suite:

```bash
python scripts/reproduce_artifact_package.py --run-id artifact_final_001
```

The wrapper performs:

```text
data preparation
smoke suite
final suite
result promotion
artifact package generation
```

To skip smoke after a successful prior smoke run:

```bash
python scripts/reproduce_artifact_package.py \
  --skip-smoke \
  --run-id artifact_final_001
```

To set explicit CPU/RAM limits:

```bash
python scripts/reproduce_artifact_package.py \
  --run-id artifact_final_001 \
  --workers 4 \
  --threads-per-job 8 \
  --ram-safety-factor 0.75
```

The wrapper prints the CPU/RAM plan before execution, sets BLAS/OpenMP thread
limits, and records task status and peak RSS samples.

## 9. Locate Raw Outputs

For `--run-id artifact_final_001`, raw final outputs are written to:

```text
experiments/runs/final/artifact_final_001/
```

Important files include:

```text
status.csv       Task status, timing, and memory information.
commands.jsonl   Commands issued by the suite runner.
logs/            Per-task logs.
cpu/             Raw experiment outputs.
analysis/        Raw analysis outputs.
```

Raw outputs are useful for auditing and debugging. They are not the final
organized artifact package.

## 10. Promote Raw Outputs to Stable Result Inputs

Promotion collects the raw final outputs into a stable intermediate result
directory used by the package builder. The full reproduction wrapper runs this
step automatically.

To run promotion manually:

```bash
python scripts/analysis/promote_final_artifact_results.py \
  --run-root experiments/runs/final/artifact_final_001 \
  --q2-uncertainty-run experiments/runs/final/artifact_final_001 \
  --out-root experiments/results/artifact_final/artifact_final_001 \
  --overwrite
```

Promoted outputs are written to:

```text
experiments/results/artifact_final/artifact_final_001/
```

This directory contains clean CSV inputs for final package generation.

## 11. Build the Final Artifact Package

The full reproduction wrapper also runs package generation automatically.

To build the package manually from promoted results:

```bash
python scripts/analysis/build_final_artifact_package.py \
  --final-results-root experiments/results/artifact_final/artifact_final_001 \
  --out-dir experiments/artifact_package_final
```

The final package contains organized tables, figures, trace CSV files, and LaTeX
snippets:

```text
experiments/artifact_package_final/
  README.md
  01_main_q2_serving/
  02_topl_choice/
  03_controlled_indexing/
  04_residual_diagnostic/
  05_build_amortization/
  06_appendix_sanity/
  trace/
  latex/
```

To keep one package per run:

```bash
python scripts/reproduce_artifact_package.py \
  --run-id artifact_final_001 \
  --run-specific-package
```

This writes:

```text
experiments/artifact_package_repro/artifact_final_001/
```

## 12. Artifact Suites

The public suite definitions are:

```text
experiments/suites/artifact_package_smoke_cpu.yaml
experiments/suites/artifact_package_final_cpu.yaml
```

Both suites cover the same experiment modules:

```text
Q2 real-graph serving
Q2 multi-seed uncertainty
Top-L sweep
Q3 controlled indexing
Q5 residual diagnostic
Exp6 build cost and amortization
Exp7 component sensitivity
result promotion
artifact package generation
```

## Repository Layout

```text
src/spectralstore/       Reusable package implementation.
scripts/                 Data, experiment, analysis, and reproduction entrypoints.
experiments/configs/     Experiment configurations.
experiments/suites/      Reproduction suite definitions.
experiments/runs/        Raw run outputs generated by reproduction.
experiments/results/     Promoted intermediate result files.
data/                    Local dataset location; large data files are not tracked.
```

Generated runs, promoted results, and artifact packages are ignored by Git. The
public repository tracks the implementation, configurations, suite definitions,
and documentation required to regenerate them.
