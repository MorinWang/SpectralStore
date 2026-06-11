from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from spectralstore.evaluation import load_experiment_config, write_experiment_outputs  # noqa: E402
from spectralstore.experiments.ablation import metrics_json, run_ablation, write_outputs  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 7 component ablations.")
    parser.add_argument("--config", required=True, help="Path to Exp7 YAML config.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    started = time.perf_counter()
    config = load_experiment_config(args.config, args.overrides)
    out_dir = Path(args.out_dir or config.get("output_dir", "experiments/runs/manual/exp7/ablation"))
    result = run_ablation(config)

    write_outputs(out_dir, result)
    write_experiment_outputs(
        out_dir=out_dir,
        metrics=result["metrics"],
        summary=result["summary_markdown"],
        config_path=args.config,
        config=config,
        started_at=started,
    )
    print(f"wrote {out_dir / 'ablation_raw.csv'}")
    print(f"wrote {out_dir / 'ablation_summary.csv'}")
    print(f"wrote {out_dir / 'component_effects.csv'}")
    print(f"wrote {out_dir / 'metrics.json'}")
    print(f"wrote {out_dir / 'summary.md'}")
    print(metrics_json(result))


if __name__ == "__main__":
    main()
