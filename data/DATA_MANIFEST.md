# Data Manifest

This repository keeps large raw data outside Git. Before running smoke or full
reproduction suites, place the required files in the paths below or generate
them with the documented data scripts.

| Dataset | Required path | Preparation policy |
| --- | --- | --- |
| Bitcoin-Alpha | `data/raw/soc-sign-bitcoinalpha.csv.gz` | Downloaded automatically from SNAP during explicit data preparation when missing. |
| Bitcoin-OTC | `data/raw/soc-sign-bitcoinotc.csv.gz` | Downloaded automatically from SNAP during explicit data preparation when missing. |
| Enron temporal | `data/raw/enron_temporal_edges.csv` | Provide this derived edge list directly, or place an Enron email CSV at `data/raw/enron/emails.csv` and run the documented conversion script. |
| OGBL-Collab | `data/ogb/ogbl_collab/` | Downloaded through the official OGB loader during explicit data preparation when missing. |

Validation command:

```bash
python scripts/data/prepare_artifact_data.py --check-only
```

Smoke and pilot outputs must stay under `experiments/runs/`. Curated result
directories under `experiments/results/` are produced only after local audit and
promotion.
