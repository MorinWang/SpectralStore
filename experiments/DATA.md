# Artifact Data

The reproduction pipeline checks local data before downloading anything.

Expected inputs:

| Dataset | Local path | Preparation |
| --- | --- | --- |
| Bitcoin-Alpha | `data/raw/soc-sign-bitcoinalpha.csv.gz` | Auto-downloads from SNAP when missing. |
| Bitcoin-OTC | `data/raw/soc-sign-bitcoinotc.csv.gz` | Auto-downloads from SNAP when missing. |
| OGBL-Collab | `data/ogb/ogbl_collab/` | Auto-downloads through the official `ogb` package when missing. |
| Enron temporal edges | `data/raw/enron_temporal_edges.csv` | Use this file directly when present. |

The Enron temporal edge file must have:

```csv
source,target,timestamp,weight
```

If `data/raw/enron_temporal_edges.csv` is missing but
`data/raw/enron/emails.csv` exists, the preparation script converts it with:

```bash
python scripts/data/build_enron_temporal_edges_from_emails.py
```

If neither Enron file is present, obtain the Enron email CSV separately and put
it at `data/raw/enron/emails.csv`, or provide a ready temporal edge list at
`data/raw/enron_temporal_edges.csv`.
