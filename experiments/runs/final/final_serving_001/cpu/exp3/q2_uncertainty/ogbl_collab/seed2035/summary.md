# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005086 ms/query, p95 0.005670 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.031680 ms/query, p95 0.034112 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.11562 | 0.129799 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0197 | 1 | nan | 1 | 0.0329344 | 0.0389624 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0197 | 1 | nan | 1.49371 | 0.0220487 | 0.0275612 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0197 | 1 | nan | 6.47588 | 0.0050857 | 0.00567036 | 10080000 | 5.06855 |
