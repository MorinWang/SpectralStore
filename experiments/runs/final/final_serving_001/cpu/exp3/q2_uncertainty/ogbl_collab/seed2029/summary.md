# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005479 ms/query, p95 0.007491 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.036756 ms/query, p95 0.044422 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.123401 | 0.134088 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0227 | 1 | nan | 1 | 0.031346 | 0.0307636 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0227 | 1 | nan | 1.34778 | 0.0232575 | 0.024639 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0227 | 1 | nan | 5.72106 | 0.00547905 | 0.0074912 | 10080000 | 5.06855 |
