# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005374 ms/query, p95 0.006215 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 6.165374 ms/query, p95 7.364094 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0620664 | 0.0695724 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | nan | 1 | 0.0246976 | 0.0288278 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | nan | 4.59563 | 0.00537414 | 0.00621489 | 6400000 | 0.0707581 |
