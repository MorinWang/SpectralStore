# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005794 ms/query, p95 0.006376 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.491376 ms/query, p95 2.141372 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0473514 | 0.0510827 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | nan | 1 | 0.100747 | 0.0435414 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | nan | 17.3873 | 0.0057943 | 0.00637581 | 6400000 | 0.283504 |
