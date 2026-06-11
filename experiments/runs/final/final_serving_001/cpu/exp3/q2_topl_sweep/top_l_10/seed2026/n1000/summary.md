# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005749 ms/query, p95 0.006114 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.605761 ms/query, p95 2.353694 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0572462 | 0.0598406 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | nan | 1 | 0.0298145 | 0.0309784 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | nan | 5.18586 | 0.00574918 | 0.00611436 | 1600000 | 0.0708759 |
