# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005309 ms/query, p95 0.006029 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 5.417949 ms/query, p95 5.886420 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0599511 | 0.0703832 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | nan | 1 | 0.0243561 | 0.0326099 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0073 | 1 | nan | 4.58759 | 0.00530912 | 0.00602919 | 6400000 | 0.0703195 |
