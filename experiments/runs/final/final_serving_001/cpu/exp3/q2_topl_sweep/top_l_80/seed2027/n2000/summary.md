# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005362 ms/query, p95 0.006130 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 8.291119 ms/query, p95 12.340026 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0767766 | 0.0932589 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | nan | 1 | 0.0261901 | 0.0296222 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0169 | 1 | nan | 4.88412 | 0.0053623 | 0.00612974 | 25600000 | 0.284929 |
