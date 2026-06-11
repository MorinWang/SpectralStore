# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.009319 ms/query, p95 0.009967 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 9.369970 ms/query, p95 10.388905 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0594286 | 0.0622261 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | nan | 1 | 0.0420277 | 0.0446631 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | nan | 4.51012 | 0.00931853 | 0.0099668 | 3200000 | 0.0353791 |
