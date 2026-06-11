# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005237 ms/query, p95 0.005976 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 5.862760 ms/query, p95 8.825652 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0545889 | 0.0554603 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | nan | 1 | 0.0271657 | 0.0280177 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | nan | 5.18715 | 0.00523712 | 0.00597622 | 12800000 | 0.141516 |
