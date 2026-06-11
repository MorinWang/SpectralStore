# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006282 ms/query, p95 0.008603 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 56.603249 ms/query, p95 88.671146 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.118628 | 0.0835314 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | nan | 1 | 0.124834 | 0.0551509 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | nan | 19.8725 | 0.00628176 | 0.00860343 | 64000000 | 0.112519 |
