# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006426 ms/query, p95 0.007205 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.465826 ms/query, p95 1.919665 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0654 | 0.0704546 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | nan | 1 | 0.146279 | 0.0302371 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | nan | 22.7639 | 0.00642591 | 0.00720506 | 12800000 | 0.567007 |
