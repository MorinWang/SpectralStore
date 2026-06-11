# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.003747 ms/query, p95 0.004240 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.474235 ms/query, p95 1.741541 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0539473 | 0.0635795 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0275 | 1 | nan | 1 | 0.029468 | 0.0305815 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0132 | 0.5 | nan | 7.86423 | 0.00374709 | 0.00424038 | 800000 | 0.0353958 |
