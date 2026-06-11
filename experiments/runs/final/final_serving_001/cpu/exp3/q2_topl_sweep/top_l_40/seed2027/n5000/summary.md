# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005152 ms/query, p95 0.005955 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 43.175787 ms/query, p95 63.626530 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0963511 | 0.0635695 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | nan | 1 | 0.113804 | 0.0576042 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | nan | 22.0899 | 0.00515185 | 0.00595467 | 32000000 | 0.0562594 |
