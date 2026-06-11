# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005259 ms/query, p95 0.006172 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 46.970024 ms/query, p95 85.708988 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0586508 | 0.0615522 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | nan | 1 | 0.0971695 | 0.0445027 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | nan | 18.476 | 0.00525923 | 0.00617216 | 8000000 | 0.014272 |
