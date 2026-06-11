# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005587 ms/query, p95 0.007167 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 60.267845 ms/query, p95 88.983110 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0970963 | 0.0616556 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | nan | 1 | 0.197805 | 0.0538906 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | nan | 35.4061 | 0.00558677 | 0.00716705 | 32000000 | 0.0570881 |
