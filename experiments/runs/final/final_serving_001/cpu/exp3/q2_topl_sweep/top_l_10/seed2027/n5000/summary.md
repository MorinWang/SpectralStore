# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005218 ms/query, p95 0.006084 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 39.846103 ms/query, p95 62.851090 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0585216 | 0.0624754 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | nan | 1 | 0.12379 | 0.0424314 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | nan | 23.7248 | 0.00521774 | 0.00608433 | 8000000 | 0.0140649 |
