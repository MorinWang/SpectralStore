# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005435 ms/query, p95 0.005816 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 54.489681 ms/query, p95 88.567958 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0666638 | 0.0719488 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | nan | 1 | 0.130327 | 0.057273 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0018 | 0.5 | nan | 23.9813 | 0.00543454 | 0.00581606 | 4000000 | 0.00703243 |
