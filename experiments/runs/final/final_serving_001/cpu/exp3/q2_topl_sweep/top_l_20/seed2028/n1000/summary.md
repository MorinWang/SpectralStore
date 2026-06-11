# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005245 ms/query, p95 0.006161 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.692397 ms/query, p95 2.065912 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0559585 | 0.0664055 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | nan | 1 | 0.0270439 | 0.0287188 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0317 | 1 | nan | 5.15602 | 0.0052451 | 0.00616079 | 3200000 | 0.141764 |
