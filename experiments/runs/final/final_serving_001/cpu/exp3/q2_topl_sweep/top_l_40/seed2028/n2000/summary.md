# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005368 ms/query, p95 0.006278 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 5.543371 ms/query, p95 6.272029 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.054641 | 0.0615906 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | nan | 1 | 0.0959555 | 0.0380794 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0073 | 1 | nan | 17.8767 | 0.00536763 | 0.00627814 | 12800000 | 0.140639 |
