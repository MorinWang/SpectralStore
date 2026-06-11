# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.007760 ms/query, p95 0.008554 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 52.285488 ms/query, p95 80.297299 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.155364 | 0.108681 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | nan | 1 | 0.160187 | 0.0487048 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | nan | 20.6416 | 0.00776038 | 0.00855381 | 64000000 | 0.114176 |
