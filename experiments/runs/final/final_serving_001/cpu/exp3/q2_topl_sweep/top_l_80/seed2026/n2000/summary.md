# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005267 ms/query, p95 0.006188 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 9.459317 ms/query, p95 12.660139 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0630946 | 0.0716032 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | nan | 1 | 0.11206 | 0.0978591 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | nan | 21.2759 | 0.00526697 | 0.00618792 | 25600000 | 0.283033 |
