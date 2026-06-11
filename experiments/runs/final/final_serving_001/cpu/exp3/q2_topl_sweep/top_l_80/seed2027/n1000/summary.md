# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005426 ms/query, p95 0.006277 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.604046 ms/query, p95 1.888476 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.062261 | 0.0717517 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0275 | 1 | nan | 1 | 0.0274047 | 0.0299107 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0275 | 1 | nan | 5.05031 | 0.00542633 | 0.00627673 | 12800000 | 0.566333 |
