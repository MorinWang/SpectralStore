# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006757 ms/query, p95 0.007676 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 51.982644 ms/query, p95 88.283388 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0812954 | 0.0868484 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | nan | 1 | 0.10242 | 0.0540156 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | nan | 15.1567 | 0.00675743 | 0.00767649 | 16000000 | 0.0281297 |
