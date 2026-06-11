# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005755 ms/query, p95 0.006459 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.535038 ms/query, p95 1.979546 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.047536 | 0.0525692 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | nan | 1 | 0.0928822 | 0.0293152 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | nan | 16.1384 | 0.00575537 | 0.00645923 | 3200000 | 0.141752 |
