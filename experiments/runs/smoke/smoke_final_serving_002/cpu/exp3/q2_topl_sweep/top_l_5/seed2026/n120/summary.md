# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 120, time steps 5
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005359 ms/query, p95 0.005359 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.205367 ms/query, p95 0.209604 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0912974 | 0.112536 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.16 | 1 | nan | 1 | 0.0280533 | 0.0388002 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.08 | 0.5 | nan | 5.2346 | 0.0053592 | 0.0053592 | 24000 | 0.247229 |
