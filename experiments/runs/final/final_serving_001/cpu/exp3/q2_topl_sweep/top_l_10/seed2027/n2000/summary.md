# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006194 ms/query, p95 0.007055 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 8.729442 ms/query, p95 12.334831 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.073054 | 0.0744969 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | nan | 1 | 0.0296364 | 0.0335325 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0169 | 1 | nan | 4.7849 | 0.00619374 | 0.00705476 | 3200000 | 0.0356162 |
