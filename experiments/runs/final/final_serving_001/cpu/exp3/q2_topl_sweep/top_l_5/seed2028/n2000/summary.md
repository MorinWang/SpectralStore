# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004641 ms/query, p95 0.004903 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 5.898320 ms/query, p95 7.172813 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0543492 | 0.0614719 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | nan | 1 | 0.100165 | 0.0338797 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.003 | 0.5 | nan | 21.5824 | 0.00464105 | 0.00490282 | 1600000 | 0.0175799 |
