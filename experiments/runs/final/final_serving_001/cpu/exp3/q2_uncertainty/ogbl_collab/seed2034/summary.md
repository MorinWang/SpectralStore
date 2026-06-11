# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005115 ms/query, p95 0.006048 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.038904 ms/query, p95 0.048280 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.114806 | 0.130937 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0196 | 1 | nan | 1 | 0.0320427 | 0.0313066 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0196 | 1 | nan | 1.3983 | 0.0229155 | 0.0264121 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0196 | 1 | nan | 6.26498 | 0.00511457 | 0.00604788 | 10080000 | 5.06855 |
