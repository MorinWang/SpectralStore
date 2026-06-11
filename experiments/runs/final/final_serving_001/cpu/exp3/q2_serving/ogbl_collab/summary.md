# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005342 ms/query, p95 0.007391 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.034978 ms/query, p95 0.043717 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.126898 | 0.156703 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.0188 | nan | 5.33062 | 0.00543735 | 0.00714569 | 15120000 | 7.60282 |
| `spectralstore_unified` | `scan_factor_only` | 0.0188 | 1 | nan | 1 | 0.0289844 | 0.0310356 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0188 | 1 | nan | 1.25483 | 0.0230983 | 0.0289504 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0188 | 1 | nan | 5.42619 | 0.00534158 | 0.00739114 | 10080000 | 5.06855 |
