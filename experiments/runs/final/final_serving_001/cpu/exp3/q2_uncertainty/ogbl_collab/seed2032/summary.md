# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005006 ms/query, p95 0.005897 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1808.197914 ms/query, p95 3132.341845 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.111569 | 0.114823 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0195 | 1 | nan | 1 | 0.0302838 | 0.0297224 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0195 | 1 | nan | 1.4236 | 0.0212727 | 0.0223918 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0195 | 1 | nan | 6.04894 | 0.00500647 | 0.00589655 | 10080000 | 5.06855 |
