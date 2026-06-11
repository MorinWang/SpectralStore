# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005262 ms/query, p95 0.006407 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.034861 ms/query, p95 0.041774 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.117786 | 0.157815 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.017 | 1 | nan | 1 | 0.0315327 | 0.0305682 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.017 | 1 | nan | 1.38064 | 0.0228392 | 0.0240802 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.017 | 1 | nan | 5.9921 | 0.00526238 | 0.00640707 | 10080000 | 5.06855 |
