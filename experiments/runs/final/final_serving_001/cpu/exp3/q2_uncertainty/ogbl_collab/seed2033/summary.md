# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005087 ms/query, p95 0.006083 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.037501 ms/query, p95 0.047396 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.11149 | 0.115263 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | nan | 1 | 0.0311949 | 0.0304207 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0224 | 1 | nan | 1.37856 | 0.0226287 | 0.0252707 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | nan | 6.13171 | 0.00508747 | 0.00608344 | 10080000 | 5.06855 |
