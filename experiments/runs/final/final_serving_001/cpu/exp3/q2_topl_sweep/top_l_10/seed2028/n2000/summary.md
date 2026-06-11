# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005319 ms/query, p95 0.006104 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 5.561334 ms/query, p95 6.376199 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0545961 | 0.0552353 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | nan | 1 | 0.0267169 | 0.0335727 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0073 | 1 | nan | 5.02265 | 0.00531929 | 0.00610444 | 3200000 | 0.0351598 |
