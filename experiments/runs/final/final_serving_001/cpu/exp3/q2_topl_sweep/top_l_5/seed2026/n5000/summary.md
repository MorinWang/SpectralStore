# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.003805 ms/query, p95 0.004248 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 51.802470 ms/query, p95 68.968166 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.10034 | 0.0630412 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | nan | 1 | 0.124435 | 0.0555893 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0016 | 0.5 | nan | 32.7008 | 0.00380524 | 0.00424831 | 4000000 | 0.00711326 |
