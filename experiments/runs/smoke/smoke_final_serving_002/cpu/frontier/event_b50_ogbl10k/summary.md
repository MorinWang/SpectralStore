# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 120, time steps 34
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004693 ms/query, p95 0.004693 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.134454 ms/query, p95 0.162492 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spectralstore_unified` | `scan_factor_only` | 0.045 | 1 | 0.95 | 1 | 0.0206374 | 0.0262406 | 0 | 0 |
| `spectralstore_unified` | `scan_residual` | 0.095 | 0.95 | 1 | 0.183735 | 0.112322 | 0.125507 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.045 | 1 | 0.95 | 4.39789 | 0.00469256 | 0.00469256 | 326400 | 5.07715 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.095 | 0.95 | 1 | 0.128512 | 0.160587 | 0.160587 | 2880 | 0.0447984 |
| `spectralstore_unified` | `semantic_observed_event` | 0.095 | 0.95 | 1 | 0.11871 | 0.173847 | 0.173847 | 2880 | 0.0447984 |
