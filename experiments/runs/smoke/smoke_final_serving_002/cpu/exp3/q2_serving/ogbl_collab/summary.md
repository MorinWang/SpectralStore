# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 120, time steps 34
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005612 ms/query, p95 0.005612 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.153399 ms/query, p95 3.958851 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0480078 | 0.0576617 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.045 | nan | 3.65648 | 0.00592656 | 0.00592656 | 489600 | 7.61573 |
| `spectralstore_unified` | `scan_factor_only` | 0.045 | 1 | nan | 1 | 0.0216704 | 0.0286836 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.045 | 1 | nan | 0.545948 | 0.0396932 | 0.0396932 | 2880 | 0.0447984 |
| `spectralstore_unified` | `materialized_index` | 0.045 | 1 | nan | 3.86121 | 0.00561234 | 0.00561234 | 326400 | 5.07715 |
