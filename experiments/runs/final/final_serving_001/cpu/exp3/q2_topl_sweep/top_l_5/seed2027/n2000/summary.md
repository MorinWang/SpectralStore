# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.003800 ms/query, p95 0.004288 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 6.162731 ms/query, p95 8.549531 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0702698 | 0.0735242 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | nan | 1 | 0.0255607 | 0.0274707 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0076 | 0.5 | nan | 6.72662 | 0.00379992 | 0.00428775 | 1600000 | 0.0178081 |
