# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005280 ms/query, p95 0.005979 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.447050 ms/query, p95 1.797942 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.047366 | 0.0510456 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | nan | 1 | 0.0963924 | 0.0296213 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0317 | 1 | nan | 18.255 | 0.00528034 | 0.00597893 | 1600000 | 0.0708822 |
