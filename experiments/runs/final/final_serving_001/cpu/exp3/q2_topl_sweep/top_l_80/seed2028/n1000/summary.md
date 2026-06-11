# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005674 ms/query, p95 0.006406 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.660089 ms/query, p95 2.020116 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0498616 | 0.051905 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | nan | 1 | 0.0297445 | 0.0313869 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0317 | 1 | nan | 5.24225 | 0.00567399 | 0.0064062 | 12800000 | 0.567057 |
