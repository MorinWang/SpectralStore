# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `raw_sparse` / `raw_materialized_top10`, mean 0.005064 ms/query, p95 0.007489 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.805157 ms/query, p95 5.402334 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0629166 | 0.063671 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.0068 | nan | 3.73383 | 0.00506365 | 0.00748928 | 7560000 | 17.2319 |
| `spectralstore_unified` | `scan_factor_only` | 0.0068 | 1 | nan | 1 | 0.0189068 | 0.0193648 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0068 | 1 | nan | 1.21108 | 0.0156115 | 0.0579006 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.0068 | 1 | nan | 3.2108 | 0.0058885 | 0.00750106 | 5040000 | 11.488 |
