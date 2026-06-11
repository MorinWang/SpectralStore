# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006892 ms/query, p95 0.008398 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.099163 ms/query, p95 7.132476 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0866853 | 0.111048 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.005 | 1 | nan | 1 | 0.105712 | 0.02752 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.005 | 1 | nan | 6.70243 | 0.0157722 | 0.0181726 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.005 | 1 | nan | 15.3387 | 0.00689184 | 0.0083982 | 5040000 | 11.488 |
