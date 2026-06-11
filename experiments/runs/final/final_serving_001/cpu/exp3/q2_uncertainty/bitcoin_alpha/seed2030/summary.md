# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005812 ms/query, p95 0.006752 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.847418 ms/query, p95 4.475081 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.106028 | 0.115294 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0091 | 1 | nan | 1 | 0.097353 | 0.0278112 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0091 | 1 | nan | 6.21178 | 0.0156723 | 0.0186899 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.0091 | 1 | nan | 16.7504 | 0.00581197 | 0.00675249 | 5040000 | 11.488 |
