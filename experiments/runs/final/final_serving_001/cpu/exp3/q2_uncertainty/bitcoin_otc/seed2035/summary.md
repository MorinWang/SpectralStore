# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005108 ms/query, p95 0.006462 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.954160 ms/query, p95 8.855040 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.107567 | 0.117858 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0215 | 1 | nan | 1 | 0.0280825 | 0.0393532 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0215 | 1 | nan | 2.08374 | 0.013477 | 0.0157984 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0215 | 1 | nan | 5.498 | 0.00510776 | 0.0064619 | 5040000 | 10.6348 |
