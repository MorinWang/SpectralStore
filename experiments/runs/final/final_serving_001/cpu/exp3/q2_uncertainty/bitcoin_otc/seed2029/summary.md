# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005046 ms/query, p95 0.006572 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.851898 ms/query, p95 10.667299 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0620571 | 0.0638107 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0209 | 1 | nan | 1 | 0.10472 | 0.0260223 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0209 | 1 | nan | 7.8544 | 0.0133327 | 0.0148143 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0209 | 1 | nan | 20.7551 | 0.00504554 | 0.00657154 | 5040000 | 10.6348 |
