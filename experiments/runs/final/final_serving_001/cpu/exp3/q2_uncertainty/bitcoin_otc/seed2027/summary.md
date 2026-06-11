# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005075 ms/query, p95 0.005953 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.772262 ms/query, p95 8.072329 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0648253 | 0.0863712 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0196 | 1 | nan | 1 | 0.0927034 | 0.0287415 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0196 | 1 | nan | 6.77612 | 0.0136809 | 0.0154005 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0196 | 1 | nan | 18.2668 | 0.00507498 | 0.0059534 | 5040000 | 10.6348 |
