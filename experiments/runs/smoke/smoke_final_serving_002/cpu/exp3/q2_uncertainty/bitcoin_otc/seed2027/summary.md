# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.007564 ms/query, p95 0.007564 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.713006 ms/query, p95 5.600837 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0676529 | 0.07823 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.125 | 1 | 0.95 | 1 | 0.0363655 | 0.0458948 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.125 | 1 | 0.95 | 0.599019 | 0.0607084 | 0.0607084 | 24000 | 0.0506419 |
| `spectralstore_unified` | `ann_index` | 0.125 | 0.95 | 0.9 | 0.754116 | 0.0482228 | 0.0482228 | 48072 | 0.101436 |
| `spectralstore_unified` | `pq_index` | 0.085 | 0.7 | 0.65 | 0.481888 | 0.0754647 | 0.0754647 | 4204 | 0.00887077 |
| `spectralstore_unified` | `ivfpq_index` | 0.125 | 0.99 | 0.94 | 0.36185 | 0.100499 | 0.100499 | 12852 | 0.0271187 |
| `spectralstore_unified` | `materialized_index` | 0.125 | 1 | 0.95 | 4.8077 | 0.00756402 | 0.00756402 | 5040000 | 10.6348 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.125 | 0.95 | 1 | 0.0441156 | 0.824325 | 0.824325 | 24000 | 0.0506419 |
