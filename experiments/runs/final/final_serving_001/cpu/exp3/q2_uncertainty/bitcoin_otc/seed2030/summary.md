# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006080 ms/query, p95 0.009153 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.310931 ms/query, p95 15.282685 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0791317 | 0.0870455 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0209 | 1 | nan | 1 | 0.0277675 | 0.0299271 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0209 | 1 | nan | 1.68695 | 0.0164601 | 0.0210749 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0209 | 1 | nan | 4.56716 | 0.00607982 | 0.00915287 | 5040000 | 10.6348 |
