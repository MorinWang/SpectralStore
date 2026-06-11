# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 120, time steps 55
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004906 ms/query, p95 0.004906 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.123276 ms/query, p95 0.134768 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0461312 | 0.0552485 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.255 | nan | 5.19983 | 0.0126816 | 0.0126816 | 792000 | 12.9378 |
| `spectralstore_unified` | `scan_factor_only` | 0.255 | 1 | nan | 1 | 0.0659423 | 0.0959098 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.255 | 1 | nan | 1.52246 | 0.043313 | 0.043313 | 2880 | 0.0470465 |
| `spectralstore_unified` | `materialized_index` | 0.255 | 1 | nan | 13.4411 | 0.00490602 | 0.00490602 | 528000 | 8.6252 |
