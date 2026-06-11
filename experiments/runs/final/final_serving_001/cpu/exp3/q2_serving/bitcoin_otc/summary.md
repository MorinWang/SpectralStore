# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `raw_sparse` / `raw_materialized_top10`, mean 0.005091 ms/query, p95 0.008112 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.176752 ms/query, p95 10.820529 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0618331 | 0.0634169 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.0176 | nan | 3.80904 | 0.00509097 | 0.00811229 | 7560000 | 15.9522 |
| `spectralstore_unified` | `scan_factor_only` | 0.0176 | 1 | nan | 1 | 0.0193917 | 0.020026 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0176 | 1 | nan | 1.42143 | 0.0136424 | 0.0505768 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0176 | 1 | nan | 3.53966 | 0.00547841 | 0.00681364 | 5040000 | 10.6348 |
