# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 120, time steps 63
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004063 ms/query, p95 0.004063 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.123467 ms/query, p95 0.137826 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0763291 | 0.0928756 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.345 | nan | 3.48957 | 0.00531245 | 0.00531245 | 907200 | 13.768 |
| `spectralstore_unified` | `scan_factor_only` | 0.345 | 1 | nan | 1 | 0.0185382 | 0.0263836 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.345 | 1 | nan | 0.604628 | 0.0306604 | 0.0306604 | 2880 | 0.0437079 |
| `spectralstore_unified` | `materialized_index` | 0.345 | 1 | nan | 4.56311 | 0.00406262 | 0.00406262 | 604800 | 9.17866 |
