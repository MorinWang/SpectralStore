# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005178 ms/query, p95 0.007324 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.724754 ms/query, p95 9.332198 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0726976 | 0.0739446 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0233 | 1 | nan | 1 | 0.0383827 | 0.0450626 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0233 | 1 | nan | 1.80769 | 0.021233 | 0.0226712 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0233 | 1 | nan | 7.412 | 0.00517846 | 0.00732397 | 5040000 | 10.6348 |
