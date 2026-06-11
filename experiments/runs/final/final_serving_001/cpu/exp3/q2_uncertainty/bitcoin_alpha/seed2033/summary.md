# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005908 ms/query, p95 0.007227 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.034951 ms/query, p95 6.024443 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0749539 | 0.0840124 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.006 | 1 | nan | 1 | 0.102487 | 0.0289483 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.006 | 1 | nan | 6.64196 | 0.0154302 | 0.0176467 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.006 | 1 | nan | 17.348 | 0.00590774 | 0.00722658 | 5040000 | 11.488 |
