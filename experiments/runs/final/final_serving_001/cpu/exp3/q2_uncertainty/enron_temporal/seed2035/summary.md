# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005183 ms/query, p95 0.006011 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 19.976380 ms/query, p95 52.801172 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.148521 | 0.161314 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9462 | 1 | nan | 1 | 0.0880847 | 0.093901 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9462 | 1 | nan | 1.05553 | 0.0834509 | 0.092985 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9462 | 1 | nan | 16.9948 | 0.00518304 | 0.00601113 | 13200000 | 2.8671 |
