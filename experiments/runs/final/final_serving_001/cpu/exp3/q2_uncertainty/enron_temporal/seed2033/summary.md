# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005113 ms/query, p95 0.006533 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 18.338573 ms/query, p95 50.488405 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.140369 | 0.155416 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9579 | 1 | nan | 1 | 0.0945268 | 0.120918 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9579 | 1 | nan | 1.1083 | 0.0852901 | 0.100529 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9579 | 1 | nan | 18.4882 | 0.00511281 | 0.00653264 | 13200000 | 2.8671 |
