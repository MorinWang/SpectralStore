# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005166 ms/query, p95 0.006996 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 17.667963 ms/query, p95 47.000853 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.112781 | 0.120307 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9577 | 1 | nan | 1 | 0.0892032 | 0.102286 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9577 | 1 | nan | 1.01495 | 0.087889 | 0.0971527 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9577 | 1 | nan | 17.2672 | 0.00516604 | 0.00699557 | 13200000 | 2.8671 |
