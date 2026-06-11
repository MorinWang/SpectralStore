# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 1000, time steps 54
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `raw_sparse` / `raw_materialized_top10`, mean 0.004253 ms/query, p95 0.004253 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.686392 ms/query, p95 4.575622 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0660395 | 0.07245 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.8 | nan | 8.34339 | 0.00425261 | 0.00425261 | 6480000 | 2.69249 |
| `spectralstore_unified` | `scan_factor_only` | 0.8 | 1 | nan | 1 | 0.0354812 | 0.0440001 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.8 | 1 | nan | 0.576449 | 0.0615513 | 0.0615513 | 24000 | 0.00997218 |
| `spectralstore_unified` | `materialized_index` | 0.8 | 1 | nan | 7.48421 | 0.0047408 | 0.0047408 | 4320000 | 1.79499 |
