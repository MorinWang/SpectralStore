# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004347 ms/query, p95 0.004427 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 57.527366 ms/query, p95 85.815202 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.062442 | 0.0673719 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | nan | 1 | 0.116778 | 0.0559039 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0011 | 0.5 | nan | 26.8649 | 0.00434686 | 0.00442661 | 4000000 | 0.00713601 |
