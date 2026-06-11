# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.003945 ms/query, p95 0.004204 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.646026 ms/query, p95 2.174631 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0500062 | 0.0574272 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | nan | 1 | 0.109251 | 0.0304583 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0101 | 0.5 | nan | 27.6901 | 0.0039455 | 0.00420378 | 800000 | 0.035438 |
