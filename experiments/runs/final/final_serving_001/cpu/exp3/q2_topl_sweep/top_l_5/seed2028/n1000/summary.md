# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 1000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.003719 ms/query, p95 0.004106 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.434265 ms/query, p95 1.694771 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0517205 | 0.0568138 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | nan | 1 | 0.0304105 | 0.0312358 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0164 | 0.5 | nan | 8.17642 | 0.0037193 | 0.00410644 | 800000 | 0.0354411 |
