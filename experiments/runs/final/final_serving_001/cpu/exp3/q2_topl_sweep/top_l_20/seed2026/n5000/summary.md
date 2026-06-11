# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 5000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006271 ms/query, p95 0.006859 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 43.946303 ms/query, p95 64.554135 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0586458 | 0.062504 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | nan | 1 | 0.103839 | 0.0528073 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | nan | 16.5575 | 0.00627144 | 0.0068585 | 16000000 | 0.0284531 |
