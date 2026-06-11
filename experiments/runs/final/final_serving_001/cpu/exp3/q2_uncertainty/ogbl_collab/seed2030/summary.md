# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005144 ms/query, p95 0.006937 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.034815 ms/query, p95 0.042974 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.116178 | 0.116711 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0143 | 1 | nan | 1 | 0.0310021 | 0.0303768 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0143 | 1 | nan | 1.35635 | 0.022857 | 0.0299189 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0143 | 1 | nan | 6.02659 | 0.00514422 | 0.00693746 | 10080000 | 5.06855 |
