# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005053 ms/query, p95 0.005694 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1883.482991 ms/query, p95 3339.047799 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.192127 | 0.19664 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.019 | 1 | nan | 1 | 0.029693 | 0.0292988 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.019 | 1 | nan | 1.35076 | 0.0219824 | 0.0278957 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.019 | 1 | nan | 5.87634 | 0.00505297 | 0.00569418 | 10080000 | 5.06855 |
