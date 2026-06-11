# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005208 ms/query, p95 0.008263 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.036679 ms/query, p95 0.045056 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.114135 | 0.118345 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0145 | 1 | nan | 1 | 0.0298371 | 0.0287898 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0145 | 1 | nan | 1.39658 | 0.0213644 | 0.0241559 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0145 | 1 | nan | 5.72916 | 0.00520793 | 0.00826317 | 10080000 | 5.06855 |
