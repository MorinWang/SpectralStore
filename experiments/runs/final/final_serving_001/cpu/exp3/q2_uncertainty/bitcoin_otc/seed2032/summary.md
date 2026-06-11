# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005065 ms/query, p95 0.005863 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.160693 ms/query, p95 13.245555 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.10535 | 0.108035 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0127 | 1 | nan | 1 | 0.14278 | 0.0329157 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0127 | 1 | nan | 10.7585 | 0.0132713 | 0.0155881 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0127 | 1 | nan | 28.1895 | 0.00506499 | 0.00586252 | 5040000 | 10.6348 |
