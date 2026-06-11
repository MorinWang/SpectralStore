# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006050 ms/query, p95 0.007470 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.069340 ms/query, p95 5.921617 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.079834 | 0.0859907 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0078 | 1 | nan | 1 | 0.108558 | 0.0301557 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0078 | 1 | nan | 6.05508 | 0.0179284 | 0.0206696 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.0078 | 1 | nan | 17.9448 | 0.00604952 | 0.00746956 | 5040000 | 11.488 |
