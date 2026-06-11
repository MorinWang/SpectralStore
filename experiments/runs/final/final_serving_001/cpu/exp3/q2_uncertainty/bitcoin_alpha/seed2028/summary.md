# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006227 ms/query, p95 0.008504 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.047199 ms/query, p95 4.662232 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0832601 | 0.0855722 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0158 | 1 | nan | 1 | 0.108719 | 0.0301814 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0158 | 1 | nan | 6.66693 | 0.0163073 | 0.021634 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.0158 | 1 | nan | 17.4589 | 0.00622718 | 0.00850445 | 5040000 | 11.488 |
