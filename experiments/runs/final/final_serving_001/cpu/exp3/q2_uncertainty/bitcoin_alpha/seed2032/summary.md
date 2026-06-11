# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.008834 ms/query, p95 0.010922 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.943785 ms/query, p95 9.484141 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0798339 | 0.0869978 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0068 | 1 | nan | 1 | 0.107126 | 0.0287818 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0068 | 1 | nan | 5.71552 | 0.018743 | 0.0267221 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.0068 | 1 | nan | 12.1263 | 0.00883416 | 0.0109224 | 5040000 | 11.488 |
