# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004995 ms/query, p95 0.005566 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.895094 ms/query, p95 5.278647 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0654779 | 0.073042 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0068 | 1 | nan | 1 | 0.0832558 | 0.0239464 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0068 | 1 | nan | 6.38398 | 0.0130414 | 0.0150572 | 64000 | 0.145879 |
| `spectralstore_unified` | `materialized_index` | 0.0068 | 1 | nan | 16.6684 | 0.00499482 | 0.00556639 | 5040000 | 11.488 |
