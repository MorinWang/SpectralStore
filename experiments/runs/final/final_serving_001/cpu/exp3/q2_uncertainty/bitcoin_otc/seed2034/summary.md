# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006036 ms/query, p95 0.007540 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.037209 ms/query, p95 12.222536 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0721859 | 0.0744633 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0245 | 1 | nan | 1 | 0.0271787 | 0.0296053 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0245 | 1 | nan | 1.76713 | 0.0153802 | 0.0218572 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0245 | 1 | nan | 4.50285 | 0.00603589 | 0.00754024 | 5040000 | 10.6348 |
