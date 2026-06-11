# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005141 ms/query, p95 0.006226 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.766104 ms/query, p95 8.870858 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.125562 | 0.177512 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0232 | 1 | nan | 1 | 0.122629 | 0.026514 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0232 | 1 | nan | 9.05498 | 0.0135428 | 0.0165531 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0232 | 1 | nan | 23.852 | 0.00514126 | 0.00622559 | 5040000 | 10.6348 |
