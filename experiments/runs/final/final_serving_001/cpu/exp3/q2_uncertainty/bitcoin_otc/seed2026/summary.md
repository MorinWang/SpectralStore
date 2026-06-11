# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005054 ms/query, p95 0.008367 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.668010 ms/query, p95 8.070154 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.10455 | 0.107295 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0176 | 1 | nan | 1 | 0.0254834 | 0.0278931 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0176 | 1 | nan | 1.92495 | 0.0132384 | 0.0206442 | 64000 | 0.135045 |
| `spectralstore_unified` | `materialized_index` | 0.0176 | 1 | nan | 5.04267 | 0.00505355 | 0.00836667 | 5040000 | 10.6348 |
