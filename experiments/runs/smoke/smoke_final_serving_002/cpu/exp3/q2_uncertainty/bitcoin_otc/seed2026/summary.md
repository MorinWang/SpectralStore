# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_otc`, nodes 1000, time steps 63
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005018 ms/query, p95 0.005018 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.276496 ms/query, p95 3.094623 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0668231 | 0.0763884 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.05 | 1 | 0.92 | 1 | 0.0277035 | 0.0427453 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.05 | 1 | 0.92 | 0.647751 | 0.0427688 | 0.0427688 | 24000 | 0.0506419 |
| `spectralstore_unified` | `ann_index` | 0.05 | 0.98 | 0.91 | 0.770409 | 0.0359595 | 0.0359595 | 48072 | 0.101436 |
| `spectralstore_unified` | `pq_index` | 0.05 | 0.915 | 0.85 | 0.518727 | 0.0534067 | 0.0534067 | 4204 | 0.00887077 |
| `spectralstore_unified` | `ivfpq_index` | 0 | 0.62 | 0.58 | 0.410836 | 0.067432 | 0.067432 | 12852 | 0.0271187 |
| `spectralstore_unified` | `materialized_index` | 0.05 | 1 | 0.92 | 5.52107 | 0.00501778 | 0.00501778 | 5040000 | 10.6348 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.06 | 0.92 | 1 | 0.0459167 | 0.603342 | 0.603342 | 24000 | 0.0506419 |
