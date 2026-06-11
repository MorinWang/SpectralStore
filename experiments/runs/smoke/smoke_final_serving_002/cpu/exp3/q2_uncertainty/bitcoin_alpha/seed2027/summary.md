# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005136 ms/query, p95 0.005136 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.741891 ms/query, p95 4.655756 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0757547 | 0.0878341 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0 | 1 | 1 | 1 | 0.0244832 | 0.0306843 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0 | 1 | 1 | 0.607601 | 0.0402948 | 0.0402948 | 24000 | 0.0547046 |
| `spectralstore_unified` | `ann_index` | 0 | 0.82 | 0.82 | 0.75486 | 0.0324341 | 0.0324341 | 48072 | 0.109573 |
| `spectralstore_unified` | `pq_index` | 0 | 0.765 | 0.765 | 0.499753 | 0.0489905 | 0.0489905 | 4204 | 0.00958242 |
| `spectralstore_unified` | `ivfpq_index` | 0 | 0.625 | 0.625 | 0.37742 | 0.0648698 | 0.0648698 | 12852 | 0.0292943 |
| `spectralstore_unified` | `materialized_index` | 0 | 1 | 1 | 4.76709 | 0.00513587 | 0.00513587 | 5040000 | 11.488 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0 | 1 | 1 | 0.0425244 | 0.575744 | 0.575744 | 24000 | 0.0547046 |
