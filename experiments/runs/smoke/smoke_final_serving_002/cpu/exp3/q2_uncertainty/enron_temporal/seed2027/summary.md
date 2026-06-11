# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 1000, time steps 54
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006020 ms/query, p95 0.006020 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 2.162182 ms/query, p95 6.224553 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0797015 | 0.0947258 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.85 | 1 | 1 | 1 | 0.0479691 | 0.0537183 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.85 | 1 | 1 | 0.756944 | 0.063372 | 0.063372 | 24000 | 0.00997218 |
| `spectralstore_unified` | `ann_index` | 0.85 | 0.985 | 0.985 | 0.765048 | 0.0627007 | 0.0627007 | 48072 | 0.0199743 |
| `spectralstore_unified` | `pq_index` | 0.85 | 0.98 | 0.98 | 0.635267 | 0.0755101 | 0.0755101 | 4204 | 0.00174679 |
| `spectralstore_unified` | `ivfpq_index` | 0 | 0.11 | 0.11 | 0.647096 | 0.0741297 | 0.0741297 | 12852 | 0.0053401 |
| `spectralstore_unified` | `materialized_index` | 0.85 | 1 | 1 | 7.96893 | 0.00601951 | 0.00601951 | 4320000 | 1.79499 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.85 | 1 | 1 | 0.093705 | 0.511916 | 0.511916 | 24000 | 0.00997218 |
