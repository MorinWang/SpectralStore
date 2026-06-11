# Exp3 Query and Index Benchmark Summary

- Dataset: `bitcoin_alpha`, nodes 1000, time steps 63
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005203 ms/query, p95 0.005203 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.794779 ms/query, p95 3.602491 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0917869 | 0.102399 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.065 | 1 | 0.885 | 1 | 0.0250576 | 0.0403363 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.065 | 1 | 0.885 | 0.585906 | 0.0427673 | 0.0427673 | 24000 | 0.0547046 |
| `spectralstore_unified` | `ann_index` | 0.065 | 0.865 | 0.755 | 0.746464 | 0.0335684 | 0.0335684 | 48072 | 0.109573 |
| `spectralstore_unified` | `pq_index` | 0.06 | 0.86 | 0.775 | 0.495819 | 0.0505378 | 0.0505378 | 4204 | 0.00958242 |
| `spectralstore_unified` | `ivfpq_index` | 0.005 | 0.435 | 0.37 | 0.38938 | 0.0643525 | 0.0643525 | 12852 | 0.0292943 |
| `spectralstore_unified` | `materialized_index` | 0.065 | 1 | 0.885 | 4.81623 | 0.00520274 | 0.00520274 | 5040000 | 11.488 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.1 | 0.885 | 1 | 0.0387615 | 0.646456 | 0.646456 | 24000 | 0.0547046 |
