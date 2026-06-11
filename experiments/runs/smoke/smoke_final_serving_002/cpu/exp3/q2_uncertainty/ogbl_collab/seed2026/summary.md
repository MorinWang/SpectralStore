# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 1000, time steps 37
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005843 ms/query, p95 0.005843 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 226.820347 ms/query, p95 365.362027 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0734078 | 0.0803916 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0 | 1 | 0.24 | 1 | 0.0296112 | 0.0380378 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0 | 1 | 0.24 | 0.610326 | 0.0485171 | 0.0485171 | 24000 | 0.0328755 |
| `spectralstore_unified` | `ann_index` | 0.02 | 0.8 | 0.215 | 0.697778 | 0.0424365 | 0.0424365 | 48072 | 0.0658495 |
| `spectralstore_unified` | `pq_index` | 0 | 0.82 | 0.2 | 0.477686 | 0.0619888 | 0.0619888 | 4204 | 0.00575868 |
| `spectralstore_unified` | `ivfpq_index` | 0 | 0.945 | 0.235 | 0.371223 | 0.0797667 | 0.0797667 | 12852 | 0.0176048 |
| `spectralstore_unified` | `materialized_index` | 0 | 1 | 0.24 | 5.06819 | 0.00584256 | 0.00584256 | 2960000 | 4.05464 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.06 | 0.24 | 1 | 0.113688 | 0.260461 | 0.260461 | 24000 | 0.0328755 |
