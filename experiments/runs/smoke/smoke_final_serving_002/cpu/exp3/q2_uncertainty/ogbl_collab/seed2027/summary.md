# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 1000, time steps 37
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005986 ms/query, p95 0.005986 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 220.188132 ms/query, p95 361.074214 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0792058 | 0.101818 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.01 | 1 | 0.35 | 1 | 0.0303449 | 0.0388367 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.01 | 1 | 0.35 | 0.552592 | 0.0549138 | 0.0549138 | 24000 | 0.0328755 |
| `spectralstore_unified` | `ann_index` | 0.01 | 1 | 0.35 | 0.774051 | 0.0392027 | 0.0392027 | 48072 | 0.0658495 |
| `spectralstore_unified` | `pq_index` | 0 | 0.775 | 0.27 | 0.532319 | 0.0570051 | 0.0570051 | 4204 | 0.00575868 |
| `spectralstore_unified` | `ivfpq_index` | 0.01 | 0.935 | 0.325 | 0.404241 | 0.0750665 | 0.0750665 | 12852 | 0.0176048 |
| `spectralstore_unified` | `materialized_index` | 0.01 | 1 | 0.35 | 5.06901 | 0.00598636 | 0.00598636 | 2960000 | 4.05464 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.06 | 0.35 | 1 | 0.12198 | 0.248769 | 0.248769 | 24000 | 0.0328755 |
