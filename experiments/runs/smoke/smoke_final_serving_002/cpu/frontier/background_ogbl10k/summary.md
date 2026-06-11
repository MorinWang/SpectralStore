# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 120, time steps 34
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004007 ms/query, p95 0.004007 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.122783 ms/query, p95 0.144171 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0587812 | 0.0709636 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.045 | nan | 4.10513 | 0.00480488 | 0.00480488 | 489600 | 7.61573 |
| `spectralstore_unified` | `scan_factor_only` | 0.045 | 1 | nan | 1 | 0.0197247 | 0.028079 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.045 | 1 | nan | 0.682487 | 0.0289012 | 0.0289012 | 2880 | 0.0447984 |
| `spectralstore_unified` | `materialized_index` | 0.045 | 1 | nan | 4.92242 | 0.00400711 | 0.00400711 | 326400 | 5.07715 |
