# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 10000, time steps 47
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `raw_sparse` / `raw_materialized_top10`, mean 0.005209 ms/query, p95 0.006467 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 224.913454 ms/query, p95 609.794781 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.359184 | 0.464965 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.0206 | nan | 12.581 | 0.00520909 | 0.00646697 | 56400000 | 9.18639 |
| `spectralstore_unified` | `scan_factor_only` | 0.0206 | 1 | nan | 1 | 0.0655354 | 0.0756891 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0206 | 1 | nan | 1.0669 | 0.0614259 | 0.14704 | 400000 | 0.0651517 |
| `spectralstore_unified` | `materialized_index` | 0.0206 | 1 | nan | 12.1461 | 0.00539561 | 0.00645896 | 37600000 | 6.12426 |
