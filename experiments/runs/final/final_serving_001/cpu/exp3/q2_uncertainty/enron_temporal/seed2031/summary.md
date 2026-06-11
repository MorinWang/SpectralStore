# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005208 ms/query, p95 0.006173 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 19.004912 ms/query, p95 53.596035 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.120316 | 0.152627 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9521 | 1 | nan | 1 | 0.189107 | 0.117133 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9521 | 1 | nan | 2.18504 | 0.0865461 | 0.0985132 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9521 | 1 | nan | 36.3082 | 0.00520838 | 0.00617334 | 13200000 | 2.8671 |
