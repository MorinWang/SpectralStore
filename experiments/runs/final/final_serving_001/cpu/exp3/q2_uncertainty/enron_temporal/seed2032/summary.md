# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005603 ms/query, p95 0.007039 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 16.742191 ms/query, p95 44.272418 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.113377 | 0.119497 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9578 | 1 | nan | 1 | 0.18077 | 0.105651 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9578 | 1 | nan | 2.13875 | 0.0845213 | 0.100836 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9578 | 1 | nan | 32.263 | 0.00560299 | 0.00703935 | 13200000 | 2.8671 |
