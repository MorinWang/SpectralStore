# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.008785 ms/query, p95 0.009902 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 21.464373 ms/query, p95 59.649936 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.143587 | 0.157816 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9536 | 1 | nan | 1 | 0.177615 | 0.118513 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9536 | 1 | nan | 1.79605 | 0.0988917 | 0.139127 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9536 | 1 | nan | 20.2179 | 0.00878501 | 0.00990151 | 13200000 | 2.8671 |
