# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005233 ms/query, p95 0.006260 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 18.458374 ms/query, p95 50.922778 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.114104 | 0.129905 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9421 | 1 | nan | 1 | 0.212424 | 0.120983 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9421 | 1 | nan | 2.4769 | 0.0857621 | 0.128822 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9421 | 1 | nan | 40.5965 | 0.00523257 | 0.0062596 | 13200000 | 2.8671 |
