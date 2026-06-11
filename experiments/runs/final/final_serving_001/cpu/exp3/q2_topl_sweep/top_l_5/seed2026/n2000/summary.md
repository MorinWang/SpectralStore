# Exp3 Query and Index Benchmark Summary

- Dataset: `synthetic_attack`, nodes 2000, time steps 20
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.004116 ms/query, p95 0.004317 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 6.306579 ms/query, p95 8.953388 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0520134 | 0.0557236 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | nan | 1 | 0.114549 | 0.0382964 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0082 | 0.5 | nan | 27.8273 | 0.00411645 | 0.0043166 | 1600000 | 0.0176895 |
