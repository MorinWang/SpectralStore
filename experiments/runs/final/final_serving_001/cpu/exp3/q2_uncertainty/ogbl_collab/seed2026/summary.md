# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 3000, time steps 42
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005153 ms/query, p95 0.006189 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 0.039786 ms/query, p95 0.050507 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.113337 | 0.12875 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.0188 | 1 | nan | 1 | 0.0301223 | 0.0298534 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.0188 | 1 | nan | 1.4141 | 0.0213014 | 0.0262046 | 120000 | 0.0603398 |
| `spectralstore_unified` | `materialized_index` | 0.0188 | 1 | nan | 5.84561 | 0.00515299 | 0.0061887 | 10080000 | 5.06855 |
