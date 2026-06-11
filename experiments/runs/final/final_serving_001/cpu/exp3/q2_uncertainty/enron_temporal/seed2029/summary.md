# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 8
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005734 ms/query, p95 0.006720 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 18.683682 ms/query, p95 56.630870 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.153672 | 0.162267 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.9539 | 1 | nan | 1 | 0.216804 | 0.109229 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9539 | 1 | nan | 2.10738 | 0.102879 | 0.173578 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9539 | 1 | nan | 37.8089 | 0.00573422 | 0.0067202 | 13200000 | 2.8671 |
