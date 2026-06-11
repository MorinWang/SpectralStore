# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 1000, time steps 54
- Output rows: 12
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.006163 ms/query, p95 0.006163 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 1.860959 ms/query, p95 5.019591 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.0783619 | 0.0873864 | 0 | 0 |
| `spectralstore_unified` | `scan_factor_only` | 0.8 | 1 | 0.95 | 1 | 0.0447556 | 0.0517979 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.8 | 1 | 0.95 | 0.672016 | 0.0665991 | 0.0665991 | 24000 | 0.00997218 |
| `spectralstore_unified` | `ann_index` | 0.8 | 1 | 0.95 | 0.817418 | 0.0547525 | 0.0547525 | 48072 | 0.0199743 |
| `spectralstore_unified` | `pq_index` | 0.8 | 0.98 | 0.93 | 0.587965 | 0.0761196 | 0.0761196 | 4204 | 0.00174679 |
| `spectralstore_unified` | `ivfpq_index` | 0 | 0.125 | 0.105 | 0.470984 | 0.0950258 | 0.0950258 | 12852 | 0.0053401 |
| `spectralstore_unified` | `materialized_index` | 0.8 | 1 | 0.95 | 7.26207 | 0.00616293 | 0.00616293 | 4320000 | 1.79499 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.85 | 0.95 | 1 | 0.0741211 | 0.603817 | 0.603817 | 24000 | 0.00997218 |
