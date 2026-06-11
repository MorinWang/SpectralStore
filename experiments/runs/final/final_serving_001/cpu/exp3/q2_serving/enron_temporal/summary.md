# Exp3 Query and Index Benchmark Summary

- Dataset: `enron_temporal`, nodes 3000, time steps 55
- Output rows: 9
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `raw_sparse` / `raw_materialized_top10`, mean 0.006061 ms/query, p95 0.007498 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 23.418763 ms/query, p95 64.062746 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | nan | 1 | 0.13333 | 0.151941 | 0 | 0 |
| `raw_sparse` | `raw_materialized_top10` | 1 | 0.9511 | nan | 16.2771 | 0.00606117 | 0.00749765 | 19800000 | 4.30066 |
| `spectralstore_unified` | `scan_factor_only` | 0.9511 | 1 | nan | 1 | 0.0986584 | 0.10442 | 0 | 0 |
| `spectralstore_unified` | `exact_index` | 0.9511 | 1 | nan | 0.927373 | 0.106385 | 0.122141 | 192000 | 0.0417033 |
| `spectralstore_unified` | `materialized_index` | 0.9511 | 1 | nan | 13.1646 | 0.00749419 | 0.00935457 | 13200000 | 2.8671 |
