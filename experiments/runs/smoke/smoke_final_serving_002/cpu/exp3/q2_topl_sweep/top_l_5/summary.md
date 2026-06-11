# Exp3 Q2 Index Scaling

## Aggregate

| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | `raw_sparse` | `raw_sparse_row_scan` | 1 | 1 | nan | 1 | 0 | 0.0912974 | 0.112536 | 0 |
| 120 | `spectralstore_unified` | `materialized_index` | 1 | 0.08 | 0.5 | 5.2346 | 0 | 0.0053592 | 0.0053592 | 0.247229 |
| 120 | `spectralstore_unified` | `scan_factor_only` | 1 | 0.16 | 1 | 1 | 0 | 0.0280533 | 0.0388002 | 0 |

## Raw Runs

| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0912974 | 0.112536 | 0 |
| 120 | `spectralstore_unified` | `scan_factor_only` | 0.16 | 1 | 1 | 0.0280533 | 0.0388002 | 0 |
| 120 | `spectralstore_unified` | `materialized_index` | 0.08 | 0.5 | 5.2346 | 0.0053592 | 0.0053592 | 0.247229 |
