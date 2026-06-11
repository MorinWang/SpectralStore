# Exp3 Q2 Index Scaling

## Aggregate

| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | `raw_sparse` | `raw_sparse_row_scan` | 1 | 1 | nan | 1 | 0 | 0.0670286 | 0.165821 | 0 |
| 120 | `spectralstore_unified` | `materialized_index` | 1 | 0.16 | 1 | 3.60614 | 0 | 0.00502057 | 0.00502057 | 0.494458 |
| 120 | `spectralstore_unified` | `scan_factor_only` | 1 | 0.16 | 1 | 1 | 0 | 0.0181049 | 0.0214653 | 0 |

## Raw Runs

| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0670286 | 0.165821 | 0 |
| 120 | `spectralstore_unified` | `scan_factor_only` | 0.16 | 1 | 1 | 0.0181049 | 0.0214653 | 0 |
| 120 | `spectralstore_unified` | `materialized_index` | 0.16 | 1 | 3.60614 | 0.00502057 | 0.00502057 | 0.494458 |
