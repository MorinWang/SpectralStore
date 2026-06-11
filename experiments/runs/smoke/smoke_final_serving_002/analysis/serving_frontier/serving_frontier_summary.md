# Serving Frontier Pilot

## Storage Decomposition

| component | bytes | vs raw sparse |
| --- | ---: | ---: |
| `raw_sparse_footprint` | 64,288 | 1.00x |
| `factor_backbone_only` | 7,520 | 0.12x |
| `residual_layer` | 29,420 | 0.46x |
| `exact_index` | 2,880 | 0.04x |
| `materialized_top_l` | 326,400 | 5.08x |
| `full_serving_state` | 36,940 | 0.57x |

## Background Serving Frontier

| path | mean ms | p95 ms | raw agree@10 | factor agree@10 | event agree@10 | total/raw | index/raw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse_row_scan` | 0.0588 | 0.0710 | 1.0000 | - | - | 1.00x | 0.00x |
| `raw_materialized_top10` | 0.0048 | 0.0048 | 1.0000 | 0.0450 | - | 8.62x | 7.62x |
| `scan_factor_only` | 0.0197 | 0.0281 | 0.0450 | 1.0000 | - | 0.57x | 0.00x |
| `exact_index` | 0.0289 | 0.0289 | 0.0450 | 1.0000 | - | 0.62x | 0.04x |
| `materialized_index` | 0.0040 | 0.0040 | 0.0450 | 1.0000 | - | 5.65x | 5.08x |

## Event-Sensitive Rerank Sweep

| B | path | mean ms | p95 ms | event agree@10 | factor agree@10 | total/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 50 | `exact_index_residual_rerank` | 0.1606 | 0.1606 | 1.0000 | 0.9500 | 0.62x |
| 50 | `semantic_observed_event` | 0.1738 | 0.1738 | 1.0000 | 0.9500 | 0.62x |
| - | `scan_factor_only` | 0.0206 | 0.0262 | 0.9500 | 1.0000 | 0.57x |
| - | `scan_residual` | 0.1123 | 0.1255 | 1.0000 | 0.9500 | 0.57x |
| - | `materialized_index` | 0.0047 | 0.0047 | 0.9500 | 1.0000 | 5.65x |

## Budgeted Background Frontier

| budget | path | mean ms | p95 ms | factor agree@10 | total/raw | break-even queries |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.00x | `scan_factor_only` | 0.0197 | 0.0281 | 1.0000 | 0.57x | - |
| 2.00x | `scan_factor_only` | 0.0197 | 0.0281 | 1.0000 | 0.57x | - |
| 5.00x | `scan_factor_only` | 0.0197 | 0.0281 | 1.0000 | 0.57x | - |
| 10.00x | `materialized_index` | 0.0040 | 0.0040 | 1.0000 | 5.65x | 352.0 |
| 20.00x | `materialized_index` | 0.0040 | 0.0040 | 1.0000 | 5.65x | 352.0 |
| 50.00x | `materialized_index` | 0.0040 | 0.0040 | 1.0000 | 5.65x | 352.0 |

## Budgeted Event Frontier

| budget | path | mean ms | p95 ms | event agree@10 | total/raw | break-even queries |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.00x | `scan_factor_only` | 0.0206 | 0.0262 | 0.9500 | 0.57x | - |
| 2.00x | `scan_factor_only` | 0.0206 | 0.0262 | 0.9500 | 0.57x | - |
| 5.00x | `scan_factor_only` | 0.0206 | 0.0262 | 0.9500 | 0.57x | - |
| 10.00x | `materialized_index` | 0.0047 | 0.0047 | 0.9500 | 5.65x | 340.0 |
| 20.00x | `materialized_index` | 0.0047 | 0.0047 | 0.9500 | 5.65x | 340.0 |
| 50.00x | `materialized_index` | 0.0047 | 0.0047 | 0.9500 | 5.65x | 340.0 |
