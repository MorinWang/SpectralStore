# Serving Frontier Pilot

## Storage Decomposition

| component | bytes | vs raw sparse |
| --- | ---: | ---: |
| `raw_sparse_footprint` | 6,139,516 | 1.00x |
| `factor_backbone_only` | 642,311 | 0.10x |
| `residual_layer` | 282,000,060 | 45.93x |
| `exact_index` | 400,000 | 0.07x |
| `materialized_top_l` | 37,600,000 | 6.12x |
| `full_serving_state` | 282,642,371 | 46.04x |

## Background Serving Frontier

| path | mean ms | p95 ms | raw agree@10 | factor agree@10 | event agree@10 | total/raw | index/raw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_sparse_row_scan` | 0.3592 | 0.4650 | 1.0000 | - | - | 1.00x | 0.00x |
| `raw_materialized_top10` | 0.0052 | 0.0065 | 1.0000 | 0.0206 | - | 10.19x | 9.19x |
| `scan_factor_only` | 0.0655 | 0.0757 | 0.0206 | 1.0000 | - | 46.04x | 0.00x |
| `exact_index` | 0.0614 | 0.1470 | 0.0206 | 1.0000 | - | 46.10x | 0.07x |
| `materialized_index` | 0.0054 | 0.0065 | 0.0206 | 1.0000 | - | 52.16x | 6.12x |

## Event-Sensitive Rerank Sweep

| B | path | mean ms | p95 ms | event agree@10 | factor agree@10 | total/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 50 | `exact_index_residual_rerank` | 2.5363 | 2.7176 | 0.9955 | 0.8454 | 46.10x |
| 50 | `semantic_observed_event` | 50.7248 | 52.8559 | 0.9955 | 0.8454 | 46.10x |
| - | `scan_factor_only` | 0.0716 | 0.0630 | 0.8465 | 1.0000 | 46.04x |
| - | `scan_residual` | 34.3990 | 51.8279 | 1.0000 | 0.8465 | 46.04x |
| - | `materialized_index` | 0.0051 | 0.0059 | 0.8465 | 1.0000 | 52.16x |

## Budgeted Background Frontier

| budget | path | mean ms | p95 ms | factor agree@10 | total/raw | break-even queries |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.00x | `none` | - | - | - | - | - |
| 2.00x | `none` | - | - | - | - | - |
| 5.00x | `none` | - | - | - | - | - |
| 10.00x | `none` | - | - | - | - | - |
| 20.00x | `none` | - | - | - | - | - |
| 50.00x | `exact_index` | 0.0614 | 0.1470 | 1.0000 | 46.10x | 17 |

## Budgeted Event Frontier

| budget | path | mean ms | p95 ms | event agree@10 | total/raw | break-even queries |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1.00x | `none` | - | - | - | - | - |
| 2.00x | `none` | - | - | - | - | - |
| 5.00x | `none` | - | - | - | - | - |
| 10.00x | `none` | - | - | - | - | - |
| 20.00x | `none` | - | - | - | - | - |
| 50.00x | `scan_factor_only` | 0.0716 | 0.0630 | 0.8465 | 46.04x | - |
