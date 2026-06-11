# Exp3 Q2 Index Scaling

## Aggregate

| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0512558 | 0.0593791 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0272 | 1 | 13.4852 | 7.12126 | 0.00554739 | 0.00637237 | 0.2834 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0272 | 1 | 1 | 0 | 0.0751741 | 0.0342159 | 0 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0587086 | 0.0650967 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0132 | 1 | 11.1316 | 6.38256 | 0.00737084 | 0.00795794 | 0.14154 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0132 | 1 | 1 | 0 | 0.0806689 | 0.0369607 | 0 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0989715 | 0.0682507 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 3 | 0.00343333 | 1 | 24.0733 | 10.4828 | 0.00588469 | 0.0066798 | 0.0567512 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.00343333 | 1 | 1 | 0 | 0.137811 | 0.0508083 | 0 |

## Raw Runs

| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0473514 | 0.0510827 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | 1 | 0.100747 | 0.0435414 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | 17.3873 | 0.0057943 | 0.00637581 | 0.283504 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0545889 | 0.0554603 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | 1 | 0.0271657 | 0.0280177 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | 5.18715 | 0.00523712 | 0.00597622 | 0.141516 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.103467 | 0.0795271 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.101823 | 0.0409301 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 14.7239 | 0.00691547 | 0.00691767 | 0.0569061 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0530708 | 0.0602501 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0275 | 1 | 1 | 0.096069 | 0.0291282 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0275 | 1 | 17.8025 | 0.00539638 | 0.00616319 | 0.283167 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0668959 | 0.0782393 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | 1 | 0.118886 | 0.0447851 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0169 | 1 | 10.3309 | 0.0115078 | 0.0116195 | 0.142465 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0963511 | 0.0635695 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | 1 | 0.113804 | 0.0576042 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | 22.0899 | 0.00515185 | 0.00595467 | 0.0562594 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0533451 | 0.0668047 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | 1 | 0.0287063 | 0.0299782 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0317 | 1 | 5.26575 | 0.00545151 | 0.0065781 | 0.283529 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.054641 | 0.0615906 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | 1 | 0.0959555 | 0.0380794 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0073 | 1 | 17.8767 | 0.00536763 | 0.00627814 | 0.140639 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0970963 | 0.0616556 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.197805 | 0.0538906 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 35.4061 | 0.00558677 | 0.00716705 | 0.0570881 |
