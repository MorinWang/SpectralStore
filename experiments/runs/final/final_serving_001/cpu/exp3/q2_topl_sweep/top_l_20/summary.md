# Exp3 Q2 Index Scaling

## Aggregate

| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0504301 | 0.0568429 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0272 | 1 | 13.0448 | 6.88465 | 0.00547485 | 0.00638073 | 0.1417 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0272 | 1 | 1 | 0 | 0.0722304 | 0.0288532 | 0 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0588013 | 0.0649282 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0132 | 1 | 4.48651 | 0.182083 | 0.00660261 | 0.00741634 | 0.07077 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0132 | 1 | 1 | 0 | 0.0293577 | 0.0345172 | 0 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.079355 | 0.07175 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 3 | 0.00343333 | 1 | 17.353 | 2.68395 | 0.00610459 | 0.00693889 | 0.0283756 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.00343333 | 1 | 1 | 0 | 0.104593 | 0.0534433 | 0 |

## Raw Runs

| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.047536 | 0.0525692 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | 1 | 0.0928822 | 0.0293152 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | 16.1384 | 0.00575537 | 0.00645923 | 0.141752 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0620664 | 0.0695724 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | 1 | 0.0246976 | 0.0288278 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | 4.59563 | 0.00537414 | 0.00621489 | 0.0707581 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0586458 | 0.062504 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.103839 | 0.0528073 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 16.5575 | 0.00627144 | 0.0068585 | 0.0284531 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0477959 | 0.0515539 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0275 | 1 | 1 | 0.0967653 | 0.0285257 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0275 | 1 | 17.84 | 0.00542407 | 0.00652218 | 0.141583 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0543865 | 0.054829 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | 1 | 0.0390195 | 0.042114 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0169 | 1 | 4.27631 | 0.00912457 | 0.0100049 | 0.0712324 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0812954 | 0.0868484 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | 1 | 0.10242 | 0.0540156 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | 15.1567 | 0.00675743 | 0.00767649 | 0.0281297 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0559585 | 0.0664055 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | 1 | 0.0270439 | 0.0287188 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0317 | 1 | 5.15602 | 0.0052451 | 0.00616079 | 0.141764 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0599511 | 0.0703832 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | 1 | 0.0243561 | 0.0326099 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0073 | 1 | 4.58759 | 0.00530912 | 0.00602919 | 0.0703195 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0981238 | 0.0658974 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.10752 | 0.0535069 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 20.3448 | 0.0052849 | 0.00628167 | 0.028544 |
