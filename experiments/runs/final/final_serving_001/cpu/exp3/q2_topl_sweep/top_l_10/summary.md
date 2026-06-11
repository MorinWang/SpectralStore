# Exp3 Q2 Index Scaling

## Aggregate

| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0516219 | 0.0555453 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0272 | 1 | 9.47452 | 7.60477 | 0.00547552 | 0.00607208 | 0.0708499 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0272 | 1 | 1 | 0 | 0.051033 | 0.0308238 | 0 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0623595 | 0.0639861 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0132 | 1 | 4.77256 | 0.256491 | 0.00694385 | 0.00770867 | 0.035385 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0132 | 1 | 1 | 0 | 0.0327937 | 0.0372561 | 0 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0595032 | 0.0671253 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 3 | 0.00343333 | 1 | 20.3333 | 2.94157 | 0.00524957 | 0.00614453 | 0.0141878 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.00343333 | 1 | 1 | 0 | 0.106688 | 0.0432584 | 0 |

## Raw Runs

| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0572462 | 0.0598406 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | 1 | 0.0298145 | 0.0309784 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | 5.18586 | 0.00574918 | 0.00611436 | 0.0708759 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0594286 | 0.0622261 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | 1 | 0.0420277 | 0.0446631 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | 4.51012 | 0.00931853 | 0.0099668 | 0.0353791 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0613371 | 0.0773484 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.0991047 | 0.0428412 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 18.7992 | 0.00527175 | 0.00617709 | 0.0142265 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0502534 | 0.0557497 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0275 | 1 | 1 | 0.026892 | 0.0318717 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0275 | 1 | 4.98272 | 0.00539705 | 0.00612294 | 0.0707917 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.073054 | 0.0744969 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | 1 | 0.0296364 | 0.0335325 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0169 | 1 | 4.7849 | 0.00619374 | 0.00705476 | 0.0356162 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0585216 | 0.0624754 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | 1 | 0.12379 | 0.0424314 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | 23.7248 | 0.00521774 | 0.00608433 | 0.0140649 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.047366 | 0.0510456 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | 1 | 0.0963924 | 0.0296213 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0317 | 1 | 18.255 | 0.00528034 | 0.00597893 | 0.0708822 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0545961 | 0.0552353 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | 1 | 0.0267169 | 0.0335727 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0073 | 1 | 5.02265 | 0.00531929 | 0.00610444 | 0.0351598 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0586508 | 0.0615522 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.0971695 | 0.0445027 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 18.476 | 0.00525923 | 0.00617216 | 0.014272 |
