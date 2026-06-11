# Exp3 Q2 Index Scaling

## Aggregate

| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0518913 | 0.0592735 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0132333 | 0.5 | 14.5769 | 11.3574 | 0.00380396 | 0.00418353 | 0.035425 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0272 | 1 | 1 | 0 | 0.0563766 | 0.0307585 | 0 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0588775 | 0.0635733 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 3 | 0.00626667 | 0.5 | 18.7121 | 10.8392 | 0.00418581 | 0.00450239 | 0.0176925 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0132 | 1 | 1 | 0 | 0.0800917 | 0.0332156 | 0 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.076482 | 0.067454 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0015 | 0.5 | 27.849 | 4.44227 | 0.00452888 | 0.00483033 | 0.0070939 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.00343333 | 1 | 1 | 0 | 0.123847 | 0.0562554 | 0 |

## Raw Runs

| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0500062 | 0.0574272 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | 1 | 0.109251 | 0.0304583 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0101 | 0.5 | 27.6901 | 0.0039455 | 0.00420378 | 0.035438 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0520134 | 0.0557236 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | 1 | 0.114549 | 0.0382964 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0082 | 0.5 | 27.8273 | 0.00411645 | 0.0043166 | 0.0176895 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.10034 | 0.0630412 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.124435 | 0.0555893 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0016 | 0.5 | 32.7008 | 0.00380524 | 0.00424831 | 0.00711326 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0539473 | 0.0635795 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0275 | 1 | 1 | 0.029468 | 0.0305815 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0132 | 0.5 | 7.86423 | 0.00374709 | 0.00424038 | 0.0353958 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0702698 | 0.0735242 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | 1 | 0.0255607 | 0.0274707 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0076 | 0.5 | 6.72662 | 0.00379992 | 0.00428775 | 0.0178081 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0666638 | 0.0719488 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | 1 | 0.130327 | 0.057273 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0018 | 0.5 | 23.9813 | 0.00543454 | 0.00581606 | 0.00703243 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0517205 | 0.0568138 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | 1 | 0.0304105 | 0.0312358 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0164 | 0.5 | 8.17642 | 0.0037193 | 0.00410644 | 0.0354411 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0543492 | 0.0614719 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | 1 | 0.100165 | 0.0338797 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.003 | 0.5 | 21.5824 | 0.00464105 | 0.00490282 | 0.0175799 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.062442 | 0.0673719 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.116778 | 0.0559039 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0011 | 0.5 | 26.8649 | 0.00434686 | 0.00442661 | 0.00713601 |
