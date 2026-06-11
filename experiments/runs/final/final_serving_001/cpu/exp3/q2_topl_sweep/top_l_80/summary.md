# Exp3 Q2 Index Scaling

## Aggregate

| n | method | path | seeds | raw recall mean | factor fidelity mean | speedup mean | speedup std | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0591742 | 0.0647038 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0272 | 1 | 11.0188 | 10.172 | 0.00584208 | 0.00662933 | 0.566799 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0272 | 1 | 1 | 0 | 0.0678093 | 0.0305116 | 0 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.0690358 | 0.0772708 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 3 | 0.0132 | 1 | 10.2377 | 9.56082 | 0.00570772 | 0.006603 | 0.28308 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.0132 | 1 | 1 | 0 | 0.0559388 | 0.0542114 | 0 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 3 | 1 | nan | 1 | 0 | 0.116459 | 0.0943532 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 3 | 0.00343333 | 1 | 14.9323 | 9.23084 | 0.0082093 | 0.0101391 | 0.113502 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 3 | 0.00343333 | 1 | 1 | 0 | 0.110119 | 0.0510119 | 0 |

## Raw Runs

| n | method | path | raw recall@k | factor fidelity@k | speedup | mean ms | p95 ms | index/raw |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0654 | 0.0704546 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0224 | 1 | 1 | 0.146279 | 0.0302371 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0224 | 1 | 22.7639 | 0.00642591 | 0.00720506 | 0.567007 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0630946 | 0.0716032 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0154 | 1 | 1 | 0.11206 | 0.0978591 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0154 | 1 | 21.2759 | 0.00526697 | 0.00618792 | 0.283033 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0753861 | 0.0908468 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.0453354 | 0.04918 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 4.28268 | 0.0105857 | 0.0132599 | 0.113812 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.062261 | 0.0717517 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0275 | 1 | 1 | 0.0274047 | 0.0299107 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0275 | 1 | 5.05031 | 0.00542633 | 0.00627673 | 0.566333 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0767766 | 0.0932589 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0169 | 1 | 1 | 0.0261901 | 0.0296222 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0169 | 1 | 4.88412 | 0.0053623 | 0.00612974 | 0.284929 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.118628 | 0.0835314 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0041 | 1 | 1 | 0.124834 | 0.0551509 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0041 | 1 | 19.8725 | 0.00628176 | 0.00860343 | 0.112519 |
| 1000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0498616 | 0.051905 | 0 |
| 1000 | `spectralstore_unified` | `scan_factor_only` | 0.0317 | 1 | 1 | 0.0297445 | 0.0313869 | 0 |
| 1000 | `spectralstore_unified` | `materialized_index` | 0.0317 | 1 | 5.24225 | 0.00567399 | 0.0064062 | 0.567057 |
| 2000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.0672363 | 0.0669504 | 0 |
| 2000 | `spectralstore_unified` | `scan_factor_only` | 0.0073 | 1 | 1 | 0.0295668 | 0.0351528 | 0 |
| 2000 | `spectralstore_unified` | `materialized_index` | 0.0073 | 1 | 4.55302 | 0.0064939 | 0.00749134 | 0.281278 |
| 5000 | `raw_sparse` | `raw_sparse_row_scan` | 1 | nan | 1 | 0.155364 | 0.108681 | 0 |
| 5000 | `spectralstore_unified` | `scan_factor_only` | 0.0031 | 1 | 1 | 0.160187 | 0.0487048 | 0 |
| 5000 | `spectralstore_unified` | `materialized_index` | 0.0031 | 1 | 20.6416 | 0.00776038 | 0.00855381 | 0.114176 |
