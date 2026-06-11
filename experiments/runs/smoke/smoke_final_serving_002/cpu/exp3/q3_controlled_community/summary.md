# Exp3 Q3/Q4 Index Scaling

This summary evaluates Q3 community index and Q4 temporal index scaling on controlled synthetic graphs.
It does not include Q2 MIPS/PQ serving results.

| n | query | path | seeds | latency ms | p95 ms | speedup | build s | index bytes | NMI | Q4 RMSE |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | Q3 | `community_cached` | 1 | 10.9279 | 31.6564 | 1.0000x | 0.0000 | 0.0000 | 1.0000 | nan |
| 120 | Q3 | `community_inverted_index` | 1 | 0.0234 | 0.0304 | 467.2547x | 0.0543 | 4972.0 | 1.0000 | nan |
| 120 | Q4 | `temporal_bplus_index` | 1 | 0.0373 | 0.0678 | 0.5107x | 0.0001 | 6664.0 | nan | 0.0000 |
| 120 | Q4 | `trend_scan_factor` | 1 | 0.0190 | 0.0377 | 1.0000x | 0.0000 | 0.0000 | nan | 0.0000 |

## Notes

- `community_inverted_index` uses CSR-like postings instead of scanning labels at query time.
- `temporal_bplus_index` uses leaf range scans over factor temporal weights.
- Q4 RMSE compares indexed factor-only execution against factor-only scanning.
- These rows are included in the artifact package only when selected by the suite.
