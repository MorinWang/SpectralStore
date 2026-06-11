# Exp3 Q3/Q4 Index Scaling

This summary evaluates Q3 community index and Q4 temporal index scaling on controlled synthetic graphs.
It does not include Q2 MIPS/PQ serving results.

| n | query | path | seeds | latency ms | p95 ms | speedup | build s | index bytes | NMI | Q4 RMSE |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Q3 | `community_cached` | 3 | 2.5519 | 24.3794 | 1.0000x | 0.0000 | 0.0000 | 1.0000 | nan |
| 1000 | Q3 | `community_inverted_index` | 3 | 0.1408 | 0.1471 | 18.1221x | 0.4744 | 160980.0 | 1.0000 | nan |
| 1000 | Q4 | `temporal_bplus_index` | 3 | 0.0188 | 0.0207 | 1.0455x | 0.0001 | 130184.0 | nan | 0.0000 |
| 1000 | Q4 | `trend_scan_factor` | 3 | 0.0197 | 0.0215 | 1.0000x | 0.0000 | 0.0000 | nan | 0.0000 |
| 2000 | Q3 | `community_cached` | 3 | 2.5812 | 25.2276 | 1.0000x | 0.0000 | 0.0000 | 1.0000 | nan |
| 2000 | Q3 | `community_inverted_index` | 3 | 0.2724 | 0.2913 | 9.4756x | 0.5199 | 320980.0 | 1.0000 | nan |
| 2000 | Q4 | `temporal_bplus_index` | 3 | 0.0238 | 0.0263 | 1.0352x | 0.0001 | 258184.0 | nan | 0.0000 |
| 2000 | Q4 | `trend_scan_factor` | 3 | 0.0247 | 0.0276 | 1.0000x | 0.0000 | 0.0000 | nan | 0.0000 |
| 5000 | Q3 | `community_cached` | 3 | 3.6401 | 35.2623 | 1.0000x | 0.0000 | 0.0000 | 1.0000 | nan |
| 5000 | Q3 | `community_inverted_index` | 3 | 0.7032 | 0.7164 | 5.1766x | 0.7198 | 800980.0 | 1.0000 | nan |
| 5000 | Q4 | `temporal_bplus_index` | 3 | 0.0258 | 0.0276 | 1.0501x | 0.0001 | 642184.0 | nan | 0.0000 |
| 5000 | Q4 | `trend_scan_factor` | 3 | 0.0271 | 0.0389 | 1.0000x | 0.0000 | 0.0000 | nan | 0.0000 |

## Notes

- `community_inverted_index` uses CSR-like postings instead of scanning labels at query time.
- `temporal_bplus_index` uses leaf range scans over factor temporal weights.
- Q4 RMSE compares indexed factor-only execution against factor-only scanning.
- These rows are included in the artifact package only when selected by the suite.
