# Exp3 Q2 Materialized Top-L Sweep

This table summarizes the storage-latency trade-off for materialized Top-L choices.

| top-L | n | seeds | raw recall mean | factor fidelity mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 120 | 1 | 0.08 | 0.5 | 5.2346 | 5.2346+/-0 | 0.0053592 | 0.0053592 | 0.247229 |
| 10 | 120 | 1 | 0.16 | 1 | 3.60614 | 3.60614+/-0 | 0.00502057 | 0.00502057 | 0.494458 |

Interpretation rule:
- Use this table to choose the smallest top-L that gives stable Q2 speedup and factor fidelity while keeping index/raw under control.
