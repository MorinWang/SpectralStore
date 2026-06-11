# Exp3 Q2 Index Table

Median latency and speedup are computed across seeds. This diagnostic table is included only when the suite requests it.

| n | path | raw recall@k mean | factor fidelity@k mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Materialized top-L | 0.0272 | 1 | 5.18586 | 9.47452+/-7.60477 | 0.00539705 | 0.00611436 | 0.0708499 |
| 1000 | Factor scan | 0.0272 | 1 | 1 | 1+/-0 | 0.0298145 | 0.0309784 | 0 |
| 2000 | Materialized top-L | 0.0132 | 1 | 4.7849 | 4.77256+/-0.256491 | 0.00619374 | 0.00705476 | 0.035385 |
| 2000 | Factor scan | 0.0132 | 1 | 1 | 1+/-0 | 0.0296364 | 0.0335727 | 0 |
| 5000 | Materialized top-L | 0.00343333 | 1 | 18.7992 | 20.3333+/-2.94157 | 0.00525923 | 0.00617216 | 0.0141878 |
| 5000 | Factor scan | 0.00343333 | 1 | 1 | 1+/-0 | 0.0991047 | 0.0428412 | 0 |

Notes:
- `Materialized top-L` is the speed-oriented compressed-domain index path; its storage cost depends on top-L.
- `Exact index` is the no-materialization factor-space MIPS baseline.
- ANN is a random-projection prototype; PQ is the product-quantized MIPS prototype.
- Residual rerank should be interpreted as an accuracy-latency trade-off, not a pure speedup path.
