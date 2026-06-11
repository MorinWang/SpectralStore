# Exp3 Q2 Index Table

Median latency and speedup are computed across seeds. This diagnostic table is included only when the suite requests it.

| n | path | raw recall@k mean | factor fidelity@k mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | Materialized top-L | 0.08 | 0.5 | 5.2346 | 5.2346+/-0 | 0.0053592 | 0.0053592 | 0.247229 |
| 120 | Factor scan | 0.16 | 1 | 1 | 1+/-0 | 0.0280533 | 0.0388002 | 0 |

Notes:
- `Materialized top-L` is the speed-oriented compressed-domain index path; its storage cost depends on top-L.
- `Exact index` is the no-materialization factor-space MIPS baseline.
- ANN is a random-projection prototype; PQ is the product-quantized MIPS prototype.
- Residual rerank should be interpreted as an accuracy-latency trade-off, not a pure speedup path.
