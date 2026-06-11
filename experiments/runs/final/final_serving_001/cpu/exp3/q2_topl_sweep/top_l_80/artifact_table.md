# Exp3 Q2 Index Table

Median latency and speedup are computed across seeds. This diagnostic table is included only when the suite requests it.

| n | path | raw recall@k mean | factor fidelity@k mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Materialized top-L | 0.0272 | 1 | 5.24225 | 11.0188+/-10.172 | 0.00567399 | 0.0064062 | 0.566799 |
| 1000 | Factor scan | 0.0272 | 1 | 1 | 1+/-0 | 0.0297445 | 0.0302371 | 0 |
| 2000 | Materialized top-L | 0.0132 | 1 | 4.88412 | 10.2377+/-9.56082 | 0.0053623 | 0.00618792 | 0.28308 |
| 2000 | Factor scan | 0.0132 | 1 | 1 | 1+/-0 | 0.0295668 | 0.0351528 | 0 |
| 5000 | Materialized top-L | 0.00343333 | 1 | 19.8725 | 14.9323+/-9.23084 | 0.00776038 | 0.00860343 | 0.113502 |
| 5000 | Factor scan | 0.00343333 | 1 | 1 | 1+/-0 | 0.124834 | 0.04918 | 0 |

Notes:
- `Materialized top-L` is the speed-oriented compressed-domain index path; its storage cost depends on top-L.
- `Exact index` is the no-materialization factor-space MIPS baseline.
- ANN is a random-projection prototype; PQ is the product-quantized MIPS prototype.
- Residual rerank should be interpreted as an accuracy-latency trade-off, not a pure speedup path.
