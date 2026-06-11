# Exp3 Q2 Index Table

Median latency and speedup are computed across seeds. This diagnostic table is included only when the suite requests it.

| n | path | raw recall@k mean | factor fidelity@k mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Materialized top-L | 0.0272 | 1 | 16.1384 | 13.0448+/-6.88465 | 0.00542407 | 0.00645923 | 0.1417 |
| 1000 | Factor scan | 0.0272 | 1 | 1 | 1+/-0 | 0.0928822 | 0.0287188 | 0 |
| 2000 | Materialized top-L | 0.0132 | 1 | 4.58759 | 4.48651+/-0.182083 | 0.00537414 | 0.00621489 | 0.07077 |
| 2000 | Factor scan | 0.0132 | 1 | 1 | 1+/-0 | 0.0246976 | 0.0326099 | 0 |
| 5000 | Materialized top-L | 0.00343333 | 1 | 16.5575 | 17.353+/-2.68395 | 0.00627144 | 0.0068585 | 0.0283756 |
| 5000 | Factor scan | 0.00343333 | 1 | 1 | 1+/-0 | 0.103839 | 0.0535069 | 0 |

Notes:
- `Materialized top-L` is the speed-oriented compressed-domain index path; its storage cost depends on top-L.
- `Exact index` is the no-materialization factor-space MIPS baseline.
- ANN is a random-projection prototype; PQ is the product-quantized MIPS prototype.
- Residual rerank should be interpreted as an accuracy-latency trade-off, not a pure speedup path.
