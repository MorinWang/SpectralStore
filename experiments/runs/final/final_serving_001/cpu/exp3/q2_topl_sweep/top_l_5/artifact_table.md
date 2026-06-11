# Exp3 Q2 Index Table

Median latency and speedup are computed across seeds. This diagnostic table is included only when the suite requests it.

| n | path | raw recall@k mean | factor fidelity@k mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Materialized top-L | 0.0132333 | 0.5 | 8.17642 | 14.5769+/-11.3574 | 0.00374709 | 0.00420378 | 0.035425 |
| 1000 | Factor scan | 0.0272 | 1 | 1 | 1+/-0 | 0.0304105 | 0.0305815 | 0 |
| 2000 | Materialized top-L | 0.00626667 | 0.5 | 21.5824 | 18.7121+/-10.8392 | 0.00411645 | 0.0043166 | 0.0176925 |
| 2000 | Factor scan | 0.0132 | 1 | 1 | 1+/-0 | 0.100165 | 0.0338797 | 0 |
| 5000 | Materialized top-L | 0.0015 | 0.5 | 26.8649 | 27.849+/-4.44227 | 0.00434686 | 0.00442661 | 0.0070939 |
| 5000 | Factor scan | 0.00343333 | 1 | 1 | 1+/-0 | 0.124435 | 0.0559039 | 0 |

Notes:
- `Materialized top-L` is the speed-oriented compressed-domain index path; its storage cost depends on top-L.
- `Exact index` is the no-materialization factor-space MIPS baseline.
- ANN is a random-projection prototype; PQ is the product-quantized MIPS prototype.
- Residual rerank should be interpreted as an accuracy-latency trade-off, not a pure speedup path.
