# Exp3 Q2 Index Table

Median latency and speedup are computed across seeds. This diagnostic table is included only when the suite requests it.

| n | path | raw recall@k mean | factor fidelity@k mean | speedup median | speedup mean+/-std | latency median ms | p95 median ms | index/raw |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Materialized top-L | 0.0272 | 1 | 17.3873 | 13.4852+/-7.12126 | 0.00545151 | 0.00637581 | 0.2834 |
| 1000 | Factor scan | 0.0272 | 1 | 1 | 1+/-0 | 0.096069 | 0.0299782 | 0 |
| 2000 | Materialized top-L | 0.0132 | 1 | 10.3309 | 11.1316+/-6.38256 | 0.00536763 | 0.00627814 | 0.14154 |
| 2000 | Factor scan | 0.0132 | 1 | 1 | 1+/-0 | 0.0959555 | 0.0380794 | 0 |
| 5000 | Materialized top-L | 0.00343333 | 1 | 22.0899 | 24.0733+/-10.4828 | 0.00558677 | 0.00691767 | 0.0567512 |
| 5000 | Factor scan | 0.00343333 | 1 | 1 | 1+/-0 | 0.113804 | 0.0538906 | 0 |

Notes:
- `Materialized top-L` is the speed-oriented compressed-domain index path; its storage cost depends on top-L.
- `Exact index` is the no-materialization factor-space MIPS baseline.
- ANN is a random-projection prototype; PQ is the product-quantized MIPS prototype.
- Residual rerank should be interpreted as an accuracy-latency trade-off, not a pure speedup path.
