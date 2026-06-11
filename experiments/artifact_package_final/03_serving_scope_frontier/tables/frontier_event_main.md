| Path | Latency (ms) | Evt. agr. | Role |
| --- | --- | --- | --- |
| Factor scan | 0.072 | 0.847 | background path |
| Materialized Top-L=10 | 0.0051 | 0.847 | background endpoint |
| Exact + residual rerank | 2.536 | 0.996 | event endpoint |
| Full residual scan | 34.399 | 1.000 | oracle |
