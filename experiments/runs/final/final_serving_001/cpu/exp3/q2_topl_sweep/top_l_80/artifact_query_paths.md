# Exp3 Q2 Query Path Summary

This file summarizes the query-path roles used by the scaling diagnostic.

## Speed path

- Query semantics: factor-only top-k semantics.
- Interpretation boundary: Materialized top-L is a factor-layer speed path. Its agreement should be interpreted against factor-space top-k results.

| n | path | raw recall@k | factor fidelity@k | latency ms | p95 ms | speedup vs group scan | index/raw | seeds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Factor scan | 0.0272 | 1 | 0.0678093 | 0.0305116 | 1x | 0 | 3 |
| 1000 | Materialized top-L | 0.0272 | 1 | 0.00584208 | 0.00662933 | 11.607x | 0.566799 | 3 |
| 2000 | Factor scan | 0.0132 | 1 | 0.0559388 | 0.0542114 | 1x | 0 | 3 |
| 2000 | Materialized top-L | 0.0132 | 1 | 0.00570772 | 0.006603 | 9.80055x | 0.28308 | 3 |
| 5000 | Factor scan | 0.00343333 | 1 | 0.110119 | 0.0510119 | 1x | 0 | 3 |
| 5000 | Materialized top-L | 0.00343333 | 1 | 0.0082093 | 0.0101391 | 13.4139x | 0.113502 | 3 |

## Event-aware path

- Query semantics: observed/event top-k semantics.
- Interpretation boundary: Residual reranking avoids a full residual scan while retaining event-aware candidates in this diagnostic.

| n | path | raw recall@k | factor fidelity@k | latency ms | p95 ms | speedup vs group scan | index/raw | seeds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |

## Safe Interpretation

- Use this table for Q2 speed, agreement, and storage trade-off diagnostics.
- Treat `materialized_index` as a factor-layer speed path, not an event-aware high-recall path.
- Treat `exact_index_residual_rerank` as an event-aware accuracy-latency trade-off path.
- Do not claim universal speedup over raw sparse baselines from this diagnostic alone.
