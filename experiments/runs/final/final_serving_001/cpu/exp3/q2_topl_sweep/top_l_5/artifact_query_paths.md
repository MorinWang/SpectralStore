# Exp3 Q2 Query Path Summary

This file summarizes the query-path roles used by the scaling diagnostic.

## Speed path

- Query semantics: factor-only top-k semantics.
- Interpretation boundary: Materialized top-L is a factor-layer speed path. Its agreement should be interpreted against factor-space top-k results.

| n | path | raw recall@k | factor fidelity@k | latency ms | p95 ms | speedup vs group scan | index/raw | seeds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Factor scan | 0.0272 | 1 | 0.0563766 | 0.0307585 | 1x | 0 | 3 |
| 1000 | Materialized top-L | 0.0132333 | 0.5 | 0.00380396 | 0.00418353 | 14.8205x | 0.035425 | 3 |
| 2000 | Factor scan | 0.0132 | 1 | 0.0800917 | 0.0332156 | 1x | 0 | 3 |
| 2000 | Materialized top-L | 0.00626667 | 0.5 | 0.00418581 | 0.00450239 | 19.1341x | 0.0176925 | 3 |
| 5000 | Factor scan | 0.00343333 | 1 | 0.123847 | 0.0562554 | 1x | 0 | 3 |
| 5000 | Materialized top-L | 0.0015 | 0.5 | 0.00452888 | 0.00483033 | 27.346x | 0.0070939 | 3 |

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
