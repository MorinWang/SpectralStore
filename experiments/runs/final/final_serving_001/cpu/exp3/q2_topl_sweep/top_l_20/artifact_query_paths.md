# Exp3 Q2 Query Path Summary

This file summarizes the query-path roles used by the scaling diagnostic.

## Speed path

- Query semantics: factor-only top-k semantics.
- Interpretation boundary: Materialized top-L is a factor-layer speed path. Its agreement should be interpreted against factor-space top-k results.

| n | path | raw recall@k | factor fidelity@k | latency ms | p95 ms | speedup vs group scan | index/raw | seeds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | Factor scan | 0.0272 | 1 | 0.0722304 | 0.0288532 | 1x | 0 | 3 |
| 1000 | Materialized top-L | 0.0272 | 1 | 0.00547485 | 0.00638073 | 13.1931x | 0.1417 | 3 |
| 2000 | Factor scan | 0.0132 | 1 | 0.0293577 | 0.0345172 | 1x | 0 | 3 |
| 2000 | Materialized top-L | 0.0132 | 1 | 0.00660261 | 0.00741634 | 4.44638x | 0.07077 | 3 |
| 5000 | Factor scan | 0.00343333 | 1 | 0.104593 | 0.0534433 | 1x | 0 | 3 |
| 5000 | Materialized top-L | 0.00343333 | 1 | 0.00610459 | 0.00693889 | 17.1336x | 0.0283756 | 3 |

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
