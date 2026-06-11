# Serving-Scope Frontier

This section contains the new 10K OGBL-Collab serving-scope evidence.

## Headline findings

- Factor backbone only: 0.10x raw.
- Residual layer: 45.93x raw.
- Materialized Top-L storage: 6.12x raw.
- Full serving state: 46.04x raw.

- Raw sparse scan: 0.3592 ms.
- Factor scan: 0.0655 ms, factor agreement@10=1.000.
- Materialized background serving: 0.0054 ms, factor agreement@10=1.000.

- Full residual scan oracle: 34.3990 ms, event agreement@10=1.000.
- Exact residual rerank: 2.5363 ms, event agreement@10=0.996.
- Materialized path under event semantics: event agreement@10=0.847.

## Boundary notes

- The compact part is the factor backbone; the dominant storage overhead comes from retained residuals.
- Materialization is the low-latency endpoint for background factor semantics.
- Exact residual reranking recovers event-sensitive rankings much faster than full residual scan.

## Cost boundary telemetry

These rows are retained for systems transparency, not as a scale-up victory claim.

- frontier_background_ogbl10k: duration 3,090 s, peak RSS 183.3 GiB.
- frontier_event_b50_ogbl10k: duration 3,356 s, peak RSS 183.3 GiB.
