# SpectralStore Final Serving Package

This is the clean final experiment package for the current ICDE draft.

## Included sections

1. `01_main_q2_serving`: multi-dataset background serving results.
2. `02_topl_choice`: Top-L operating-point analysis.
3. `03_serving_scope_frontier`: 10K OGBL-Collab serving-scope frontier.
4. `04_non_q2_diagnostics`: scope diagnostics for Q3/Q4/Q5.

## Main story

- Materialized Top-L=10 is the low-latency endpoint for background factor semantics.
- The factor backbone itself is compact: 0.10x raw.
- Retained residuals dominate full-state storage: 45.93x raw.
- Exact residual reranking restores event-sensitive rankings with agreement@10=0.996 at 2.536 ms.
- Non-Q2 diagnostics are retained as scope checks, not broad superiority claims.

Excluded from this final package:

- Exp6 amortization,
- Exp7 appendix sensitivity.
