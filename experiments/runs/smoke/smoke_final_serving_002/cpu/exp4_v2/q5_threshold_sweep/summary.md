# Exp4_v2 Query Semantics Summary

- Purpose: evaluate residuals as event/anomaly layers rather than clean corrections.
- Normal/background queries use the clean expected graph as truth and prefer factor-only paths.
- Observed/event queries use the attacked observed graph as truth and prefer factor+residual paths.
- Anomaly queries use attack edges as truth and prefer residual-only or Q5 paths.

## Semantic Metrics

- `sparse_spike` eps=0.0020, tau=0.0000, `spectralstore_unified`: clean Q1 factor/residual=0.0738/4.0093, observed Q1 factor/residual=3.9559/0.0000, residual F1=0.7967, Q5 F1=0.7967, sparse ratio=0.1190
- `sparse_spike` eps=0.0020, tau=1.0000, `spectralstore_unified`: clean Q1 factor/residual=0.0738/4.0093, observed Q1 factor/residual=3.9559/0.0000, residual F1=0.7967, Q5 F1=0.8951, sparse ratio=0.1190
- `targeted_cross_community` eps=0.0020, tau=0.0000, `spectralstore_unified`: clean Q1 factor/residual=0.0268/0.3276, observed Q1 factor/residual=0.9482/0.8867, residual F1=0.0701, Q5 F1=0.0701, sparse ratio=0.1196
- `targeted_cross_community` eps=0.0020, tau=1.0000, `spectralstore_unified`: clean Q1 factor/residual=0.0268/0.3276, observed Q1 factor/residual=0.9482/0.8867, residual F1=0.0701, Q5 F1=0.0161, sparse ratio=0.1196

## Interpretation

- If factor+residual is worse against clean truth, this indicates that residuals reintroduce observed events.
- If factor+residual is better against observed truth, residuals are useful for observed/event query paths.
- If residual or Q5 paths have F1 signal on attack edges, residual-only paths can support anomaly queries.
- `q1_attack_*` and `q4_attack_*` fields are retained only as compatibility aliases.
