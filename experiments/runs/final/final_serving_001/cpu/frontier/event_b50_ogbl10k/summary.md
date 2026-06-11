# Exp3 Query and Index Benchmark Summary

- Dataset: `ogbl_collab`, nodes 10000, time steps 47
- Output rows: 7
- This summary reports query latency, index paths, recall, fidelity, speedup, and storage metrics.

## Fastest Path by Query

- Q2: `spectralstore_unified` / `materialized_index`, mean 0.005105 ms/query, p95 0.005930 ms/query
- Q5: `spectralstore_unified` / `residual_threshold_0`, mean 224.424130 ms/query, p95 609.971017 ms/query

## Q2 Path Matrix

| method | path | raw recall@k | factor fidelity@k | event fidelity@k | speedup | mean ms | p95 ms | index bytes | index/raw |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `spectralstore_unified` | `scan_factor_only` | 0.0206 | 1 | 0.8465 | 1 | 0.0715919 | 0.0630205 | 0 | 0 |
| `spectralstore_unified` | `scan_residual` | 0.0717 | 0.8465 | 1 | 0.00208122 | 34.399 | 51.8279 | 0 | 0 |
| `spectralstore_unified` | `materialized_index` | 0.0206 | 1 | 0.8465 | 14.0225 | 0.00510549 | 0.0059302 | 37600000 | 6.12426 |
| `spectralstore_unified` | `exact_index_residual_rerank` | 0.0706 | 0.8454 | 0.9955 | 0.0282273 | 2.53626 | 2.71757 | 400000 | 0.0651517 |
| `spectralstore_unified` | `semantic_observed_event` | 0.0706 | 0.8454 | 0.9955 | 0.00141138 | 50.7248 | 52.8559 | 400000 | 0.0651517 |
