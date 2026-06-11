| Path | Latency (ms) | P95 (ms) | Fac. agr. | Scope/raw | Index/raw |
| --- | --- | --- | --- | --- | --- |
| Raw sparse | 0.359 | 0.465 | - | 1.00x | 0.00x |
| Factor scan | 0.066 | 0.076 | 1.000 | 0.10x | 0.00x |
| Exact index | 0.061 | 0.147 | 1.000 | 0.17x | 0.07x |
| Materialized Top-L=10 | 0.0054 | 0.0065 | 1.000 | 6.23x | 6.12x |
