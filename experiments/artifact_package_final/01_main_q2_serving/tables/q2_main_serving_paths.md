| Dataset | Path | Latency (ms) | Fac. agr. | Total/raw |
| --- | --- | --- | --- | --- |
| Bitcoin-Alpha | Raw sparse | 0.083 | - | 1.00x |
| Bitcoin-Alpha | Raw Top-10 cache | 0.0051 | 0.007 | 18.23x |
| Bitcoin-Alpha | Factor scan | 0.106 | 1.000 | 8.82x |
| Bitcoin-Alpha | Exact index | 0.016 | 1.000 | 8.97x |
| Bitcoin-Alpha | Materialized Top-L=10 | 0.0062 | 1.000 | 20.31x |
| Bitcoin-OTC | Raw sparse | 0.087 | - | 1.00x |
| Bitcoin-OTC | Raw Top-10 cache | 0.0051 | 0.018 | 16.95x |
| Bitcoin-OTC | Factor scan | 0.064 | 1.000 | 8.17x |
| Bitcoin-OTC | Exact index | 0.015 | 1.000 | 8.30x |
| Bitcoin-OTC | Materialized Top-L=10 | 0.0054 | 1.000 | 18.80x |
| Enron | Raw sparse | 0.130 | - | 1.00x |
| Enron | Raw Top-10 cache | 0.0061 | 0.951 | 5.30x |
| Enron | Factor scan | 0.157 | 1.000 | 6.51x |
| Enron | Exact index | 0.089 | 1.000 | 6.55x |
| Enron | Materialized Top-L=10 | 0.0057 | 1.000 | 9.38x |
| OGBL-Collab | Raw sparse | 0.123 | - | 1.00x |
| OGBL-Collab | Raw Top-10 cache | 0.0054 | 0.019 | 8.60x |
| OGBL-Collab | Factor scan | 0.031 | 1.000 | 0.41x |
| OGBL-Collab | Exact index | 0.022 | 1.000 | 0.47x |
| OGBL-Collab | Materialized Top-L=10 | 0.0052 | 1.000 | 5.48x |
