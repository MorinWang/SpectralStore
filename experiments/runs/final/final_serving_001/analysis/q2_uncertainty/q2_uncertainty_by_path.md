| Dataset | Path | Seeds | Mean ms (95% CI) | Factor fidelity@10 | Observed recall@10 |
| --- | --- | --- | --- | --- | --- |
| bitcoin_alpha | Raw sparse | 10 | 0.0829 [0.0727, 0.0930] | - | 1.000 |
| bitcoin_alpha | Factor scan | 10 | 0.1063 [0.0939, 0.1187] | 1.000 | 0.008 |
| bitcoin_alpha | Exact index | 10 | 0.0157 [0.0143, 0.0170] | 1.000 | 0.008 |
| bitcoin_alpha | Materialized Top-L=10 | 10 | 0.0062 [0.0054, 0.0070] | 1.000 | 0.008 |
| bitcoin_otc | Raw sparse | 10 | 0.0867 [0.0710, 0.1024] | - | 1.000 |
| bitcoin_otc | Factor scan | 10 | 0.0635 [0.0301, 0.0970] | 1.000 | 0.021 |
| bitcoin_otc | Exact index | 10 | 0.0150 [0.0132, 0.0168] | 1.000 | 0.021 |
| bitcoin_otc | Materialized Top-L=10 | 10 | 0.0054 [0.0051, 0.0057] | 1.000 | 0.021 |
| enron_temporal | Raw sparse | 10 | 0.1296 [0.1178, 0.1415] | - | 1.000 |
| enron_temporal | Factor scan | 10 | 0.1574 [0.1220, 0.1928] | 1.000 | 0.951 |
| enron_temporal | Exact index | 10 | 0.0895 [0.0845, 0.0944] | 1.000 | 0.951 |
| enron_temporal | Materialized Top-L=10 | 10 | 0.0057 [0.0049, 0.0065] | 1.000 | 0.951 |
| ogbl_collab | Raw sparse | 10 | 0.1230 [0.1055, 0.1406] | - | 1.000 |
| ogbl_collab | Factor scan | 10 | 0.0310 [0.0303, 0.0317] | 1.000 | 0.019 |
| ogbl_collab | Exact index | 10 | 0.0222 [0.0217, 0.0228] | 1.000 | 0.019 |
| ogbl_collab | Materialized Top-L=10 | 10 | 0.0052 [0.0051, 0.0053] | 1.000 | 0.019 |
