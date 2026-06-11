| Dataset | Path | Seeds | Mean ms (95% CI) | Factor fidelity@10 | Observed recall@10 |
| --- | --- | --- | --- | --- | --- |
| bitcoin_alpha | Raw sparse | 2 | 0.0838 [-0.0181, 0.1856] | - | 1.000 |
| bitcoin_alpha | Factor scan | 2 | 0.0248 [0.0211, 0.0284] | 1.000 | 0.033 |
| bitcoin_alpha | Exact index | 2 | 0.0415 [0.0258, 0.0572] | 1.000 | 0.033 |
| bitcoin_alpha | Materialized Top-L=10 | 2 | 0.0052 [0.0047, 0.0056] | 1.000 | 0.033 |
| bitcoin_otc | Raw sparse | 2 | 0.0672 [0.0620, 0.0725] | - | 1.000 |
| bitcoin_otc | Factor scan | 2 | 0.0320 [-0.0230, 0.0871] | 1.000 | 0.087 |
| bitcoin_otc | Exact index | 2 | 0.0517 [-0.0622, 0.1657] | 1.000 | 0.087 |
| bitcoin_otc | Materialized Top-L=10 | 2 | 0.0063 [-0.0099, 0.0225] | 1.000 | 0.087 |
| enron_temporal | Raw sparse | 2 | 0.0790 [0.0705, 0.0875] | - | 1.000 |
| enron_temporal | Factor scan | 2 | 0.0464 [0.0259, 0.0668] | 1.000 | 0.825 |
| enron_temporal | Exact index | 2 | 0.0650 [0.0445, 0.0855] | 1.000 | 0.825 |
| enron_temporal | Materialized Top-L=10 | 2 | 0.0061 [0.0052, 0.0070] | 1.000 | 0.825 |
| ogbl_collab | Raw sparse | 2 | 0.0763 [0.0395, 0.1131] | - | 1.000 |
| ogbl_collab | Factor scan | 2 | 0.0300 [0.0253, 0.0346] | 1.000 | 0.005 |
| ogbl_collab | Exact index | 2 | 0.0517 [0.0111, 0.0924] | 1.000 | 0.005 |
| ogbl_collab | Materialized Top-L=10 | 2 | 0.0059 [0.0050, 0.0068] | 1.000 | 0.005 |
