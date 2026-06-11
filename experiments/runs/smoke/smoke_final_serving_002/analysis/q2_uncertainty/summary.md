# Q2 Uncertainty Analysis

- Run root: `experiments/runs/smoke/smoke_final_serving_002/cpu/exp3/q2_uncertainty`
- Summary files: 8
- Latency sample rows: 368
- Datasets: bitcoin_alpha, bitcoin_otc, enron_temporal, ogbl_collab

## Paired Tests

| Dataset | Pairs | Comparator | Mat. ms | Comp. ms | Speedup | Speedup 95% CI | p-value | p<0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bitcoin_alpha | 2 | Factor scan | 0.0052 | 0.0248 | 4.79x | [4.48, 5.10] | 0.0082 | yes |
| bitcoin_otc | 2 | Factor scan | 0.0063 | 0.0320 | 5.16x | [0.63, 9.70] | 0.0753 | no |
| enron_temporal | 2 | Factor scan | 0.0061 | 0.0464 | 7.62x | [3.12, 12.11] | 0.0265 | yes |
| ogbl_collab | 2 | Factor scan | 0.0059 | 0.0300 | 5.07x | [5.06, 5.07] | 0.0078 | yes |
