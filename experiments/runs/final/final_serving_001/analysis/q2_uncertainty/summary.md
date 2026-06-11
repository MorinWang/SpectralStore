# Q2 Uncertainty Analysis

- Run root: `experiments/runs/final/final_serving_001/cpu/exp3/q2_uncertainty`
- Summary files: 40
- Latency sample rows: 84000
- Datasets: bitcoin_alpha, bitcoin_otc, enron_temporal, ogbl_collab

## Paired Tests

| Dataset | Pairs | Comparator | Mat. ms | Comp. ms | Speedup | Speedup 95% CI | p-value | p<0.05 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bitcoin_alpha | 10 | Exact index | 0.0062 | 0.0157 | 2.56x | [2.40, 2.73] | 0.0000 | yes |
| bitcoin_otc | 10 | Exact index | 0.0054 | 0.0150 | 2.79x | [2.46, 3.12] | 0.0000 | yes |
| enron_temporal | 10 | Exact index | 0.0057 | 0.0895 | 15.92x | [14.63, 17.21] | 0.0000 | yes |
| ogbl_collab | 10 | Exact index | 0.0052 | 0.0222 | 4.31x | [4.22, 4.41] | 0.0000 | yes |
