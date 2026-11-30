# Summary of series `amp16`

Total rows: 75.

## Re-test of amplitude encoding of 16 features on an extended number of seeds

| Model | Test accuracy | Training accuracy |
|---|---|---|
| Hybrid | 0.965 ± 0.013 | 0.993 ± 0.008 |
| MLP | 0.955 ± 0.016 | 0.991 ± 0.010 |
| MLP with normalisation | 0.954 ± 0.016 | 0.980 ± 0.012 |
| Logistic regression | 0.951 ± 0.016 | 0.955 ± 0.007 |
| SVM (RBF) | 0.974 ± 0.009 | 0.991 ± 0.010 |

| Comparison | Difference, mean ± std | better / equal / worse | p (paired t-test) | p (Wilcoxon) |
|---|---|---|---|---|
| hybrid − MLP | +0.010 ± 0.010 | 12 / 2 / 1 | 0.001 | 0.009 |
| hybrid − MLP with normalisation | +0.011 ± 0.010 | 13 / 0 / 2 | 0.001 | 0.003 |
| hybrid − Logistic regression | +0.014 ± 0.010 | 12 / 0 / 3 | 0.000 | 0.002 |
| hybrid − SVM (RBF) | -0.009 ± 0.012 | 4 / 0 / 11 | 0.014 | 0.031 |
