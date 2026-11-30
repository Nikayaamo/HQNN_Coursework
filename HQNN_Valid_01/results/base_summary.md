# Summary of series `base`

Total rows: 80.

## Accuracy by model

| Dataset | Features | Model | Test accuracy | Training accuracy | Parameters | Time, s | Seeds |
|---|---|---|---|---|---|---|---|
| MNIST, digits 3 and 8 | 4 | Hybrid | 0.847 ± 0.020 | 0.849 | 54 | 19.6 | 5 |
| MNIST, digits 3 and 8 | 4 | MLP | 0.847 ± 0.010 | 0.843 | 51 | 1.3 | 5 |
| MNIST, digits 3 and 8 | 4 | Logistic regression | 0.846 ± 0.011 | 0.833 | 5 | 0.0 | 5 |
| MNIST, digits 3 and 8 | 4 | SVM (RBF) | 0.851 ± 0.018 | 0.871 | 247 (support vectors) | 0.0 | 5 |
| MNIST, digits 3 and 8 | 8 | Hybrid | 0.946 ± 0.019 | 0.965 | 138 | 49.5 | 5 |
| MNIST, digits 3 and 8 | 8 | MLP | 0.950 ± 0.017 | 0.970 | 134 | 0.7 | 5 |
| MNIST, digits 3 and 8 | 8 | Logistic regression | 0.934 ± 0.019 | 0.932 | 9 | 0.0 | 5 |
| MNIST, digits 3 and 8 | 8 | SVM (RBF) | 0.961 ± 0.022 | 0.970 | 188 (support vectors) | 0.1 | 5 |
| Breast Cancer Wisconsin | 4 | Hybrid | 0.970 ± 0.010 | 0.965 | 54 | 11.4 | 5 |
| Breast Cancer Wisconsin | 4 | MLP | 0.967 ± 0.014 | 0.965 | 51 | 0.4 | 5 |
| Breast Cancer Wisconsin | 4 | Logistic regression | 0.968 ± 0.018 | 0.962 | 5 | 0.0 | 5 |
| Breast Cancer Wisconsin | 4 | SVM (RBF) | 0.961 ± 0.019 | 0.972 | 94 (support vectors) | 0.0 | 5 |
| Breast Cancer Wisconsin | 8 | Hybrid | 0.977 ± 0.005 | 0.988 | 138 | 32.0 | 5 |
| Breast Cancer Wisconsin | 8 | MLP | 0.977 ± 0.010 | 0.988 | 134 | 0.4 | 5 |
| Breast Cancer Wisconsin | 8 | Logistic regression | 0.977 ± 0.008 | 0.988 | 9 | 0.0 | 5 |
| Breast Cancer Wisconsin | 8 | SVM (RBF) | 0.967 ± 0.011 | 0.994 | 84 (support vectors) | 0.0 | 5 |

## Paired differences on identical splits

| Dataset | Features | Comparison | Difference, mean ± std | Hybrid better / equal / worse |
|---|---|---|---|---|
| MNIST, digits 3 and 8 | 4 | hybrid − MLP | +0.000 ± 0.013 | 2 / 2 / 1 |
| MNIST, digits 3 and 8 | 4 | hybrid − Logistic regression | +0.001 ± 0.014 | 3 / 0 / 2 |
| MNIST, digits 3 and 8 | 4 | hybrid − SVM (RBF) | -0.004 ± 0.007 | 2 / 0 / 3 |
| MNIST, digits 3 and 8 | 8 | hybrid − MLP | -0.004 ± 0.013 | 2 / 1 / 2 |
| MNIST, digits 3 and 8 | 8 | hybrid − Logistic regression | +0.012 ± 0.014 | 4 / 0 / 1 |
| MNIST, digits 3 and 8 | 8 | hybrid − SVM (RBF) | -0.015 ± 0.012 | 1 / 0 / 4 |
| Breast Cancer Wisconsin | 4 | hybrid − MLP | +0.004 ± 0.008 | 3 / 1 / 1 |
| Breast Cancer Wisconsin | 4 | hybrid − Logistic regression | +0.002 ± 0.011 | 4 / 0 / 1 |
| Breast Cancer Wisconsin | 4 | hybrid − SVM (RBF) | +0.009 ± 0.016 | 4 / 0 / 1 |
| Breast Cancer Wisconsin | 8 | hybrid − MLP | +0.000 ± 0.006 | 1 / 3 / 1 |
| Breast Cancer Wisconsin | 8 | hybrid − Logistic regression | +0.000 ± 0.006 | 3 / 0 / 2 |
| Breast Cancer Wisconsin | 8 | hybrid − SVM (RBF) | +0.011 ± 0.016 | 2 / 0 / 3 |
