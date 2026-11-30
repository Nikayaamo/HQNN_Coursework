# Summary of series `encoding`

Total rows: 120.

## Angle and amplitude encoding

| Dataset | Encoding | Qubits | Features | Hybrid | MLP | Logistic regression | SVM | Parameters (hybrid / MLP) | Hybrid − MLP | better / equal / worse |
|---|---|---|---|---|---|---|---|---|---|---|
| MNIST, digits 3 and 8 | angle | 4 | 4 | 0.847 ± 0.020 | 0.847 ± 0.010 | 0.846 ± 0.011 | 0.851 ± 0.018 | 54 / 51 | +0.000 ± 0.013 | 2 / 2 / 1 |
| MNIST, digits 3 and 8 | amplitude | 2 | 4 | 0.849 ± 0.024 | 0.841 ± 0.012 | 0.846 ± 0.011 | 0.851 ± 0.018 | 38 / 37 | +0.008 ± 0.023 | 3 / 1 / 1 |
| MNIST, digits 3 and 8 | amplitude | 4 | 16 | 0.967 ± 0.014 | 0.953 ± 0.017 | 0.955 ± 0.012 | 0.975 ± 0.005 | 306 / 306 | +0.014 ± 0.009 | 4 / 1 / 0 |
| Breast Cancer Wisconsin | angle | 4 | 4 | 0.970 ± 0.010 | 0.967 ± 0.014 | 0.968 ± 0.018 | 0.961 ± 0.019 | 54 / 51 | +0.004 ± 0.008 | 3 / 1 / 1 |
| Breast Cancer Wisconsin | amplitude | 2 | 4 | 0.961 ± 0.005 | 0.960 ± 0.013 | 0.968 ± 0.018 | 0.961 ± 0.019 | 38 / 37 | +0.002 ± 0.014 | 1 / 2 / 2 |
| Breast Cancer Wisconsin | amplitude | 4 | 16 | 0.958 ± 0.017 | 0.970 ± 0.010 | 0.967 ± 0.011 | 0.956 ± 0.014 | 306 / 306 | -0.012 ± 0.026 | 1 / 1 / 3 |
