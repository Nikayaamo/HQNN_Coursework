# Summary of experiment 02

Total rows: 330; seeds 0–14, 16 features, 4 qubits.

## MNIST, digits 3 and 8

| Model | Parameters | Test accuracy | Training | Model − hybrid | better / equal / worse | p (paired t-test) |
|---|---|---|---|---|---|---|
| Hybrid (amplitude encoding) | 306 | 0.965 ± 0.013 | 0.993 |  |  |  |
| Quadratic copy, any unitary U | 538 | 0.958 ± 0.015 | 0.994 | -0.007 ± 0.013 | 4 / 0 / 11 | 0.050 |
| Quadratic copy, any orthogonal O | 402 | 0.962 ± 0.015 | 0.990 | -0.003 ± 0.010 | 5 / 3 / 7 | 0.238 |
| 4 free quadratic forms | 826 | 0.963 ± 0.013 | 0.992 | -0.002 ± 0.015 | 6 / 0 / 9 | 0.613 |
| SVM, polynomial kernel 2, on u | 117 supp. vec. | 0.969 ± 0.013 | 0.987 | +0.004 ± 0.010 | 9 / 0 / 6 | 0.115 |
| Logistic regression on monomials of u | 153 | 0.974 ± 0.013 | 0.996 | +0.009 ± 0.017 | 11 / 0 / 4 | 0.057 |
| Logistic regression on monomials of x | 153 | 0.981 ± 0.009 | 0.996 | +0.016 ± 0.018 | 11 / 0 / 4 | 0.003 |
| MLP | 306 | 0.955 ± 0.016 | 0.991 | -0.010 ± 0.010 | 1 / 2 / 12 | 0.001 |
| MLP with normalisation | 312 | 0.954 ± 0.016 | 0.980 | -0.011 ± 0.010 | 2 / 0 / 13 | 0.001 |
| Logistic regression | 17 | 0.951 ± 0.016 | 0.955 | -0.014 ± 0.010 | 3 / 0 / 12 | 0.000 |
| SVM (RBF) | 224 supp. vec. | 0.974 ± 0.009 | 0.991 | +0.009 ± 0.012 | 11 / 0 / 4 | 0.014 |

## Breast Cancer Wisconsin

| Model | Parameters | Test accuracy | Training | Model − hybrid | better / equal / worse | p (paired t-test) |
|---|---|---|---|---|---|---|
| Hybrid (amplitude encoding) | 306 | 0.964 ± 0.014 | 0.991 |  |  |  |
| Quadratic copy, any unitary U | 538 | 0.970 ± 0.013 | 0.990 | +0.006 ± 0.014 | 7 / 5 / 3 | 0.136 |
| Quadratic copy, any orthogonal O | 402 | 0.970 ± 0.009 | 0.989 | +0.006 ± 0.015 | 8 / 4 / 3 | 0.146 |
| 4 free quadratic forms | 826 | 0.968 ± 0.014 | 0.994 | +0.004 ± 0.018 | 6 / 5 / 4 | 0.380 |
| SVM, polynomial kernel 2, on u | 83 supp. vec. | 0.967 ± 0.011 | 0.986 | +0.004 ± 0.019 | 8 / 0 / 7 | 0.479 |
| Logistic regression on monomials of u | 153 | 0.933 ± 0.019 | 0.988 | -0.031 ± 0.022 | 1 / 0 / 14 | 0.000 |
| Logistic regression on monomials of x | 153 | 0.952 ± 0.015 | 0.987 | -0.012 ± 0.018 | 6 / 0 / 9 | 0.027 |
| MLP | 306 | 0.969 ± 0.011 | 0.982 | +0.005 ± 0.021 | 8 / 2 / 5 | 0.340 |
| MLP with normalisation | 312 | 0.965 ± 0.012 | 0.980 | +0.001 ± 0.017 | 6 / 3 / 6 | 0.788 |
| Logistic regression | 17 | 0.973 ± 0.010 | 0.981 | +0.009 ± 0.014 | 11 / 0 / 4 | 0.034 |
| SVM (RBF) | 128 supp. vec. | 0.954 ± 0.017 | 0.992 | -0.009 ± 0.020 | 7 / 0 / 8 | 0.096 |
