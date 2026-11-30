# Summary of experiment 04

## Part A: single-qubit model and Fourier series

Harmonic amplitudes of the fitted function (mean over initialisations). For the target function they equal 0.5, 0.3 and 0.2 at frequencies 1, 2 and 3.

| Loadings r | MSE (median) | Frequency 1 | Frequency 2 | Frequency 3 | Frequency 4 |
|---|---|---|---|---|---|
| 1 | 6.4e-02 | 0.500 | 0.000 | 0.000 | 0.000 |
| 2 | 2.0e-02 | 0.503 | 0.299 | 0.000 | 0.000 |
| 3 | 5.7e-14 | 0.500 | 0.300 | 0.200 | 0.000 |
| 4 | 3.3e-05 | 0.500 | 0.300 | 0.198 | 0.009 |

## Part B: MNIST 3 and 8, 4 qubits

| Layers L | Single encoding | Re-uploading | MLP | Re-uploading − single | better / equal / worse | p |
|---|---|---|---|---|---|---|
| 1 | 0.840 ± 0.020 | 0.840 ± 0.020 | 0.848 ± 0.023 | +0.000 ± 0.000 | 0 / 5 / 0 | nan |
| 2 | 0.847 ± 0.020 | 0.840 ± 0.032 | 0.847 ± 0.010 | -0.007 ± 0.017 | 2 / 1 / 2 | 0.414 |
| 3 | 0.842 ± 0.010 | 0.843 ± 0.016 | 0.843 ± 0.010 | +0.001 ± 0.007 | 2 / 2 / 1 | 0.778 |
| 4 | 0.843 ± 0.017 | 0.851 ± 0.028 | 0.847 ± 0.012 | +0.008 ± 0.019 | 3 / 1 / 1 | 0.398 |
