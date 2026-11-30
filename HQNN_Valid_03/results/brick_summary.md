# Summary of experiment 03

MNIST 3 and 8, angle encoding, L = 2, 5 seeds.

| Qubits | Model | Parameters | Test accuracy | Training | Best epoch | ‖∇‖ over the circuit at initialisation | ‖∇‖ over the input layer at initialisation | Time, s |
|---|---|---|---|---|---|---|---|---|
| 8 | Hybrid, CNOT ring | 138 | 0.946 ± 0.019 | 0.965 | 19.0 | 2.6e-02 | 5.2e-02 | 41 |
| 8 | Hybrid, brickwork | 138 | 0.954 ± 0.023 | 0.966 | 15.0 | 5.2e-02 | 1.5e-01 | 41 |
| 8 | MLP of the same size | 134 | 0.950 ± 0.017 | 0.970 | 17.0 |  | 2.6e-01 | 1 |
| 10 | Hybrid, CNOT ring | 192 | 0.946 ± 0.016 | 0.972 | 15.4 | 1.5e-02 | 3.4e-02 | 116 |
| 10 | Hybrid, brickwork | 192 | 0.946 ± 0.017 | 0.985 | 15.6 | 3.9e-02 | 9.8e-02 | 112 |
| 10 | MLP of the same size | 197 | 0.941 ± 0.015 | 0.980 | 16.2 |  | 2.6e-01 | 2 |

## Paired differences on identical splits

| Qubits | Comparison | Difference, mean ± std | better / equal / worse | p (paired t-test) |
|---|---|---|---|---|
| 8 | Hybrid, brickwork − Hybrid, CNOT ring | +0.008 ± 0.010 | 4 / 0 / 1 | 0.140 |
| 8 | Hybrid, CNOT ring − MLP of the same size | -0.004 ± 0.013 | 2 / 1 / 2 | 0.528 |
| 8 | Hybrid, brickwork − MLP of the same size | +0.004 ± 0.011 | 2 / 2 / 1 | 0.456 |
| 10 | Hybrid, brickwork − Hybrid, CNOT ring | +0.000 ± 0.013 | 2 / 0 / 3 | 1.000 |
| 10 | Hybrid, CNOT ring − MLP of the same size | +0.005 ± 0.013 | 4 / 0 / 1 | 0.430 |
| 10 | Hybrid, brickwork − MLP of the same size | +0.005 ± 0.020 | 2 / 1 / 2 | 0.600 |
