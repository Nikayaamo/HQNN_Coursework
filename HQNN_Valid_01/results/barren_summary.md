# Summary of series `barren`

Total rows: 40.

## Gradient variance Var(∂C/∂θ) over random circuits

| Circuit | Cost | Depth | n = 2 | n = 4 | n = 6 | n = 8 | n = 10 |
|---|---|---|---|---|---|---|---|
| CNOT ring | local ⟨Z₀⟩ | L = 2 | 2.1e-01 | 3.8e-02 | 6.1e-03 | 1.4e-03 | 2.2e-04 |
| CNOT ring | local ⟨Z₀⟩ | L = 40 | 1.4e-01 | 3.0e-02 | 9.7e-03 | 1.7e-03 | 5.2e-04 |
| CNOT ring | global ⟨Z…Z⟩ | L = 2 | 3.8e-02 | 8.0e-02 | 4.2e-03 | 4.2e-03 | 3.4e-04 |
| CNOT ring | global ⟨Z…Z⟩ | L = 40 | 1.3e-01 | 3.2e-02 | 8.8e-03 | 1.8e-03 | 5.5e-04 |
| brickwork | local ⟨Z₀⟩ | L = 2 | 2.6e-01 | 3.0e-01 | 3.2e-01 | 2.5e-01 | 2.7e-01 |
| brickwork | local ⟨Z₀⟩ | L = 40 | 1.5e-01 | 3.2e-02 | 7.8e-03 | 2.0e-03 | 4.5e-04 |
| brickwork | global ⟨Z…Z⟩ | L = 2 | 1.4e-01 | 6.1e-02 | 2.5e-03 | 6.8e-04 | 3.4e-04 |
| brickwork | global ⟨Z…Z⟩ | L = 40 | 1.3e-01 | 3.0e-02 | 7.6e-03 | 2.3e-03 | 4.5e-04 |

The plot is produced by `barren_plateaus.py` itself (results/barren.png).
