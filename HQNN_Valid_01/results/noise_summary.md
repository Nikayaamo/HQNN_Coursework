# Summary of series `noise`

Total rows: 30.

## Effect of depolarising noise

| Depolarisation probability p | Test accuracy | Training accuracy | Time, s |
|---|---|---|---|
| 0 | 0.847 ± 0.020 | 0.849 ± 0.014 | 12.6 |
| 0.01 | 0.847 ± 0.016 | 0.849 ± 0.017 | 48.1 |
| 0.03 | 0.849 ± 0.018 | 0.849 ± 0.015 | 49.3 |
| 0.05 | 0.846 ± 0.019 | 0.853 ± 0.015 | 48.2 |
| 0.1 | 0.848 ± 0.018 | 0.845 ± 0.014 | 48.9 |
| 0.2 | 0.846 ± 0.017 | 0.836 ± 0.018 | 110.7 |

For reference: the MLP on the same task without noise reaches 0.847 ± 0.010 (series base).
