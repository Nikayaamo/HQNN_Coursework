# HQNN, experiment 05: learning curves over the size of the training set

## Question

The quantum machine learning literature sometimes claims that quantum models generalise better when few training examples are available. In `HQNN_Valid_01` all models were trained on 600 samples, and at that size there were hardly any differences. This experiment checks whether a difference appears with 25 to 400 samples.

## Experimental design

The training set is reduced to 25, 50, 100, 200 and 400 samples. The subsample is stratified and depends on the seed. The validation and test parts stay the same as in `HQNN_Valid_01` (200 images each), so accuracy at different sizes can be compared directly. Principal component analysis and scaling are, as before, fitted on the full training part. Rows for 600 samples are taken from `HQNN_Valid_01`.

One methodological detail concerns the number of training steps. With a fixed 40 epochs, a model trained on 25 samples would take only 40 gradient steps instead of about 760 with 600 samples, and it would lose simply because it was undertrained. The number of epochs therefore grows inversely with the size, $\lceil 40 \cdot 600 / n \rceil$, so that the model takes roughly the same number of steps at any size. Validation accuracy is checked about 40 times per run, as with the full size, and the weights and learning rate are selected on it.

Two settings on MNIST with the digits 3 and 8 are compared. The first uses angle encoding of 4 features into 4 qubits; the second uses amplitude encoding of 16 features into 4 qubits, where the hybrid model beat the MLP in `HQNN_Valid_01`. In each setting four models are trained: the hybrid model, an MLP of the same size, logistic regression and an SVM with an RBF kernel. Everything is computed on 5 seeds.

## Results

The full tables are in `results/curves_summary.md`, and the plot is `results/curves.png`. "Hybrid − MLP" gives the mean difference and, in brackets, the number of seeds on which the hybrid model was better / equal / worse.

**Angle encoding, 4 qubits, 4 features**

| Training size | Hybrid | MLP | Logistic regression | SVM (RBF) | Hybrid − MLP |
|---|---|---|---|---|---|
| 25 | 0.758 ± 0.043 | 0.794 ± 0.028 | 0.791 ± 0.045 | 0.744 ± 0.053 | −0.036 (0 / 0 / 5) |
| 50 | 0.798 ± 0.046 | 0.816 ± 0.041 | 0.820 ± 0.028 | 0.811 ± 0.029 | −0.018 (2 / 0 / 3) |
| 100 | 0.823 ± 0.013 | 0.845 ± 0.015 | 0.838 ± 0.010 | 0.834 ± 0.013 | −0.022 (1 / 0 / 4) |
| 200 | 0.817 ± 0.021 | 0.839 ± 0.009 | 0.838 ± 0.012 | 0.841 ± 0.011 | −0.022 (0 / 1 / 4) |
| 400 | 0.840 ± 0.017 | 0.838 ± 0.018 | 0.842 ± 0.015 | 0.848 ± 0.016 | +0.002 (2 / 1 / 2) |
| 600 | 0.847 ± 0.020 | 0.847 ± 0.010 | 0.846 ± 0.011 | 0.851 ± 0.018 | +0.000 (2 / 2 / 1) |

**Amplitude encoding, 4 qubits, 16 features**

| Training size | Hybrid | MLP | Logistic regression | SVM (RBF) | Hybrid − MLP |
|---|---|---|---|---|---|
| 25 | 0.701 ± 0.060 | 0.803 ± 0.057 | 0.800 ± 0.076 | 0.818 ± 0.070 | −0.102 (1 / 0 / 4) |
| 50 | 0.836 ± 0.044 | 0.896 ± 0.030 | 0.895 ± 0.029 | 0.922 ± 0.029 | −0.060 (0 / 0 / 5) |
| 100 | 0.930 ± 0.038 | 0.926 ± 0.035 | 0.941 ± 0.029 | 0.959 ± 0.022 | +0.004 (3 / 0 / 2) |
| 200 | 0.951 ± 0.015 | 0.936 ± 0.032 | 0.939 ± 0.022 | 0.971 ± 0.010 | +0.015 (3 / 0 / 2) |
| 400 | 0.952 ± 0.022 | 0.950 ± 0.023 | 0.949 ± 0.016 | 0.972 ± 0.012 | +0.002 (3 / 0 / 2) |
| 600 | 0.967 ± 0.014 | 0.953 ± 0.017 | 0.955 ± 0.012 | 0.975 ± 0.005 | +0.014 (4 / 1 / 0) |

With angle encoding the hybrid model is the weakest or nearly the weakest model at every size up to 200 samples. With 25 samples it loses to the MLP on all 5 seeds (by 0.036, p = 0.028); from 50 to 200 samples it trails the MLP by about 2 percentage points (p between 0.09 and 0.30). Only from 400 samples onwards does it catch up with the classical models.

With amplitude encoding the gap at small sizes is much larger. With 25 samples the hybrid model reaches 0.701 against 0.803 for the MLP and 0.818 for the SVM; with 50 samples it loses to the MLP on all 5 seeds (by 0.060, p = 0.050). The reason is visible in the training accuracy: with up to 200 samples the hybrid model fits the training set perfectly (accuracy 1.000), because its 306 parameters far exceed the number of examples, and it overfits. From 100 samples onwards it matches the MLP and logistic regression, and its advantage over the MLP becomes noticeable only with the full 600 samples (+0.014, better on 4 of 5 seeds, p = 0.025), which agrees with `HQNN_Valid_01`. The SVM with an RBF kernel is the most accurate model at every size in this setting.

## What follows

The claim that quantum models generalise better from few examples is not supported in this study; on MNIST the opposite is observed. At small training sizes the hybrid model is less accurate than classical models in both settings, and with amplitude encoding it overfits strongly. The hybrid model reaches the level of classical models only once there is enough data, and its single advantage, over the MLP with amplitude encoding, appears only at the full training size and, as experiment 02 shows, is explained by the quadratic form of its function.

The results at small sizes are noisy: the spread between seeds reaches 0.04 to 0.07, and each size uses only 5 seeds. For this reason the individual differences in the table should be read as a trend and not as precise estimates. The direction of the effect, however, is the same in both settings and at every size up to 200.

## How to run

The code uses the shared framework from the neighbouring folder `HQNN_Valid_01`, so both folders must sit side by side.

| Command | What it does | Time on 2 processes |
|---|---|---|
| `python learning_curves.py` | the whole experiment, `results/curves.csv` | about 10 minutes |
| `python learning_curves.py --summary` | tables `results/curves_summary.md` and plot `results/curves.png` from the existing CSV | seconds |

An interrupted run can be repeated with the same command; rows that have already been computed are skipped. The `source` column of `results/curves.csv` shows which rows for 600 samples were taken from `HQNN_Valid_01`.
