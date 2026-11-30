# HQNN, experiment 04: data re-uploading

## Question

Schuld, Sweke and Meyer (2021) showed that the output of a variational circuit is a partial Fourier series in the input data, and that the set of available frequencies is determined by how many times the data are loaded into the circuit. The notebook in `HQNN_Prob_01` shows this on the simplest example: with a single encoding the model equals $\cos(x+\theta)$ and contains a single frequency. In all experiments of `HQNN_Valid_01` the data were also loaded once, before the first layer. This experiment tests the theory directly and checks whether re-uploading helps on a real task.

## Experimental design

**Part A: a single-qubit model and its Fourier series.** The model is $f(x) = a\langle Z\rangle + c$, where the circuit alternates trainable `Rot` rotations with $r$ loadings $R_X(x)$. The target function contains three harmonics:

$$g(x) = 0.5\cos x + 0.3\sin(2x + 0.4) + 0.2\cos(3x + 1.0).$$

According to the theory, with $r$ loadings the model can contain only frequencies from 0 to $r$. With $r = 1$ it can therefore approximate only the first harmonic, with $r = 2$ the first two, and from $r = 3$ onwards it can approximate $g$ fully. For each $r \in \{1, 2, 3, 4\}$ the model is trained for 600 Adam steps from 5 random initialisations. The error (MSE) and the harmonic amplitudes of the fitted function, obtained with a fast Fourier transform, are recorded.

**Part B: MNIST.** The hybrid model from `HQNN_Valid_01` is used: 4 qubits, angle encoding, `Rot` layers with a CNOT ring. Two variants are compared. In the first the features are encoded once before the first layer, as before. In the second the same angles are loaded again before each of the $L$ layers. Both variants have the same number of trainable parameters, because re-uploading reuses the same angles. Depth $L \in \{1, 2, 3, 4\}$, 5 seeds, with an MLP of the same size as a reference. The training procedure and hyperparameter selection are the same as in `HQNN_Valid_01`.

## Results

The full tables are in `results/reuploading_summary.md`, and the plot for part A is `results/toy.png`.

**Part A.** Amplitudes of the harmonics of the fitted function, averaged over 5 initialisations. For the target function they equal 0.5, 0.3 and 0.2.

| Loadings r | MSE (median) | Frequency 1 | Frequency 2 | Frequency 3 | Frequency 4 |
|---|---|---|---|---|---|
| 1 | 6.4e-02 | 0.500 | 0.000 | 0.000 | 0.000 |
| 2 | 2.0e-02 | 0.503 | 0.299 | 0.000 | 0.000 |
| 3 | 5.7e-14 | 0.500 | 0.300 | 0.200 | 0.000 |
| 4 | 3.3e-05 | 0.500 | 0.300 | 0.198 | 0.009 |

The theory is confirmed exactly. With one loading the model reproduces the first harmonic perfectly and contains no higher harmonics at all, to within rounding. Its error of 0.064 coincides with the energy of the two harmonics it cannot represent, $(0.3^2 + 0.2^2)/2 = 0.065$. With two loadings the second harmonic appears, and the error drops to 0.020, which is the energy of the third harmonic alone, $0.2^2/2$. With three loadings the target function is recovered to machine precision on all 5 initialisations. With four loadings the model may in principle contain frequency 4, and some initialisations show a small spurious amplitude there (up to 0.026), which the optimiser did not fully remove in 600 steps. Frequency 5 never appears, as the theory requires.

**Part B. MNIST, digits 3 and 8, 4 qubits (5 seeds)**

| Layers L | Single encoding | Re-uploading | MLP | Re-uploading − single | better / equal / worse | p |
|---|---|---|---|---|---|---|
| 1 | 0.840 ± 0.020 | 0.840 ± 0.020 | 0.848 ± 0.023 | +0.000 ± 0.000 | 0 / 5 / 0 | |
| 2 | 0.847 ± 0.020 | 0.840 ± 0.032 | 0.847 ± 0.010 | −0.007 ± 0.017 | 2 / 1 / 2 | 0.414 |
| 3 | 0.842 ± 0.010 | 0.843 ± 0.016 | 0.843 ± 0.010 | +0.001 ± 0.007 | 2 / 2 / 1 | 0.778 |
| 4 | 0.843 ± 0.017 | 0.851 ± 0.028 | 0.847 ± 0.012 | +0.008 ± 0.019 | 3 / 1 / 1 | 0.398 |

With $L = 1$ the two variants coincide by construction, and they gave identical results on all seeds, so this row serves as a check of the code (the t-test is undefined there, which is why `reuploading_summary.md` shows `nan`). The single-encoding results reproduce the depth series of `HQNN_Valid_01` to the third decimal place. At no depth does re-uploading change test accuracy significantly: the differences are below one percentage point and change sign. Re-uploading slightly raises training accuracy at $L = 4$ (0.867 against 0.856), which agrees with the richer frequency spectrum, but this does not carry over to the test set.

## What follows

Part A gives a clean numerical confirmation of the theorem of Schuld, Sweke and Meyer and makes a good illustration for the theoretical chapter: the number of data loadings directly bounds which frequencies a quantum model can represent, and the error with too few loadings equals exactly the energy of the missing harmonics.

Part B shows that on MNIST with 4 features this extra expressiveness is not needed. All models, hybrid and classical, reach the same ceiling of about 0.85 that is set by the information in four principal components (see also the depth series of `HQNN_Valid_01`). Re-uploading therefore does not help here, not because it does not work, but because the expressiveness of the circuit is not the bottleneck of this task.

## How to run

The code uses the shared framework from the neighbouring folder `HQNN_Valid_01`, so both folders must sit side by side.

| Command | What it does | Time on 2 processes |
|---|---|---|
| `python reuploading.py --toy` | part A only | about 1 to 2 minutes |
| `python reuploading.py` | both parts | about 10 minutes |
| `python reuploading.py --summary` | tables `results/reuploading_summary.md` and plot `results/toy.png` from existing CSVs | seconds |

An interrupted run can be repeated with the same command; rows that have already been computed are skipped.
