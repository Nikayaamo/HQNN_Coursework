# HQNN, Valid stage: experiments and results

This folder contains the code for all experiments of the coursework, the results of six series, and two separate experiments on measurement noise and on gradient variance. Any series can be rerun with a single command and will reproduce the same numbers, because every source of randomness is fixed through the seed.

## How to run

Install the dependencies once with `pip install -r requirements.txt`. All commands below are run from this folder.

| Command | What it does | Time on 2 processes |
|---|---|---|
| `python run_experiments.py --list` | lists all series and the number of runs in each | |
| `python run_experiments.py base --workers 2` | baseline comparison of the hybrid model with classical ones | about 5 min |
| `python run_experiments.py depth --workers 2` | circuit depth from 1 to 6 layers | about 6 min |
| `python run_experiments.py encoding --workers 2` | angle and amplitude encoding | about 2 min |
| `python run_experiments.py amp16 --workers 2` | re-test of amplitude encoding on 15 seeds | about 5 min |
| `python run_experiments.py entanglement --workers 2` | circuit with and without entanglement | about 3 min |
| `python run_experiments.py noise --workers 2` | depolarising noise on the exact simulator | about 15 min |
| `python noise_shots.py` | noise combined with a finite number of measurements | about 25 min |
| `python barren_plateaus.py` | gradient variance as a function of the number of qubits | about 15 min |
| `python summarize.py all` | tables `results/*_summary.md` and plots `results/*.png` | seconds |

Configurations that have already been computed are skipped, so an interrupted series can be restarted with the same command. If the same configuration already exists in another series (for example, the entangled circuit with L = 2 coincides with the baseline one), its row is copied rather than recomputed. `noise_shots.py --plot` and `barren_plateaus.py --plot` redraw the corresponding plots from the existing CSV files without recomputing anything.

## Code structure

`hqnn_exp.py` contains all shared logic: loading and preparing the data, the hybrid model, the classical models, and a single training procedure. One run is described by a `Config` object with the fields dataset, model, number of qubits, number of features, encoding, circuit depth, presence of entanglement, noise level and seed. `run_experiments.py` holds the configuration grids for all series and writes the results to `results/<series>.csv`. `noise_shots.py` and `barren_plateaus.py` are organised differently from the regular series, so they are separate scripts. `summarize.py` turns the CSV files into tables and plots.

## Methodology

For every seed the data are split anew into training, validation and test parts in a 60/20/20 ratio, stratified by class. Principal component analysis (PCA) and scaling are fitted on the training part only, so no information from the test set reaches the model. With angle encoding the number of principal components equals the number of qubits, so "4 features" means 4 qubits.

The hybrid model consists of a linear layer, a quantum circuit and a linear output layer. With angle encoding the output of the first layer passes through $\tanh(\cdot)\cdot\pi/2$ and is fed into $R_Y$ rotations. With amplitude encoding the vector is normalised to unit length and written into the amplitudes of the state. These are followed by $L$ variational layers, each consisting of a `Rot` rotation on every qubit and a ring of CNOTs. The outputs of the circuit are the expectation values $\langle Z_i\rangle$ of all qubits.

There are four classical models. An MLP with one hidden layer is sized so that its parameter count nearly matches the hybrid model (for example, 51 against 54 with 4 qubits and L = 2). The "MLP with normalisation" serves as a control for amplitude encoding: it has the same input layer and the same normalisation to unit length as the hybrid model, but an ordinary hidden layer instead of the quantum circuit. Logistic regression and an SVM with an RBF kernel are included as strong standard models, whose importance is stressed by Bowles, Ahmed and Schuld (2024).

All models are tuned by the same rule, so that none gains an advantage through more careful tuning. The neural models are trained for 40 epochs (30 in the noise series) with Adam at two learning rates, 0.01 and 0.05. The weights from the epoch with the highest validation accuracy are kept, and the learning rate is selected on the same validation set. For logistic regression and the SVM, C is selected from {0.1, 1, 10} on validation. The test set is used only once, for the final number. In the tables, "better / equal / worse" gives the number of seeds on which the hybrid model was more accurate, equally accurate or less accurate on the same data split.

MNIST is represented by a subsample of 1000 images (500 each of the digits 3 and 8) from the open dataset distributed with the mlxtend library. The file `data/mnist38.npz` is already included in the folder. Breast Cancer Wisconsin (569 samples, 30 features) is built into scikit-learn. The test set contains 200 MNIST images or 114 Breast Cancer samples, so a single error changes accuracy by 0.005 and 0.009 respectively.

## Results

### 1. Baseline comparison (`base`)

| Dataset | Features | Hybrid | MLP | Logistic regression | SVM |
|---|---|---|---|---|---|
| MNIST 3 and 8 | 4 | 0.847 ± 0.020 | 0.847 ± 0.010 | 0.846 ± 0.011 | 0.851 ± 0.018 |
| MNIST 3 and 8 | 8 | 0.946 ± 0.019 | 0.950 ± 0.017 | 0.934 ± 0.019 | 0.961 ± 0.022 |
| Breast Cancer | 4 | 0.970 ± 0.010 | 0.967 ± 0.014 | 0.968 ± 0.018 | 0.961 ± 0.019 |
| Breast Cancer | 8 | 0.977 ± 0.005 | 0.977 ± 0.010 | 0.977 ± 0.008 | 0.967 ± 0.011 |

In all four settings the hybrid model differs from the best classical model by no more than 0.015, and almost everywhere the difference is smaller than the spread between seeds. The per-seed comparison gives a mixed picture with no systematic advantage. The largest gap appeared on MNIST with 8 features, where the SVM beat the hybrid model on 4 of 5 seeds, by 0.015 on average, that is by about three images out of 200. On the simulator the hybrid model trains 15 to 70 times slower than the MLP.

### 2. Circuit depth (`depth`)

On MNIST with 4 qubits the accuracy of the hybrid model stays between 0.840 and 0.847 for any depth from 1 to 6 layers, and that of an MLP of the same size between 0.840 and 0.848. At no depth does the difference between them exceed the spread between seeds. Training accuracy is also about 0.85, so the models neither overfit nor underfit. With 4 features the ceiling is set by the data themselves: four principal components are not enough to reliably distinguish a 3 from an 8. The training time of the hybrid model grows linearly with depth, from 12.9 to 36.4 seconds.

### 3. Data encoding (`encoding`, `amp16`)

When the number of features is the same (4), amplitude encoding into 2 qubits performs as well as angle encoding into 4 qubits: 0.849 against 0.847 on MNIST and 0.961 against 0.970 on Breast Cancer. Amplitude encoding saves qubits (it needs $\log_2 d$ instead of $d$), and at this problem size quality does not suffer.

The only notable effect in the entire study appeared with amplitude encoding of 16 features into 4 qubits on MNIST. Here the hybrid model beat the MLP on 4 of 5 seeds and never lost, so this variant was re-tested on 15 seeds, with an additional control model that uses the same normalisation.

| Model (MNIST, 16 features, 15 seeds) | Test accuracy |
|---|---|
| Hybrid, amplitude encoding into 4 qubits | 0.965 ± 0.013 |
| MLP | 0.955 ± 0.016 |
| MLP with normalisation | 0.954 ± 0.016 |
| Logistic regression | 0.951 ± 0.016 |
| SVM (RBF) | 0.974 ± 0.009 |

The hybrid model is more accurate than the MLP on 12 of 15 seeds (p = 0.001, paired t-test) and more accurate than the MLP with normalisation on 13 of 15 (p = 0.001). On seeds 5 to 14, which were not part of the original series, the effect persists: 8 wins, 1 tie and 1 loss against the MLP, p = 0.033. The advantage over a neural network of the same size therefore reproduces and is not explained by input normalisation alone.

This cannot be called a quantum advantage, for two reasons. The SVM with an RBF kernel remains more accurate than the hybrid model (0.974 against 0.965, better on 11 of 15 seeds, p = 0.014). On Breast Cancer the same encoding variant gives no effect: there the hybrid model is worse than the MLP (0.958 against 0.970). A plausible explanation is that the circuit outputs $\langle\psi|U^\dagger Z_i U|\psi\rangle$ are quadratic forms in the normalised feature vector. This is a particular inductive bias related to kernel methods, and on MNIST it turned out to suit the data better than that of a small MLP. Within the scope of this coursework this hypothesis can only be stated, not tested.

### 4. Entanglement (`entanglement`)

| Dataset | Qubits | With CNOT ring | Without CNOT | Difference | better / equal / worse |
|---|---|---|---|---|---|
| MNIST 3 and 8 | 4 | 0.847 ± 0.020 | 0.843 ± 0.013 | +0.004 ± 0.011 | 4 / 0 / 1 |
| MNIST 3 and 8 | 8 | 0.946 ± 0.019 | 0.946 ± 0.007 | +0.000 ± 0.016 | 2 / 0 / 3 |
| Breast Cancer | 4 | 0.970 ± 0.010 | 0.960 ± 0.018 | +0.011 ± 0.011 | 3 / 2 / 0 |
| Breast Cancer | 8 | 0.977 ± 0.005 | 0.972 ± 0.007 | +0.005 ± 0.005 | 3 / 2 / 0 |

Without CNOTs each qubit processes its own feature independently, and the circuit decomposes into a set of single-qubit models. Even so, quality drops by no more than 0.011. On MNIST the difference is indistinguishable from noise; on Breast Cancer entanglement never made the result worse and adds 0.5 to 1 percentage point on average. This agrees with the finding of Bowles, Ahmed and Schuld (2024) that removing entanglement often barely changes performance.

### 5. Noise (`noise`, `noise_shots`)

On the exact simulator depolarising noise has no effect on accuracy at all: it stays between 0.846 and 0.849 for any p from 0 to 0.2. The reason follows from the form of the channel. Depolarising a qubit multiplies every non-identity Pauli component by $(1 - 4p/3)$, so it mainly shrinks the outputs $\langle Z_i\rangle$ towards zero. The simulator returns them exactly, and the next linear layer simply compensates for the shrinkage.

On a real device $\langle Z_i\rangle$ are estimated from a finite number of circuit executions, and the shrunken signal starts to drown in measurement noise. The script `noise_shots.py` emulates this: a given number of measurements is sampled from the exact distribution over bit strings, $\langle Z_i\rangle$ are estimated from them, and these estimates are passed to the output layer.

| p | Exact ⟨Z⟩ | 10000 shots | 1000 shots | 100 shots |
|---|---|---|---|---|
| 0 | 0.847 | 0.847 | 0.844 | 0.840 |
| 0.05 | 0.846 | 0.845 | 0.842 | 0.841 |
| 0.1 | 0.848 | 0.846 | 0.844 | 0.829 |
| 0.2 | 0.846 | 0.846 | 0.842 | 0.821 |

With 1000 or more measurements the model barely notices either the noise or the sampling statistics. With 100 measurements the loss grows with the noise level: 0.007 without noise and 0.025 at p = 0.2. The methodological conclusion is that a noise experiment that ignores the finite number of measurements gives an overly optimistic picture.

### 6. Vanishing gradients (`barren_plateaus.py`)

For circuits with random parameters the variance of the derivative of the cost function with respect to one parameter was computed, using 200 circuits per point. Two entangling layers were compared: the CNOT ring (as in the coursework model) and a "brickwork" layer, where CNOTs are placed first on the pairs (0,1), (2,3), … and then on (1,2), (3,4), ….

| Circuit | Cost | Depth | n = 2 | n = 6 | n = 10 |
|---|---|---|---|---|---|
| CNOT ring | local ⟨Z₀⟩ | L = 2 | 2.1e-01 | 6.1e-03 | 2.2e-04 |
| CNOT ring | global ⟨Z…Z⟩ | L = 2 | 3.8e-02 | 4.2e-03 | 3.4e-04 |
| brickwork | local ⟨Z₀⟩ | L = 2 | 2.6e-01 | 3.2e-01 | 2.7e-01 |
| brickwork | global ⟨Z…Z⟩ | L = 2 | 1.5e-01 | 2.5e-03 | 3.4e-04 |
| both circuits | both costs | L = 40 | about 1.4e-01 | about 8e-03 | about 5e-04 |

Deep circuits (L = 40) lose the gradient exponentially with the number of qubits for either cost, as predicted by McClean et al. (2018). For the shallow brickwork circuit with a local cost the variance stays at about 0.3 for any n, in line with the result of Cerezo et al. (2021) that barren plateaus depend on the cost function.

An unexpected result concerns the coursework circuit itself. For the CNOT ring the variance drops by a factor of about 1000 from 2 to 10 qubits even at L = 2 with a local cost. The reason is that the CNOTs in the ring are applied one after another. Tracing them in reverse order (the Heisenberg picture), each CNOT carries the operator $Z$ over to the neighbouring qubit, and a single ring turns $Z_0$ into the product $Z_1 Z_2 \cdots Z_{n-1}$ (verified numerically). Within one layer a local observable becomes almost global. With 4 and 8 qubits the variance is still sufficient (0.04 and 0.0014), and the model trains normally. However, this particular circuit cannot be scaled to tens of qubits; that would require a local structure such as the brickwork layout.

## Overall conclusions for the results chapter

In none of the settings with angle encoding did the hybrid model show a systematic advantage over classical models of the same size. The differences do not exceed 1 to 1.5 percentage points and lie within the spread between seeds. Quality is determined primarily by the amount of information in the input (the number of principal components), not by the type of model, the depth of the circuit or the presence of entanglement.

The only reproducible effect is associated with amplitude encoding of 16 features on MNIST. There the hybrid model is consistently more accurate than an MLP of the same size, including an MLP with the same normalisation, but it is outperformed by the SVM, and the effect is absent on the second dataset. This points to an inductive bias that suits these data, not to a quantum advantage.

Two methodological results matter independently of the model comparison. First, noise is almost invisible on the exact simulator, and its effect appears only once the finite number of measurements is taken into account. Second, vanishing gradients depend on how exactly the entangling layer is built: the CNOT ring, which is often used by default, loses the gradient as the number of qubits grows even at small depth.

## Limitations

All experiments were performed on a simulator with 2 to 10 qubits and on small samples. Five seeds and test sets of 200 and 114 samples make it possible to detect differences of the order of one or two percentage points, but not to claim that the models are equivalent. Many series were run, so a single significant result could have appeared by chance. This is why the amplitude encoding effect was re-tested on new seeds. Noise was modelled with a single channel type, and the finite number of measurements was taken into account only at evaluation, not during training.
