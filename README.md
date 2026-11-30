# Hybrid Quantum Neural Networks: a fair comparison with classical models

Coursework project (L. N. Gumilyov Eurasian National University, Artificial Intelligence Technologies). The work compares a hybrid quantum-classical classifier with classical models of matched size. In the hybrid model a variational quantum circuit is placed between classical layers, implemented with PennyLane and PyTorch. The work also studies how its quality depends on data encoding, circuit depth, entanglement, noise, the number of qubits and the amount of training data. All quantum circuits are simulated on a CPU.

This is the `english` branch, which contains the complete English version with every experiment computed. The `main` branch holds the Russian version, in which experiments 04 and 05 are prepared but not run.

## Structure

| Folder or file | Contents |
|---|---|
| `HQNN_Prob_01/` | Stage 1 (problem and theory). The notebook `HQNN_stage1_theory.ipynb` derives the required mathematics (qubits, gates, measurement, entanglement, data encoding, the parameter-shift rule), checks every formula numerically, and trains a first minimal hybrid model. |
| `HQNN_Valid_01/` | Stage 2, main experiments, and the shared experimental framework used by all other folders. Series on the baseline comparison, circuit depth, encoding, entanglement and noise, plus a finite-measurement experiment and a gradient-variance (barren plateau) experiment. |
| `HQNN_Valid_02/` | Test of the hypothesis that the amplitude encoding effect is explained by quadratic forms. |
| `HQNN_Valid_03/` | Training with a CNOT ring versus a brickwork entangling layer at 8 and 10 qubits. |
| `HQNN_Valid_04/` | Data re-uploading: a single-qubit Fourier-series test and MNIST. |
| `HQNN_Valid_05/` | Learning curves over the size of the training set. |
| `Study_materials.md` | Courses, books and papers used for the work, ordered by stage. |

Every folder has its own `README.md` with the methodology, the results and the commands to reproduce them.

## Main findings

**Angle encoding.** The hybrid model shows no systematic advantage over classical models of the same size on either MNIST (digits 3 and 8) or Breast Cancer Wisconsin. The differences stay within 1 to 1.5 percentage points and within the spread between seeds. Circuit depth, entanglement and data re-uploading barely affect quality, which is set by the number of input features.

**Amplitude encoding.** The only reproducible effect is that amplitude encoding of 16 features into 4 qubits makes the hybrid model more accurate than an MLP of equal size on MNIST (12 of 15 seeds, p = 0.001). Experiment 02 shows that this effect is fully explained by the quadratic form of the model's function. A classical copy in which the circuit is replaced by an arbitrary orthogonal matrix is indistinguishable from the hybrid model, and logistic regression on pairwise feature products is even more accurate (0.981 against 0.965, p = 0.003).

**Small training sets.** The hybrid model does not generalise better from few examples. With 25 to 200 training samples it is less accurate than the classical models in both settings, and with amplitude encoding it overfits strongly (experiment 05).

**Expressiveness.** Re-uploading the data confirms the Fourier-series theory exactly: a single-qubit model with r loadings contains only frequencies up to r. On MNIST, however, it does not improve accuracy, because the expressiveness of the circuit is not the bottleneck (experiment 04).

**Noise and gradients.** Depolarising noise is invisible on an exact simulator and becomes visible only when a finite number of measurements is emulated. The CNOT ring used in the model loses gradient variance exponentially with the number of qubits even at depth 2. At 8 to 10 qubits this only slows down the first training epochs and does not affect final accuracy (experiment 03).

## How to run

Install the dependencies with `pip install -r HQNN_Valid_01/requirements.txt` (plus `jupyter` for the notebook). The notebook runs in about a minute. The commands for every experimental series are listed in the README of the corresponding folder. The included MNIST subsample in `HQNN_Valid_01/data/` means that no internet connection is required. All experiments are deterministic given the seed and reproduce the same numbers when rerun.
