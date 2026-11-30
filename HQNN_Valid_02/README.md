# HQNN, experiment 02: is the amplitude encoding effect explained by quadratic forms?

## Question

The amp16 series in `HQNN_Valid_01` produced the only reproducible effect of the whole study. With amplitude encoding of 16 features into 4 qubits the hybrid model on MNIST was more accurate than an MLP of the same size on 12 of 15 seeds (p = 0.001). The README of that series proposed an explanation. Each circuit output $\langle Z_k\rangle = \langle\psi|U^\dagger Z_k U|\psi\rangle$ with a normalised input $\psi = (Wx+b)/\|Wx+b\|$ is a quadratic form in $\psi$, and the output layer takes a linear combination of them. If the effect is created by this type of function rather than by the quantum circuit as such, classical models with the same type of function should catch up with the hybrid model. This experiment tests that hypothesis.

## Models compared

All models receive the same 16 principal components on the same data splits (60/20/20, 15 seeds). The hybrid model, the MLP, the MLP with normalisation, logistic regression and the SVM with an RBF kernel are taken from `HQNN_Valid_01`, where they had already been computed, and for Breast Cancer they are computed here for seeds 5 to 14. There are six new classical models, all with a quadratic inductive bias.

| Model | What it is |
|---|---|
| Copy with orthogonal O | The same architecture as the hybrid model, but the quantum circuit is replaced by an arbitrary trainable 16×16 orthogonal matrix $O$: the outputs equal $\sum_j s_{kj}(Ou)_j^2$, where $s_{kj}=\pm1$ match the eigenvalues of $Z_k$ on the basis states. |
| Copy with unitary U | The same with an arbitrary complex unitary matrix; this function class fully contains the hybrid model. |
| Free quadratic forms | Four forms $u^\top A_k u$ with arbitrary symmetric $A_k$, the widest class of this kind. |
| SVM with a polynomial kernel of degree 2 on u | A kernel method with the same type of function, $u = x/\|x\|$. |
| Logistic regression on monomials of u | A linear model over all monomials of degree at most 2 of the normalised vector. |
| Logistic regression on monomials of x | The same without normalisation; checks whether normalisation is needed at all. |

The neural models are trained with the same procedure as in `HQNN_Valid_01`: Adam, learning rates 0.01 and 0.05, 40 epochs, with weights and learning rate selected on validation. For the logistic regressions C is selected on validation from {0.01, 0.1, 1, 10}; for the polynomial SVM C is selected from {0.1, 1, 10} and the kernel's free term from {0, 1}. Before the runs it was verified that the classical copy with $O = I$ produces exactly the same $\langle Z_k\rangle$ as PennyLane with amplitude encoding.

## Results

The full tables are in `results/quad_summary.md`, and the plot is `results/quad.png`. In the table, "better / equal / worse" gives the number of seeds on which the model in that row was more accurate than the hybrid model, equally accurate, or less accurate.

**MNIST, digits 3 and 8 (15 seeds)**

| Model | Parameters | Test accuracy | Model − hybrid | better / equal / worse | p |
|---|---|---|---|---|---|
| Hybrid (amplitude encoding) | 306 | 0.965 ± 0.013 | | | |
| Copy with orthogonal O | 402 | 0.962 ± 0.015 | −0.003 ± 0.010 | 5 / 3 / 7 | 0.238 |
| Free quadratic forms | 826 | 0.963 ± 0.013 | −0.002 ± 0.015 | 6 / 0 / 9 | 0.613 |
| Copy with unitary U | 538 | 0.958 ± 0.015 | −0.007 ± 0.013 | 4 / 0 / 11 | 0.050 |
| SVM, polynomial kernel 2, on u | 117 support vectors | 0.969 ± 0.013 | +0.004 ± 0.010 | 9 / 0 / 6 | 0.115 |
| Logistic regression on monomials of u | 153 | 0.974 ± 0.013 | +0.009 ± 0.017 | 11 / 0 / 4 | 0.057 |
| Logistic regression on monomials of x | 153 | 0.981 ± 0.009 | +0.016 ± 0.018 | 11 / 0 / 4 | 0.003 |
| MLP | 306 | 0.955 ± 0.016 | −0.010 ± 0.010 | 1 / 2 / 12 | 0.001 |
| MLP with normalisation | 312 | 0.954 ± 0.016 | −0.011 ± 0.010 | 2 / 0 / 13 | 0.001 |
| Logistic regression | 17 | 0.951 ± 0.016 | −0.014 ± 0.010 | 3 / 0 / 12 | 0.000 |
| SVM (RBF) | 224 support vectors | 0.974 ± 0.009 | +0.009 ± 0.012 | 11 / 0 / 4 | 0.014 |

**Breast Cancer Wisconsin (15 seeds).** The hybrid model reaches 0.964 ± 0.014. The classical copies and the free quadratic forms give 0.968 to 0.970, the polynomial SVM 0.967, the MLP 0.969, and plain logistic regression 0.973. None of these differences from the hybrid model is significant except for logistic regression (p = 0.034, in favour of the classical model). The logistic regressions on monomials are noticeably worse here (0.933 and 0.952), so quadratic features do not help on this dataset.

## What follows

The hypothesis is confirmed. A classical model with exactly the same type of function, in which the quantum circuit is replaced by an arbitrary orthogonal matrix, is indistinguishable from the hybrid model on MNIST (0.962 against 0.965, p = 0.24). The four free quadratic forms behave the same way (0.963, p = 0.61). The advantage of the hybrid model over the MLP is therefore created by the quadratic type of function, not by anything specifically quantum.

Simpler quadratic models turned out to be even better than the hybrid model. Logistic regression on all degree-2 monomials of the original features has half as many parameters (153 against 306), yet reaches 0.981 and beats the hybrid model on 11 of 15 seeds (p = 0.003). Normalisation is not needed for this: on the normalised vector the same regression reaches 0.974. This also shows why the MLP lost. For telling a 3 from an 8 by 16 principal components, pairwise products of the components are important, and a small single-hidden-layer tanh MLP represents them worse than a model in which they are built in explicitly.

The copy with an arbitrary unitary matrix formally contains the hybrid model as a special case, but it came out slightly worse (0.958, p = 0.050). A plausible reason is that a dense 16×16 unitary matrix is harder to optimise than the 24 rotation angles of the circuit, and the small parameter space of the circuit acts as a regulariser. With eleven comparisons in the table, a p-value of this size cannot be considered a reliable result, so in the coursework text it should be mentioned only as an observation.

With 15 seeds on Breast Cancer, the hybrid model with amplitude encoding no longer loses significantly to the MLP (0.964 against 0.969, p = 0.34). In the encoding series with 5 seeds the difference looked larger (0.958 against 0.970). This is another example of why conclusions drawn from 5 seeds must be phrased carefully.

The conclusion for the results chapter is that the only effect found for the hybrid model is fully explained by the quadratic inductive bias of amplitude encoding and is reproduced by classical models of the same kind, including simpler ones.

## How to run

The code uses the shared framework from the neighbouring folder `HQNN_Valid_01`, so both folders must sit side by side. `python quad_forms.py` computes the missing runs and builds the summary, and `python quad_forms.py --summary` only rebuilds the tables and plot from the existing `results/quad.csv`. A full run from scratch takes about 15 minutes on two processes. The `source` column of `results/quad.csv` shows which rows were taken from `HQNN_Valid_01`.
