# HQNN, experiment 03: CNOT ring versus a "brickwork" circuit during training

## Question

The vanishing gradient experiment in `HQNN_Valid_01` (`barren_plateaus.py`) revealed something unexpected about the coursework circuit itself. For random circuits with a CNOT ring, the variance of the derivative dropped by a factor of about 1000 from 2 to 10 qubits already with two layers. For the "brickwork" circuit with a local cost it stayed at about 0.3 for any number of qubits. That experiment computed gradients of random circuits without any training. Here we check whether the difference matters when training the actual hybrid model.

## Experimental design

The model is the same as in `HQNN_Valid_01`: an input linear layer, angle encoding, two layers of `Rot` with an entangling layer, the outputs $\langle Z_i\rangle$ of all qubits, and an output linear layer. Only the entangling layer changes. In the "ring" variant CNOT(0,1), CNOT(1,2), …, CNOT(n−1,0) are applied one after another, as before. In the "brickwork" variant CNOTs are placed first on the pairs (0,1), (2,3), … and then on (1,2), (3,4), …. Both variants have the same number of parameters.

Data: MNIST with the digits 3 and 8, with the number of principal components equal to the number of qubits, 8 and 10. An MLP of the same size on the same features is trained as a reference. The training procedure and learning-rate selection are the same as in `HQNN_Valid_01`, with 5 seeds. Besides the final accuracy, the learning curve (training loss and validation accuracy per epoch) and the norms of the loss gradient at initialisation are recorded, separately for the parameters of the quantum circuit and for the input layer.

## Results

The full tables are in `results/brick_summary.md`, and the learning curves are in `results/brick_curves.png`.

| Qubits | Model | Parameters | Test accuracy | ‖∇‖ over the circuit at initialisation | ‖∇‖ over the input layer at initialisation |
|---|---|---|---|---|---|
| 8 | Hybrid, CNOT ring | 138 | 0.946 ± 0.019 | 2.6e-02 | 5.2e-02 |
| 8 | Hybrid, brickwork | 138 | 0.954 ± 0.023 | 5.2e-02 | 1.5e-01 |
| 8 | MLP of the same size | 134 | 0.950 ± 0.017 | | 2.6e-01 |
| 10 | Hybrid, CNOT ring | 192 | 0.946 ± 0.016 | 1.5e-02 | 3.4e-02 |
| 10 | Hybrid, brickwork | 192 | 0.946 ± 0.017 | 3.9e-02 | 9.8e-02 |
| 10 | MLP of the same size | 197 | 0.941 ± 0.015 | | 2.6e-01 |

The difference "brickwork minus ring" on identical splits is +0.008 ± 0.010 with 8 qubits (better on 4 of 5 seeds, p = 0.14) and 0.000 ± 0.013 with 10 qubits (2 of 5, p = 1.0). Neither hybrid model differs significantly from the MLP. With 8 qubits the ring circuit reached the same accuracy of 0.946 as in the base series, so the result reproduced.

The difference between the circuits shows up at the start of training. At initialisation the gradient over the circuit parameters is 2 to 2.6 times larger for the brickwork circuit, and the gradient over the input layer almost 3 times larger. As the number of qubits grows from 8 to 10, the circuit gradient of the ring shrinks more than that of the brickwork circuit (by a factor of 1.7 against 1.3). With 10 qubits this is visible after the first epoch: validation accuracy after it is 0.746 for the ring, 0.901 for the brickwork circuit and 0.923 for the MLP. By the fifth epoch, however, all three models reach 0.94 to 0.95, and from then on the curves do not differ. With 10 qubits the brickwork circuit ends up fitting the training set better (loss 0.011 against 0.040, training accuracy 0.985 against 0.972), but this is not reflected in test accuracy.

## What follows

At the sizes of the coursework (8 to 10 qubits) the vanishing gradient of the ring circuit only slows down the first epochs and does not affect the final quality. There are two reasons why the effect on training is much weaker than in the variance experiment. First, that experiment measured the derivative of a single output $\langle Z_0\rangle$ with respect to a single parameter, whereas here the gradient is collected from all outputs of the circuit through a trainable output layer, and some outputs remain sensitive to the parameters. Second, the Adam optimiser normalises the step by the magnitude of each parameter's gradient. As long as the gradient is computed exactly, as on a simulator, its small size hardly matters. On a real device the gradient is estimated from a finite number of measurements, and a small signal would drown in statistical noise. This link to the result of `noise_shots.py` in `HQNN_Valid_01` deserves its own paragraph in the discussion.

The conclusion for the results chapter is as follows. The problem of the ring circuit is one of scaling: with 8 to 10 qubits on an exact simulator it does not affect quality, but its gradient is already 2 to 3 times smaller than that of the brickwork circuit, and the gap grows with the number of qubits. Keeping the ring in the coursework model is therefore acceptable, while for circuits on tens of qubits or for training on a real device a local structure such as brickwork is the more reasonable choice.

## How to run

The code uses the shared framework from the neighbouring folder `HQNN_Valid_01`, so both folders must sit side by side. `python brickwork_training.py` computes the missing runs and builds the summary, and `python brickwork_training.py --summary` only rebuilds the tables and plot from the existing `results/brick.csv`. A full run takes about 20 minutes on two processes; the 10-qubit model trains for about two minutes per seed. The `curve` column of `results/brick.csv` stores the learning curve in JSON format, one pair (training loss, validation accuracy) per epoch.
