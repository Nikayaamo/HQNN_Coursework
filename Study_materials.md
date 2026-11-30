# Study materials for the HQNN coursework

The list is ordered in the sequence in which it is best worked through and is tied to the stages of the coursework. The guiding principle is not to read everything in a row, but to take exactly what the current stage requires and to check what has been understood in code right away (the notebook `HQNN_Prob_01/HQNN_stage1_theory.ipynb` is organised in exactly this way).

## Prob stage: mathematics and the foundations of quantum computing

**1. Linear algebra over the complex numbers (1 to 2 days if there are gaps).** One needs to be comfortable with complex conjugation, the conjugate transpose of a matrix, eigenvectors, unitary and Hermitian matrices, and the Kronecker product. The video series "Essence of linear algebra" by 3Blue1Brown on YouTube is good for intuition, and the first lesson of the Watrous course from item 2 is enough for rigour.

**2. John Watrous, "Basics of Quantum Information" (the main theoretical source, about 5 hours of video plus text).** A rigorous but accessible university-level course covering single systems, multiple systems, quantum circuits and entanglement. The first four lessons are sufficient for the coursework. The lectures are available on the IBM Quantum Learning platform and on the Qiskit YouTube channel, and the whole series of Watrous courses is also published as a free book on arXiv, which is convenient to cite in the bibliography.
- Course: https://quantum.cloud.ibm.com/learning/courses (section "Basics of Quantum Information")
- Book: J. Watrous, "Understanding Quantum Information and Computation", arXiv:2507.11536, https://arxiv.org/abs/2507.11536

**3. PennyLane Codebook (practice, in parallel with item 2).** Interactive modules with exercises in PennyLane, the same library used in the coursework. The "Foundations of Quantum Computing" path is worth completing, especially the modules on qubits, single-qubit gates, measurement and multi-qubit systems.
- https://pennylane.ai/codebook

**4. qmlcourse by the ODS community (in Russian).** An open course on quantum machine learning in Russian, built on PennyLane. Useful when an English explanation does not click and it helps to read the same material in Russian.
- https://github.com/quantum-ods/qmlcourse

## Valid stage: variational circuits, training, experiments

**5. PennyLane demo "Turning quantum nodes into Torch Layers".** A short practical tutorial on exactly the construction used in the coursework: `qml.qnn.TorchLayer` and hybrid models in PyTorch.
- https://pennylane.ai/qml/demos/tutorial_qnn_module_torch

**6. Papers that must be read (and cited).** Read them in this order, one evening per paper. It is enough to understand the problem statement, the main result and the figures; the proofs can be skipped. All of them are freely available on arXiv.
- K. Mitarai, M. Negoro, M. Kitagawa, K. Fujii. Quantum circuit learning. Phys. Rev. A 98, 032309 (2018). arXiv:1803.00745. One of the first formulations of a low-depth circuit as a trainable model.
- M. Schuld, V. Bergholm, C. Gogolin, J. Izaac, N. Killoran. Evaluating analytic gradients on quantum hardware. Phys. Rev. A 99, 032331 (2019). arXiv:1811.11184. The parameter-shift rule derived in the notebook.
- M. Cerezo et al. Variational quantum algorithms. Nature Reviews Physics 3, 625–644 (2021). arXiv:2012.09265. A review of the whole field of variational algorithms, a good backbone for the theoretical chapter.
- J. McClean et al. Barren plateaus in quantum neural network training landscapes. Nature Communications 9, 4812 (2018). arXiv:1803.11173. Why gradients vanish as the number of qubits grows; needed for the gradient variance plot.
- M. Schuld, R. Sweke, J. J. Meyer. The effect of data encoding on the expressive power of variational quantum machine learning models. Phys. Rev. A 103, 032430 (2021). arXiv:2008.08605. The model as a Fourier series in the data; explains what the encoding contributes.
- J. Bowles, S. Ahmed, M. Schuld. Better than classical? The subtle art of benchmarking quantum machine learning models (2024). arXiv:2403.07059. The most important paper for the methodology of the coursework: in a large benchmark classical models outperformed quantum ones overall, and hybrid models behaved roughly like their classical "backbone". This is where the rules for a fair comparison come from (equal tuning conditions, several seeds, a strong classical baseline).

## Final stage: deeper reading and reference books

**7. M. Schuld, F. Petruccione. Machine Learning with Quantum Computers, 2nd edition, Springer, 2021.** The main monograph on the topic: data encoding, variational circuits as models, the connection with kernel methods. The book is not free, so it is worth checking access through the university library. Chapters 4 and 5 are the ones to read; the rest as needed.

**8. M. Nielsen, I. Chuang. Quantum Computation and Quantum Information.** The classic reference cited by almost everyone. It does not need to be read in full; chapter 2 (quantum mechanics for computation) and section 4.2 on single-qubit gates are enough as a source of citations.

## Suggested pace for the first two weeks

The first week goes to lessons 1 to 4 of the Watrous course and the corresponding Codebook modules, one lesson a day, checking every topic in the Prob stage notebook. The second week is for the papers by Mitarai and by Schuld et al. (parameter-shift) and for the TorchLayer demo, after which the theoretical chapter can be written. The papers by Cerezo, McClean, Schuld–Sweke–Meyer and Bowles are read in parallel with the Valid stage experiments.
