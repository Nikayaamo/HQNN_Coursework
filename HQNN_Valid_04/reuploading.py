"""Experiment 04: data re-uploading.

Schuld, Sweke and Meyer (2021) showed that the output of a variational circuit is
a partial Fourier series in the input data, and that the set of frequencies is fixed
by how many times the data are loaded into the circuit. With a single encoding of x
through R(x) on one qubit the model contains only frequency 1 (in the notebook
HQNN_Prob_01 this shows up as f(x; θ) = cos(x + θ)). With r loadings the frequencies
0, 1, ..., r become available.

The experiment has two parts.

Part A (toy). One qubit, model f(x) = a·⟨Z⟩ + c, where the circuit alternates
trainable rotations and r loadings RX(x). The target function contains the
frequencies 1, 2 and 3:
    g(x) = 0.5 cos(x) + 0.3 sin(2x + 0.4) + 0.2 cos(3x + 1.0).
The theory predicts that with r = 1 the model will approximate only the first
harmonic, with r = 2 the first two, and with r ≥ 3 it can approximate g fully. For
every r the model is trained from 5 different initialisations, and the error (MSE)
and the Fourier spectrum of the fitted function are recorded.

Part B (MNIST). The hybrid model from HQNN_Valid_01 (4 qubits, angle encoding) in
two variants: the data are encoded once before the first layer, or again before
each of the L layers. Both variants have the same number of trainable parameters,
because re-uploading reuses the same angles. L = 1, 2, 3, 4; 5 seeds; an MLP of the
same size serves as a reference (its rows coincide with the depth series of
HQNN_Valid_01).

    python reuploading.py            # both parts: results/toy.csv, results/mnist.csv
    python reuploading.py --toy      # part A only (about 1 minute)
    python reuploading.py --summary  # tables and plots only
"""
from __future__ import annotations

import copy
import os
import sys
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "HQNN_Valid_01"))
from hqnn_exp import Config, load_data, make_mlp  # noqa: E402

RESULTS = HERE / "results"
SEEDS = range(5)

# --------------------------------------------------------------------------- part A: Fourier series

TOY_R = (1, 2, 3, 4)
TOY_STEPS = 600


def target(x):
    return 0.5 * np.cos(x) + 0.3 * np.sin(2 * x + 0.4) + 0.2 * np.cos(3 * x + 1.0)


def toy_model(r: int):
    dev = qml.device("default.qubit", wires=1)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, w):
        qml.Rot(w[0, 0], w[0, 1], w[0, 2], wires=0)
        for k in range(r):
            qml.RX(x, wires=0)
            qml.Rot(w[k + 1, 0], w[k + 1, 1], w[k + 1, 2], wires=0)
        return qml.expval(qml.PauliZ(0))

    return circuit


def toy_job(args):
    r, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    circuit = toy_model(r)
    w = torch.nn.Parameter(torch.rand(r + 1, 3) * 2 * np.pi)
    scale = torch.nn.Parameter(torch.tensor(1.0))
    shift = torch.nn.Parameter(torch.tensor(0.0))
    x = torch.linspace(-np.pi, np.pi, 64)
    y = torch.tensor(target(x.numpy()), dtype=torch.float32)
    opt = torch.optim.Adam([w, scale, shift], lr=0.05)
    for _ in range(TOY_STEPS):
        opt.zero_grad()
        loss = ((scale * circuit(x, w).float() + shift - y) ** 2).mean()
        loss.backward()
        opt.step()
    xs = torch.linspace(-np.pi, np.pi, 256, dtype=torch.float64)[:-1]
    with torch.no_grad():
        f = (scale * circuit(xs, w) + shift).numpy()
    spec = np.abs(np.fft.rfft(f)) / len(f) * 2
    row = {"r": r, "seed": seed, "mse": loss.item(), "pred": " ".join(f"{v:.5f}" for v in f)}
    for k in range(6):
        row[f"amp_{k}"] = spec[k] if k > 0 else spec[0] / 2
    print(f"toy r={r} seed={seed} mse={row['mse']:.2e}", flush=True)
    return row


# --------------------------------------------------------------------------- part B: MNIST

MNIST_L = (1, 2, 3, 4)
NQ = 4
EPOCHS, BATCH, LRS = 40, 32, (0.01, 0.05)


class Hybrid(torch.nn.Module):
    def __init__(self, nq: int, n_layers: int, reupload: bool):
        super().__init__()
        dev = qml.device("default.qubit", wires=nq)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            for layer in range(n_layers):
                if layer == 0 or reupload:
                    qml.AngleEmbedding(inputs, wires=range(nq), rotation="Y")
                for w in range(nq):
                    qml.Rot(weights[layer, w, 0], weights[layer, w, 1], weights[layer, w, 2], wires=w)
                for w in range(nq):
                    qml.CNOT(wires=[w, (w + 1) % nq])
            return [qml.expval(qml.PauliZ(w)) for w in range(nq)]

        self.pre = torch.nn.Linear(nq, nq)
        self.q = qml.qnn.TorchLayer(circuit, {"weights": (n_layers, nq, 3)})
        self.post = torch.nn.Linear(nq, 2)

    def forward(self, x):
        return self.post(self.q(torch.tanh(self.pre(x)) * (np.pi / 2)).float())


def _acc(m, X, y):
    with torch.no_grad():
        return (m(X).argmax(1) == y).float().mean().item()


def mnist_job(args):
    model, L, seed = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    X_tr, X_va, X_te, y_tr, y_va, y_te = (torch.tensor(a) for a in load_data("mnist38", NQ, seed))
    best = None
    for lr in LRS:
        torch.manual_seed(seed)
        if model == "mlp":
            m = make_mlp(Config(dataset="mnist38", model="mlp", n_qubits=NQ, n_layers=L))
        else:
            m = Hybrid(NQ, L, reupload=(model == "reupload"))
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(seed)
        best_val, best_state, best_ep = -1.0, None, -1
        for ep in range(EPOCHS):
            perm = torch.randperm(len(X_tr), generator=gen)
            for i in range(0, len(X_tr), BATCH):
                idx = perm[i:i + BATCH]
                opt.zero_grad()
                loss_fn(m(X_tr[idx]), y_tr[idx]).backward()
                opt.step()
            va = _acc(m, X_va, y_va)
            if va > best_val:
                best_val, best_state, best_ep = va, copy.deepcopy(m.state_dict()), ep
        m.load_state_dict(best_state)
        res = {"lr": lr, "best_epoch": best_ep, "train_acc": _acc(m, X_tr, y_tr), "val_acc": best_val,
               "test_acc": _acc(m, X_te, y_te), "n_params": sum(p.numel() for p in m.parameters())}
        if best is None or res["val_acc"] > best["val_acc"]:
            best = res
    row = {"model": model, "n_layers": L, "seed": seed, **best, "seconds": round(time.perf_counter() - t0, 1)}
    print(f"mnist {model:8s} L={L} seed={seed} test={row['test_acc']:.3f} ({row['seconds']}s)", flush=True)
    return row


def _run(fn, jobs, out: Path, keycols):
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    have = {tuple(int(r[k]) if k != "model" else r[k] for k in keycols) for r in rows}
    todo = [j for j in jobs if j not in have]
    print(f"{out.name}: {len(rows)} done, {len(todo)} remaining")
    with Pool(max(1, os.cpu_count() or 2)) as pool:
        for row in pool.imap_unordered(fn, todo):
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)


def compute(toy_only=False):
    RESULTS.mkdir(exist_ok=True)
    _run(toy_job, list(product(TOY_R, SEEDS)), RESULTS / "toy.csv", ("r", "seed"))
    if not toy_only:
        jobs = list(product(("single", "reupload", "mlp"), MNIST_L, SEEDS))
        jobs.sort(key=lambda j: j[0] != "mlp")
        _run(mnist_job, jobs, RESULTS / "mnist.csv", ("model", "n_layers", "seed"))


# --------------------------------------------------------------------------- summary

def summary():
    import matplotlib.pyplot as plt
    md = ["# Summary of experiment 04", ""]
    toy_path, mnist_path = RESULTS / "toy.csv", RESULTS / "mnist.csv"
    if toy_path.exists():
        t = pd.read_csv(toy_path)
        md += ["## Part A: single-qubit model and Fourier series", "",
               "Harmonic amplitudes of the fitted function (mean over initialisations). For the target function they equal 0.5, 0.3 and 0.2 at frequencies 1, 2 and 3.", "",
               "| Loadings r | MSE (median) | Frequency 1 | Frequency 2 | Frequency 3 | Frequency 4 |", "|---|---|---|---|---|---|"]
        for r in TOY_R:
            s = t[t.r == r]
            md.append(f"| {r} | {s.mse.median():.1e} | " + " | ".join(f"{s[f'amp_{k}'].mean():.3f}" for k in range(1, 5)) + " |")
        md.append("")
        fig, ax = plt.subplots(figsize=(8, 4.2))
        xs = np.linspace(-np.pi, np.pi, 256)[:-1]
        ax.plot(xs, target(xs), color="#cfcfcf", lw=7, solid_capstyle="round", zorder=1, label="target g(x)")
        shades = {1: "#86b6ef", 2: "#2a78d6", 3: "#0d366b", 4: "#eb6834"}
        for r in TOY_R:
            s = t[t.r == r].sort_values("mse").iloc[0]
            ax.plot(xs, np.array(s.pred.split(), dtype=float), color=shades[r], lw=1.8,
                    ls={1: "--", 2: "--", 3: "-", 4: ":"}[r], zorder=2, label=f"r = {r} (MSE {s.mse:.1e})")
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.legend(frameon=False, fontsize=8.5)
        ax.grid(color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title("Single-qubit model with r loadings of x (best of 5 initialisations)", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(RESULTS / "toy.png", dpi=160)
    if mnist_path.exists():
        from scipy.stats import ttest_rel
        m = pd.read_csv(mnist_path)
        md += ["## Part B: MNIST 3 and 8, 4 qubits", "",
               "| Layers L | Single encoding | Re-uploading | MLP | Re-uploading − single | better / equal / worse | p |",
               "|---|---|---|---|---|---|---|"]
        for L in MNIST_L:
            by = {k: m[(m.n_layers == L) & (m.model == k)].set_index("seed").test_acc.sort_index()
                  for k in ("single", "reupload", "mlp")}
            d = by["reupload"] - by["single"]
            md.append(f"| {L} | " + " | ".join(f"{by[k].mean():.3f} ± {by[k].std():.3f}" for k in ("single", "reupload", "mlp"))
                      + f" | {round(d.mean(), 3) + 0.0:+.3f} ± {d.std():.3f} | {(d > 1e-9).sum()} / {(d.abs() <= 1e-9).sum()} / "
                      f"{(d < -1e-9).sum()} | {ttest_rel(by['reupload'], by['single']).pvalue:.3f} |")
        md.append("")
    (RESULTS / "reuploading_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        compute(toy_only="--toy" in sys.argv)
    summary()
