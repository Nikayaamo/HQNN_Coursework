"""Experiment 03: CNOT ring versus a "brickwork" circuit when training the model.

In HQNN_Valid_01 (barren_plateaus.py) the gradient variance of random circuits with
a CNOT ring dropped by a factor of about 1000 from 2 to 10 qubits already at L = 2,
while for the "brickwork" circuit with a local cost it stayed at about 0.3. This
experiment checks whether that matters when training the actual hybrid model.

The model is the same as in HQNN_Valid_01 (angle encoding, L = 2 layers of Rot plus
an entangling layer, outputs ⟨Z_i⟩ of all qubits); only the entangling layer changes:
  ring   CNOT(0,1), CNOT(1,2), ..., CNOT(n−1,0) one after another (as in Valid_01)
  brick  CNOTs on the pairs (0,1), (2,3), ..., then on (1,2), (3,4), ...
Data: MNIST 3 and 8, the number of principal components equals the number of
qubits (8 and 10). For every model the learning curve (loss and validation accuracy
per epoch) and the gradient norms at initialisation are recorded, separately for
the parameters of the quantum circuit and for the classical input layer.
An MLP of the same size on the same features is trained as a reference.

    python brickwork_training.py             # results/brick.csv, results/brick_curves.csv
    python brickwork_training.py --summary   # tables and plots only
"""
from __future__ import annotations

import copy
import json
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
QUBITS = (8, 10)
N_LAYERS = 2
MODELS = ("ring", "brick", "mlp")
EPOCHS, BATCH, LRS = 40, 32, (0.01, 0.05)


def entangler(nq: int, ansatz: str):
    if ansatz == "ring":
        for w in range(nq):
            qml.CNOT(wires=[w, (w + 1) % nq])
    else:
        for start in (0, 1):
            for w in range(start, nq - 1, 2):
                qml.CNOT(wires=[w, w + 1])


class Hybrid(torch.nn.Module):
    """Linear(n → n) → tanh·π/2 → angle encoding → L × (Rot + entangling) → ⟨Z_i⟩ → Linear(n → 2)."""

    def __init__(self, nq: int, ansatz: str, n_layers: int = N_LAYERS):
        super().__init__()
        dev = qml.device("default.qubit", wires=nq)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(nq), rotation="Y")
            for layer in range(n_layers):
                for w in range(nq):
                    qml.Rot(weights[layer, w, 0], weights[layer, w, 1], weights[layer, w, 2], wires=w)
                entangler(nq, ansatz)
            return [qml.expval(qml.PauliZ(w)) for w in range(nq)]

        self.pre = torch.nn.Linear(nq, nq)
        self.q = qml.qnn.TorchLayer(circuit, {"weights": (n_layers, nq, 3)})
        self.post = torch.nn.Linear(nq, 2)

    def forward(self, x):
        return self.post(self.q(torch.tanh(self.pre(x)) * (np.pi / 2)).float())


def _acc(m, X, y):
    with torch.no_grad():
        return (m(X).argmax(1) == y).float().mean().item()


def init_grad_norms(m, X, y):
    """Gradient norms of the loss over the whole training set at initialisation."""
    m.zero_grad()
    torch.nn.functional.cross_entropy(m(X), y).backward()
    out = {}
    for name, p in m.named_parameters():
        group = "grad0_quantum" if name.startswith("q.") else ("grad0_pre" if name.startswith(("pre", "0.")) else None)
        if group:
            out[group] = out.get(group, 0.0) + p.grad.pow(2).sum().item()
    m.zero_grad()
    return {k: v ** 0.5 for k, v in out.items()}


def job(args):
    model, nq, seed = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    data = load_data("mnist38", nq, seed)
    X_tr, X_va, X_te, y_tr, y_va, y_te = (torch.tensor(a) for a in data)
    best = None
    for lr in LRS:
        torch.manual_seed(seed)
        if model == "mlp":
            m = make_mlp(Config(dataset="mnist38", model="mlp", n_qubits=nq, n_layers=N_LAYERS))
        else:
            m = Hybrid(nq, model)
        g0 = init_grad_norms(m, X_tr, y_tr)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(seed)
        best_val, best_state, best_ep, curve = -1.0, None, -1, []
        for ep in range(EPOCHS):
            perm = torch.randperm(len(X_tr), generator=gen)
            for i in range(0, len(X_tr), BATCH):
                idx = perm[i:i + BATCH]
                opt.zero_grad()
                loss_fn(m(X_tr[idx]), y_tr[idx]).backward()
                opt.step()
            with torch.no_grad():
                tr_loss = loss_fn(m(X_tr), y_tr).item()
            va = _acc(m, X_va, y_va)
            curve.append((tr_loss, va))
            if va > best_val:
                best_val, best_state, best_ep = va, copy.deepcopy(m.state_dict()), ep
        m.load_state_dict(best_state)
        res = {"lr": lr, "best_epoch": best_ep, "train_acc": _acc(m, X_tr, y_tr), "val_acc": best_val,
               "test_acc": _acc(m, X_te, y_te), "n_params": sum(p.numel() for p in m.parameters()),
               "curve": json.dumps(curve), **g0}
        if best is None or res["val_acc"] > best["val_acc"]:
            best = res
    row = {"model": model, "n_qubits": nq, "seed": seed, **best, "seconds": round(time.perf_counter() - t0, 1)}
    print(f"{model:5s} n={nq:2d} seed={seed} test={row['test_acc']:.3f} ({row['seconds']}s)", flush=True)
    return row


def compute():
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "brick.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    have = {(r["model"], int(r["n_qubits"]), int(r["seed"])) for r in rows}
    todo = [t for t in product(MODELS, QUBITS, SEEDS) if t not in have]
    todo.sort(key=lambda t: (t[0] != "mlp", -t[1]))
    print(f"{len(rows)} done, {len(todo)} remaining")
    with Pool(max(1, os.cpu_count() or 2)) as pool:
        for row in pool.imap_unordered(job, todo):
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)


NAMES = {"ring": "Hybrid, CNOT ring", "brick": "Hybrid, brickwork", "mlp": "MLP of the same size"}
COLORS = {"ring": "#2a78d6", "brick": "#1baf7a", "mlp": "#eb6834"}


def summary():
    from scipy.stats import ttest_rel
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "brick.csv")
    md = ["# Summary of experiment 03", "", f"MNIST 3 and 8, angle encoding, L = {N_LAYERS}, {len(SEEDS)} seeds.", "",
          "| Qubits | Model | Parameters | Test accuracy | Training | Best epoch | ‖∇‖ over the circuit at initialisation | ‖∇‖ over the input layer at initialisation | Time, s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for nq in QUBITS:
        for m in MODELS:
            s = df[(df.n_qubits == nq) & (df.model == m)]
            gq = f"{s.grad0_quantum.mean():.1e}" if m != "mlp" else ""
            md.append(f"| {nq} | {NAMES[m]} | {int(s.n_params.median())} | {s.test_acc.mean():.3f} ± {s.test_acc.std():.3f} "
                      f"| {s.train_acc.mean():.3f} | {s.best_epoch.mean():.1f} | {gq} | {s.grad0_pre.mean():.1e} | {s.seconds.mean():.0f} |")
    md += ["", "## Paired differences on identical splits", "",
           "| Qubits | Comparison | Difference, mean ± std | better / equal / worse | p (paired t-test) |", "|---|---|---|---|---|"]
    for nq in QUBITS:
        by = {m: df[(df.n_qubits == nq) & (df.model == m)].set_index("seed").test_acc.sort_index() for m in MODELS}
        for a, b in (("brick", "ring"), ("ring", "mlp"), ("brick", "mlp")):
            d = by[a] - by[b]
            md.append(f"| {nq} | {NAMES[a]} − {NAMES[b]} | {round(d.mean(), 3) + 0.0:+.3f} ± {d.std():.3f} | "
                      f"{(d > 1e-9).sum()} / {(d.abs() <= 1e-9).sum()} / {(d < -1e-9).sum()} | {ttest_rel(by[a], by[b]).pvalue:.3f} |")
    md.append("")
    (RESULTS / "brick_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    fig, axes = plt.subplots(2, len(QUBITS), figsize=(12, 7.5), sharex=True)
    for j, nq in enumerate(QUBITS):
        for m in MODELS:
            s = df[(df.n_qubits == nq) & (df.model == m)]
            curves = np.array([json.loads(c) for c in s.curve])  # seed × epoch × (loss, val_acc)
            ep = np.arange(1, curves.shape[1] + 1)
            for i, (ax, k) in enumerate(((axes[0, j], 0), (axes[1, j], 1))):
                mean, sd = curves[:, :, k].mean(0), curves[:, :, k].std(0)
                ax.fill_between(ep, mean - sd, mean + sd, color=COLORS[m], alpha=0.12, lw=0)
                ax.plot(ep, mean, color=COLORS[m], lw=2, label=NAMES[m])
        axes[0, j].set_title(f"{nq} qubits: training loss", fontsize=10, loc="left")
        axes[1, j].set_title(f"{nq} qubits: validation accuracy", fontsize=10, loc="left")
        axes[1, j].set_xlabel("epoch (lr selected on validation)")
    for ax in axes.ravel():
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("cross-entropy")
    axes[1, 0].set_ylabel("accuracy")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Learning curves: mean ± std over {len(SEEDS)} seeds", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "brick_curves.png", dpi=160)


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        compute()
    summary()
