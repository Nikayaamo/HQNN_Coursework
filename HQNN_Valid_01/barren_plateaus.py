"""Gradient variance as a function of the number of qubits (barren plateaus).

The same variational circuit as in the hybrid model is used (Rot on every qubit
plus a CNOT ring), with parameters drawn uniformly at random from [0, 2π). For each
random circuit the derivative of the cost function with respect to one parameter is
computed, and its variance is then estimated over the sample of circuits. If the
variance decays exponentially with the number of qubits, gradient descent from a
random initialisation practically does not move.

Two cost functions are compared (McClean et al. 2018; Cerezo et al. 2021):
  local:   C = <Z_0>                    (one qubit is measured)
  global:  C = <Z_0 Z_1 ... Z_{n-1}>    (all qubits are measured at once)
together with two depths: shallow (L = 2, as in the coursework model) and deep (L = 40).

The entangling layer comes in two variants. "ring" matches the coursework model:
CNOT(0,1), CNOT(1,2), ..., CNOT(n-1,0) are applied one after another. "brick" places
CNOTs first on the pairs (0,1), (2,3), ..., and then on (1,2), (3,4), ..., so that
within one layer a qubit influences only its neighbours.

    python barren_plateaus.py            # results in results/barren.csv and results/barren.png
    python barren_plateaus.py --plot     # only redraw the plot from an existing CSV
"""
from __future__ import annotations

import csv
import sys
import time
from functools import reduce
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch

RESULTS = Path(__file__).resolve().parent / "results"
QUBITS = (2, 4, 6, 8, 10)
DEPTHS = {"L = 2": 2, "L = 40": 40}
N_SAMPLES = 200
COLORS = {("local", "L = 2"): "#2a78d6", ("local", "L = 40"): "#86b6ef",
          ("global", "L = 2"): "#eb6834", ("global", "L = 40"): "#f4a582"}
STYLES = {"L = 2": "-", "L = 40": "--"}
ANSATZE = {"ring": "CNOT ring (as in the model)", "brick": "CNOT brickwork"}
NAMES = {"local": "local ⟨Z₀⟩", "global": "global ⟨Z₀…Zₙ₋₁⟩"}


def entangler(n: int, ansatz: str):
    if n < 2:
        return
    if ansatz == "ring":
        for w in range(n):
            qml.CNOT(wires=[w, (w + 1) % n])
    else:
        for start in (0, 1):
            for w in range(start, n - 1, 2):
                qml.CNOT(wires=[w, w + 1])


def grad_samples(n: int, L: int, rng: np.random.Generator, ansatz: str = "ring") -> dict[str, np.ndarray]:
    """Derivative with respect to the RY parameter of the first layer on qubit 0
    (weights[0, 0, 1]) for N_SAMPLES random circuits, for both cost functions."""
    dev = qml.device("default.qubit", wires=n)
    obs_global = reduce(lambda a, b: a @ b, [qml.PauliZ(w) for w in range(n)])

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(weights):
        for layer in range(L):
            for w in range(n):
                qml.Rot(weights[layer, w, 0], weights[layer, w, 1], weights[layer, w, 2], wires=w)
            entangler(n, ansatz)
        return qml.expval(qml.PauliZ(0)), qml.expval(obs_global)

    out = {"local": [], "global": []}
    for _ in range(N_SAMPLES):
        w = torch.tensor(rng.uniform(0, 2 * np.pi, (L, n, 3)), requires_grad=True)
        loc, glob = circuit(w)
        g_loc, = torch.autograd.grad(loc, w, retain_graph=True)
        g_glob, = torch.autograd.grad(glob, w)
        out["local"].append(g_loc[0, 0, 1].item())
        out["global"].append(g_glob[0, 0, 1].item())
    return {k: np.array(v) for k, v in out.items()}


def plot(rows: list[dict]):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    ns = np.array(QUBITS)
    for ax, (ansatz, aname) in zip(axes, ANSATZE.items()):
        for cost in ("local", "global"):
            for dname in DEPTHS:
                sub = [r for r in rows if r["ansatz"] == ansatz and r["cost"] == cost and r["depth"] == dname]
                ax.plot([r["n_qubits"] for r in sub], [r["var_grad"] for r in sub], STYLES[dname],
                        marker="o", ms=7, lw=2, color=COLORS[(cost, dname)], mec="white", mew=1.5,
                        label=f"{NAMES[cost]}, {dname}")
        ax.plot(ns, 0.25 * 2.0 ** (-ns), ":", color="#888888", lw=1.2, label="reference ∝ 2⁻ⁿ")
        ax.set_yscale("log")
        ax.set_xticks(QUBITS)
        ax.set_xlabel("number of qubits n")
        ax.grid(color="#e5e5e5", linewidth=0.8, which="major")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(aname, fontsize=10, loc="left")
    axes[0].set_ylabel("Var(∂C/∂θ)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(f"Gradient variance over {N_SAMPLES} random circuits", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "barren.png", dpi=160)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--plot":
        with (RESULTS / "barren.csv").open(newline="", encoding="utf-8") as f:
            rows = [{**r, "n_qubits": int(r["n_qubits"]), "var_grad": float(r["var_grad"])} for r in csv.DictReader(f)]
        plot(rows)
        return
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    rows = []
    for ansatz in ANSATZE:
      for dname, L in DEPTHS.items():
        for n in QUBITS:
            t0 = time.perf_counter()
            g = grad_samples(n, L, rng, ansatz)
            for cost, v in g.items():
                rows.append({"ansatz": ansatz, "cost": cost, "depth": dname, "n_layers": L, "n_qubits": n,
                             "mean_grad": v.mean(), "var_grad": v.var(ddof=1), "n_samples": len(v)})
            print(f"{ansatz:5s} {dname:7s} n={n:2d}  Var local={rows[-2]['var_grad']:.2e}  "
                  f"Var global={rows[-1]['var_grad']:.2e}  ({time.perf_counter() - t0:.1f}s)", flush=True)

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "barren.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plot(rows)


if __name__ == "__main__":
    main()
