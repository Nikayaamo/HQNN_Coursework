"""Noise combined with a finite number of measurements.

The simulator returns exact expectation values ⟨Z_i⟩. Depolarising noise mostly
shrinks them towards zero, and the following linear layer easily compensates for
this shrinkage, which is why accuracy hardly changes in the noise series. On a real
device ⟨Z_i⟩ are estimated from a finite number of circuit executions (shots), and
the shrunken signal starts to drown in the statistical measurement noise.

The script trains the hybrid model at every noise level in the same way as the noise
series and then evaluates it on the test set while emulating measurements: `shots`
bit strings are sampled from the exact output distribution of the circuit, estimates
of ⟨Z_i⟩ are computed from them, and these estimates are fed to the output layer.
Each evaluation is repeated 5 times.

    python noise_shots.py          # results/noise_shots.csv and results/noise_shots.png
    python noise_shots.py --plot   # only redraw the plot from an existing CSV
"""
from __future__ import annotations

import csv
import os
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from hqnn_exp import Config, _train_torch, load_data, make_qlayer

RESULTS = Path(__file__).resolve().parent / "results"
NOISE = (0.0, 0.01, 0.03, 0.05, 0.1, 0.2)
SHOTS = (100, 1000, 10000)
REPEATS = 5
# ordinal single-hue scale: lighter means fewer measurements
SHOT_COLORS = {100: "#9ec5f4", 1000: "#5598e7", 10000: "#256abf", 0: "#0d366b"}


def evaluate(p_seed):
    p, seed = p_seed
    torch.set_num_threads(1)
    cfg = Config(dataset="mnist38", model="hybrid", n_qubits=4, noise=p, seed=seed, epochs=30)
    data = load_data(cfg.dataset, cfg.d, cfg.seed)
    res, model = _train_torch(cfg, data, return_model=True)
    X_te, y_te = torch.tensor(data[2]), data[5]
    nq = cfg.n_qubits
    ql = make_qlayer(cfg, probs=True)
    ql.load_state_dict(model.q.state_dict())
    with torch.no_grad():
        P = ql(torch.tanh(model.pre(X_te)) * (np.pi / 2)).double().numpy()
    P = np.clip(P, 0, None)
    P /= P.sum(1, keepdims=True)
    # z[b, i] = +1 if qubit i is 0 in bit string b, otherwise −1 (wire 0 = most significant bit)
    bits = (np.arange(2 ** nq)[:, None] >> (nq - 1 - np.arange(nq))[None, :]) & 1
    z = 1.0 - 2.0 * bits

    def acc_from(Z):
        with torch.no_grad():
            logits = model.post(torch.tensor(Z, dtype=torch.float32))
        return float((logits.argmax(1).numpy() == y_te).mean())

    rows = [{"noise": p, "seed": seed, "shots": 0, "repeat": 0, "test_acc": acc_from(P @ z),
             "model_test_acc": res["test_acc"]}]
    rng = np.random.default_rng(1000 + seed)
    for shots, r in product(SHOTS, range(REPEATS)):
        counts = np.stack([rng.multinomial(shots, pi) for pi in P])
        rows.append({"noise": p, "seed": seed, "shots": shots, "repeat": r,
                     "test_acc": acc_from((counts / shots) @ z), "model_test_acc": res["test_acc"]})
    print(f"p={p:<5} seed={seed} exact={rows[0]['test_acc']:.3f} "
          + " ".join(f"{s}:{np.mean([x['test_acc'] for x in rows if x['shots'] == s]):.3f}" for s in SHOTS), flush=True)
    return rows


def plot(df: pd.DataFrame):
    per_seed = df.groupby(["noise", "shots", "seed"]).test_acc.mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for shots in (0,) + SHOTS:
        sub = per_seed[per_seed.shots == shots]
        g = sub.groupby("noise").test_acc
        m = g.mean()
        x = np.arange(len(m))
        label = "exact ⟨Z⟩ (as in the noise series)" if shots == 0 else f"{shots} shots"
        ax.plot(x, m.values, "-", color=SHOT_COLORS[shots], lw=2, marker="o", ms=7,
                mec="white", mew=1.5, label=label)
    ax.set_xticks(range(len(NOISE)), [f"{p:g}" for p in NOISE])
    ax.set_xlabel("depolarisation probability p after each layer")
    ax.set_ylabel("test accuracy")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("MNIST 3 and 8, 4 qubits: noise combined with a finite number of measurements\n(mean over 5 seeds, spread between seeds about ±0.02)",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "noise_shots.png", dpi=160)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--plot":
        plot(pd.read_csv(RESULTS / "noise_shots.csv"))
        return
    jobs = list(product(NOISE, range(5)))
    with Pool(max(1, (os.cpu_count() or 2) // 2)) as pool:
        rows = [r for chunk in pool.imap_unordered(evaluate, jobs) for r in chunk]
    with (RESULTS / "noise_shots.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
