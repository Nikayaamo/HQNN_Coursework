"""Run a series of experiments and write the results to results/<series>.csv.

Examples:
    python run_experiments.py base              # baseline comparison
    python run_experiments.py depth --workers 2 # dependence on circuit depth
    python run_experiments.py --list            # list the available series

Configurations that have already been computed are skipped, so an interrupted
run can simply be repeated with the same command.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

from hqnn_exp import Config, run

SEEDS = range(5)
RESULTS = Path(__file__).resolve().parent / "results"


def grid_base():
    """Hybrid model against classical baselines on two datasets."""
    for ds, nq, model, s in product(("mnist38", "breast_cancer"), (4, 8),
                                    ("hybrid", "mlp", "logreg", "svm"), SEEDS):
        yield Config(dataset=ds, model=model, n_qubits=nq, seed=s)


def grid_depth():
    """Circuit depth from 1 to 6 layers; the MLP is resized for every depth."""
    for L, model, s in product(range(1, 7), ("hybrid", "mlp"), SEEDS):
        yield Config(dataset="mnist38", model=model, n_qubits=4, n_layers=L, seed=s)


def grid_encoding():
    """Angle versus amplitude encoding: at an equal number of features
    (4 features: 4 qubits versus 2) and at an equal number of qubits (4 qubits:
    4 features versus 16)."""
    variants = (
        dict(encoding="angle", n_qubits=4),
        dict(encoding="amplitude", n_qubits=2, n_features=4),
        dict(encoding="amplitude", n_qubits=4),
    )
    for ds, v, model, s in product(("mnist38", "breast_cancer"), variants,
                                   ("hybrid", "mlp", "logreg", "svm"), SEEDS):
        yield Config(dataset=ds, model=model, seed=s, **v)


def grid_amp16():
    """Re-test of the only notable effect of the encoding series on 15 seeds:
    amplitude encoding of 16 features into 4 qubits on MNIST. The mlp_norm model
    repeats the normalisation of the hybrid model without the quantum circuit."""
    for model, s in product(("hybrid", "mlp", "mlp_norm", "logreg", "svm"), range(15)):
        yield Config(dataset="mnist38", model=model, encoding="amplitude", n_qubits=4, seed=s)


def grid_entanglement():
    """The same circuit with and without the CNOT ring."""
    for ds, nq, ent, s in product(("mnist38", "breast_cancer"), (4, 8), (True, False), SEEDS):
        yield Config(dataset=ds, model="hybrid", n_qubits=nq, entangle=ent, seed=s)


def grid_noise():
    """Depolarising noise after each layer (default.mixed simulator)."""
    for p, s in product((0.0, 0.01, 0.03, 0.05, 0.1, 0.2), SEEDS):
        yield Config(dataset="mnist38", model="hybrid", n_qubits=4, noise=p, seed=s, epochs=30)


GRIDS = {
    "base": grid_base,
    "depth": grid_depth,
    "encoding": grid_encoding,
    "entanglement": grid_entanglement,
    "noise": grid_noise,
    "amp16": grid_amp16,
}


def _done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {row["key"] for row in csv.DictReader(f)}


def _reuse(out: Path, wanted: set[str]) -> None:
    """If the same configuration has already been computed in another series (for
    example, the entangled circuit with L=2 coincides with the baseline one), its row
    is copied instead of being recomputed. Runs are deterministic given the seed,
    so the result is the same."""
    have = _done_keys(out)
    rows = []
    for other in sorted(RESULTS.glob("*.csv")):
        if other == out:
            continue
        with other.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["key"] in wanted and row["key"] not in have:
                    rows.append(row)
                    have.add(row["key"])
    if not rows:
        return
    write_header = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"reused from other series: {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="?", choices=sorted(GRIDS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.series:
        for name, fn in GRIDS.items():
            print(f"{name:13s} {len(list(fn())):4d} runs  {fn.__doc__.split(chr(10))[0]}")
        return

    out = RESULTS / f"{args.series}.csv"
    out.parent.mkdir(exist_ok=True)
    _reuse(out, {c.key() for c in GRIDS[args.series]()})
    done = _done_keys(out)
    todo = [c for c in GRIDS[args.series]() if c.key() not in done]
    # fast classical models first, then the hybrid ones
    todo.sort(key=lambda c: (c.model == "hybrid", c.n_qubits, c.noise))
    print(f"series {args.series}: done {len(done)}, remaining {len(todo)}, workers {args.workers}")
    if not todo:
        return

    write_header = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f, Pool(args.workers) as pool:
        writer = None
        for i, row in enumerate(pool.imap_unordered(run, todo), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                if write_header:
                    writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"[{i}/{len(todo)}] {row['dataset']:13s} {row['model']:6s} q={row['n_qubits']} "
                  f"seed={row['seed']} test={row['test_acc']:.3f} ({row['seconds']}s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
