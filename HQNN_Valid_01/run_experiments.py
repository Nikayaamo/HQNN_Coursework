"""Запуск серии экспериментов и запись результатов в results/<серия>.csv.

Примеры:
    python run_experiments.py base              # базовое сравнение
    python run_experiments.py depth --workers 2 # зависимость от глубины схемы
    python run_experiments.py --list            # какие серии есть

Уже выполненные конфигурации пропускаются, поэтому прерванный запуск можно
просто повторить той же командой.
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
    """Гибридная модель против классических ориентиров на двух датасетах."""
    for ds, nq, model, s in product(("mnist38", "breast_cancer"), (4, 8),
                                    ("hybrid", "mlp", "logreg", "svm"), SEEDS):
        yield Config(dataset=ds, model=model, n_qubits=nq, seed=s)


def grid_depth():
    """Глубина схемы от 1 до 6 слоёв; MLP подбирается под каждую глубину."""
    for L, model, s in product(range(1, 7), ("hybrid", "mlp"), SEEDS):
        yield Config(dataset="mnist38", model=model, n_qubits=4, n_layers=L, seed=s)


def grid_encoding():
    """Угловое кодирование против амплитудного: при равном числе признаков
    (4 признака: 4 кубита против 2) и при равном числе кубитов (4 кубита:
    4 признака против 16)."""
    variants = (
        dict(encoding="angle", n_qubits=4),
        dict(encoding="amplitude", n_qubits=2, n_features=4),
        dict(encoding="amplitude", n_qubits=4),
    )
    for ds, v, model, s in product(("mnist38", "breast_cancer"), variants,
                                   ("hybrid", "mlp", "logreg", "svm"), SEEDS):
        yield Config(dataset=ds, model=model, seed=s, **v)


def grid_amp16():
    """Проверка единственного заметного эффекта серии encoding на 15 seed:
    амплитудное кодирование 16 признаков в 4 кубита на MNIST. Модель mlp_norm
    повторяет нормировку гибридной модели без квантовой схемы."""
    for model, s in product(("hybrid", "mlp", "mlp_norm", "logreg", "svm"), range(15)):
        yield Config(dataset="mnist38", model=model, encoding="amplitude", n_qubits=4, seed=s)


def grid_entanglement():
    """Та же схема с кольцом CNOT и без него."""
    for ds, nq, ent, s in product(("mnist38", "breast_cancer"), (4, 8), (True, False), SEEDS):
        yield Config(dataset=ds, model="hybrid", n_qubits=nq, entangle=ent, seed=s)


def grid_noise():
    """Деполяризующий шум после каждого слоя (симулятор default.mixed)."""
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
    """Если такая же конфигурация уже посчитана в другой серии (например,
    схема с запутыванием и L=2 совпадает с базовой), строка копируется,
    а не считается заново. Запуски детерминированы по seed, поэтому
    результат тот же."""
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
    print(f"взято из других серий: {len(rows)} строк")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("series", nargs="?", choices=sorted(GRIDS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list or not args.series:
        for name, fn in GRIDS.items():
            print(f"{name:13s} {len(list(fn())):4d} запусков  {fn.__doc__.split(chr(10))[0]}")
        return

    out = RESULTS / f"{args.series}.csv"
    out.parent.mkdir(exist_ok=True)
    _reuse(out, {c.key() for c in GRIDS[args.series]()})
    done = _done_keys(out)
    todo = [c for c in GRIDS[args.series]() if c.key() not in done]
    # сначала быстрые классические модели, потом гибридные
    todo.sort(key=lambda c: (c.model == "hybrid", c.n_qubits, c.noise))
    print(f"серия {args.series}: выполнено {len(done)}, осталось {len(todo)}, процессов {args.workers}")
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
