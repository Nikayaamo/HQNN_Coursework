"""Эксперимент 05: кривые обучения по объёму обучающей выборки.

В литературе встречается утверждение, что квантовые модели лучше обобщают при
малом числе обучающих примеров. В HQNN_Valid_01 все модели обучались на 600
объектах, и при таком объёме различий почти не было. Здесь обучающая выборка
уменьшается до 25, 50, 100, 200 и 400 объектов, а валидационная и тестовая
части остаются теми же, что в HQNN_Valid_01 (по 200 изображений MNIST),
поэтому точность при разных объёмах сравнима.

Подвыборка берётся стратифицированно и зависит от seed. Вложенности подвыборок
нет: при каждом объёме объекты выбираются заново из тех же 600. Чтобы маленькие
выборки не получали меньше шагов оптимизации, число эпох растёт обратно объёму:
epochs = ceil(40 · 600 / n), то есть при любом n модель делает примерно столько же
шагов градиентного спуска (около 760), сколько при обучении на 600 объектах.
Точность на валидации проверяется примерно 40 раз за обучение (каждые
epochs // 40 эпох), как и при 600 объектах; по ней выбираются веса и lr.
PCA и масштабирование, как и раньше, обучаются на полной обучающей части.

Сравниваются две постановки на MNIST 3 и 8:
  angle4  угловое кодирование, 4 кубита, 4 признака
  amp16   амплитудное кодирование 16 признаков в 4 кубита (там, где в Valid_01
          гибридная модель обошла MLP)
и модели: гибридная, MLP того же размера, логистическая регрессия, SVM (RBF).
Строки для n = 600 берутся из HQNN_Valid_01 (серии base, encoding, amp16).

    python learning_curves.py            # results/curves.csv
    python learning_curves.py --summary  # только таблицы и график
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "HQNN_Valid_01"))
from hqnn_exp import Config, Hybrid, load_data, make_mlp  # noqa: E402

RESULTS = HERE / "results"
VALID01 = HERE.parent / "HQNN_Valid_01" / "results"
SEEDS = range(5)
SIZES = (25, 50, 100, 200, 400)
SETTINGS = {"angle4": dict(encoding="angle", n_qubits=4), "amp16": dict(encoding="amplitude", n_qubits=4)}
MODELS = ("hybrid", "mlp", "logreg", "svm")
BASE_EPOCHS, FULL_N, BATCH, LRS = 40, 600, 32, (0.01, 0.05)


def subsample(X, y, n, seed):
    if n >= len(y):
        return X, y
    Xs, _, ys, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=1000 + seed)
    return Xs, ys


def _acc(m, X, y):
    with torch.no_grad():
        return (m(X).argmax(1) == y).float().mean().item()


def job(args):
    setting, model, n, seed = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cfg = Config(dataset="mnist38", model=model, seed=seed, **SETTINGS[setting])
    X_tr, X_va, X_te, y_tr, y_va, y_te = load_data(cfg.dataset, cfg.d, seed)
    X_tr, y_tr = subsample(X_tr, y_tr, n, seed)
    epochs = math.ceil(BASE_EPOCHS * FULL_N / n)
    eval_every = max(1, epochs // BASE_EPOCHS)  # около 40 проверок на валидации при любом n
    best = None
    if model in ("logreg", "svm"):
        for C in (0.1, 1.0, 10.0):
            m = LogisticRegression(C=C, max_iter=2000) if model == "logreg" else SVC(C=C, kernel="rbf", gamma="scale")
            m.fit(X_tr, y_tr)
            res = {"hparam": f"C={C}", "epochs": 0, "best_epoch": -1, "train_acc": m.score(X_tr, y_tr),
                   "val_acc": m.score(X_va, y_va), "test_acc": m.score(X_te, y_te)}
            if best is None or res["val_acc"] > best["val_acc"]:
                best = res
    else:
        Xt, Xv, Xe = (torch.tensor(a) for a in (X_tr, X_va, X_te))
        yt, yv, ye = (torch.tensor(a) for a in (y_tr, y_va, y_te))
        for lr in LRS:
            torch.manual_seed(seed)
            m = Hybrid(cfg) if model == "hybrid" else make_mlp(cfg)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            loss_fn = torch.nn.CrossEntropyLoss()
            gen = torch.Generator().manual_seed(seed)
            best_val, best_state, best_ep = -1.0, None, -1
            for ep in range(epochs):
                perm = torch.randperm(len(Xt), generator=gen)
                for i in range(0, len(Xt), BATCH):
                    idx = perm[i:i + BATCH]
                    opt.zero_grad()
                    loss_fn(m(Xt[idx]), yt[idx]).backward()
                    opt.step()
                if (ep + 1) % eval_every and ep != epochs - 1:
                    continue
                va = _acc(m, Xv, yv)
                if va > best_val:
                    best_val, best_state, best_ep = va, copy.deepcopy(m.state_dict()), ep
            m.load_state_dict(best_state)
            res = {"hparam": f"lr={lr}", "epochs": epochs, "best_epoch": best_ep, "train_acc": _acc(m, Xt, yt),
                   "val_acc": best_val, "test_acc": _acc(m, Xe, ye)}
            if best is None or res["val_acc"] > best["val_acc"]:
                best = res
    row = {"setting": setting, "model": model, "n_train": n, "seed": seed, **best,
           "seconds": round(time.perf_counter() - t0, 1), "source": "Valid_05"}
    print(f"{setting} {model:6s} n={n:3d} seed={seed} test={row['test_acc']:.3f} ({row['seconds']}s)", flush=True)
    return row


def reuse_full() -> list[dict]:
    """Строки для n = 600 из HQNN_Valid_01: те же модели, разбиения и процедура."""
    rows = []
    want = {"angle4": dict(encoding="angle", n_qubits=4, d=4), "amp16": dict(encoding="amplitude", n_qubits=4, d=16)}
    for name in ("base.csv", "encoding.csv", "amp16.csv"):
        path = VALID01 / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[(df.dataset == "mnist38") & (df.n_layers == 2) & (df.noise == 0) & (df.epochs == 40) & df.seed.isin(list(SEEDS))]
        for setting, w in want.items():
            sel = df[(df.encoding == w["encoding"]) & (df.n_qubits == w["n_qubits"]) & (df.d == w["d"]) & df.model.isin(MODELS)]
            for _, r in sel.iterrows():
                rows.append({"setting": setting, "model": r.model, "n_train": FULL_N, "seed": int(r.seed),
                             "hparam": r.hparam, "epochs": 40 if r.model in ("hybrid", "mlp") else 0,
                             "best_epoch": int(r.best_epoch), "train_acc": r.train_acc, "val_acc": r.val_acc,
                             "test_acc": r.test_acc, "seconds": r.seconds, "source": f"Valid_01/{name}"})
    uniq = {}
    for r in rows:
        uniq.setdefault((r["setting"], r["model"], r["seed"]), r)
    return list(uniq.values())


def compute():
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "curves.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else reuse_full()
    have = {(r["setting"], r["model"], int(r["n_train"]), int(r["seed"])) for r in rows}
    todo = [j for j in product(SETTINGS, MODELS, SIZES, SEEDS) if j not in have]
    todo.sort(key=lambda j: (j[1] == "hybrid", j[2]))
    print(f"уже есть {len(rows)}, осталось {len(todo)}")
    with Pool(max(1, os.cpu_count() or 2)) as pool:
        for row in pool.imap_unordered(job, todo):
            rows.append(row)
            pd.DataFrame(rows).to_csv(out, index=False)


NAMES = {"hybrid": "Гибридная", "mlp": "MLP", "logreg": "Логрегрессия", "svm": "SVM (RBF)"}
COLORS = {"hybrid": "#2a78d6", "mlp": "#eb6834", "logreg": "#1baf7a", "svm": "#eda100"}
TITLES = {"angle4": "Угловое кодирование, 4 кубита, 4 признака",
          "amp16": "Амплитудное кодирование, 4 кубита, 16 признаков"}


def summary():
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "curves.csv")
    sizes = sorted(df.n_train.unique())
    md = ["# Сводка эксперимента 05", "", "MNIST 3 и 8, точность на тесте (200 изображений), среднее ± std по 5 seed.", ""]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=False)
    for ax, setting in zip(axes, SETTINGS):
        md += [f"## {TITLES[setting]}", "", "| Объём обучения | " + " | ".join(NAMES[m] for m in MODELS) + " | Гибридная − MLP |",
               "|---|" + "---|" * (len(MODELS) + 1)]
        for n in sizes:
            by = {m: df[(df.setting == setting) & (df.model == m) & (df.n_train == n)].set_index("seed").test_acc.sort_index()
                  for m in MODELS}
            d = (by["hybrid"] - by["mlp"]).dropna()
            md.append(f"| {n} | " + " | ".join(f"{by[m].mean():.3f} ± {by[m].std():.3f}" if len(by[m]) else "" for m in MODELS)
                      + (f" | {round(d.mean(), 3) + 0.0:+.3f} ({(d > 1e-9).sum()} / {(d.abs() <= 1e-9).sum()} / {(d < -1e-9).sum()}) |" if len(d) else " | |"))
        md.append("")
        for m in MODELS:
            s = df[(df.setting == setting) & (df.model == m)].groupby("n_train").test_acc
            mean, sd = s.mean(), s.std()
            ax.fill_between(mean.index, mean - sd, mean + sd, color=COLORS[m], alpha=0.12, lw=0)
            ax.plot(mean.index, mean.values, color=COLORS[m], lw=2, marker="o", ms=6, mec="white", mew=1.2, label=NAMES[m])
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(s) for s in sizes])
        ax.set_xlabel("объём обучающей выборки (логарифмическая шкала)")
        ax.set_ylabel("точность на тесте")
        ax.set_title(TITLES[setting], fontsize=10, loc="left")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Кривые обучения по объёму данных, MNIST 3 и 8 (среднее ± std по 5 seed)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "curves.png", dpi=160)
    (RESULTS / "curves_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        compute()
    summary()
