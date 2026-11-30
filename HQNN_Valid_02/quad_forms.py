"""Эксперимент 02: объясняется ли эффект амплитудного кодирования квадратичными формами.

В серии amp16 (HQNN_Valid_01) гибридная модель с амплитудным кодированием
16 признаков в 4 кубита оказалась точнее MLP того же размера на MNIST.
Гипотеза из README той серии такова. Выход схемы равен
    ⟨Z_k⟩ = ⟨ψ|U† Z_k U|ψ⟩,   ψ = (Wx + b) / ‖Wx + b‖,
то есть каждый выход является квадратичной формой от нормированного вектора,
а выходной слой берёт их линейную комбинацию. Если эффект создаёт именно этот
вид функции, а не квантовая схема как таковая, то классические модели с тем же
видом функции должны догнать гибридную модель.

Проверяются шесть классических моделей с квадратичным индуктивным сдвигом:
  logreg_quad_raw   логистическая регрессия на всех мономах степени ≤ 2 от x
  logreg_quad_norm  то же на мономах от u = x / ‖x‖
  svm_poly2_norm    SVM с полиномиальным ядром степени 2 на u
  ortho_quad        Linear(16→16) → нормировка → O·u → Σ_j s_kj (O·u)_j² → Linear(4→2),
                    где O это произвольная обучаемая ортогональная матрица 16×16,
                    а s_kj = ±1 повторяет собственные значения Z_k на базисных состояниях.
                    Это точная классическая копия гибридной модели, в которой
                    квантовая схема заменена любым вещественным поворотом.
  unitary_quad      то же с произвольной обучаемой унитарной матрицей 16×16
                    (комплексной); этот класс функций включает гибридную модель.
  quad_net_free     то же, но 4 квадратичные формы u^T A_k u с произвольными
                    симметричными A_k (самый широкий квадратичный класс).
Гибридная модель, MLP, MLP с нормировкой, логрегрессия и SVM (RBF) взяты из
HQNN_Valid_01 там, где они уже посчитаны, и досчитаны там, где их нет.
Разбиения данных совпадают, потому что зависят только от seed.

    python quad_forms.py              # считает всё, results/quad.csv
    python quad_forms.py --summary    # только таблицы и график
"""
from __future__ import annotations

import copy
import csv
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
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "HQNN_Valid_01"))
from hqnn_exp import Config, Normalize, load_data, run  # noqa: E402

RESULTS = HERE / "results"
VALID01 = HERE.parent / "HQNN_Valid_01" / "results"
SEEDS = range(15)
DATASETS = ("mnist38", "breast_cancer")
N_QUBITS, D = 4, 16
OLD_MODELS = ("hybrid", "mlp", "mlp_norm", "logreg", "svm")
NEW_SK = ("logreg_quad_raw", "logreg_quad_norm", "svm_poly2_norm")
NEW_TORCH = ("ortho_quad", "unitary_quad", "quad_net_free")


# --------------------------------------------------------------------------- классические квадратичные модели

def _unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def fit_sklearn(model: str, data):
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    if model == "logreg_quad_norm" or model == "svm_poly2_norm":
        X_tr, X_va, X_te = _unit(X_tr), _unit(X_va), _unit(X_te)
    if model.startswith("logreg_quad"):
        poly = PolynomialFeatures(degree=2, include_bias=False).fit(X_tr)
        sc = StandardScaler().fit(poly.transform(X_tr))
        f = lambda A: sc.transform(poly.transform(A))
        X_tr, X_va, X_te = f(X_tr), f(X_va), f(X_te)
        grid = [dict(C=C) for C in (0.01, 0.1, 1.0, 10.0)]
        make = lambda p: LogisticRegression(C=p["C"], max_iter=5000)
        n_params = X_tr.shape[1] + 1
    else:
        grid = [dict(C=C, coef0=c0) for C in (0.1, 1.0, 10.0) for c0 in (0.0, 1.0)]
        make = lambda p: SVC(kernel="poly", degree=2, gamma="scale", C=p["C"], coef0=p["coef0"])
        n_params = None
    best = None
    for p in grid:
        m = make(p).fit(X_tr, y_tr)
        res = {"hparam": " ".join(f"{k}={v}" for k, v in p.items()), "best_epoch": -1,
               "train_acc": m.score(X_tr, y_tr), "val_acc": m.score(X_va, y_va), "test_acc": m.score(X_te, y_te),
               "n_params": n_params if n_params is not None else int(m.n_support_.sum())}
        if best is None or res["val_acc"] > best["val_acc"]:
            best = res
    return best


# --------------------------------------------------------------------------- классические копии гибридной модели

def z_signs(nq: int) -> torch.Tensor:
    """s[k, j] = +1, если в базисном состоянии j кубит k равен 0, иначе −1
    (провод 0 соответствует старшему биту, как в PennyLane)."""
    j = torch.arange(2 ** nq)
    bits = (j[None, :] >> (nq - 1 - torch.arange(nq))[:, None]) & 1
    return (1 - 2 * bits).float()


class RotQuad(torch.nn.Module):
    """Linear(d → 2^n) → нормировка → V·u → ⟨Z_k⟩ = Σ_j s_kj |(V u)_j|² → Linear(n → 2).
    V = exp(A − A^†) обучается целиком: ортогональная (вещественная) или унитарная."""

    def __init__(self, d: int, nq: int, complex_: bool):
        super().__init__()
        q = 2 ** nq
        self.complex_ = complex_
        self.pre = torch.nn.Linear(d, q)
        self.norm = Normalize()
        self.A = torch.nn.Parameter(0.1 * torch.randn(q, q))
        if complex_:
            self.B = torch.nn.Parameter(0.1 * torch.randn(q, q))
        self.register_buffer("s", z_signs(nq))
        self.post = torch.nn.Linear(nq, 2)

    def rotation(self):
        if self.complex_:
            M = torch.complex(self.A, self.B)
            return torch.linalg.matrix_exp(M - M.conj().T)
        return torch.linalg.matrix_exp(self.A - self.A.T)

    def forward(self, x):
        u = self.norm(self.pre(x) + 1e-6)
        V = self.rotation()
        if self.complex_:
            v = u.to(V.dtype) @ V.T
            p = v.real ** 2 + v.imag ** 2
        else:
            p = (u @ V.T) ** 2
        return self.post(p @ self.s.T)

    def n_effective_params(self):
        q = self.A.shape[0]
        rot = q * (q - 1) // 2 if not self.complex_ else q * q
        return sum(p.numel() for n, p in self.named_parameters() if n.startswith(("pre", "post"))) + rot


class FreeQuad(torch.nn.Module):
    """Linear(d → 2^n) → нормировка → 4 квадратичные формы u^T A_k u с любыми симметричными A_k → Linear(4 → 2)."""

    def __init__(self, d: int, nq: int):
        super().__init__()
        q = 2 ** nq
        self.pre = torch.nn.Linear(d, q)
        self.norm = Normalize()
        self.A = torch.nn.Parameter(0.1 * torch.randn(nq, q, q))
        self.post = torch.nn.Linear(nq, 2)

    def forward(self, x):
        u = self.norm(self.pre(x) + 1e-6)
        S = 0.5 * (self.A + self.A.transpose(1, 2))
        return self.post(torch.einsum("bi,kij,bj->bk", u, S, u))

    def n_effective_params(self):
        q = self.A.shape[1]
        return sum(p.numel() for n, p in self.named_parameters() if n.startswith(("pre", "post"))) + \
            self.A.shape[0] * q * (q + 1) // 2


def make_torch(model: str):
    if model == "ortho_quad":
        return RotQuad(D, N_QUBITS, complex_=False)
    if model == "unitary_quad":
        return RotQuad(D, N_QUBITS, complex_=True)
    return FreeQuad(D, N_QUBITS)


def _acc(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def fit_torch(model: str, seed: int, data, epochs=40, batch=32, lrs=(0.01, 0.05)):
    """Та же процедура, что hqnn_exp._train_torch: для каждого lr лучшие веса по
    валидации, затем lr выбирается по той же валидации."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = (torch.tensor(a) for a in data)
    best = None
    for lr in lrs:
        torch.manual_seed(seed)
        m = make_torch(model)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(seed)
        best_val, best_state, best_ep = -1.0, None, -1
        for ep in range(epochs):
            perm = torch.randperm(len(X_tr), generator=gen)
            for i in range(0, len(X_tr), batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss_fn(m(X_tr[idx]), y_tr[idx]).backward()
                opt.step()
            va = _acc(m, X_va, y_va)
            if va > best_val:
                best_val, best_state, best_ep = va, copy.deepcopy(m.state_dict()), ep
        m.load_state_dict(best_state)
        res = {"hparam": f"lr={lr}", "best_epoch": best_ep, "train_acc": _acc(m, X_tr, y_tr),
               "val_acc": best_val, "test_acc": _acc(m, X_te, y_te), "n_params": m.n_effective_params()}
        if best is None or res["val_acc"] > best["val_acc"]:
            best = res
    return best


# --------------------------------------------------------------------------- запуск

def job(args):
    dataset, model, seed = args
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    if model in OLD_MODELS:
        cfg = Config(dataset=dataset, model=model, encoding="amplitude", n_qubits=N_QUBITS, seed=seed)
        r = run(cfg)
        res = {k: r[k] for k in ("hparam", "best_epoch", "train_acc", "val_acc", "test_acc", "n_params")}
    else:
        data = load_data(dataset, D, seed)
        res = fit_sklearn(model, data) if model in NEW_SK else fit_torch(model, seed, data)
    row = {"dataset": dataset, "model": model, "seed": seed, **res,
           "seconds": round(time.perf_counter() - t0, 2), "source": "Valid_02"}
    print(f"{dataset:13s} {model:16s} seed={seed:2d} test={row['test_acc']:.3f} ({row['seconds']}s)", flush=True)
    return row


def reuse_valid01() -> list[dict]:
    """Строки, которые уже посчитаны в HQNN_Valid_01 с теми же настройками."""
    rows = []
    for name in ("amp16.csv", "encoding.csv"):
        path = VALID01 / name
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[(df.encoding == "amplitude") & (df.n_qubits == N_QUBITS) & (df.d == D) & (df.n_layers == 2)
                & (df.noise == 0) & (df.epochs == 40)]
        for _, r in df.iterrows():
            rows.append({"dataset": r.dataset, "model": r.model, "seed": int(r.seed), "hparam": r.hparam,
                         "best_epoch": int(r.best_epoch), "train_acc": r.train_acc, "val_acc": r.val_acc,
                         "test_acc": r.test_acc, "n_params": int(r.n_params), "seconds": r.seconds,
                         "source": f"Valid_01/{name}"})
    uniq = {}
    for r in rows:
        uniq.setdefault((r["dataset"], r["model"], r["seed"]), r)
    return list(uniq.values())


FIELDS = ["dataset", "model", "seed", "hparam", "best_epoch", "train_acc", "val_acc", "test_acc",
          "n_params", "seconds", "source"]


def compute():
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "quad.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else reuse_valid01()
    have = {(r["dataset"], r["model"], int(r["seed"])) for r in rows}
    todo = [(ds, m, s) for ds, m, s in product(DATASETS, OLD_MODELS + NEW_SK + NEW_TORCH, SEEDS)
            if (ds, m, s) not in have]
    todo.sort(key=lambda t: t[1] == "hybrid")
    print(f"уже есть {len(rows)} строк, осталось {len(todo)} запусков")
    with Pool(max(1, (os.cpu_count() or 2))) as pool:
        for row in pool.imap_unordered(job, todo):
            rows.append(row)
            pd.DataFrame(rows)[FIELDS].to_csv(out, index=False)
    pd.DataFrame(rows)[FIELDS].to_csv(out, index=False)


# --------------------------------------------------------------------------- сводка

ORDER = ["hybrid", "unitary_quad", "ortho_quad", "quad_net_free", "svm_poly2_norm", "logreg_quad_norm",
         "logreg_quad_raw", "mlp", "mlp_norm", "logreg", "svm"]
NAMES = {"hybrid": "Гибридная (амплитудное кодирование)", "unitary_quad": "Квадр. копия, любая унитарная U",
         "ortho_quad": "Квадр. копия, любая ортогональная O", "quad_net_free": "4 свободные квадр. формы",
         "svm_poly2_norm": "SVM, полиномиальное ядро 2, на u", "logreg_quad_norm": "Логрегрессия на мономах u",
         "logreg_quad_raw": "Логрегрессия на мономах x", "mlp": "MLP", "mlp_norm": "MLP с нормировкой",
         "logreg": "Логрегрессия", "svm": "SVM (RBF)"}
SHORT = {"hybrid": "Гибридная", "unitary_quad": "Копия,\nунитарная\nU", "ortho_quad": "Копия,\nортогон.\nO",
         "quad_net_free": "Свободные\nквадр.\nформы", "svm_poly2_norm": "SVM\npoly2\nна u",
         "logreg_quad_norm": "Логрегр.\nмономы\nu", "logreg_quad_raw": "Логрегр.\nмономы\nx", "mlp": "MLP",
         "mlp_norm": "MLP с\nнорми-\nровкой", "logreg": "Логрегр.", "svm": "SVM\n(RBF)"}
COLORS = {"hybrid": "#2a78d6", "quad": "#7c4dbe", "classic": "#9a9a9a"}
DS_NAMES = {"mnist38": "MNIST, цифры 3 и 8", "breast_cancer": "Breast Cancer Wisconsin"}


def _color(m):
    if m == "hybrid":
        return COLORS["hybrid"]
    return COLORS["quad"] if m in NEW_SK + NEW_TORCH else COLORS["classic"]


def summary():
    from scipy.stats import ttest_rel
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "quad.csv")
    md = ["# Сводка эксперимента 02", "", f"Всего строк: {len(df)}; seed 0–{max(SEEDS)}, "
          f"признаков {D}, кубитов {N_QUBITS}.", ""]
    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    rng = np.random.default_rng(0)
    for ax, ds in zip(axes, DATASETS):
        sub = df[df.dataset == ds]
        h = sub[sub.model == "hybrid"].set_index("seed").test_acc.sort_index()
        md += [f"## {DS_NAMES[ds]}", "",
               "| Модель | Параметров | Точность на тесте | На обучении | Модель − гибридная | лучше / равна / хуже | p (парный t-тест) |",
               "|---|---|---|---|---|---|---|"]
        for k, m in enumerate(ORDER):
            s = sub[sub.model == m].set_index("seed").sort_index()
            if s.empty:
                continue
            v = s.test_acc
            if m == "hybrid":
                cmp_, wl, p = "", "", ""
            else:
                d = (v - h).dropna()
                cmp_ = f"{round(d.mean(), 3) + 0.0:+.3f} ± {d.std():.3f}"
                wl = f"{(d > 1e-9).sum()} / {(d.abs() <= 1e-9).sum()} / {(d < -1e-9).sum()}"
                p = f"{ttest_rel(v.loc[d.index], h.loc[d.index]).pvalue:.3f}"
            params = int(s.n_params.median()) if m != "svm" and m != "svm_poly2_norm" else f"{int(s.n_params.median())} опорн. в."
            md.append(f"| {NAMES[m]} | {params} | {v.mean():.3f} ± {v.std():.3f} | {s.train_acc.mean():.3f} | {cmp_} | {wl} | {p} |")
            c = _color(m)
            ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color=c, alpha=0.4,
                       edgecolors="white", linewidths=0.6, zorder=2)
            ax.errorbar(k, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=7, color=c, elinewidth=2,
                        mec="white", mew=1.5, zorder=3)
            ax.annotate(f"{v.mean():.3f}", (k, v.mean() + v.std(ddof=1) + 0.003), ha="center", fontsize=8,
                        color="#333333")
        ax.axhline(h.mean(), color=COLORS["hybrid"], lw=1, ls=":", zorder=1)
        ax.set_xticks(range(len(ORDER)), [SHORT[m] for m in ORDER], fontsize=8)
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.set_title(DS_NAMES[ds], fontsize=10, loc="left")
        ax.set_ylabel("точность на тесте")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        md.append("")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=COLORS[k], label=l) for k, l in
               (("hybrid", "гибридная модель"), ("quad", "классические модели с квадратичным сдвигом (новые)"),
                ("classic", "классические модели из HQNN_Valid_01"))]
    fig.legend(handles=handles, frameon=False, fontsize=9, loc="lower center", ncol=3)
    fig.suptitle(f"16 признаков, амплитудное кодирование в 4 кубита: гибридная модель против квадратичных моделей "
                 f"({len(SEEDS)} seed; пунктир это среднее гибридной)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(RESULTS / "quad.png", dpi=160)
    (RESULTS / "quad_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if "--summary" not in sys.argv:
        compute()
    summary()
