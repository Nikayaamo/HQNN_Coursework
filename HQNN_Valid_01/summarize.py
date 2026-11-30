"""Сводка серии экспериментов: таблицы среднее ± std по seed, попарные
разности на одинаковых разбиениях и график.

    python summarize.py base          # одна серия
    python summarize.py all           # все посчитанные серии
создаёт results/<серия>_summary.md и results/<серия>.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
MODEL_ORDER = ["hybrid", "mlp", "logreg", "svm"]
MODEL_NAMES = {"hybrid": "Гибридная", "mlp": "MLP", "mlp_norm": "MLP с нормировкой", "logreg": "Логрегрессия", "svm": "SVM (RBF)"}
# фиксированный порядок категориальных цветов: цвет закреплён за моделью
MODEL_COLORS = {"hybrid": "#2a78d6", "mlp": "#eb6834", "mlp_norm": "#e87ba4", "logreg": "#1baf7a", "svm": "#eda100"}
DS_NAMES = {"mnist38": "MNIST, цифры 3 и 8", "breast_cancer": "Breast Cancer Wisconsin"}


def table(df: pd.DataFrame) -> str:
    g = df.groupby(["dataset", "n_qubits", "model"])
    s = g.agg(test_mean=("test_acc", "mean"), test_std=("test_acc", "std"),
              train_mean=("train_acc", "mean"), params=("n_params", "median"),
              sec=("seconds", "mean"), n=("seed", "count")).reset_index()
    lines = ["| Датасет | Признаков | Модель | Точность на тесте | Точность на обучении | Параметров | Время, с | Seed |",
             "|---|---|---|---|---|---|---|---|"]
    for ds in ["mnist38", "breast_cancer"]:
        for nq in sorted(s.n_qubits.unique()):
            for m in MODEL_ORDER:
                r = s[(s.dataset == ds) & (s.n_qubits == nq) & (s.model == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                params = f"{int(r.params)}" + (" (опорных векторов)" if m == "svm" else "")
                lines.append(f"| {DS_NAMES[ds]} | {nq} | {MODEL_NAMES[m]} | {r.test_mean:.3f} ± {r.test_std:.3f} "
                             f"| {r.train_mean:.3f} | {params} | {r.sec:.1f} | {int(r.n)} |")
    return "\n".join(lines)


def paired(df: pd.DataFrame) -> str:
    """Разность точности (гибридная минус ориентир) на одном и том же разбиении."""
    lines = ["| Датасет | Признаков | Сравнение | Разность, среднее ± std | Гибридная лучше / равна / хуже |",
             "|---|---|---|---|---|"]
    for ds in ["mnist38", "breast_cancer"]:
      for nq in sorted(df.n_qubits.unique()):
        sub = df[(df.dataset == ds) & (df.n_qubits == nq)]
        h = sub[sub.model == "hybrid"].set_index("seed").test_acc
        for m in MODEL_ORDER[1:]:
            b = sub[sub.model == m].set_index("seed").test_acc
            d = (h - b).dropna()
            if d.empty:
                continue
            mean = round(d.mean(), 3) + 0.0  # убираем «-0.000»
            win, tie, loss = (d > 1e-9).sum(), (d.abs() <= 1e-9).sum(), (d < -1e-9).sum()
            lines.append(f"| {DS_NAMES[ds]} | {nq} | гибридная − {MODEL_NAMES[m]} | {mean:+.3f} ± {d.std():.3f} "
                         f"| {win} / {tie} / {loss} |")
    return "\n".join(lines)


def plot(df: pd.DataFrame, path: Path):
    datasets = [d for d in ["mnist38", "breast_cancer"] if d in set(df.dataset)]
    qubits = sorted(df.n_qubits.unique())
    fig, axes = plt.subplots(len(datasets), len(qubits), figsize=(5.2 * len(qubits), 3.8 * len(datasets)),
                             sharey="row", squeeze=False)
    rng = np.random.default_rng(0)
    for i, ds in enumerate(datasets):
        for j, nq in enumerate(qubits):
            ax = axes[i, j]
            sub = df[(df.dataset == ds) & (df.n_qubits == nq)]
            for k, m in enumerate(MODEL_ORDER):
                v = sub[sub.model == m].test_acc.values
                if len(v) == 0:
                    continue
                c = MODEL_COLORS[m]
                ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=c, alpha=0.45,
                           edgecolors="white", linewidths=0.8, zorder=2)
                ax.errorbar(k, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=8, color=c, ecolor=c,
                            elinewidth=2, capsize=0, mec="white", mew=1.5, zorder=3)
                ax.annotate(f"{v.mean():.3f}", (k + 0.2, v.mean()), va="center", fontsize=9, color="#333333")
            ax.set_xticks(range(len(MODEL_ORDER)), [MODEL_NAMES[m] for m in MODEL_ORDER], fontsize=9)
            ax.set_xlim(-0.5, len(MODEL_ORDER) - 0.2)
            ax.set_title(f"{DS_NAMES[ds]}, {nq} признака" if nq == 4 else f"{DS_NAMES[ds]}, {nq} признаков",
                         fontsize=10, loc="left")
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if j == 0:
                ax.set_ylabel("точность на тесте")
    fig.suptitle("Базовое сравнение: точки соответствуют seed, крупный маркер это среднее ± std",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)



# --------------------------------------------------------------------------- общие помощники

def _style(ax, ylabel=None):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)


def _ms(v: pd.Series) -> str:
    return f"{v.mean():.3f} ± {v.std():.3f}"


def _paired_line(a: pd.Series, b: pd.Series) -> str:
    """Разность a − b по seed: «среднее ± std | лучше / равна / хуже»."""
    d = (a - b).dropna()
    mean = round(d.mean(), 3) + 0.0
    w, t, l = (d > 1e-9).sum(), (d.abs() <= 1e-9).sum(), (d < -1e-9).sum()
    return f"{mean:+.3f} ± {d.std():.3f} | {w} / {t} / {l}"


def _band(ax, x, groups, color, label, ls="-"):
    m = np.array([g.mean() for g in groups])
    sd = np.array([g.std() for g in groups])
    ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
    ax.plot(x, m, ls, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=label)


# --------------------------------------------------------------------------- base

def summarize_base(df):
    md = ["## Точность по моделям", "", table(df), "",
          "## Попарные разности на одинаковых разбиениях", "", paired(df), ""]
    plot(df, RESULTS / "base.png")
    return md


# --------------------------------------------------------------------------- depth

def summarize_depth(df):
    Ls = sorted(df.n_layers.unique())
    lines = ["| Слоёв L | Гибридная | MLP | Параметров (гибр. / MLP) | Время, с (гибр. / MLP) | Гибридная − MLP | лучше / равна / хуже |",
             "|---|---|---|---|---|---|---|"]
    for L in Ls:
        h = df[(df.n_layers == L) & (df.model == "hybrid")].set_index("seed")
        m = df[(df.n_layers == L) & (df.model == "mlp")].set_index("seed")
        lines.append(f"| {L} | {_ms(h.test_acc)} | {_ms(m.test_acc)} | {int(h.n_params.median())} / {int(m.n_params.median())} "
                     f"| {h.seconds.mean():.1f} / {m.seconds.mean():.1f} | {_paired_line(h.test_acc, m.test_acc)} |")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for model in ("hybrid", "mlp"):
        sub = df[df.model == model]
        _band(axes[0], Ls, [sub[sub.n_layers == L].test_acc for L in Ls], MODEL_COLORS[model], MODEL_NAMES[model])
        _band(axes[1], Ls, [sub[sub.n_layers == L].train_acc for L in Ls], MODEL_COLORS[model], MODEL_NAMES[model])
    axes[0].set_title("Точность на тесте", fontsize=10, loc="left")
    axes[1].set_title("Точность на обучении", fontsize=10, loc="left")
    for ax in axes:
        ax.set_xlabel("число вариационных слоёв L (MLP подобран по числу параметров)")
        ax.set_xticks(Ls)
        _style(ax, "точность")
    axes[0].legend(frameon=False)
    fig.suptitle("MNIST 3 и 8, 4 кубита: зависимость от глубины схемы (среднее ± std по 5 seed)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "depth.png", dpi=160)
    return ["## Зависимость от глубины схемы", "", "\n".join(lines), ""]


# --------------------------------------------------------------------------- encoding

VARIANT_ORDER = [("angle", 4, 4), ("amplitude", 2, 4), ("amplitude", 4, 16)]
VARIANT_NAMES = {("angle", 4, 4): "угловое,\n4 кубита, 4 признака",
                 ("amplitude", 2, 4): "амплитудное,\n2 кубита, 4 признака",
                 ("amplitude", 4, 16): "амплитудное,\n4 кубита, 16 признаков"}


def summarize_encoding(df):
    lines = ["| Датасет | Кодирование | Кубитов | Признаков | Гибридная | MLP | Логрегрессия | SVM | Параметров (гибр. / MLP) | Гибридная − MLP | лучше / равна / хуже |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    offsets = dict(zip(MODEL_ORDER, (-0.24, -0.08, 0.08, 0.24)))
    for ax, ds in zip(axes, ["mnist38", "breast_cancer"]):
        for k, (enc, nq, d) in enumerate(VARIANT_ORDER):
            sel = df[(df.dataset == ds) & (df.encoding == enc) & (df.n_qubits == nq) & (df.d == d)]
            by = {m: sel[sel.model == m].set_index("seed") for m in MODEL_ORDER}
            enc_ru = "угловое" if enc == "angle" else "амплитудное"
            h, m = by["hybrid"], by["mlp"]
            lines.append(f"| {DS_NAMES[ds]} | {enc_ru} | {nq} | {d} | " +
                         " | ".join(_ms(by[x].test_acc) if len(by[x]) else "" for x in MODEL_ORDER) +
                         f" | {int(h.n_params.median())} / {int(m.n_params.median())} | {_paired_line(h.test_acc, m.test_acc)} |")
            for model in MODEL_ORDER:
                v = by[model].test_acc.values
                if len(v) == 0:
                    continue
                ax.errorbar(k + offsets[model], v.mean(), yerr=v.std(ddof=1), fmt="o", ms=7, color=MODEL_COLORS[model],
                            elinewidth=2, mec="white", mew=1.5, label=MODEL_NAMES[model] if k == 0 else None)
        ax.set_xticks(range(3), [VARIANT_NAMES[v] for v in VARIANT_ORDER], fontsize=8.5)
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(DS_NAMES[ds], fontsize=10, loc="left")
        _style(ax, "точность на тесте")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Угловое и амплитудное кодирование (среднее ± std по 5 seed; классические модели получают те же признаки)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "encoding.png", dpi=160)
    return ["## Угловое и амплитудное кодирование", "", "\n".join(lines), ""]


# --------------------------------------------------------------------------- amp16

def summarize_amp16(df):
    from scipy.stats import ttest_rel, wilcoxon
    AMP_ORDER = [m for m in ["hybrid", "mlp", "mlp_norm", "logreg", "svm"] if m in set(df.model)]
    by = {m: df[df.model == m].set_index("seed").sort_index() for m in AMP_ORDER}
    n = len(by["hybrid"])
    lines = ["| Модель | Точность на тесте | Точность на обучении |", "|---|---|---|"]
    for m in AMP_ORDER:
        lines.append(f"| {MODEL_NAMES[m]} | {_ms(by[m].test_acc)} | {_ms(by[m].train_acc)} |")
    pl = ["| Сравнение | Разность, среднее ± std | лучше / равна / хуже | p (парный t-тест) | p (Уилкоксон) |",
          "|---|---|---|---|---|"]
    for m in AMP_ORDER[1:]:
        a, b = by["hybrid"].test_acc, by[m].test_acc
        t_p = ttest_rel(a, b).pvalue
        d = a - b
        w_p = wilcoxon(d[d.abs() > 1e-9]).pvalue if (d.abs() > 1e-9).sum() > 0 else float("nan")
        pl.append(f"| гибридная − {MODEL_NAMES[m]} | {_paired_line(a, b)} | {t_p:.3f} | {w_p:.3f} |")
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    rng = np.random.default_rng(0)
    for k, m in enumerate(AMP_ORDER):
        v = by[m].test_acc.values
        ax.scatter(k + rng.uniform(-0.12, 0.12, len(v)), v, s=20, color=MODEL_COLORS[m], alpha=0.45,
                   edgecolors="white", linewidths=0.8, zorder=2)
        ax.errorbar(k, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=8, color=MODEL_COLORS[m], elinewidth=2,
                    mec="white", mew=1.5, zorder=3)
        ax.annotate(f"{v.mean():.3f}", (k + 0.2, v.mean()), va="center", fontsize=9, color="#333333")
    ax.set_xticks(range(len(AMP_ORDER)), [MODEL_NAMES[m].replace(" с ", "\nс ") for m in AMP_ORDER], fontsize=9)
    ax.set_xlim(-0.5, len(AMP_ORDER) - 0.2)
    _style(ax, "точность на тесте")
    ax.set_title(f"MNIST 3 и 8, 16 признаков, амплитудное кодирование в 4 кубита ({n} seed)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "amp16.png", dpi=160)
    return ["## Проверка амплитудного кодирования 16 признаков на расширенном числе seed", "",
            "\n".join(lines), "", "\n".join(pl), ""]


# --------------------------------------------------------------------------- entanglement

def summarize_entanglement(df):
    df = df.copy()
    df["entangle"] = df.entangle.astype(str).str.lower() == "true"
    lines = ["| Датасет | Кубитов | С кольцом CNOT | Без CNOT | С CNOT − без CNOT | лучше / равна / хуже | Обучение (с / без) |",
             "|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = {True: "#2a78d6", False: "#86b6ef"}
    for ax, ds in zip(axes, ["mnist38", "breast_cancer"]):
        for k, nq in enumerate(sorted(df.n_qubits.unique())):
            sel = df[(df.dataset == ds) & (df.n_qubits == nq)]
            a = sel[sel.entangle].set_index("seed")
            b = sel[~sel.entangle].set_index("seed")
            lines.append(f"| {DS_NAMES[ds]} | {nq} | {_ms(a.test_acc)} | {_ms(b.test_acc)} | "
                         f"{_paired_line(a.test_acc, b.test_acc)} | {a.train_acc.mean():.3f} / {b.train_acc.mean():.3f} |")
            for off, ent, src in ((-0.12, True, a), (0.12, False, b)):
                v = src.test_acc.values
                ax.errorbar(k + off, v.mean(), yerr=v.std(ddof=1), fmt="o", ms=8, color=colors[ent],
                            elinewidth=2, mec="white", mew=1.5,
                            label=("с кольцом CNOT" if ent else "без CNOT") if k == 0 else None)
        ax.set_xticks(range(len(df.n_qubits.unique())), [f"{q} кубита" if q == 4 else f"{q} кубитов"
                                                        for q in sorted(df.n_qubits.unique())])
        ax.set_xlim(-0.5, len(df.n_qubits.unique()) - 0.5)
        ax.set_title(DS_NAMES[ds], fontsize=10, loc="left")
        _style(ax, "точность на тесте")
    axes[0].legend(frameon=False)
    fig.suptitle("Гибридная модель с запутыванием и без него (среднее ± std по 5 seed)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "entanglement.png", dpi=160)
    return ["## Влияние запутывающих гейтов", "", "\n".join(lines), ""]


# --------------------------------------------------------------------------- noise

def summarize_noise(df):
    ps = sorted(df.noise.unique())
    lines = ["| Вероятность деполяризации p | Точность на тесте | Точность на обучении | Время, с |",
             "|---|---|---|---|"]
    for p in ps:
        s = df[df.noise == p]
        lines.append(f"| {p:g} | {_ms(s.test_acc)} | {_ms(s.train_acc)} | {s.seconds.mean():.1f} |")
    ref_note = []
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    _band(ax, ps, [df[df.noise == p].test_acc for p in ps], MODEL_COLORS["hybrid"], "гибридная модель, тест")
    base_path = RESULTS / "base.csv"
    if base_path.exists():
        b = pd.read_csv(base_path)
        mlp = b[(b.dataset == "mnist38") & (b.n_qubits == 4) & (b.model == "mlp")].test_acc
        ax.axhline(mlp.mean(), color=MODEL_COLORS["mlp"], ls="--", lw=1.5, label=f"MLP без шума ({mlp.mean():.3f})")
        ref_note = [f"Для сравнения: MLP на той же задаче без шума даёт {_ms(mlp)} (серия base).", ""]
    ax.set_xticks(ps, [f"{p:g}" for p in ps])
    ax.set_xlabel("вероятность деполяризации p после каждого слоя")
    _style(ax, "точность на тесте")
    ax.legend(frameon=False)
    ax.set_title("MNIST 3 и 8, 4 кубита, L = 2: влияние шума (среднее ± std по 5 seed)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "noise.png", dpi=160)
    return ["## Влияние деполяризующего шума", "", "\n".join(lines), ""] + ref_note


# --------------------------------------------------------------------------- barren plateaus

def summarize_barren(df):
    lines = ["| Схема | Стоимость | Глубина | " + " | ".join(f"n = {n}" for n in sorted(df.n_qubits.unique())) + " |",
             "|---|---|---|" + "---|" * df.n_qubits.nunique()]
    names = {"ring": "кольцо CNOT", "brick": "кирпичная кладка"}
    cost = {"local": "локальная ⟨Z₀⟩", "global": "глобальная ⟨Z…Z⟩"}
    for a in ("ring", "brick"):
        for c in ("local", "global"):
            for dname in sorted(df.depth.unique(), key=lambda s: int(s.split()[-1])):
                sub = df[(df.ansatz == a) & (df.cost == c) & (df.depth == dname)].sort_values("n_qubits")
                lines.append(f"| {names[a]} | {cost[c]} | {dname} | " + " | ".join(f"{v:.1e}" for v in sub.var_grad) + " |")
    return ["## Дисперсия градиента Var(∂C/∂θ) по случайным схемам", "", "\n".join(lines), "",
            "График строит сам скрипт `barren_plateaus.py` (results/barren.png).", ""]


SERIES = {"base": summarize_base, "depth": summarize_depth, "encoding": summarize_encoding,
          "entanglement": summarize_entanglement, "noise": summarize_noise, "amp16": summarize_amp16, "barren": summarize_barren}


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "base"
    names = [s for s in SERIES if (RESULTS / f"{s}.csv").exists()] if arg == "all" else [arg]
    for series in names:
        df = pd.read_csv(RESULTS / f"{series}.csv")
        md = [f"# Сводка серии `{series}`", "", f"Всего строк: {len(df)}.", ""] + SERIES[series](df)
        (RESULTS / f"{series}_summary.md").write_text("\n".join(md), encoding="utf-8")
        print("\n".join(md))


if __name__ == "__main__":
    main()
