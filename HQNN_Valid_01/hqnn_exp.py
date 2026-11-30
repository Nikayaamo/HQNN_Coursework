"""Общий каркас экспериментов курсовой HQNN.

Один эксперимент задаётся объектом Config. Функция run(cfg) загружает данные,
обучает модель с одинаковой для всех моделей процедурой выбора гиперпараметров
и возвращает словарь с результатами, который дописывается строкой в CSV.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_DIR = Path(__file__).resolve().parent / "data"
TORCH_MODELS = ("hybrid", "mlp", "mlp_norm")
SKLEARN_MODELS = ("logreg", "svm")


@dataclass(frozen=True)
class Config:
    dataset: str = "mnist38"      # "mnist38" (цифры 3 и 8) или "breast_cancer"
    model: str = "hybrid"         # "hybrid", "mlp", "logreg", "svm"
    n_qubits: int = 4
    n_features: int = 0           # число PCA-компонент; 0 означает «по умолчанию»
    encoding: str = "angle"       # "angle" или "amplitude"
    n_layers: int = 2             # число вариационных слоёв
    entangle: bool = True         # есть ли кольцо CNOT в каждом слое
    noise: float = 0.0            # вероятность деполяризации после каждого слоя
    seed: int = 0
    epochs: int = 40
    batch_size: int = 32
    lrs: tuple = (0.01, 0.05)

    @property
    def d(self) -> int:
        """Сколько признаков получает модель на вход."""
        if self.n_features:
            return self.n_features
        return self.n_qubits if self.encoding == "angle" else 2 ** self.n_qubits

    @property
    def q_in(self) -> int:
        """Размер входа квантовой схемы."""
        return self.n_qubits if self.encoding == "angle" else 2 ** self.n_qubits

    def key(self) -> str:
        """Строка, однозначно определяющая запуск (нужна для возобновления)."""
        return "|".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self))


# --------------------------------------------------------------------------- данные

def _raw(dataset: str):
    if dataset == "mnist38":
        z = np.load(DATA_DIR / "mnist38.npz")
        return z["X"].astype(np.float64) / 255.0, z["y"]
    if dataset == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
        return StandardScaler().fit_transform(X), y
    raise ValueError(f"неизвестный датасет {dataset}")


@lru_cache(maxsize=64)
def load_data(dataset: str, n_features: int, seed: int):
    """Разбиение 60/20/20 (train/val/test) зависит от seed. PCA и масштабирование
    обучаются только на train, чтобы в валидацию и тест ничего не протекало."""
    X, y = _raw(dataset)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    pca = PCA(n_components=n_features, random_state=seed).fit(X_tr)
    sc = StandardScaler().fit(pca.transform(X_tr))
    f = lambda A: sc.transform(pca.transform(A)).astype(np.float32)
    return f(X_tr), f(X_va), f(X_te), y_tr, y_va, y_te


# --------------------------------------------------------------------------- модели

def make_qlayer(cfg: Config, probs: bool = False) -> qml.qnn.TorchLayer:
    """Квантовый слой гибридной модели. При probs=True схема возвращает
    распределение вероятностей битовых строк вместо ⟨Z_i⟩; это нужно, чтобы
    эмулировать конечное число измерений (см. noise_shots.py)."""
    nq = cfg.n_qubits
    dev_name = "default.mixed" if cfg.noise > 0 else "default.qubit"
    dev = qml.device(dev_name, wires=nq)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        if cfg.encoding == "angle":
            qml.AngleEmbedding(inputs, wires=range(nq), rotation="Y")
        else:
            qml.AmplitudeEmbedding(inputs, wires=range(nq), normalize=True)
        for layer in range(cfg.n_layers):
            for w in range(nq):
                qml.Rot(weights[layer, w, 0], weights[layer, w, 1], weights[layer, w, 2], wires=w)
            if cfg.entangle and nq > 1:
                for w in range(nq):
                    qml.CNOT(wires=[w, (w + 1) % nq])
            if cfg.noise > 0:
                for w in range(nq):
                    qml.DepolarizingChannel(cfg.noise, wires=w)
        if probs:
            return qml.probs(wires=range(nq))
        return [qml.expval(qml.PauliZ(w)) for w in range(nq)]

    return qml.qnn.TorchLayer(circuit, {"weights": (cfg.n_layers, nq, 3)})


class Hybrid(torch.nn.Module):
    """Linear(d → вход схемы) → квантовая схема → Linear(n_qubits → 2)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.angle = cfg.encoding == "angle"
        self.pre = torch.nn.Linear(cfg.d, cfg.q_in)
        self.q = make_qlayer(cfg)
        self.post = torch.nn.Linear(cfg.n_qubits, 2)

    def forward(self, x):
        h = self.pre(x)
        if self.angle:
            h = torch.tanh(h) * (np.pi / 2)
        else:
            h = h + 1e-6  # защита от нулевого вектора при нормировке
        return self.post(self.q(h).float())


def hybrid_param_count(cfg: Config) -> int:
    return cfg.d * cfg.q_in + cfg.q_in + cfg.n_layers * cfg.n_qubits * 3 + cfg.n_qubits * 2 + 2


def mlp_hidden(cfg: Config) -> int:
    """Ширина скрытого слоя MLP, при которой число параметров ближе всего
    к гибридной модели с теми же настройками: d*h + h + 2h + 2 ≈ target."""
    target = hybrid_param_count(cfg)
    return max(1, round((target - 2) / (cfg.d + 3)))


def make_mlp(cfg: Config) -> torch.nn.Module:
    h = mlp_hidden(cfg)
    return torch.nn.Sequential(torch.nn.Linear(cfg.d, h), torch.nn.Tanh(), torch.nn.Linear(h, 2))


class Normalize(torch.nn.Module):
    def forward(self, x):
        return x / (x.norm(dim=1, keepdim=True) + 1e-8)


def make_mlp_norm(cfg: Config) -> torch.nn.Module:
    """Классический контроль для амплитудного кодирования: тот же входной слой
    Linear(d → 2^n) и та же нормировка на единичную длину, что в гибридной
    модели, но вместо квантовой схемы обычный MLP. Ширина h подбирается так,
    чтобы число параметров было близко к гибридной модели."""
    q = cfg.q_in
    rest = hybrid_param_count(cfg) - (cfg.d * q + q)
    h = max(1, round((rest - 2) / (q + 3)))
    return torch.nn.Sequential(torch.nn.Linear(cfg.d, q), Normalize(),
                               torch.nn.Linear(q, h), torch.nn.Tanh(), torch.nn.Linear(h, 2))


# --------------------------------------------------------------------------- обучение

def _acc(model, X, y) -> float:
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def _train_torch(cfg: Config, data, return_model: bool = False):
    """Для каждого lr из сетки обучаем модель и запоминаем веса на эпохе
    с лучшей точностью на валидации. Затем выбираем lr по той же валидации.
    Процедура одинакова для гибридной модели и MLP."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = (torch.tensor(a) for a in data)
    best = None
    for lr in cfg.lrs:
        torch.manual_seed(cfg.seed)
        model = {"hybrid": Hybrid, "mlp": make_mlp, "mlp_norm": make_mlp_norm}[cfg.model](cfg)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(cfg.seed)
        best_val, best_state, best_ep = -1.0, None, -1
        for ep in range(cfg.epochs):
            model.train()
            perm = torch.randperm(len(X_tr), generator=gen)
            for i in range(0, len(X_tr), cfg.batch_size):
                idx = perm[i:i + cfg.batch_size]
                opt.zero_grad()
                loss_fn(model(X_tr[idx]), y_tr[idx]).backward()
                opt.step()
            model.eval()
            va = _acc(model, X_va, y_va)
            if va > best_val:
                best_val, best_state, best_ep = va, copy.deepcopy(model.state_dict()), ep
        model.load_state_dict(best_state)
        res = {
            "hparam": f"lr={lr}",
            "best_epoch": best_ep,
            "train_acc": _acc(model, X_tr, y_tr),
            "val_acc": best_val,
            "test_acc": _acc(model, X_te, y_te),
            "n_params": sum(p.numel() for p in model.parameters()),
        }
        if best is None or res["val_acc"] > best["val_acc"]:
            best, best_model = res, model
    return (best, best_model) if return_model else best


def _train_sklearn(cfg: Config, data):
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    best = None
    for C in (0.1, 1.0, 10.0):
        if cfg.model == "logreg":
            m = LogisticRegression(C=C, max_iter=2000)
        else:
            m = SVC(C=C, kernel="rbf", gamma="scale")
        m.fit(X_tr, y_tr)
        res = {
            "hparam": f"C={C}",
            "best_epoch": -1,
            "train_acc": m.score(X_tr, y_tr),
            "val_acc": m.score(X_va, y_va),
            "test_acc": m.score(X_te, y_te),
            # у SVM нет фиксированного числа весов, записываем число опорных векторов
            "n_params": cfg.d + 1 if cfg.model == "logreg" else int(m.n_support_.sum()),
        }
        if best is None or res["val_acc"] > best["val_acc"]:
            best = res
    return best


def run(cfg: Config) -> dict:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    data = load_data(cfg.dataset, cfg.d, cfg.seed)
    if cfg.model in TORCH_MODELS:
        res = _train_torch(cfg, data)
    elif cfg.model in SKLEARN_MODELS:
        res = _train_sklearn(cfg, data)
    else:
        raise ValueError(f"неизвестная модель {cfg.model}")
    row = asdict(cfg)
    row["lrs"] = " ".join(map(str, cfg.lrs))
    row["d"] = cfg.d
    row.update(res)
    row["seconds"] = round(time.perf_counter() - t0, 2)
    row["key"] = cfg.key()
    return row
