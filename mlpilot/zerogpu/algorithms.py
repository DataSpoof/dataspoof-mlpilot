"""The algorithm catalogue: every learner the engine can run, how it runs without the whole dataset in RAM,
and a memory model the planner evaluates *before* anything is trained.

Families:

* ``incremental`` - trained batch by batch with ``partial_fit`` (one batch in RAM at a time):
  SGD logistic / linear regression, Gaussian naive Bayes, a PyTorch MLP on CPU (or GPU in hybrid mode),
  MiniBatchKMeans, IncrementalPCA, window / reservoir anomaly detection.
* ``external_memory`` - XGBoost with ``ExtMemQuantileDMatrix``: the quantised data is paged to SSD, RAM
  holds one page plus per-row gradients.
* ``in_memory`` - histogram gradient boosting, random forest, exact XGBoost: the best accuracy when the
  data (or a sample of it) fits.

``mergeable`` learners can be trained on several workers and combined (parameter averaging for SGD and the
MLP, exact sufficient-statistics merge for naive Bayes).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = [
    "ALGORITHMS",
    "WORKLOAD_GPU_GUIDANCE",
    "AlgorithmSpec",
    "Learner",
    "algorithms_for",
    "get_algorithm",
    "merge_learners",
]

# Honest guidance on where a GPU matters (shown by the planner and the docs).
WORKLOAD_GPU_GUIDANCE = [
    ("100 GB CSV / Parquet processing", "usually no GPU"),
    ("Data profiling and EDA", "usually no GPU"),
    ("Feature engineering", "usually no GPU"),
    ("SQL analytics and aggregations", "usually no GPU"),
    ("Classical ML (linear, naive Bayes, k-means, PCA)", "usually no GPU"),
    ("Large-scale gradient boosting", "depends on data size and implementation (GPU helps above ~10 M rows)"),
    ("Small neural networks on tables", "CPU is possible"),
    ("Large vision model training", "GPU strongly recommended"),
    ("Large LLM training", "GPU strongly recommended"),
]


class Learner:
    """Common interface. Incremental learners implement ``partial_fit``; in-memory ones ``fit``;
    external-memory ones ``fit_external``."""

    name = "base"
    task = "classification"

    def partial_fit(self, X, y, sample_weight=None):          # pragma: no cover - interface
        raise NotImplementedError

    def fit(self, X, y, sample_weight=None):
        return self.partial_fit(X, y, sample_weight)

    def predict(self, X):                                      # pragma: no cover - interface
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError(f"{self.name} has no probabilities")

    def finalize(self):
        return self


# --------------------------------------------------------------------------------------------- learners
class SGDLearner(Learner):
    def __init__(self, task: str, classes=None, *, seed: int = 0, alpha: float = 1e-5, y_mean: float = 0.0,
                 y_std: float = 1.0, **_):
        from sklearn.linear_model import SGDClassifier, SGDRegressor
        self.task, self.classes = task, None if classes is None else np.arange(len(classes))
        self.name = "sgd_logistic" if task == "classification" else "sgd_linear"
        self.y_mean, self.y_std = y_mean, (y_std or 1.0)
        self.model = (SGDClassifier(loss="log_loss", alpha=alpha, random_state=seed, average=False)
                      if task == "classification" else SGDRegressor(alpha=alpha, random_state=seed, learning_rate="invscaling",
                                                                     eta0=0.01))

    def partial_fit(self, X, y, sample_weight=None):
        if self.task == "classification":
            self.model.partial_fit(X, y, classes=self.classes, sample_weight=sample_weight)
        else:
            self.model.partial_fit(X, (y - self.y_mean) / self.y_std, sample_weight=sample_weight)
        return self

    def predict(self, X):
        p = self.model.predict(X)
        return p if self.task == "classification" else p * self.y_std + self.y_mean

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def params(self):
        return [self.model.coef_.copy(), np.atleast_1d(self.model.intercept_).copy()]

    def set_params_(self, ps):
        # averaged parameters come back as float64; scikit-learn trains float32 batches with float32 weights and
        # rejects a mix, so keep the dtype the model was trained with (float32: the featurizer's output)
        dt = self.model.coef_.dtype if hasattr(self.model, "coef_") else np.float32
        self.model.coef_ = np.ascontiguousarray(ps[0], dtype=dt)
        self.model.intercept_ = np.asarray(ps[1], dtype=dt)
        return self


class NaiveBayesLearner(Learner):
    name = "naive_bayes"

    def __init__(self, task: str, classes=None, **_):
        from sklearn.naive_bayes import GaussianNB
        self.task, self.classes = task, np.arange(len(classes))
        self.model = GaussianNB()

    def partial_fit(self, X, y, sample_weight=None):
        self.model.partial_fit(X, y, classes=self.classes, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class MLPLearner(Learner):
    """A two-hidden-layer network trained with mini-batches (PyTorch; CPU by default, CUDA in hybrid mode)."""

    name = "mlp"

    def __init__(self, task: str, classes=None, *, n_features: int, seed: int = 0, hidden=(128, 64), lr: float = 1e-3,
                 device: str = "cpu", threads: int | None = None, y_mean: float = 0.0, y_std: float = 1.0, minibatch: int = 512, **_):
        import torch
        torch.manual_seed(seed)
        if threads:
            torch.set_num_threads(max(1, int(threads)))
        self.task, self.n_out = task, (len(classes) if task == "classification" else 1)
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        layers, prev = [], n_features
        for h in hidden:
            layers += [torch.nn.Linear(prev, h), torch.nn.ReLU()]
            prev = h
        layers.append(torch.nn.Linear(prev, self.n_out))
        self.net = torch.nn.Sequential(*layers).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.y_mean, self.y_std, self.minibatch = y_mean, (y_std or 1.0), minibatch
        self._g = torch.Generator().manual_seed(seed)

    def partial_fit(self, X, y, sample_weight=None):
        import torch
        Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        if self.task == "classification":
            yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
            loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
        else:
            yt = torch.from_numpy(((np.asarray(y, dtype=np.float64) - self.y_mean) / self.y_std).astype(np.float32))
            loss_fn = torch.nn.MSELoss(reduction="none")
        wt = None if sample_weight is None else torch.from_numpy(np.asarray(sample_weight, dtype=np.float32))
        self.net.train()
        perm = torch.randperm(len(Xt), generator=self._g)
        for i in range(0, len(Xt), self.minibatch):
            idx = perm[i:i + self.minibatch]
            xb, yb = Xt[idx].to(self.device), yt[idx].to(self.device)
            out = self.net(xb)
            loss = loss_fn(out, yb) if self.task == "classification" else loss_fn(out.squeeze(1), yb)
            loss = (loss * wt[idx].to(self.device)).sum() / wt[idx].sum() if wt is not None else loss.mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
        return self

    def _forward(self, X):
        import torch
        self.net.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(X), 65_536):
                outs.append(self.net(torch.from_numpy(np.ascontiguousarray(X[i:i + 65_536], dtype=np.float32)).to(self.device)).cpu())
        return torch.cat(outs) if outs else torch.zeros((0, self.n_out))

    def predict_proba(self, X):
        import torch
        return torch.softmax(self._forward(X), dim=1).numpy()

    def predict(self, X):
        out = self._forward(X)
        if self.task == "classification":
            return out.argmax(1).numpy()
        return out.squeeze(1).numpy() * self.y_std + self.y_mean

    def params(self):
        return [p.detach().cpu().numpy().copy() for p in self.net.state_dict().values()]

    def set_params_(self, ps):
        import torch
        sd = self.net.state_dict()
        self.net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in zip(sd, ps)})
        return self

    def __getstate__(self):
        d = self.__dict__.copy()
        d["net"] = self.net.to("cpu")
        d["_g"] = None
        return d

    def __setstate__(self, d):
        import torch
        self.__dict__.update(d)
        self._g = torch.Generator().manual_seed(0)
        if self.device != "cpu" and torch.cuda.is_available():
            self.net.to(self.device)


class InMemoryLearner(Learner):
    """Wraps an sklearn / XGBoost estimator that needs all of its training rows in RAM."""

    def __init__(self, name: str, task: str, classes=None, *, seed: int = 0, workers: int = 1, use_gpu: bool = False,
                 rounds: int = 300, **_):
        self.name, self.task = name, task
        clf = task == "classification"
        if name == "random_forest":
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            cls = RandomForestClassifier if clf else RandomForestRegressor
            self.model = cls(n_estimators=100, min_samples_leaf=5, n_jobs=workers, random_state=seed)
        elif name == "hist_gbm":
            from sklearn.ensemble import (
                HistGradientBoostingClassifier,
                HistGradientBoostingRegressor,
            )
            cls = HistGradientBoostingClassifier if clf else HistGradientBoostingRegressor
            self.model = cls(max_iter=rounds, early_stopping=True, random_state=seed)
        elif name == "xgboost":
            import xgboost as xgb
            kw = dict(n_estimators=min(rounds, 200), learning_rate=0.05, max_depth=6, min_child_weight=5, subsample=0.8,
                      colsample_bytree=0.8, tree_method="hist", max_bin=256, n_jobs=workers, random_state=seed,
                      device="cuda" if use_gpu else "cpu")
            self.model = xgb.XGBClassifier(**kw) if clf else xgb.XGBRegressor(**kw)
        else:
            raise ValueError(f"unknown in-memory algorithm {name!r}")

    def fit(self, X, y, sample_weight=None):
        self.model.fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


class XGBExternalLearner(Learner):
    """XGBoost on data bigger than RAM: featurised batches stream through a ``DataIter`` into an
    ``ExtMemQuantileDMatrix`` whose quantised pages live on SSD (``cache_prefix``)."""

    name = "xgboost_external"

    def __init__(self, task: str, classes=None, *, seed: int = 0, workers: int = 1, use_gpu: bool = False, rounds: int = 300,
                 max_depth: int = 6, learning_rate: float = 0.05, **_):
        self.task, self.n_classes = task, (len(classes) if classes is not None else None)
        self.params = {"tree_method": "hist", "max_bin": 256, "max_depth": max_depth, "eta": learning_rate, "nthread": workers,
                       "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "seed": seed,
                       "device": "cuda" if use_gpu else "cpu"}
        if task == "classification":
            if self.n_classes == 2:
                self.params.update(objective="binary:logistic", eval_metric="auc")
            else:
                self.params.update(objective="multi:softprob", num_class=self.n_classes, eval_metric="mlogloss")
        else:
            self.params.update(objective="reg:squarederror", eval_metric="rmse")
        self.rounds = rounds
        self.booster: Any = None
        self.history: list = []

    def fit_external(self, batches: Callable, cache_prefix: str, *, eval_set=None, early_stopping: int = 20, on_round=None,
                     init_booster=None, rounds: int | None = None):
        """``batches()`` returns a fresh iterator of ``(X, y, weight)``; XGBoost reads it twice (sketch, then pages).
        ``eval_set`` may be a callable, evaluated after the pages are built (the holdout is collected on the way);
        ``on_round(i, booster)`` runs after every round (checkpoints); ``init_booster`` continues a saved model."""
        import xgboost as xgb

        class _Iter(xgb.DataIter):
            def __init__(self):
                self._it = None
                super().__init__(cache_prefix=cache_prefix, release_data=True)

            def next(self, input_data):
                if self._it is None:
                    self._it = batches()
                try:
                    X, y, w = next(self._it)
                except StopIteration:
                    return False
                input_data(data=X, label=y, weight=w)
                return True

            def reset(self):
                self._it = None

        dtrain = xgb.ExtMemQuantileDMatrix(_Iter(), max_bin=256, nthread=self.params["nthread"])
        evals: list = []
        res: dict = {}
        if callable(eval_set):
            eval_set = eval_set()
        if eval_set is not None:
            evals = [(xgb.DMatrix(eval_set[0], label=eval_set[1]), "holdout")]
        callbacks = []
        if on_round is not None:
            class _CB(xgb.callback.TrainingCallback):
                def after_iteration(self, model, epoch, evals_log):
                    on_round(epoch, model)
                    return False
            callbacks.append(_CB())
        self.booster = xgb.train(self.params, dtrain, num_boost_round=self.rounds if rounds is None else rounds, evals=evals,
                                 evals_result=res, early_stopping_rounds=early_stopping if evals else None, verbose_eval=False,
                                 callbacks=callbacks, xgb_model=init_booster)
        self.history = res.get("holdout", {})
        del dtrain
        return self

    def _raw(self, X):
        import xgboost as xgb
        it = getattr(self.booster, "best_iteration", None)
        rng = (0, it + 1) if it is not None else (0, 0)
        return self.booster.predict(xgb.DMatrix(X), iteration_range=rng)

    def predict_proba(self, X):
        p = self._raw(X)
        return np.column_stack([1 - p, p]) if p.ndim == 1 else p

    def predict(self, X):
        p = self._raw(X)
        if self.task == "classification":
            return (p > 0.5).astype(int) if p.ndim == 1 else p.argmax(1)
        return p


class KMeansLearner(Learner):
    name, task = "kmeans", "clustering"

    def __init__(self, task: str = "clustering", classes=None, *, n_clusters: int = 8, seed: int = 0, **_):
        from sklearn.cluster import MiniBatchKMeans
        self.model = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, n_init=3, batch_size=4096)

    def partial_fit(self, X, y=None, sample_weight=None):
        self.model.partial_fit(X)
        return self

    def predict(self, X):
        return self.model.predict(X)

    def score(self, X) -> float:
        return float(-self.model.score(X) / max(1, len(X)))      # mean squared distance to the centre


class PCALearner(Learner):
    name, task = "pca", "decomposition"

    def __init__(self, task: str = "decomposition", classes=None, *, n_components: int = 10, n_features: int = 10, **_):
        from sklearn.decomposition import IncrementalPCA
        self.model = IncrementalPCA(n_components=min(n_components, n_features))

    def partial_fit(self, X, y=None, sample_weight=None):
        if len(X) >= self.model.n_components:
            self.model.partial_fit(X)
        return self

    def predict(self, X):
        return self.model.transform(X)

    def score(self, X) -> float:
        return float(self.model.explained_variance_ratio_.sum())


class AnomalyLearner(Learner):
    """Window / reservoir anomaly detection: an IsolationForest fitted on a bounded reservoir (uniform over the
    stream) or on the latest ``window`` rows, then streamed over every batch to score it."""

    name, task = "anomaly", "anomaly"

    def __init__(self, task: str = "anomaly", classes=None, *, reservoir_rows: int = 200_000, window: int | None = None,
                 seed: int = 0, workers: int = 1, contamination: float | str = "auto", **_):
        self.reservoir_rows, self.window, self.seed, self.workers = reservoir_rows, window, seed, workers
        self.contamination = contamination
        self.rng = np.random.default_rng(seed)
        self.buf: np.ndarray | None = None
        self.keys: np.ndarray | None = None
        self.seen = 0
        self.model: Any = None

    def partial_fit(self, X, y=None, sample_weight=None):
        X = np.asarray(X, dtype=np.float32)
        self.seen += len(X)
        if self.window:
            self.buf = X[-self.window:] if self.buf is None else np.vstack([self.buf, X])[-self.window:]
            return self
        keys = self.rng.random(len(X))
        if self.buf is None:
            self.buf, self.keys = X, keys
        else:
            self.buf, self.keys = np.vstack([self.buf, X]), np.concatenate([self.keys, keys])
        if len(self.buf) > self.reservoir_rows:
            keep = np.argpartition(self.keys, self.reservoir_rows)[: self.reservoir_rows]
            self.buf, self.keys = self.buf[keep], self.keys[keep]
        return self

    def finalize(self):
        from sklearn.ensemble import IsolationForest
        self.model = IsolationForest(n_estimators=200, contamination=self.contamination, random_state=self.seed,
                                     n_jobs=self.workers).fit(self.buf)
        self.buf = self.keys = None
        return self

    def predict(self, X):
        return (self.model.predict(X) == -1).astype(int)

    def score_samples(self, X):
        return -self.model.score_samples(X)


# --------------------------------------------------------------------------------------------- merging
def merge_learners(learners: list, weights: list):
    """Combine learners trained on different shards: weighted parameter averaging (SGD, MLP) or the exact
    pooled statistics (naive Bayes). Returns the first learner, updated."""
    base = learners[0]
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    if isinstance(base, NaiveBayesLearner):
        ms = [m.model for m in learners]
        eps = ms[0].epsilon_
        n = sum(m.class_count_ for m in ms)
        safe = np.where(n > 0, n, 1)[:, None]
        mean = sum(m.class_count_[:, None] * m.theta_ for m in ms) / safe
        var = sum(m.class_count_[:, None] * ((m.var_ - eps) + (m.theta_ - mean) ** 2) for m in ms) / safe
        base.model.class_count_, base.model.theta_, base.model.var_ = n, mean, var + eps
        base.model.class_prior_ = n / n.sum()
        return base
    if hasattr(base, "params"):
        ps = [lr.params() for lr in learners]
        avg = [sum(wi * p[i] for wi, p in zip(w, ps)) for i in range(len(ps[0]))]
        return base.set_params_(avg)
    raise ValueError(f"{base.name} can't be merged across workers")


# --------------------------------------------------------------------------------------------- catalogue
@dataclasses.dataclass
class AlgorithmSpec:
    name: str
    label: str
    tasks: tuple
    family: str                       # incremental | external_memory | in_memory
    gpu: str                          # none | optional | benefits
    cpu_approach: str
    mergeable: bool
    passes: int                       # default passes over the data
    memory: Callable                  # (rows, features, classes, batch_rows) -> bytes
    disk: Callable = staticmethod(lambda rows, features: 0)
    factory: Callable | None = None

    def memory_bytes(self, rows: int, features: int, classes: int = 2, batch_rows: int = 65_536) -> int:
        return int(self.memory(rows, features, classes, batch_rows))

    def disk_bytes(self, rows: int, features: int) -> int:
        return int(self.disk(rows, features))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("name", "label", "tasks", "family", "gpu", "cpu_approach", "mergeable", "passes")}


def _batch(br, f):
    """Working memory of one featurised batch, measured (2M rows x 102 features, SGD): the float32 matrix, the
    float64 copy scikit-learn makes, Polars intermediates and the allocator's cached pages ~ 8x the matrix."""
    return 8 * br * f * 4


ALGORITHMS: dict = {}


def _reg(spec: AlgorithmSpec):
    ALGORITHMS[spec.name] = spec


_reg(AlgorithmSpec("sgd_logistic", "Logistic regression (SGD)", ("classification",), "incremental", "none",
                   "stochastic gradient descent, one batch at a time", True, 3,
                   lambda r, f, c, br: _batch(br, f) + 64 * f * max(1, c)))
_reg(AlgorithmSpec("sgd_linear", "Linear regression (SGD)", ("regression",), "incremental", "none",
                   "online gradient descent", True, 3, lambda r, f, c, br: _batch(br, f) + 64 * f))
_reg(AlgorithmSpec("naive_bayes", "Gaussian naive Bayes", ("classification",), "incremental", "none",
                   "incremental per-class statistics (exact)", True, 1, lambda r, f, c, br: _batch(br, f) + 32 * f * max(1, c)))
_reg(AlgorithmSpec("mlp", "Neural network (MLP)", ("classification", "regression"), "incremental", "optional",
                   "mini-batch training on CPU (CUDA when available in hybrid mode)", True, 3,
                   lambda r, f, c, br: _batch(br, f) + 16 * 4 * (f * 128 + 128 * 64 + 64 * max(1, c)) + 32 * 1024 ** 2))
_reg(AlgorithmSpec("xgboost_external", "XGBoost (external memory)", ("classification", "regression"), "external_memory", "benefits",
                   "quantised pages on SSD, per-row gradients in RAM", False, 1,
                   lambda r, f, c, br: _batch(br, f) + r * (8 + 4 * max(1, c if c > 2 else 1)) + 64 * 1024 ** 2,
                   lambda r, f: int(r * f * 1.3) + 64 * 1024 ** 2))
_reg(AlgorithmSpec("xgboost", "XGBoost (in memory)", ("classification", "regression"), "in_memory", "benefits",
                   "all rows quantised in RAM", False, 1,
                   lambda r, f, c, br: r * f * 4 * 2 + r * f + r * (8 + 4 * max(1, c if c > 2 else 1)) + 64 * 1024 ** 2))
_reg(AlgorithmSpec("hist_gbm", "Histogram gradient boosting", ("classification", "regression"), "in_memory", "none",
                   "all rows binned in RAM", False, 1,
                   # our float32 matrix, scikit-learn's float64 copy, the float64 train / validation split it makes
                   # for early stopping, then uint8 bins (measured: the split copy is what an 8-bytes model missed)
                   lambda r, f, c, br: r * f * (4 + 8 + 8 + 1) + r * 24 * max(1, c if c > 2 else 1) + 32 * 1024 ** 2))
_reg(AlgorithmSpec("random_forest", "Random forest", ("classification", "regression"), "in_memory", "none",
                   "all rows in RAM, 100 deep trees", False, 1,
                   lambda r, f, c, br: r * f * 4 * 2 + int(100 * 2 * 0.63 * r / 5 * (72 + 8 * max(1, c)))))
_reg(AlgorithmSpec("kmeans", "K-means (mini-batch)", ("clustering",), "incremental", "none", "MiniBatchKMeans", False, 2,
                   lambda r, f, c, br: _batch(br, f) + 8 * 64 * f))
_reg(AlgorithmSpec("pca", "PCA (incremental)", ("decomposition",), "incremental", "none", "IncrementalPCA", False, 1,
                   lambda r, f, c, br: _batch(br, f) + 3 * 8 * f * f))
_reg(AlgorithmSpec("anomaly", "Isolation forest (reservoir / window)", ("anomaly",), "incremental", "none",
                   "fit on a bounded reservoir or the latest window, score every batch", False, 1,
                   lambda r, f, c, br: _batch(br, f) + min(r, 200_000) * f * 4 * 2 + 50 * 1024 ** 2))


# Python modules each learner imports, and their resident-memory cost when first imported (measured on CPython 3.13,
# Windows / Linux x86-64: torch ~170 MB, xgboost ~130 MB, scikit-learn + SciPy ~130 MB). Only modules not yet imported
# in the process count toward a plan's peak.
LIBRARIES = {"mlp": ("torch",), "xgboost_external": ("xgboost", "sklearn"), "xgboost": ("xgboost", "sklearn")}
LIBRARY_FOOTPRINT = {"torch": 200 * 1024 ** 2, "xgboost": 140 * 1024 ** 2, "sklearn": 140 * 1024 ** 2}


def library_overhead(name: str) -> int:
    """Memory the algorithm's libraries will add to this process (0 for libraries already imported)."""
    import sys
    mods = LIBRARIES.get(name, ("sklearn",))
    return sum(LIBRARY_FOOTPRINT[m] for m in mods if m not in sys.modules)


# a fresh worker process after ``import mlpilot.zerogpu.engine`` (Python, NumPy, Polars, PyArrow, scikit-learn),
# measured: ~205 MB on CPython 3.13 / Windows
WORKER_RUNTIME = 220 * 1024 ** 2


def library_overhead_fresh(name: str) -> int:
    """What the algorithm's libraries add to a fresh worker process beyond :data:`WORKER_RUNTIME`
    (scikit-learn is part of the runtime)."""
    return sum(LIBRARY_FOOTPRINT[m] for m in LIBRARIES.get(name, ("sklearn",)) if m != "sklearn")


def get_algorithm(name: str) -> AlgorithmSpec:
    try:
        return ALGORITHMS[name]
    except KeyError:
        raise ValueError(f"unknown algorithm {name!r}; choose from {sorted(ALGORITHMS)}") from None


def algorithms_for(task: str) -> list:
    return [a for a in ALGORITHMS.values() if task in a.tasks]


def make_learner(name: str, task: str, classes=None, *, n_features: int, seed: int = 0, workers: int = 1, use_gpu: bool = False,
                 y_mean: float = 0.0, y_std: float = 1.0, params: dict | None = None) -> Learner:
    kw = dict(seed=seed, workers=workers, use_gpu=use_gpu, n_features=n_features, y_mean=y_mean, y_std=y_std, **(params or {}))
    if name in ("sgd_logistic", "sgd_linear"):
        return SGDLearner(task, classes, **kw)
    if name == "naive_bayes":
        return NaiveBayesLearner(task, classes, **kw)
    if name == "mlp":
        return MLPLearner(task, classes, device="cuda" if use_gpu else "cpu", threads=workers, **kw)
    if name == "xgboost_external":
        return XGBExternalLearner(task, classes, **kw)
    if name in ("xgboost", "hist_gbm", "random_forest"):
        return InMemoryLearner(name, task, classes, **kw)
    if name == "kmeans":
        return KMeansLearner(task, classes, **kw)
    if name == "pca":
        return PCALearner(task, classes, **kw)
    if name == "anomaly":
        return AnomalyLearner(task, classes, **kw)
    raise ValueError(f"unknown algorithm {name!r}")


def rows_that_fit(spec: AlgorithmSpec, budget_bytes: int, features: int, classes: int = 2, batch_rows: int = 65_536) -> int:
    """The largest row count whose memory model stays under ``budget_bytes`` (binary search)."""
    lo, hi = 0, 10 ** 11
    if spec.memory_bytes(1000, features, classes, batch_rows) > budget_bytes:
        return 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if spec.memory_bytes(mid, features, classes, min(batch_rows, mid)) <= budget_bytes:
            lo = mid
        else:
            hi = mid - 1
    return lo


del math
