"""Candidate models and their hyperparameter search spaces."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import importlib.util
import math
import os
import time
from typing import Callable

import numpy as np

# Threads a model may use while training. -1 (all cores) by default; the Hub caps it per run so concurrent runs,
# notebooks and other work on the machine don't starve each other (an end-to-end test on a busy machine saw a
# 9-second LightGBM fit take 30 minutes with every core requested). MLPILOT_TRAIN_THREADS sets it process-wide.
_TRAIN_THREADS: contextvars.ContextVar = contextvars.ContextVar("mlpilot_train_threads", default=None)


def train_threads() -> int:
    """``n_jobs`` for models being trained in this context (see ``limit_train_threads``)."""
    v = _TRAIN_THREADS.get()
    if v is not None:
        return v
    env = os.environ.get("MLPILOT_TRAIN_THREADS", "").strip()
    return int(env) if env.lstrip("-").isdigit() and int(env) != 0 else -1


@contextlib.contextmanager
def limit_train_threads(n: int):
    """Train with at most ``n`` threads per model inside this block (this thread/context only)."""
    token = _TRAIN_THREADS.set(max(1, int(n)))
    try:
        yield
    finally:
        _TRAIN_THREADS.reset(token)


# ── a deadline models stop at ────────────────────────────────────────────────
# AutoML checks its time budget between trials, but one trial is a cross-validation of a model that can run long
# (a LightGBM trial once took 1,836 s against a 120 s budget). While a deadline is set, the slow model families
# stop themselves when it passes, keeping what they have built: boosting stops adding rounds, forests stop adding
# trees. Only search-time models get this; the final refit uses the plain classes.
_DEADLINE: contextvars.ContextVar = contextvars.ContextVar("mlpilot_train_deadline", default=None)


class PastDeadline(Exception):
    """A fit started after the search deadline (once a model has been found, later fits are skipped)."""


@dataclasses.dataclass
class Deadline:
    when: float                  # a time.time() value
    strict: bool = False         # True once a model is found: fits starting after ``when`` are skipped

    def passed(self) -> bool:
        return time.time() >= self.when


@contextlib.contextmanager
def train_deadline(when: float | None):
    """Inside this block, models built by AutoML stop growing at ``when`` (a ``time.time()`` value). Yields the
    :class:`Deadline`; set ``.strict = True`` to skip fits that start after it."""
    d = Deadline(when) if when is not None else None
    token = _DEADLINE.set(d)
    try:
        yield d
    finally:
        _DEADLINE.reset(token)


def _deadline():
    d = _DEADLINE.get()
    if d is not None and d.strict and d.passed():
        raise PastDeadline("skipped: the time budget was reached")
    return d


def _grow_until_deadline(self, X, y, sample_weight=None):
    """Fit in chunks with ``warm_start`` (trees for forests, rounds for histogram boosting); stop at the deadline."""
    base, d = self._timed_base, _deadline()
    if d is None:
        return base.fit(self, X, y, sample_weight=sample_weight)
    grow = self._timed_grow
    target = getattr(self, grow)
    n, t0 = min(10, target), time.time()
    self.set_params(warm_start=True)
    try:
        while True:
            self.set_params(**{grow: n})
            base.fit(self, X, y, sample_weight=sample_weight)
            if n >= target or d.passed():
                break
            per = (time.time() - t0) / n                  # seconds per tree / round so far
            n = min(target, n + max(5, int((d.when - time.time()) / max(per, 1e-6))))
    finally:
        self.set_params(warm_start=False)
    self.stopped_at_deadline_ = n < target
    return self


class _LgbStop:
    """LightGBM callback: end boosting at the deadline, keeping the rounds so far."""
    order = 100

    def __init__(self, deadline: float):
        self.deadline = deadline

    def __call__(self, env):
        if time.time() >= self.deadline:
            import lightgbm as lgb
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list or [])


def _lgb_until_deadline(self, X, y, **kw):
    d = _deadline()
    if d is not None:
        kw["callbacks"] = [*(kw.get("callbacks") or []), _LgbStop(d.when)]
    return self._timed_base.fit(self, X, y, **kw)


def _xgb_until_deadline(self, X, y, **kw):
    d = _deadline()
    if d is None:
        return self._timed_base.fit(self, X, y, **kw)
    deadline = d.when
    import xgboost as xgb

    class _Stop(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            return time.time() >= deadline

    old = self.get_params().get("callbacks")
    self.set_params(callbacks=[*(old or []), _Stop()])
    try:
        return self._timed_base.fit(self, X, y, **kw)
    finally:
        self.set_params(callbacks=old)


_TIMED = {  # name -> (module, class, fit, what grows)
    "_TimedRandomForestClassifier": ("sklearn.ensemble", "RandomForestClassifier", _grow_until_deadline, "n_estimators"),
    "_TimedRandomForestRegressor": ("sklearn.ensemble", "RandomForestRegressor", _grow_until_deadline, "n_estimators"),
    "_TimedExtraTreesClassifier": ("sklearn.ensemble", "ExtraTreesClassifier", _grow_until_deadline, "n_estimators"),
    "_TimedExtraTreesRegressor": ("sklearn.ensemble", "ExtraTreesRegressor", _grow_until_deadline, "n_estimators"),
    "_TimedHistGradientBoostingClassifier": ("sklearn.ensemble", "HistGradientBoostingClassifier", _grow_until_deadline, "max_iter"),
    "_TimedHistGradientBoostingRegressor": ("sklearn.ensemble", "HistGradientBoostingRegressor", _grow_until_deadline, "max_iter"),
    "_TimedLGBMClassifier": ("lightgbm", "LGBMClassifier", _lgb_until_deadline, None),
    "_TimedLGBMRegressor": ("lightgbm", "LGBMRegressor", _lgb_until_deadline, None),
    "_TimedXGBClassifier": ("xgboost", "XGBClassifier", _xgb_until_deadline, None),
    "_TimedXGBRegressor": ("xgboost", "XGBRegressor", _xgb_until_deadline, None),
}
_timed_cache: dict = {}


def __getattr__(name):                       # the timed classes are made on first use (and found again by pickle)
    if name in _TIMED:
        if name not in _timed_cache:
            import importlib
            mod, base_name, fit, grow = _TIMED[name]
            base = getattr(importlib.import_module(mod), base_name)
            # the real class stays the first base (XGBoost's get_params reads __bases__[0])
            cls = type(name, (base,), {"__module__": __name__, "fit": fit, "_timed_base": base, "_timed_grow": grow,
                                       "__doc__": f"{base_name} that stops growing at a search deadline."})
            cls.__qualname__ = name
            _timed_cache[name] = cls
        return _timed_cache[name]
    raise AttributeError(name)


def _maybe_timed(cls):
    """``cls``, or its deadline-aware twin while a search deadline is set."""
    if _DEADLINE.get() is None:
        return cls
    return __getattr__(f"_Timed{cls.__name__}")


# Search-space entries: ("log", lo, hi) | ("uniform", lo, hi) | ("int", lo, hi) | ("choice", [...])


@dataclasses.dataclass
class ModelSpec:
    name: str
    build: Callable            # build(params: dict, seed: int, classify: bool) -> estimator
    space: dict
    defaults: dict
    scale: bool = False        # needs standardised inputs
    max_rows: int | None = None
    baseline: bool = False
    opt_in: bool = False       # only searched when named in AutoML(include=[...])


def sample_params(space: dict, rng: np.random.Generator) -> dict:
    params = {}
    for key, spec in space.items():
        kind = spec[0]
        if kind == "log":
            params[key] = float(math.exp(rng.uniform(math.log(spec[1]), math.log(spec[2]))))
        elif kind == "uniform":
            params[key] = float(rng.uniform(spec[1], spec[2]))
        elif kind == "int":
            params[key] = int(rng.integers(spec[1], spec[2] + 1))
        elif kind == "choice":
            params[key] = spec[1][int(rng.integers(len(spec[1])))]
        else:
            raise ValueError(f"Unknown search-space kind {kind!r}")
    return params


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


# ── builders ─────────────────────────────────────────────────────────────────

def _dummy(p, seed, classify):
    from sklearn.dummy import DummyClassifier, DummyRegressor
    return DummyClassifier(strategy="prior") if classify else DummyRegressor(strategy="mean")


def _linear(p, seed, classify):
    from sklearn.linear_model import LogisticRegression, Ridge
    if classify:
        return LogisticRegression(C=p.get("C", 1.0), class_weight=p.get("class_weight"),
                                  max_iter=3000, random_state=seed)
    return Ridge(alpha=p.get("alpha", 1.0), random_state=seed)


def _forest(kind):
    def build(p, seed, classify):
        from sklearn import ensemble
        cls = {("rf", True): ensemble.RandomForestClassifier, ("rf", False): ensemble.RandomForestRegressor,
               ("et", True): ensemble.ExtraTreesClassifier, ("et", False): ensemble.ExtraTreesRegressor}[(kind, classify)]
        extra = {"class_weight": p.get("class_weight")} if classify else {}
        cls = _maybe_timed(cls)
        return cls(n_estimators=p.get("n_estimators", 200), max_depth=p.get("max_depth"),
                   min_samples_leaf=p.get("min_samples_leaf", 1),
                   max_features=p.get("max_features", "sqrt" if classify else 1.0),
                   n_jobs=train_threads(), random_state=seed, **extra)
    return build


def _hgb(p, seed, classify):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    cls = _maybe_timed(HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor)
    extra = {"class_weight": p.get("class_weight")} if classify else {}
    return cls(learning_rate=p.get("learning_rate", 0.1), max_iter=p.get("max_iter", 200),
               max_leaf_nodes=p.get("max_leaf_nodes", 31), min_samples_leaf=p.get("min_samples_leaf", 20),
               l2_regularization=p.get("l2_regularization", 0.0), random_state=seed, **extra)


def _knn(p, seed, classify):
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    cls = KNeighborsClassifier if classify else KNeighborsRegressor
    return cls(n_neighbors=p.get("n_neighbors", 15), weights=p.get("weights", "distance"))


def _mlp(p, seed, classify):
    from sklearn.neural_network import MLPClassifier, MLPRegressor
    cls = MLPClassifier if classify else MLPRegressor
    return cls(hidden_layer_sizes=tuple(p.get("hidden_layer_sizes", (128, 64))), alpha=p.get("alpha", 1e-4),
               learning_rate_init=p.get("learning_rate_init", 1e-3), batch_size=p.get("batch_size", 256),
               early_stopping=True, n_iter_no_change=10, max_iter=400, random_state=seed)


def _lightgbm(p, seed, classify):
    import lightgbm as lgb
    cls = _maybe_timed(lgb.LGBMClassifier if classify else lgb.LGBMRegressor)
    return cls(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
               num_leaves=p.get("num_leaves", 31), min_child_samples=p.get("min_child_samples", 20),
               subsample=p.get("subsample", 1.0), subsample_freq=1,
               colsample_bytree=p.get("colsample_bytree", 1.0), reg_lambda=p.get("reg_lambda", 0.0),
               random_state=seed, verbose=-1, n_jobs=train_threads())


def _xgboost(p, seed, classify):
    import xgboost as xgb
    cls = _maybe_timed(xgb.XGBClassifier if classify else xgb.XGBRegressor)
    return cls(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.05),
               max_depth=p.get("max_depth", 6), subsample=p.get("subsample", 1.0),
               colsample_bytree=p.get("colsample_bytree", 1.0),
               min_child_weight=p.get("min_child_weight", 1.0), random_state=seed, n_jobs=train_threads(),
               tree_method="hist", verbosity=0)


_FOREST_SPACE = {"n_estimators": ("int", 100, 400), "max_depth": ("choice", [None, 6, 10, 16, 24]),
                 "min_samples_leaf": ("int", 1, 10), "max_features": ("choice", ["sqrt", "log2", 0.5, 1.0])}


def model_specs(task: str) -> list:
    """Candidate models for ``task`` (binary | multiclass | regression), cheapest first."""
    classify = task in ("binary", "multiclass")
    weight = {"class_weight": ("choice", [None, "balanced"])} if classify else {}
    specs = [
        ModelSpec("baseline", _dummy, {}, {}, baseline=True),
        ModelSpec("logistic_regression" if classify else "ridge", _linear,
                  {"C": ("log", 1e-3, 1e2), **weight} if classify else {"alpha": ("log", 1e-3, 1e3)},
                  {}, scale=True),
        ModelSpec("hist_gradient_boosting", _hgb,
                  {"learning_rate": ("log", 0.02, 0.3), "max_iter": ("int", 100, 500),
                   "max_leaf_nodes": ("int", 15, 63), "min_samples_leaf": ("int", 5, 50),
                   "l2_regularization": ("log", 1e-6, 1.0), **weight}, {}),
        ModelSpec("random_forest", _forest("rf"), {**_FOREST_SPACE, **weight}, {}),
        ModelSpec("extra_trees", _forest("et"), {**_FOREST_SPACE, **weight}, {}),
        ModelSpec("knn", _knn, {"n_neighbors": ("int", 3, 50), "weights": ("choice", ["uniform", "distance"])},
                  {}, scale=True, max_rows=20000),
        # A neural network: rarely the best on tabular data, but the one model family whose ONNX
        # export int8 / fp16 quantization can shrink (mlpilot.deploy.quantize). Opt-in.
        ModelSpec("mlp", _mlp, {"hidden_layer_sizes": ("choice", [(64,), (128,), (128, 64), (256, 128)]),
                                "alpha": ("log", 1e-6, 1e-2), "learning_rate_init": ("log", 1e-4, 1e-2)},
                  {}, scale=True, opt_in=True),
    ]
    boost_space = {"n_estimators": ("int", 100, 600), "learning_rate": ("log", 0.02, 0.3),
                   "subsample": ("uniform", 0.6, 1.0), "colsample_bytree": ("uniform", 0.6, 1.0)}
    if _has("lightgbm"):
        specs.append(ModelSpec("lightgbm", _lightgbm,
                               {**boost_space, "num_leaves": ("int", 15, 127),
                                "min_child_samples": ("int", 5, 60), "reg_lambda": ("log", 1e-6, 10.0)}, {}))
    if _has("xgboost"):
        specs.append(ModelSpec("xgboost", _xgboost,
                               {**boost_space, "max_depth": ("int", 3, 10),
                                "min_child_weight": ("log", 0.5, 10.0)}, {}))
    return specs


def available_models(task: str = "binary") -> list:
    """Names of the models AutoML can try for ``task`` in this environment (``mlp`` only runs
    when named in ``include=``)."""
    return [s.name for s in model_specs(task)]
