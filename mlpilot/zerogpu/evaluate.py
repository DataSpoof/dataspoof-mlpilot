"""Metrics and the pilot runner shared by the planner, algorithm substitution and the engine."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .algorithms import get_algorithm, make_learner

__all__ = ["class_weights", "holdout_mask", "pilot", "primary_metric", "score"]


def primary_metric(task: str, n_classes: int | None = None) -> tuple:
    """(metric name, higher is better) used to rank plans."""
    if task == "classification":
        return ("auc", True)
    if task == "regression":
        return ("rmse", False)
    if task == "clustering":
        return ("inertia", False)
    if task == "decomposition":
        return ("explained_variance", True)
    return ("flagged_share", True)


def score(task: str, y, pred=None, proba=None, n_classes: int | None = None) -> dict:
    from sklearn import metrics as m
    out: dict = {"rows": len(y)}
    if task == "classification":
        y = np.asarray(y)
        keep = y >= 0
        y, pred = y[keep], (None if pred is None else np.asarray(pred)[keep])
        proba = None if proba is None else np.asarray(proba)[keep]
        if pred is not None:
            out["accuracy"] = float(m.accuracy_score(y, pred))
            out["f1"] = float(m.f1_score(y, pred, average="binary" if n_classes == 2 else "macro", zero_division=0))
        if proba is not None and len(np.unique(y)) > 1:
            try:
                if n_classes == 2:
                    out["auc"] = float(m.roc_auc_score(y, proba[:, 1]))
                else:
                    out["auc"] = float(m.roc_auc_score(y, proba, multi_class="ovr", labels=list(range(proba.shape[1]))))
                out["log_loss"] = float(m.log_loss(y, np.clip(proba, 1e-7, 1 - 1e-7), labels=list(range(proba.shape[1]))))
            except ValueError:
                pass
    elif task == "regression":
        y = np.asarray(y, dtype=np.float64)
        ok = np.isfinite(y)
        y, pred = y[ok], np.asarray(pred, dtype=np.float64)[ok]
        out["rmse"] = float(np.sqrt(np.mean((y - pred) ** 2)))
        out["mae"] = float(np.mean(np.abs(y - pred)))
        var = float(np.var(y))
        out["r2"] = float(1 - np.mean((y - pred) ** 2) / var) if var > 0 else 0.0
    return out


def holdout_mask(row_hashes: np.ndarray, fraction: float) -> np.ndarray:
    """Deterministic holdout membership from a row hash: the same rows on every pass, worker and resume."""
    from .sketches import mix64
    return (mix64(row_hashes) % np.uint64(10_000)) < np.uint64(int(round(fraction * 10_000)))


def class_weights(counts: dict | None, classes: list | None, mode=None) -> np.ndarray | None:
    """Per-class sample weights: ``None`` (default - ranking metrics such as AUC don't need them), ``"balanced"``,
    or ``"auto"`` (balanced when the smallest class is under 10 % of rows)."""
    if not counts or not classes or mode in (None, False, "none"):
        return None
    c = np.array([counts.get(k, 0) for k in classes], dtype=np.float64)
    if mode == "auto" and c.min() / max(1.0, c.sum()) >= 0.10:
        return None
    w = c.sum() / (len(c) * np.maximum(c, 1.0))
    return np.minimum(w, 50.0)


def pilot(name: str, task: str, classes, Xtr, ytr, Xte, yte, *, passes: int = 1, seed: int = 0, workers: int = 1,
          use_gpu: bool = False, y_mean: float = 0.0, y_std: float = 1.0, weights=None, chunk: int = 8192,
          params: dict | None = None) -> dict:
    """Train ``name`` on an in-memory pilot set and score it on the pilot holdout. Returns metric values,
    training seconds and training throughput (rows per second per pass)."""
    spec = get_algorithm(name)
    n_cls = len(classes) if classes is not None else None
    learner: Any = make_learner(name, task, classes, n_features=Xtr.shape[1], seed=seed, workers=workers, use_gpu=use_gpu,
                           y_mean=y_mean, y_std=y_std, params=params)
    sw = None if weights is None or task != "classification" else weights[ytr]
    t = time.perf_counter()
    if spec.family == "incremental":
        for _ in range(passes):
            for i in range(0, len(Xtr), chunk):
                learner.partial_fit(Xtr[i:i + chunk], None if ytr is None else ytr[i:i + chunk],
                                    None if sw is None else sw[i:i + chunk])
        learner.finalize()
    elif spec.family == "external_memory":
        import tempfile

        def batches():
            for i in range(0, len(Xtr), 65_536):
                yield Xtr[i:i + 65_536], ytr[i:i + 65_536], None if sw is None else sw[i:i + 65_536]
        with tempfile.TemporaryDirectory(prefix="mlpilot-pilot-") as d:
            learner.fit_external(batches, f"{d}/cache", eval_set=(Xte, yte))
    else:
        learner.fit(Xtr, ytr, sample_weight=sw)
    secs = time.perf_counter() - t
    if task in ("classification", "regression"):
        proba = learner.predict_proba(Xte) if task == "classification" else None
        pred = proba.argmax(1) if proba is not None else learner.predict(Xte)
        metrics = score(task, yte, pred, proba, n_cls)
    elif task in ("clustering", "decomposition"):
        metrics = {primary_metric(task)[0]: learner.score(Xte)}
    else:
        metrics = {"flagged_share": float(learner.predict(Xte).mean())}
    rows = len(Xtr) * (passes if spec.family == "incremental" else 1)
    return {"algorithm": name, "metrics": metrics, "seconds": secs, "rows_per_s": len(Xtr) / max(secs / max(1, passes), 1e-6)
            if spec.family == "incremental" else len(Xtr) / max(secs, 1e-6), "train_rows": len(Xtr), "rows_seen": rows,
            "learner": learner}
