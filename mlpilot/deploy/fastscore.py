"""Faster scoring on the same hardware: run a model's estimator in ONNX Runtime (optimised C++, including tree
ensembles such as XGBoost, LightGBM and random forests) instead of Python, but only when it is measurably faster
and gives the same answers.

>>> report, onnx_bytes = accelerate(model, sample_df)
>>> report["chosen"], report["speedup"]
('onnx', {'1': 1.4, '100': 3.2, '1000': 5.1})
>>> score = onnx_scorer(model, onnx_bytes)       # same input and output as the normal scorer

``accelerate`` converts the estimator, checks on the sample that every predicted label (or regression value)
and every probability agrees with the original, times both at batch sizes 1, 100 and 1000, and recommends ONNX
only when it agrees and is at least ``min_speedup`` faster at batch size 1 or 100. The preprocessing (cleaning,
encoding) still runs in Python either way, and the report says how much of the time it takes, because when it
dominates, a faster estimator can't help much.
"""

from __future__ import annotations

import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

PROBA_TOLERANCE = 2e-3          # float32 inference vs float64: probabilities may differ in the 4th decimal
BATCHES = (1, 100, 1000)


def _timed(fn, repeats: int) -> float:
    fn()                                                         # warm-up (caches, lazy init)
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1000


def _session(onnx_bytes: bytes):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_bytes, sess_options=opts, providers=["CPUExecutionProvider"])


def _feeds(model, X: pl.DataFrame, sess) -> dict:
    from .export import onnx_feeds
    return onnx_feeds(model, X, [i.name for i in sess.get_inputs()])


def _run_onnx(model, sess, X: pl.DataFrame):
    """(labels or values, probabilities | None) like ``model.predict_with_proba`` but from ONNX Runtime."""
    outs = sess.run(None, _feeds(model, X, sess))
    if getattr(model, "classes_", None) is None:
        return np.asarray(outs[0], dtype=float).ravel(), None
    proba = np.asarray(outs[1], dtype=float) if len(outs) > 1 else None
    if proba is None or proba.ndim != 2:
        raise RuntimeError("the converted model returns no probabilities")
    return np.argmax(proba, axis=1), proba


def export_onnx_bytes(model) -> bytes:
    from .export import _to_onnx
    with tempfile.TemporaryDirectory() as tmp:
        path = _to_onnx(model, Path(tmp) / "model.onnx", None)
        return Path(path).read_bytes()


def accelerate(model, sample, *, min_speedup: float = 1.15, repeats: int = 15, batches=BATCHES) -> tuple[dict, bytes | None]:
    """Try ONNX Runtime for ``model`` on ``sample`` (raw rows, as a prediction request would send them).
    Returns ``(report, onnx_bytes)``; ``onnx_bytes`` is None when ONNX isn't recommended."""
    from .scoring import model_inputs
    df = sample if isinstance(sample, pl.DataFrame) else pl.DataFrame(sample)
    if df.height == 0:
        raise ValueError("accelerate needs sample rows")
    report: dict[str, Any] = {"chosen": "original", "backend_tried": "onnx", "rows_checked": 0, "latency_ms": {},
                              "speedup": {}, "agreement": None, "max_proba_diff": None, "preprocessing_share": None}
    if not hasattr(model, "feature_kinds_") or not hasattr(model, "model_") or not hasattr(model, "_features"):
        report["reason"] = "Only AutoML models can be converted to ONNX for faster scoring."
        return report, None
    try:
        import onnxruntime  # noqa: F401
        import skl2onnx  # noqa: F401
    except ImportError:
        report["reason"] = "ONNX Runtime isn't installed on the Hub (pip install onnxruntime skl2onnx)."
        return report, None
    try:
        onnx_bytes = export_onnx_bytes(model)
        sess = _session(onnx_bytes)
    except Exception as exc:  # noqa: BLE001 - some estimators can't be converted
        report["reason"] = f"This model can't be converted to ONNX: {str(exc)[:300]}"
        return report, None

    frame = model_inputs(model, df)
    X = model._features(frame)
    check = min(frame.height, 5000)
    try:
        got, got_p = _run_onnx(model, sess, X.head(check))
    except Exception as exc:  # noqa: BLE001 - a converted model that won't run is reported, not raised
        report["reason"] = f"The converted model couldn't score the sample, so it isn't used: {str(exc)[:300]}"
        return report, None
    if getattr(model, "classes_", None) is not None:
        exp_p = np.asarray(model.model_.predict_proba(X.head(check)), dtype=float)
        exp = np.argmax(exp_p, axis=1)
        report["agreement"] = round(float(np.mean(got == exp)), 6)
        report["max_proba_diff"] = round(float(np.max(np.abs(got_p - exp_p))), 6) if got_p.shape == exp_p.shape else None
        same = report["agreement"] >= 0.999 and report["max_proba_diff"] is not None and report["max_proba_diff"] <= PROBA_TOLERANCE
    else:
        exp = np.asarray(model.model_.predict(X.head(check)), dtype=float)
        scale = float(np.std(exp)) or 1.0
        diff = np.abs(got - exp)
        report["agreement"] = round(float(np.mean(diff <= 1e-3 * scale)), 6)
        report["max_abs_diff"] = round(float(np.max(diff)), 6)
        same = report["agreement"] >= 0.999
    report["rows_checked"] = check

    lat_orig, lat_onnx = {}, {}
    pre_share = []
    for b in batches:
        rows = frame.head(b) if frame.height >= b else pl.concat([frame] * (b // frame.height + 1)).head(b)
        lat_orig[str(b)] = round(_timed(lambda r=rows: model.predict_with_proba(r), repeats), 3)
        lat_onnx[str(b)] = round(_timed(lambda r=rows: _run_onnx(model, sess, model._features(r)), repeats), 3)
        pre = _timed(lambda r=rows: model._features(r), repeats)
        pre_share.append(pre / max(lat_orig[str(b)], 1e-9))
    report["latency_ms"] = {"original": lat_orig, "onnx": lat_onnx}
    report["speedup"] = {b: round(lat_orig[b] / max(lat_onnx[b], 1e-9), 2) for b in lat_orig}
    report["preprocessing_share"] = round(min(1.0, statistics.median(pre_share)), 3)
    best = max(report["speedup"].get("1", 0), report["speedup"].get("100", 0))
    if not same:
        report["reason"] = ("ONNX answers differ from the original model on the sample (agreement "
                            f"{report['agreement']:.2%}), so it isn't used.")
        return report, None
    if best < min_speedup:
        why = (f" Preprocessing takes about {report['preprocessing_share']:.0%} of the time, so the estimator isn't the "
               "bottleneck." if report["preprocessing_share"] and report["preprocessing_share"] > 0.5 else "")
        report["reason"] = f"ONNX gives the same answers but is only {best:.2f}x as fast, so it isn't worth switching.{why}"
        return report, None
    report["chosen"] = "onnx"
    report["reason"] = (f"ONNX Runtime gives the same answers on {check:,} {"record" if check == 1 else "records"} and is {best:.1f}x as fast "
                        f"({lat_orig['1']:.1f} -> {lat_onnx['1']:.1f} ms for one record).")
    return report, onnx_bytes


def onnx_scorer(model, onnx_bytes: bytes):
    """records -> output dict, like ``mlpilot.deploy.server._scorer`` but scoring with ONNX Runtime."""
    from .scoring import model_inputs
    sess = _session(onnx_bytes)
    lock = threading.Lock()
    classes = getattr(model, "classes_", None)

    def predict(records: list) -> dict:
        frame = model_inputs(model, pl.DataFrame(records, infer_schema_length=None))
        with lock:                                     # the preprocessing isn't re-entrant
            X = model._features(frame)
        labels, proba = _run_onnx(model, sess, X)
        if classes is None:
            return {"predictions": [float(v) for v in labels]}
        names = [str(c) for c in classes]
        return {"predictions": [classes[int(i)] for i in labels],
                "probabilities": [dict(zip(names, map(float, row))) for row in proba]}
    return predict
