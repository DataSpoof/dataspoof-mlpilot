"""Small, dependable time-series tools for dashboards: a forecast with a backtest, and robust anomaly flags.

The forecast is Holt's linear method with a damped trend (smoothing parameters chosen by one-step
error), with multiplicative seasonal indices when there are at least two full seasons. It reports a
backtest on the last points it was not fitted on, so a dashboard can say how wrong it has been. For
heavier forecasting (many series, covariates, gradient boosting) use :mod:`mlpilot.forecast`.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

SEASON = {"day": 7, "week": 52, "month": 12, "quarter": 4, "year": 0}


def _holt(y: np.ndarray, alpha: float, beta: float, phi: float):
    level, trend = y[0], (y[1] - y[0]) if len(y) > 1 else 0.0
    errs = []
    for t in range(1, len(y)):
        pred = level + phi * trend
        errs.append(y[t] - pred)
        new_level = alpha * y[t] + (1 - alpha) * (level + phi * trend)
        trend = beta * (new_level - level) + (1 - beta) * phi * trend
        level = new_level
    return level, trend, np.asarray(errs)


def _fit(y: np.ndarray):
    best = None
    for alpha in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
        for beta in (0.01, 0.05, 0.1, 0.2, 0.4):
            for phi in (0.8, 0.9, 0.98):
                level, trend, e = _holt(y, alpha, beta, phi)
                sse = float(np.sum(e[1:] ** 2)) if len(e) > 1 else float(np.sum(e ** 2))
                if best is None or sse < best[0]:
                    best = (sse, alpha, beta, phi, level, trend, e)
    return best


def _seasonal_indices(y: np.ndarray, m: int) -> np.ndarray | None:
    if m < 2 or len(y) < 2 * m or np.any(y <= 0):
        return None
    pos = np.arange(len(y)) % m
    # ratio to a centred moving average (simple, robust to trend)
    k = np.ones(m) / m
    ma = np.convolve(y, k, mode="same")
    valid = (np.arange(len(y)) >= m // 2) & (np.arange(len(y)) < len(y) - m // 2)
    ratios = np.where(valid & (ma > 0), y / np.where(ma > 0, ma, 1), np.nan)
    idx = np.array([np.nanmean(ratios[pos == p]) if np.any(~np.isnan(ratios[pos == p])) else 1.0 for p in range(m)])
    idx = np.where(np.isfinite(idx), idx, 1.0)
    return idx / idx.mean()


def forecast(values, horizon: int = 3, *, grain: str = "month", backtest: bool = True) -> dict:
    """Forecast ``horizon`` steps after ``values``. Returns ``{"forecast", "lower", "upper", "method",
    "backtest_mape"}`` (95 % intervals from the one-step errors)."""
    y = np.asarray([float(v) for v in values], dtype=float)
    if len(y) < 4:
        raise ValueError("A forecast needs at least 4 points")
    horizon = int(max(1, min(horizon, 60)))
    m = SEASON.get(grain, 0)
    idx = _seasonal_indices(y, m)
    pos = (np.arange(len(y)) % m) if idx is not None else None
    z = y / idx[pos] if idx is not None else y
    sse, alpha, beta, phi, level, trend, errs = _fit(z)
    sigma = float(np.std(errs[1:])) if len(errs) > 2 else float(np.std(errs) or 0)
    out, lo, hi = [], [], []
    damp = 0.0
    for h in range(1, horizon + 1):
        damp += phi ** h
        f = level + damp * trend
        s = idx[(len(y) + h - 1) % m] if idx is not None else 1.0
        w = 1.96 * sigma * math.sqrt(h)
        out.append(f * s)
        lo.append((f - w) * s)
        hi.append((f + w) * s)
    res = {"forecast": out, "lower": lo, "upper": hi,
           "method": "Holt damped trend" + (f" with seasonal indices (period {m})" if idx is not None else ""),
           "params": {"alpha": alpha, "beta": beta, "phi": phi}, "backtest_mape": None, "backtest_points": 0}
    if backtest and len(y) >= 8:
        k = max(1, min(horizon, len(y) // 4))
        try:
            past = forecast(y[:-k], k, grain=grain, backtest=False)["forecast"]
            actual = y[-k:]
            nz = actual != 0
            if nz.any():
                res["backtest_mape"] = float(np.mean(np.abs((actual[nz] - np.asarray(past)[nz]) / actual[nz])))
                res["backtest_points"] = int(nz.sum())
        except ValueError:
            pass
    return res


def next_periods(last: dt.date, grain: str, n: int) -> list[dt.date]:
    out, d = [], last
    for _ in range(n):
        if grain == "day":
            d = d + dt.timedelta(days=1)
        elif grain == "week":
            d = d + dt.timedelta(days=7)
        else:
            months = {"month": 1, "quarter": 3, "year": 12}[grain]
            y, mo = divmod(d.month - 1 + months, 12)
            d = dt.date(d.year + y, mo + 1, 1)
        out.append(d)
    return out


def anomalies(values, *, threshold: float = 3.5, min_points: int = 14) -> list[dict]:
    """Points far from the typical level: robust z-scores (median and MAD) against a rolling baseline.
    Returns one dict per point: ``{"z", "expected", "anomaly"}``."""
    y = np.asarray([float(v) if v is not None else np.nan for v in values], dtype=float)
    n = len(y)
    out = []
    if n < min_points:
        return [{"z": 0.0, "expected": None, "anomaly": False} for _ in y]
    win = min(28, max(7, n // 6))
    for i in range(n):
        lo, hi = max(0, i - win), min(n, i + win + 1)
        ref = np.delete(y[lo:hi], i - lo)
        ref = ref[~np.isnan(ref)]
        med = float(np.median(ref)) if len(ref) else float("nan")
        mad = float(np.median(np.abs(ref - med))) * 1.4826 if len(ref) else float("nan")
        if not np.isfinite(y[i]) or not np.isfinite(med):
            out.append({"z": 0.0, "expected": None, "anomaly": False})
            continue
        scale = mad if mad > 0 else (abs(med) * 0.05 or 1.0)
        z = (y[i] - med) / scale
        out.append({"z": round(float(z), 2), "expected": med, "anomaly": abs(z) >= threshold})
    return out
