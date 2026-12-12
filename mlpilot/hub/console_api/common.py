"""Helpers shared by the console endpoints: time windows, bucketed series, deltas, people."""

from __future__ import annotations

import datetime as dt
from collections import defaultdict
from typing import overload

from sqlalchemy import select

from ..db import MetricPoint, User, utcnow


@overload
def aware(t: dt.datetime) -> dt.datetime: ...
@overload
def aware(t: None) -> None: ...
def aware(t):
    """SQLite hands datetimes back without a zone; every timestamp the Hub stores is UTC."""
    if t is None:
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def iso(t: dt.datetime | None) -> str | None:
    t = aware(t)
    return t.isoformat() if t else None


def window(days: int) -> tuple[dt.datetime, dt.datetime, dt.datetime]:
    """(now, start of this period, start of the previous period of the same length)."""
    now = utcnow()
    start = now - dt.timedelta(days=days)
    return now, start, start - dt.timedelta(days=days)


def day_keys(days: int, now: dt.datetime | None = None) -> list[str]:
    now = now or utcnow()
    return [(now - dt.timedelta(days=days - 1 - i)).strftime("%Y-%m-%d") for i in range(days)]


def hour_keys(hours: int, now: dt.datetime | None = None) -> list[str]:
    now = (now or utcnow()).replace(minute=0, second=0, microsecond=0)
    return [(now - dt.timedelta(hours=hours - 1 - i)).strftime("%Y-%m-%dT%H") for i in range(hours)]


def day_key(t: dt.datetime) -> str:
    return aware(t).strftime("%Y-%m-%d")  # type: ignore[union-attr]


def hour_key(t: dt.datetime) -> str:
    return aware(t).strftime("%Y-%m-%dT%H")  # type: ignore[union-attr]


def change_pct(cur: float | None, prev: float | None) -> float | None:
    """Relative change in percent (None when there is nothing to compare with)."""
    if cur is None or prev in (None, 0):
        return None
    return round((cur - prev) / abs(prev) * 100, 1)  # type: ignore[operator]


def points(session, workspace_id: str, entity: str | tuple | list, names, since: dt.datetime,
           until: dt.datetime | None = None) -> list[MetricPoint]:
    """Metric points for one entity (or entities starting with a prefix when ``entity`` ends in ``*``)."""
    q = select(MetricPoint).where(MetricPoint.workspace_id == workspace_id, MetricPoint.ts >= since)
    if until is not None:
        q = q.where(MetricPoint.ts < until)
    if isinstance(names, str):
        names = [names]
    q = q.where(MetricPoint.name.in_(list(names)))
    ents = [entity] if isinstance(entity, str) else list(entity)
    exact = [e for e in ents if not e.endswith("*")]
    prefixes = [e[:-1] for e in ents if e.endswith("*")]
    from sqlalchemy import or_
    conds: list = []
    if exact:
        conds.append(MetricPoint.entity.in_(exact))
    conds += [MetricPoint.entity.startswith(p) for p in prefixes]
    q = q.where(or_(*conds))
    return list(session.scalars(q.order_by(MetricPoint.ts)))


def bucket(rows, keys: list[str], *, by: str = "day", agg: str = "avg", name: str | None = None) -> list:
    """Aggregate metric points into the given day / hour keys (missing buckets are None)."""
    acc: dict = defaultdict(list)
    keyf = day_key if by == "day" else hour_key
    for r in rows:
        if name is None or r.name == name:
            acc[keyf(r.ts)].append(r.value)
    out: list = []
    for k in keys:
        v = acc.get(k)
        if not v:
            out.append(None)
        elif agg == "sum":
            out.append(round(sum(v), 4))
        elif agg == "max":
            out.append(round(max(v), 4))
        elif agg == "last":
            out.append(round(v[-1], 4))
        else:
            out.append(round(sum(v) / len(v), 4))
    return out


def latest(rows, name: str):
    vals = [r for r in rows if r.name == name]
    return vals[-1].value if vals else None


def mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def person(session, user_id: str | None) -> dict | None:
    if not user_id:
        return None
    u = session.get(User, user_id)
    if u is None:
        return None
    name = u.name or (u.email or u.subject).split("@")[0].replace("local:", "")
    parts = [p for p in name.replace(".", " ").replace("_", " ").split() if p]
    initials = "".join(p[0] for p in parts[:2]).upper() or name[:2].upper()
    return {"id": u.id, "name": name, "email": u.email, "initials": initials}


def duration_s(start: dt.datetime | None, end: dt.datetime | None = None) -> float | None:
    if start is None:
        return None
    return round(((aware(end) or utcnow()) - aware(start)).total_seconds(), 1)  # type: ignore[operator]


def psi_level(psi: float | None) -> str:
    if psi is None:
        return "none"
    if psi >= 0.25:
        return "high"
    if psi >= 0.1:
        return "moderate"
    return "low" if psi >= 0.05 else "none"


def next_run(schedule: str | None) -> str | None:
    """The next fire time of a cron schedule (``@daily``, ``*/15`` ... or full cron with croniter)."""
    if not schedule:
        return None
    try:
        from ...bigdata.workflow import Workflow
        return iso(Workflow("x").next_runs(schedule, n=1)[0])
    except Exception:  # noqa: BLE001 - an expression we can't evaluate without croniter
        return None


_METRIC_ALIASES = {
    "auc": ("auc", "roc_auc", "test_roc_auc", "holdout_roc_auc", "cv_roc_auc", "val_auc"),
    "accuracy": ("accuracy", "test_accuracy", "holdout_accuracy", "cv_accuracy", "val_accuracy"),
    "precision": ("precision", "test_precision", "holdout_precision", "precision_macro"),
    "recall": ("recall", "test_recall", "holdout_recall", "recall_macro"),
    "f1": ("f1", "test_f1", "holdout_f1", "f1_macro", "macro_f1", "test_f1_macro"),
    "rmse": ("rmse", "test_rmse", "holdout_rmse"),
    "mae": ("mae", "test_mae", "holdout_mae"),
    "r2": ("r2", "test_r2", "holdout_r2"),
    "map": ("map", "mAP", "map50", "test_map"),
}


def norm_metrics(m: dict | None) -> dict:
    """Registry metrics under one naming scheme (``auc``, ``accuracy``, ``precision``, ``recall``, ``f1`` ...)."""
    m = m or {}
    out = {}
    for k, names in _METRIC_ALIASES.items():
        v = next((m[n] for n in names if isinstance(m.get(n), (int, float))), None)
        if v is not None:
            out[k] = round(float(v), 4)
    return out


# Price list for cost estimates (USD per hour); override with AC_HUB_PRICE_VCPU / _GB / _GPU.
def hourly_price(cpu: float, memory_gb: float, gpu: int = 0) -> float:
    import os
    return (cpu * float(os.environ.get("AC_HUB_PRICE_VCPU", "0.0425")) + memory_gb * float(os.environ.get("AC_HUB_PRICE_GB", "0.0047"))
            + gpu * float(os.environ.get("AC_HUB_PRICE_GPU", "0.526")))
