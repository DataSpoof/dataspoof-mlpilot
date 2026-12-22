"""Safe analytical queries: a small JSON spec, validated against the semantic model, run with Polars.

Nothing here executes text written by a person or by an AI. A question becomes a :class:`dict` spec
(measures, dimensions, filters, a time range, a sort, a limit); :func:`validate` checks every column,
aggregation and operator against allow-lists and the semantic model, caps the row count and adds the
model's mandatory row filters; :func:`run` compiles it to a Polars lazy query. The equivalent SQL is
rendered for people to read (``QueryResult.sql``); it is never executed.

Spec::

    {"measures":   [{"column": "revenue", "agg": "sum"}, {"kpi": "aov"}],
     "dimensions": [{"column": "order_date", "grain": "month"}, {"column": "region"}],
     "filters":    [{"column": "region", "op": "in", "value": ["North", "South"]}],
     "time_range": {"last": 6, "unit": "month"},          # or {"period": "90d"} / {"start": ..., "end": ...}
     "sort": {"by": "Revenue", "desc": true}, "limit": 10, "others": false,
     "derive": ["share" | "growth" | "cumulative"]}

Relative time ranges are anchored to the latest date in the data, so a static extract still shows its
own "last 30 days".
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import polars as pl

from .semantic import SemanticModel

AGGS = ("sum", "mean", "median", "min", "max", "count", "count_distinct")
OPS = ("eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "between", "contains", "is_null", "not_null")
GRAINS = {"day": "1d", "week": "1w", "month": "1mo", "quarter": "1q", "year": "1y"}
UNITS = ("day", "week", "month", "quarter", "year")
PERIODS = ("all", "7d", "30d", "90d", "6m", "12m", "ytd", "qtd", "mtd")
DERIVE = ("share", "growth", "cumulative")
MAX_ROWS = 5000
MAX_DIMENSIONS = 3
MAX_MEASURES = 8
MAX_FILTERS = 20
_NUMERIC_AGGS = {"sum", "mean", "median"}
_SQL_AGG = {"sum": "SUM", "mean": "AVG", "median": "MEDIAN", "min": "MIN", "max": "MAX", "count": "COUNT"}


class QueryError(ValueError):
    """The spec asks for something the semantic model doesn't allow (unknown column, bad aggregation ...)."""


@dataclass
class QueryResult:
    frame: pl.DataFrame
    spec: dict                                   # the validated spec that ran
    columns: list = field(default_factory=list)  # [{name, role: dimension|measure, format, source}]
    sql: str = ""
    rows_scanned: int = 0
    truncated: bool = False
    partial: list = field(default_factory=list)  # period starts (ISO) the data covers only in part

    def records(self) -> list[dict]:
        return [{k: _jsonable(v) for k, v in r.items()} for r in self.frame.to_dicts()]

    def to_dict(self) -> dict:
        return {"rows": self.records(), "columns": self.columns, "sql": self.sql, "spec": self.spec,
                "rows_scanned": self.rows_scanned, "truncated": self.truncated, "partial": self.partial,
                "grain": next((d["grain"] for d in self.spec.get("dimensions", []) if d.get("grain")), None)}


def _jsonable(v):
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
        return None
    return v


def plain(obj):
    """``obj`` with numpy scalars/arrays, dates, tuples and NaN made JSON-safe (for APIs and stored specs)."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, (str, int, type(None))) and not isinstance(obj, bool):
        return obj
    if isinstance(obj, bool):
        return obj
    item = getattr(obj, "item", None)            # numpy / polars scalars
    if callable(item) and getattr(obj, "ndim", 0) == 0:
        obj = item()
    elif hasattr(obj, "tolist"):
        return plain(obj.tolist())
    return _jsonable(obj)


# ---------------------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------------------

def _measure_name(m: dict, model: SemanticModel) -> str:
    if m.get("as"):
        return str(m["as"])[:80]
    if m.get("kpi"):
        return model.kpi(m["kpi"]).label
    if m["column"] == "*":
        return "Records"
    c = model.column(m["column"])
    if m["agg"] == "count_distinct":
        return {"order_id": "Orders", "customer_id": "Customers"}.get(c.business or "", f"Distinct {c.label}")
    if m["agg"] == "count":
        return f"{c.label} count"
    if m["agg"] == "sum":
        return c.label
    return f"{ {'mean': 'Avg', 'median': 'Median', 'min': 'Min', 'max': 'Max'}[m['agg']]} {c.label}"


def _dimension_name(d: dict, model: SemanticModel) -> str:
    c = model.column(d["column"])
    if d.get("bins"):
        return f"{c.label} group"
    return c.label if not d.get("grain") else f"{c.label} ({d['grain']})"


def nice_bins(lo: float, hi: float, bins: int, integer: bool) -> tuple[float, float]:
    """``(start, step)`` for about ``bins`` equal ranges covering ``lo``–``hi`` on round numbers (10, 20, 25, 50 …)."""
    import math
    span = max(hi - lo, 1e-9)
    raw = span / max(bins, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    if integer:
        step = max(1.0, round(step))
    return math.floor(lo / step) * step, step


def bin_label(start: float, step: float, integer: bool) -> str:
    """"25–34" for whole numbers, "2.5–5" otherwise."""
    def f(v):
        return f"{int(round(v)):,}" if float(v).is_integer() else f"{v:,.2f}".rstrip("0").rstrip(".")
    end = start + step - 1 if integer and step >= 2 else start + step
    return f(start) if integer and step == 1 else f"{f(start)}–{f(end)}"


def validate(spec: dict, model: SemanticModel) -> dict:
    """Return a normalised copy of ``spec`` or raise :class:`QueryError`. Mandatory row filters are added."""
    if not isinstance(spec, dict):
        raise QueryError("A query spec must be an object")
    unknown = set(spec) - {"measures", "dimensions", "filters", "time_range", "sort", "limit", "others", "derive", "title"}
    if unknown:
        raise QueryError(f"Unknown query fields: {sorted(unknown)}")
    measures = list(spec.get("measures") or [])
    dims = list(spec.get("dimensions") or [])
    filters = list(spec.get("filters") or [])
    if not measures and not dims:
        raise QueryError("Ask for at least one measure or dimension")
    if len(measures) > MAX_MEASURES or len(dims) > MAX_DIMENSIONS or len(filters) > MAX_FILTERS:
        raise QueryError(f"At most {MAX_MEASURES} measures, {MAX_DIMENSIONS} dimensions and {MAX_FILTERS} filters")
    out_m = []
    for m in measures:
        if not isinstance(m, dict):
            raise QueryError("Each measure must be an object")
        if m.get("kpi"):
            try:
                k = model.kpi(str(m["kpi"]))
            except KeyError as e:
                raise QueryError(str(e.args[0])) from None
            out_m.append({"kpi": k.id, **({"as": str(m["as"])[:80]} if m.get("as") else {})})
            continue
        col, agg = m.get("column"), m.get("agg")
        if col is None:
            raise QueryError("A measure needs a column (or a kpi)")
        if col != "*" and col not in model:
            raise QueryError(f"Unknown column {col!r}")
        c = model.column(col) if col != "*" else None
        agg = agg or (c.agg if c else "count")
        if agg not in AGGS:
            raise QueryError(f"Aggregation {agg!r} is not allowed; use one of {AGGS}")
        if col == "*" and agg != "count":
            raise QueryError("'*' can only be counted")
        if c is not None:
            numeric = c.role == "measure" or (c.dtype and any(t in c.dtype for t in ("Int", "Float", "Decimal", "UInt")))
            if agg in _NUMERIC_AGGS and not numeric:
                raise QueryError(f"Can't {agg} {col!r}: it isn't numeric")
            if agg in ("min", "max") and not (numeric or c.role == "time"):
                raise QueryError(f"Can't take the {agg} of {col!r}")
            if c.role == "text" and agg != "count":
                raise QueryError(f"{col!r} is free text: it can only be counted")
            if c.role == "identifier" and agg in _NUMERIC_AGGS:
                raise QueryError(f"{col!r} is an identifier: count it (count_distinct) instead of {agg}")
        out_m.append({"column": col, "agg": agg, **({"as": str(m["as"])[:80]} if m.get("as") else {})})
    out_d = []
    for d in dims:
        if isinstance(d, str):
            d = {"column": d}
        col = d.get("column")
        if col not in model:
            raise QueryError(f"Unknown column {col!r}")
        c = model.column(col)
        if c.role == "text":
            raise QueryError(f"{col!r} is free text and can't be grouped by")
        grain = d.get("grain")
        if d.get("bins") is not None:
            bins = d["bins"]
            if isinstance(bins, bool) or not isinstance(bins, int) or not 2 <= bins <= 20:
                raise QueryError("bins must be a whole number from 2 to 20")
            numeric = c.dtype and any(t in c.dtype for t in ("Int", "Float", "Decimal", "UInt"))
            if not numeric or c.role in ("identifier", "time"):
                raise QueryError(f"{col!r} isn't a number: it can't be split into ranges")
            out_d.append({"column": col, "bins": bins})
            continue
        if grain is not None:
            if grain not in GRAINS and grain != "auto":
                raise QueryError(f"Time grain {grain!r} is not allowed; use one of {tuple(GRAINS) + ('auto',)}")
            if c.role != "time":
                raise QueryError(f"{col!r} isn't a date: it can't have a time grain")
        elif c.role == "time":
            grain = "month"
        out_d.append({"column": col, **({"grain": grain} if grain else {})})
    out_f = [_validate_filter(f, model) for f in filters]
    out_f += [_validate_filter({**f, "mandatory": True}, model) for f in model.row_filters]
    tr = spec.get("time_range")
    if tr is not None:
        tr = _validate_time_range(tr, model)
    limit = spec.get("limit")
    if limit is None:
        limit = 1000 if out_d else 1
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        raise QueryError("limit must be a whole number") from None
    if not 1 <= limit <= MAX_ROWS:
        raise QueryError(f"limit must be between 1 and {MAX_ROWS}")
    names = [_measure_name(m, model) for m in out_m] + [_dimension_name(d, model) for d in out_d]
    if len(set(names)) != len(names):
        raise QueryError("Two outputs have the same name: give one of them an 'as'")
    sort = spec.get("sort")
    if sort is not None:
        if not isinstance(sort, dict) or sort.get("by") not in names:
            raise QueryError(f"sort.by must be one of the outputs: {names}")
        sort = {"by": sort["by"], "desc": bool(sort.get("desc", True))}
    derive = [x for x in (spec.get("derive") or [])]
    bad = [x for x in derive if x not in DERIVE]
    if bad:
        raise QueryError(f"Unknown derivations {bad}; use {DERIVE}")
    if "growth" in derive and not (out_d and model.column(out_d[0]["column"]).role == "time"):
        raise QueryError("growth needs a date as the first dimension")
    return {"measures": out_m, "dimensions": out_d, "filters": out_f, "time_range": tr, "sort": sort,
            "limit": limit, "others": bool(spec.get("others", False)), "derive": derive,
            **({"title": str(spec["title"])[:120]} if spec.get("title") else {})}


def _validate_filter(f: dict, model: SemanticModel) -> dict:
    if not isinstance(f, dict):
        raise QueryError("Each filter must be an object")
    col, op = f.get("column"), f.get("op", "eq")
    if col not in model:
        raise QueryError(f"Unknown filter column {col!r}")
    if op not in OPS:
        raise QueryError(f"Filter operator {op!r} is not allowed; use one of {OPS}")
    c = model.column(col)
    v = f.get("value")
    numeric = any(t in c.dtype for t in ("Int", "Float", "Decimal", "UInt"))

    def conv(x):
        if x is None:
            raise QueryError(f"Filter on {col!r} needs a value")
        if c.role == "time":
            try:
                return dt.date.fromisoformat(str(x)[:10])
            except ValueError:
                raise QueryError(f"{x!r} isn't a date (use YYYY-MM-DD)") from None
        if numeric:
            try:
                return float(x)
            except (TypeError, ValueError):
                raise QueryError(f"{x!r} isn't a number") from None
        if "Boolean" in c.dtype:
            return str(x).lower() in ("true", "1", "yes")
        return str(x)[:500]
    if op in ("is_null", "not_null"):
        val = None
    elif op in ("in", "not_in"):
        if not isinstance(v, (list, tuple)) or not v or len(v) > 500:
            raise QueryError(f"'{op}' needs a list of 1 to 500 values")
        val = [conv(x) for x in v]
    elif op == "between":
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise QueryError("'between' needs [low, high]")
        val = [conv(v[0]), conv(v[1])]
    elif op == "contains":
        if c.role == "time" or numeric:
            raise QueryError("'contains' only works on text")
        val = str(v)[:200]
    else:
        val = conv(v)
    out = {"column": col, "op": op, "value": val}
    if f.get("mandatory"):
        out["mandatory"] = True
    return out


def _validate_time_range(tr, model: SemanticModel) -> dict:
    if model.time is None:
        raise QueryError("The data has no date column, so it can't be filtered by time")
    if isinstance(tr, str):
        tr = {"period": tr}
    if not isinstance(tr, dict):
        raise QueryError("time_range must be an object")
    col = tr.get("column") or model.time.name
    if col not in model or model.column(col).role != "time":
        raise QueryError(f"{col!r} isn't a date column")
    if "period" in tr:
        if tr["period"] not in PERIODS:
            raise QueryError(f"Unknown period {tr['period']!r}; use one of {PERIODS}")
        return {"column": col, "period": tr["period"]}
    if "last" in tr:
        unit = tr.get("unit", "day")
        if unit not in UNITS:
            raise QueryError(f"Unknown unit {unit!r}; use one of {UNITS}")
        n = int(tr["last"])
        if not 1 <= n <= 3650:
            raise QueryError("last must be between 1 and 3650")
        return {"column": col, "last": n, "unit": unit}
    out = {"column": col}
    for k in ("start", "end"):
        if tr.get(k):
            try:
                out[k] = dt.date.fromisoformat(str(tr[k])[:10]).isoformat()
            except ValueError:
                raise QueryError(f"time_range.{k} isn't a date (YYYY-MM-DD)") from None
    if len(out) == 1:
        raise QueryError("time_range needs a period, last/unit, or start/end")
    return out


# ---------------------------------------------------------------------------------------------------------
# time windows
# ---------------------------------------------------------------------------------------------------------

def _shift(d: dt.date, *, months: int = 0, days: int = 0) -> dt.date:
    if months:
        y, m = divmod(d.month - 1 + months, 12)
        year, month = d.year + y, m + 1
        import calendar
        d = dt.date(year, month, min(d.day, calendar.monthrange(year, month)[1]))
    return d + dt.timedelta(days=days)


def window(tr: dict | None, lo: dt.date | None, hi: dt.date | None) -> tuple:
    """``(start, end, prev_start, prev_end, label)`` for a validated time range; ``end`` is inclusive.
    ``prev_*`` is the window of the same length just before (``None`` when the data doesn't reach it)."""
    if tr is None or hi is None or tr.get("period") == "all":
        return lo, hi, None, None, "All time"
    if "start" in tr or "end" in tr:
        s = dt.date.fromisoformat(tr["start"]) if tr.get("start") else lo
        e = dt.date.fromisoformat(tr["end"]) if tr.get("end") else hi
        n = (e - s).days + 1
        ps, pe = s - dt.timedelta(days=n), s - dt.timedelta(days=1)
        return s, e, ps, pe, f"{s.isoformat()} to {e.isoformat()}"
    if "period" in tr:
        p = tr["period"]
        if p.endswith("d") and p[:-1].isdigit():
            n = int(p[:-1])
            s = hi - dt.timedelta(days=n - 1)
            return s, hi, s - dt.timedelta(days=n), s - dt.timedelta(days=1), f"Last {n} days"
        if p.endswith("m") and p[:-1].isdigit():
            n = int(p[:-1])
            s = _shift(hi + dt.timedelta(days=1), months=-n)
            return s, hi, _shift(s, months=-n), s - dt.timedelta(days=1), f"Last {n} months"
        if p == "ytd":
            s = dt.date(hi.year, 1, 1)
            return s, hi, dt.date(hi.year - 1, 1, 1), _shift(hi, months=-12), "Year to date"
        if p == "qtd":
            s = dt.date(hi.year, 3 * ((hi.month - 1) // 3) + 1, 1)
            return s, hi, _shift(s, months=-3), _shift(hi, months=-3), "Quarter to date"
        s = dt.date(hi.year, hi.month, 1)                                     # mtd
        return s, hi, _shift(s, months=-1), _shift(hi, months=-1), "Month to date"
    n, unit = tr["last"], tr["unit"]
    if unit in ("day", "week"):
        days = n * (7 if unit == "week" else 1)
        s = hi - dt.timedelta(days=days - 1)
        return s, hi, s - dt.timedelta(days=days), s - dt.timedelta(days=1), f"Last {n} {unit}s"
    months = n * {"month": 1, "quarter": 3, "year": 12}[unit]
    s = _shift(hi + dt.timedelta(days=1), months=-months)
    return s, hi, _shift(s, months=-months), s - dt.timedelta(days=1), f"Last {n} {unit}s"


def last_full_month(hi):
    """The latest calendar month the data covers completely."""
    import calendar
    if hi.day == calendar.monthrange(hi.year, hi.month)[1]:
        return dt.date(hi.year, hi.month, 1), hi
    e = dt.date(hi.year, hi.month, 1) - dt.timedelta(days=1)
    return dt.date(e.year, e.month, 1), e


def date_bounds(lf: pl.LazyFrame, col: str) -> tuple:
    b = lf.select(pl.col(col).min().alias("lo"), pl.col(col).max().alias("hi")).collect()
    lo, hi = b["lo"][0], b["hi"][0]
    if isinstance(lo, dt.datetime):
        lo, hi = lo.date(), hi.date()
    return lo, hi


# ---------------------------------------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------------------------------------

def period_start(d: dt.date, grain: str) -> dt.date:
    if grain == "week":
        return d - dt.timedelta(days=d.weekday())
    if grain == "month":
        return d.replace(day=1)
    if grain == "quarter":
        return dt.date(d.year, (d.month - 1) // 3 * 3 + 1, 1)
    if grain == "year":
        return dt.date(d.year, 1, 1)
    return d


def period_end(d: dt.date, grain: str) -> dt.date:
    """The last day of the period that starts at (or contains) ``d``."""
    s = period_start(d, grain)
    nxt = {"week": lambda: s + dt.timedelta(days=7), "month": lambda: _shift(s, months=1),
           "quarter": lambda: _shift(s, months=3), "year": lambda: _shift(s, months=12)}.get(grain, lambda: s + dt.timedelta(days=1))()
    return nxt - dt.timedelta(days=1)


def partial_periods(lo, hi, grain: str | None) -> list[str]:
    """Start dates (ISO) of the first/last periods that ``lo``..``hi`` covers only in part."""
    if lo is None or hi is None or grain in (None, "day", "hour"):
        return []
    out = []
    if period_start(lo, grain) < lo:
        out.append(period_start(lo, grain).isoformat())
    if period_end(hi, grain) > hi and period_start(hi, grain).isoformat() not in out:
        out.append(period_start(hi, grain).isoformat())
    return out


def _auto_grain(lo, hi) -> str:
    if lo is None or hi is None:
        return "month"
    span = (hi - lo).days
    return "month" if span > 120 else "week" if span > 21 else "day"


def _filter_expr(f: dict) -> pl.Expr:
    c = pl.col(f["column"])
    op, v = f["op"], f["value"]
    return {
        "eq": lambda: c == v, "ne": lambda: c != v, "gt": lambda: c > v, "gte": lambda: c >= v,
        "lt": lambda: c < v, "lte": lambda: c <= v,
        "in": lambda: c.is_in(v), "not_in": lambda: ~c.is_in(v),
        "between": lambda: c.is_between(v[0], v[1]),
        "contains": lambda: c.cast(pl.String).str.to_lowercase().str.contains(str(v).lower(), literal=True),
        "is_null": lambda: c.is_null(), "not_null": lambda: c.is_not_null(),
    }[op]()


def _date_col(lf: pl.LazyFrame, col: str) -> pl.Expr:
    schema = lf.collect_schema()
    return pl.col(col).cast(pl.Date) if schema[col] == pl.Datetime else pl.col(col)


def apply_filters(lf: pl.LazyFrame, spec: dict, model: SemanticModel, *, window_override: tuple | None = None):
    """The filtered frame and the time window used (``(start, end)`` or ``None``)."""
    for f in spec.get("filters", []):
        if model.column(f["column"]).role == "time" and f["op"] not in ("is_null", "not_null"):
            lf = lf.filter(_time_filter(lf, f))
        else:
            lf = lf.filter(_filter_expr(f))
    tr = spec.get("time_range")
    span = None
    if window_override is not None:
        s, e = window_override
        col = (tr or {}).get("column") or model.time.name
        lf = lf.filter(_date_col(lf, col).is_between(s, e))
        span = (s, e)
    elif tr is not None:
        lo, hi = date_bounds(lf, tr["column"])
        s, e, *_ = window(tr, lo, hi)
        if s is not None:
            lf = lf.filter(_date_col(lf, tr["column"]).is_between(s, e))
            span = (s, e)
    return lf, span


def _time_filter(lf: pl.LazyFrame, f: dict) -> pl.Expr:
    c = _date_col(lf, f["column"])
    op, v = f["op"], f["value"]
    return {"eq": lambda: c == v, "ne": lambda: c != v, "gt": lambda: c > v, "gte": lambda: c >= v,
            "lt": lambda: c < v, "lte": lambda: c <= v, "in": lambda: c.is_in(v), "not_in": lambda: ~c.is_in(v),
            "between": lambda: c.is_between(v[0], v[1])}[op]()


def _agg_expr(col: str, agg: str) -> pl.Expr:
    if col == "*":
        return pl.len()
    c = pl.col(col)
    return {"sum": c.sum(), "mean": c.mean(), "median": c.median(), "min": c.min(), "max": c.max(),
            "count": c.count(), "count_distinct": c.drop_nulls().n_unique()}[agg]


def run(df, model: SemanticModel, spec: dict, *, prepared: bool = False, validated: bool = False,
        window_override: tuple | None = None) -> QueryResult:
    """Validate (unless ``validated``) and run ``spec`` on ``df`` (a DataFrame or LazyFrame)."""
    spec = spec if validated else validate(spec, model)
    lf = df.lazy() if prepared else model.prepare(df)
    rows_scanned = model.rows
    lf, _span = apply_filters(lf, spec, model, window_override=window_override)
    # the aggregations: plain measures, and the parts of ratio KPIs
    parts: dict[str, pl.Expr] = {}
    outputs: list[tuple[str, dict]] = []
    for m in spec["measures"]:
        name = _measure_name(m, model)
        if "kpi" in m:
            k = model.kpi(m["kpi"])
            for kk in ([model.kpi(k.numerator), model.kpi(k.denominator)] if k.agg == "ratio" else [k]):
                parts[f"__{kk.id}"] = _agg_expr(kk.column, kk.agg).alias(f"__{kk.id}")
        else:
            parts[name] = _agg_expr(m["column"], m["agg"]).alias(name)
        outputs.append((name, m))
    if any(d.get("grain") == "auto" for d in spec["dimensions"]):        # day / week / month from the window
        spec = {**spec, "dimensions": [dict(d) for d in spec["dimensions"]]}
        for d in spec["dimensions"]:
            if d.get("grain") == "auto":
                lo, hi = _span if _span else date_bounds(lf, d["column"])
                d["grain"] = _auto_grain(lo, hi)
    partial: list[str] = []
    tdim = next((d for d in spec["dimensions"] if d.get("grain") in ("week", "month", "quarter", "year")), None)
    if tdim is not None:
        lo, hi = date_bounds(lf, tdim["column"])
        if _span and lo is not None:              # the window's edges count even where a day has no rows
            lo, hi = max(lo, _span[0]), min(hi, _span[1])
        partial = partial_periods(lo, hi, tdim["grain"])
    keys, binned = [], {}
    for d in spec["dimensions"]:
        name = _dimension_name(d, model)
        if d.get("grain"):
            keys.append(_date_col(lf, d["column"]).dt.truncate(GRAINS[d["grain"]]).alias(name))
        elif d.get("bins"):
            col = pl.col(d["column"]).cast(pl.Float64)
            lohi = lf.select(col.min().alias("lo"), col.max().alias("hi")).collect()
            lo, hi = lohi["lo"][0], lohi["hi"][0]
            integer = "Int" in (model.column(d["column"]).dtype or "")
            start, step = nice_bins(lo if lo is not None else 0.0, hi if hi is not None else 1.0, d["bins"], integer)
            binned[name] = (step, integer)
            keys.append(((col - start) / step).floor().mul(step).add(start).alias(name))
        else:
            keys.append(pl.col(d["column"]).alias(name))
    aggs = list(parts.values())
    if keys:
        q = lf.group_by(keys).agg(aggs) if aggs else lf.select(keys).unique()
    else:
        q = lf.select(aggs)
    out = q.collect()
    # ratio KPIs and KPI renames
    exprs = []
    for name, m in outputs:
        if "kpi" in m:
            k = model.kpi(m["kpi"])
            if k.agg == "ratio":
                num, den = pl.col(f"__{k.numerator}"), pl.col(f"__{k.denominator}")
                exprs.append(pl.when(den != 0).then(num / den).otherwise(None).alias(name))
            else:
                exprs.append(pl.col(f"__{k.id}").alias(name))
    if exprs:
        out = out.with_columns(exprs)
    dim_names = [_dimension_name(d, model) for d in spec["dimensions"]]
    meas_names = [n for n, _ in outputs]
    # a missing category is a value people should see, not a blank bar
    out = out.with_columns([pl.col(n).fill_null("(missing)") for n in dim_names if out.schema[n] == pl.String])
    out = out.select(dim_names + meas_names)
    # sort: dates ascending; otherwise the first measure, largest first
    time_first = bool(spec["dimensions"]) and (model.column(spec["dimensions"][0]["column"]).role == "time"
                                               or bool(spec["dimensions"][0].get("bins")))
    if spec.get("sort"):
        out = out.sort(spec["sort"]["by"], descending=spec["sort"]["desc"], nulls_last=True)
    elif time_first:
        out = out.sort(dim_names[0])
    elif meas_names and dim_names:
        out = out.sort(meas_names[0], descending=True, nulls_last=True)
    truncated = out.height > spec["limit"]
    if truncated and spec.get("others") and len(dim_names) == 1 and meas_names:
        additive = all(m.get("agg") in ("sum", "count") for _, m in outputs)
        head, rest = out.head(spec["limit"]), out.slice(spec["limit"])
        if additive:
            other = {dim_names[0]: "Other", **{n: rest[n].sum() for n in meas_names}}
            out = pl.concat([head.with_columns(pl.col(dim_names[0]).cast(pl.String)),
                             pl.DataFrame([other], schema={dim_names[0]: pl.String, **{n: head.schema[n] for n in meas_names}})],
                            how="vertical_relaxed")
        else:
            out = head
    elif truncated:
        out = out.head(spec["limit"])
    for name, (step, integer) in binned.items():        # range starts -> "25–34", kept in range order
        out = out.with_columns(pl.col(name).map_elements(lambda v, s=step, i=integer: "(missing)" if v is None else bin_label(v, s, i),
                                                         return_dtype=pl.String).fill_null("(missing)").alias(name))
    for x in spec.get("derive", []):
        for n in meas_names[:1] if x != "share" else meas_names:
            if x == "share":
                tot = out[n].sum()
                out = out.with_columns((pl.col(n) / tot if tot else pl.lit(None)).alias(f"{n} share"))
            elif x == "growth":
                out = out.with_columns((pl.col(n) / pl.col(n).shift(1) - 1).alias(f"{n} growth"))
            elif x == "cumulative":
                out = out.with_columns(pl.col(n).cum_sum().alias(f"{n} cumulative"))
    cols = [{"name": n, "role": "dimension", "format": "date" if spec["dimensions"][i].get("grain") else "text",
             "source": spec["dimensions"][i]["column"]} for i, n in enumerate(dim_names)]
    for n, m in outputs:
        if "kpi" in m:
            fmt = model.kpi(m["kpi"]).format
        elif m["column"] == "*" or m["agg"] in ("count", "count_distinct"):
            fmt = "integer"
        else:
            fmt = model.column(m["column"]).format
        cols.append({"name": n, "role": "measure", "format": fmt, "source": m.get("column") or m.get("kpi")})
    for c in out.columns[len(dim_names) + len(meas_names):]:
        cols.append({"name": c, "role": "measure", "format": "percent" if c.endswith((" share", " growth")) else
                     next(x["format"] for x in cols if x["name"] == c.rsplit(" ", 1)[0]), "derived": True})
    return QueryResult(out, spec, cols, to_sql(spec, model), rows_scanned, truncated, partial)


# ---------------------------------------------------------------------------------------------------------
# SQL for people to read
# ---------------------------------------------------------------------------------------------------------

def _q(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _lit(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, dt.date):
        return f"DATE '{v.isoformat()}'"
    return "'" + str(v).replace("'", "''") + "'"


def to_sql(spec: dict, model: SemanticModel, table: str = "data") -> str:
    """The SQL a person would write for ``spec`` (shown next to AI answers; never executed)."""
    sel, groups = [], []
    for i, d in enumerate(spec["dimensions"], 1):
        name = _dimension_name(d, model)
        expr = (f"DATE_TRUNC('{d['grain']}', {_q(d['column'])})" if d.get("grain") else
                f"WIDTH_BUCKET({_q(d['column'])}, MIN({_q(d['column'])}) OVER (), MAX({_q(d['column'])}) OVER (), {d['bins']})"
                if d.get("bins") else _q(d["column"]))
        sel.append(f"{expr} AS {_q(name)}")
        groups.append(str(i))
    for m in spec["measures"]:
        name = _measure_name(m, model)
        if "kpi" in m:
            k = model.kpi(m["kpi"])
            if k.agg == "ratio":
                a, b = model.kpi(k.numerator), model.kpi(k.denominator)
                sel.append(f"{_sql_agg(a.column, a.agg)} / NULLIF({_sql_agg(b.column, b.agg)}, 0) AS {_q(name)}")
            else:
                sel.append(f"{_sql_agg(k.column, k.agg)} AS {_q(name)}")
        else:
            sel.append(f"{_sql_agg(m['column'], m['agg'])} AS {_q(name)}")
    where = []
    for f in spec["filters"]:
        c, op, v = _q(f["column"]), f["op"], f["value"]
        where.append({"eq": f"{c} = {_lit(v)}", "ne": f"{c} <> {_lit(v)}", "gt": f"{c} > {_lit(v)}",
                      "gte": f"{c} >= {_lit(v)}", "lt": f"{c} < {_lit(v)}", "lte": f"{c} <= {_lit(v)}",
                      "in": f"{c} IN ({', '.join(map(_lit, v or []))})",
                      "not_in": f"{c} NOT IN ({', '.join(map(_lit, v or []))})",
                      "between": f"{c} BETWEEN {_lit(v[0]) if v else ''} AND {_lit(v[1]) if v else ''}",
                      "contains": f"LOWER({c}) LIKE {_lit('%' + str(v).lower() + '%')}",
                      "is_null": f"{c} IS NULL", "not_null": f"{c} IS NOT NULL"}[op])
    tr = spec.get("time_range")
    if tr:
        c = _q(tr["column"])
        if "period" in tr:
            if tr["period"] != "all":
                where.append(f"{c} >= <{tr['period']} before the latest date>")
        elif "last" in tr:
            where.append(f"{c} > MAX({c}) - INTERVAL '{tr['last']} {tr['unit']}'")
        else:
            if tr.get("start"):
                where.append(f"{c} >= DATE '{tr['start']}'")
            if tr.get("end"):
                where.append(f"{c} <= DATE '{tr['end']}'")
    sql = "SELECT " + ",\n       ".join(sel) + f"\nFROM {table}"
    if where:
        sql += "\nWHERE " + "\n  AND ".join(where)
    if groups:
        sql += "\nGROUP BY " + ", ".join(groups)
    if spec.get("sort"):
        sql += f"\nORDER BY {_q(spec['sort']['by'])} {'DESC' if spec['sort']['desc'] else 'ASC'}"
    elif spec["dimensions"] and spec["measures"]:
        first = spec["dimensions"][0]
        sql += ("\nORDER BY 1" if model.column(first["column"]).role == "time"
                else f"\nORDER BY {_q(_measure_name(spec['measures'][0], model))} DESC")
    if groups:
        sql += f"\nLIMIT {spec['limit']}"
    return sql


def _sql_agg(col: str, agg: str) -> str:
    if col == "*":
        return "COUNT(*)"
    if agg == "count_distinct":
        return f"COUNT(DISTINCT {_q(col)})"
    return f"{_SQL_AGG[agg]}({_q(col)})"
