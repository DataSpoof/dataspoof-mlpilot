"""Chart recommendation and rendering.

A chart is a plain dict: a type, a title and either a query spec (see :mod:`mlpilot.autobi.query`) or one
of the special kinds below. :func:`recommend` scores candidate charts from the semantic model (a date and
revenue make a trend line; a category and sales a bar or a share; a region a regional view; a product and
quantity a top-products list ...) and keeps the best ``k`` that don't repeat each other. :func:`materialize`
runs a chart against the data with the dashboard's filters and returns rows ready to plot.

Query chart types: ``kpi``, ``gauge`` (a number against a target), ``line``, ``area``, ``bar``, ``hbar``,
``stacked_bar``, ``grouped_bar``, ``combo`` (bars plus a line on a second axis), ``donut``, ``treemap``,
``funnel``, ``geo`` (ranked places), ``map`` (places on a map), ``heatmap`` and ``table``.

Special kinds: ``histogram`` (one numeric column), ``correlation`` (a heatmap of numeric columns),
``scatter`` (two numeric columns, sampled), ``forecast`` (a measure over time plus the next periods),
``anomalies`` (a measure per day with unusual days flagged), ``waterfall`` (what moved a measure between
two periods, by a dimension), ``box`` (the spread of single values per group) and ``bubble`` (each member
of a dimension placed by two measures and sized by a third).
"""

from __future__ import annotations

import copy
import datetime as dt

import numpy as np
import polars as pl

from . import analytics, geo
from .query import QueryError, date_bounds, last_full_month, run, validate, window
from .semantic import SemanticModel

TYPES = ("kpi", "gauge", "line", "area", "bar", "hbar", "stacked_bar", "grouped_bar", "combo", "donut", "treemap",
         "funnel", "table", "geo", "map", "heatmap", "histogram", "scatter", "forecast", "anomalies", "waterfall",
         "box", "bubble")
TYPE_NAMES = {"kpi": "number", "hbar": "horizontal bar", "stacked_bar": "stacked bar", "grouped_bar": "grouped bar",
              "combo": "combo chart", "box": "box plot", "bubble": "bubble chart", "geo": "region list", "map": "map",
              "funnel": "funnel", "treemap": "treemap", "waterfall": "waterfall", "gauge": "gauge"}
SPECIAL = ("histogram", "correlation", "scatter", "forecast", "anomalies", "waterfall", "box", "bubble")
_SPECIAL_TYPES = {"histogram": ["histogram", "table"], "correlation": ["heatmap", "table"], "scatter": ["scatter", "table"],
                  "forecast": ["forecast", "table"], "anomalies": ["anomalies", "table"], "waterfall": ["waterfall", "table"],
                  "box": ["box", "table"], "bubble": ["bubble", "table"]}


def auto_grain(lo: dt.date | None, hi: dt.date | None) -> str:
    if lo is None or hi is None:
        return "month"
    span = (hi - lo).days
    return "month" if span > 120 else "week" if span > 21 else "day"


def new_id(prefix: str = "t") -> str:
    import uuid
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def additive(measure: dict, model: SemanticModel) -> bool:
    """True when the measure's group values add up to its total (a sum or a count).

    Distinct counts, averages and ratios don't: a customer who buys in two segments is counted in
    both, so their shares of a whole (a donut) would be wrong.
    """
    if "kpi" in measure:
        k = model.kpi(measure["kpi"])
        return k.numerator is None and k.agg in ("sum", "count")
    col = measure.get("column")
    agg = measure.get("agg") or ("count" if col == "*" else model.column(col).agg)
    return agg in ("sum", "count")


def compatible_types(chart: dict, model: SemanticModel) -> list[str]:
    """The chart types this chart can switch to without changing its data."""
    kind = chart.get("kind", "query")
    if kind != "query":
        return list(_SPECIAL_TYPES[kind])
    q = chart.get("query", {})
    dims = q.get("dimensions", [])
    ms = q.get("measures", [])
    nm = len(ms)
    all_add = nm > 0 and all(additive(m, model) for m in ms)
    # a line on a second axis: a second measure, or a derived column (growth, share, running total)
    two_scales = nm == 2 or (nm == 1 and bool(q.get("derive")))
    if not dims:
        out = ["kpi"] + (["gauge"] if nm == 1 else []) + ["table"]
        # several counts (visits, carts, orders): the steps of a funnel
        if nm >= 2 and all(_agg_of(m, model) in ("sum", "count", "count_distinct") for m in ms):
            out.insert(1, "funnel")
        return out
    col = lambda d: model.column(d["column"] if isinstance(d, dict) else d)  # noqa: E731
    first = col(dims[0])
    if first.role == "time":
        out = ["line", "area", "bar", "table"]
        if len(dims) > 1:
            out += ["stacked_bar", "grouped_bar"]
        elif two_scales:
            out.append("combo")
        return out
    if len(dims) > 1:
        out = ["stacked_bar", "grouped_bar", "heatmap", "table"]
        if nm == 1 and all_add and col(dims[1]).role != "time":
            out.insert(2, "treemap")
        return out
    out = ["bar", "hbar", "table"]
    if nm == 1 and all_add:
        out += ["donut", "treemap"]
    # a funnel is offered for stage-like columns; asked for by name, any short list of steps will do
    if nm == 1 and (first.business == "stage" or (chart.get("type") == "funnel" and first.distinct <= 20)):
        out.append("funnel")
    if two_scales:
        out.append("combo")
    if first.role == "geo":
        out.append("geo")
        if geo.mappable(first):
            out.append("map")
    return out


def _agg_of(measure: dict, model: SemanticModel) -> str:
    if "kpi" in measure:
        return model.kpi(measure["kpi"]).agg
    col = measure.get("column")
    return measure.get("agg") or ("count" if col == "*" else model.column(col).agg)


def set_type(chart: dict, new_type: str, model: SemanticModel) -> dict:
    ok = compatible_types(chart, model)
    if new_type not in ok:
        raise ValueError(f"A {chart.get('type')} of this data can be shown as {ok}, not {new_type!r}")
    out = copy.deepcopy(chart)
    out["type"] = new_type
    return out


# ---------------------------------------------------------------------------------------------------------
# recommendation
# ---------------------------------------------------------------------------------------------------------

def _measure_ref(model: SemanticModel, col) -> dict:
    """A measure as a query item: the KPI when the column has one (so labels match the KPI cards)."""
    k = next((k for k in model.kpis if k.column == col.name and k.agg == col.agg), None)
    return {"kpi": k.id} if k else {"column": col.name, "agg": col.agg}


_RANGE_WORDS = ("age", "tenure", "experience", "income", "salary", "price", "score", "rating", "duration", "distance", "weight")


def ranked_measures(model: SemanticModel) -> list:
    """Measures people usually look at in ranges or as averages (age, income, price …) first."""
    def rank(c):
        n = c.name.lower()
        hit = next((i for i, w in enumerate(_RANGE_WORDS) if w in n), len(_RANGE_WORDS))
        return (hit, c.agg != "mean", "Int" not in (c.dtype or ""))
    return sorted(model.measures(), key=rank)


def recommend(model: SemanticModel, df: pl.DataFrame | None = None, *, k: int = 8) -> list[dict]:
    """The ``k`` most useful charts for this data, scored and de-duplicated, best first."""
    lf = model.prepare(df) if df is not None else None
    t, p = model.time, model.primary_measure
    grain = "month"
    periods = 0
    if t is not None and lf is not None:
        lo, hi = date_bounds(lf, t.name)
        grain = auto_grain(lo, hi)
        if lo and hi:
            periods = {"month": (hi.year - lo.year) * 12 + hi.month - lo.month + 1,
                       "week": (hi - lo).days // 7 + 1, "day": (hi - lo).days + 1}[grain]
    cands: list[dict] = []

    def add(score, ctype, title, reason, query=None, w=1, kind="query", **extra):
        cands.append({"id": new_id(), "type": ctype, "title": title, "reason": reason, "score": round(score, 3),
                      "w": w, "kind": kind, **({"query": query} if query is not None else {}), **extra})
    dims = sorted([c for c in model.dimensions() if c.role != "target" and 2 <= c.distinct],
                  key=lambda c: (c.distinct > 30, c.distinct))
    if p is not None:
        pm = _measure_ref(model, p)
        plabel = p.label if "kpi" not in pm else model.kpi(pm["kpi"]).label.replace("Total ", "")
        if t is not None:
            add(0.95, "line", f"{plabel} trend", f"{t.label} with {p.label}: a trend line shows the movement over time",
                {"measures": [pm], "dimensions": [{"column": t.name, "grain": "auto"}]}, w=2)
        cat = model.business("category")
        if cat is not None and cat.role == "dimension":
            add(0.88, "donut" if additive(pm, model) else "bar", f"{plabel} by {cat.label}", f"{cat.label} has {cat.distinct} values: a share of the total",
                {"measures": [pm], "dimensions": [{"column": cat.name}], "limit": 6, "others": True})
        geos = sorted(model.by_role("geo"), key=lambda c: (c.distinct > 12, c.distinct))
        if geos:
            g = geos[0]
            add(0.86, "geo", f"{g.label} performance", f"{g.label} is a place: compare {p.label} across it",
                {"measures": [pm], "dimensions": [{"column": g.name}], "limit": 12})
        mapped = next((g for g in geos if geo.mappable(g)), None)
        if mapped is not None:
            add(0.84 if mapped is geos[0] else 0.8, "map", f"{plabel} by {mapped.label.lower()}",
                f"{mapped.label} values are places: see where {p.label.lower()} comes from", w=2,
                query={"measures": [pm], "dimensions": [{"column": mapped.name}], "limit": 100})
        prod = model.business("product")
        if prod is not None and prod.role in ("dimension", "identifier"):
            add(0.85, "hbar", f"Top 5 {prod.label.lower()}s", f"{prod.label} with {p.label}: the leaders",
                {"measures": [pm], "dimensions": [{"column": prod.name}], "limit": 5})
        seg = model.business("segment")
        if seg is not None and seg.role == "dimension":
            cust = next((kk for kk in model.kpis if kk.id == "customers"), None)
            sm = {"kpi": "customers"} if cust else pm
            add(0.76, "donut" if additive(sm, model) else "bar", f"{'Customers' if cust else plabel} by {seg.label.lower()}",
                f"{seg.label}: how the base splits", {"measures": [sm], "dimensions": [{"column": seg.name}], "limit": 6,
                                                     "others": additive(sm, model)})
        chan = model.business("channel")
        if chan is not None and chan.role == "dimension":
            add(0.7, "bar", f"{plabel} by {chan.label.lower()}", f"{chan.label}: compare the routes to market",
                {"measures": [pm], "dimensions": [{"column": chan.name}], "limit": 10})
        stage = model.business("stage")
        if stage is not None and stage.role == "dimension" and stage.distinct <= 12:
            sm = next(({"kpi": kk.id} for kk in model.kpis if kk.id == "customers"), None) or {"column": "*", "agg": "count"}
            add(0.9, "funnel", f"{stage.label} funnel", f"{stage.label} looks like the steps of a process: how many reach each",
                {"measures": [sm], "dimensions": [{"column": stage.name}], "limit": 12})
        if cat is not None and prod is not None and cat.role == "dimension" and additive(pm, model):
            add(0.6, "treemap", f"{plabel} by {cat.label.lower()} and {prod.label.lower()}",
                f"{prod.label}s inside each {cat.label.lower()}, sized by {p.label.lower()}", w=2,
                query={"measures": [pm], "dimensions": [{"column": cat.name}, {"column": prod.name}], "limit": 80})
        if t is not None and cat is not None and cat.role == "dimension" and additive(pm, model):
            add(0.56, "waterfall", f"What moved {plabel.lower()}: by {cat.label.lower()}",
                f"The change against the previous period, split by {cat.label.lower()}", kind="waterfall", w=2,
                query={"measures": [pm], "dimensions": [{"column": cat.name}]}, limit=8)
        if t is not None and periods >= 3 and grain == "month":
            add(0.47, "combo", f"{plabel} and growth", f"Monthly {p.label.lower()} with the change from the month before",
                {"measures": [pm], "dimensions": [{"column": t.name, "grain": "month"}], "derive": ["growth"]}, w=2)
        if geos and chan is not None and chan.role == "dimension" and geos[0].distinct <= 8 and chan.distinct <= 5:
            add(0.4, "grouped_bar", f"{plabel} by {geos[0].label.lower()} and {chan.label.lower()}",
                f"{chan.label}s side by side in each {geos[0].label.lower()}",
                {"measures": [pm], "dimensions": [{"column": geos[0].name}, {"column": chan.name}]})
        kids = {kk.id for kk in model.kpis}
        if prod is not None and {"orders", "aov"} <= kids:
            add(0.44, "bubble", f"{prod.label}s: orders, order value and {plabel.lower()}",
                f"Each {prod.label.lower()} by orders and average order value, sized by {p.label.lower()}", kind="bubble",
                query={"measures": [{"kpi": "orders"}, {"kpi": "aov"}, pm], "dimensions": [{"column": prod.name}], "limit": 30})
        if cat is not None and cat.role == "dimension":
            add(0.42, "box", f"{p.label} spread by {cat.label.lower()}",
                f"Single {p.label.lower()} values in each {cat.label.lower()}: median, quartiles and outliers", kind="box",
                column=p.name, by=cat.name)
        for kk in model.kpis:
            if kk.target:
                add(0.83, "gauge", f"{kk.label} against target", f"{kk.label} has a target", {"measures": [{"kpi": kk.id}]})
        used = {c.name for c in (cat, prod, seg, chan) if c is not None} | {g.name for g in geos[:1]}
        share = additive(pm, model)
        for i, d in enumerate([d for d in dims if d.name not in used and d.role == "dimension" and d.distinct <= 30][:4]):
            if d.distinct <= 5 and share:           # a few values: a share of the whole reads best as a donut
                add(0.64 - 0.04 * i, "donut", f"{plabel} by {d.label.lower()}", f"{d.label} has {d.distinct} values: each one's share",
                    {"measures": [pm], "dimensions": [{"column": d.name}], "limit": 6, "others": True})
            else:                                   # more: a ranked list, largest first
                add(0.63 - 0.04 * i, "hbar", f"{plabel} by {d.label.lower()}", f"{d.label} has {d.distinct} values: ranked",
                    {"measures": [pm], "dimensions": [{"column": d.name}], "limit": 10, "others": share})
        # numbers people think of in ranges (age, price, income …): the measure across those ranges
        ranged = [c for c in ranked_measures(model) if c.name != p.name and c.distinct > 12
                  and any(x in (c.dtype or "") for x in ("Int", "Float", "UInt"))]
        for i, c in enumerate(ranged[:3]):
            add(0.6 - 0.03 * i, "bar", f"{plabel} by {c.label.lower()} group", f"{c.label} split into ranges",
                {"measures": [pm], "dimensions": [{"column": c.name, "bins": 8}]})
        # the average of another number in each group: "Average price by shelf location"
        small = [d for d in dims if d.role == "dimension" and d.distinct <= 12]
        if ranged and small:
            c, d = ranged[0], small[0]
            add(0.5, "bar", f"Average {c.label.lower()} by {d.label.lower()}", f"How {c.label.lower()} differs across {d.label.lower()}",
                {"measures": [{"column": c.name, "agg": "mean"}], "dimensions": [{"column": d.name}], "limit": 12})
        # the number that moves most with the main measure, point by point
        if lf is not None:
            others = [c for c in model.measures() if c.name != p.name and c.distinct > 12][:12]
            if others:
                try:
                    row = lf.select([pl.corr(pl.col(p.name).cast(pl.Float64), pl.col(c.name).cast(pl.Float64)).alias(c.name)
                                     for c in others]).collect().row(0, named=True)
                    best = max(((n, v) for n, v in row.items() if v is not None and v == v), key=lambda x: abs(x[1]), default=None)
                except Exception:                    # noqa: BLE001 - a nicety; never fail the dashboard over it
                    best = None
                if best and abs(best[1]) >= 0.2:
                    bc = model.column(best[0])
                    add(0.49, "scatter", f"{p.label} vs {bc.label.lower()}",
                        f"{bc.label} moves {'with' if best[1] > 0 else 'against'} {p.label.lower()} (correlation {best[1]:.2f})",
                        kind="scatter", x=bc.name, y=p.name)
        if t is not None and periods >= 6:
            add(0.52, "forecast", f"{plabel} forecast", f"{periods} {grain}s of history: project the next 3",
                kind="forecast", query={"measures": [pm], "dimensions": [{"column": t.name, "grain": grain}]}, horizon=3, w=2)
        if t is not None:
            add(0.5, "anomalies", f"Unusual days in {plabel.lower()}", "Days far from the typical level",
                kind="anomalies", query={"measures": [pm], "dimensions": [{"column": t.name, "grain": "day"}]}, w=2)
        add(0.48, "histogram", f"Distribution of {p.label.lower()}", f"How {p.label} values are spread",
            kind="histogram", column=p.name, bins=20)
    orders = next((kk for kk in model.kpis if kk.id == "orders"), None)
    if t is not None and orders is not None:
        add(0.55, "bar", "Orders over time", "Order count by period",
            {"measures": [{"kpi": "orders"}], "dimensions": [{"column": t.name, "grain": "auto"}]})
    nums = [c for c in model.measures()]
    if len(nums) >= 3:
        add(0.45, "heatmap", "Correlation between measures", f"{len(nums)} numeric columns: which move together",
            kind="correlation", columns=[c.name for c in nums[:10]], w=2 if len(nums) >= 5 else 1)
    elif len(nums) == 2:
        add(0.4, "scatter", f"{nums[0].label} vs {nums[1].label}", "Two numeric columns", kind="scatter",
            x=nums[0].name, y=nums[1].name)
    if model.target and model.target in model:
        tc = model.column(model.target)
        numeric = any(x in tc.dtype for x in ("Int", "Float", "UInt")) and tc.distinct > 12
        if numeric:
            add(0.9, "histogram", f"{tc.label} distribution", "The column the model predicts", kind="histogram",
                column=tc.name, bins=20)
        else:
            add(0.9, "donut" if tc.distinct <= 6 else "bar", f"{tc.label} distribution", "The column the model predicts",
                {"measures": [{"column": "*", "agg": "count"}], "dimensions": [{"column": tc.name}], "limit": 12})
    if not cands and dims:                                  # no measures at all: count rows by the best dimension
        d = dims[0]
        add(0.6, "bar", f"Records by {d.label.lower()}", "No numeric measures: counts per category",
            {"measures": [{"column": "*", "agg": "count"}], "dimensions": [{"column": d.name}], "limit": 12})
    # greedy pick with diversity: the same type or the same dimension again costs score
    picked: list[dict] = []
    pool = sorted(cands, key=lambda c: -c["score"])
    while pool and len(picked) < k:
        def adjusted(c):
            same_type = sum(1 for x in picked if x["type"] == c["type"])
            dcols = {d["column"] for d in c.get("query", {}).get("dimensions", [])}
            same_dim = sum(1 for x in picked if dcols & {d["column"] for d in x.get("query", {}).get("dimensions", [])}
                           and model.column(next(iter(dcols))).role != "time")
            return c["score"] - 0.12 * same_type - 0.3 * same_dim
        best = max(pool, key=adjusted)
        pool.remove(best)
        best["score"] = round(adjusted(best), 3)
        picked.append(best)
    return picked


# ---------------------------------------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------------------------------------

def merge_filters(query: dict, global_filters: dict | None, model: SemanticModel, *, pin_time: bool = False) -> dict:
    """The chart's query with the dashboard's filters: the dashboard's time range unless the chart pins its
    own, and the dashboard's filters added to the chart's (on columns the data has)."""
    q = copy.deepcopy(query)
    g = global_filters or {}
    if g.get("time_range") is not None and q.get("time_range") is None and model.time is not None and not pin_time:
        q["time_range"] = g["time_range"]
    extra = [f for f in g.get("filters") or [] if f.get("column") in model]
    if extra:
        q["filters"] = list(q.get("filters") or []) + extra
    return q


def materialize(chart: dict, df, model: SemanticModel, global_filters: dict | None = None, *,
                prepared: bool = False) -> dict:
    """Run one chart. Returns ``{"rows", "columns", "sql"?, "meta"?}``, or ``{"error"}`` for a bad chart
    (one broken tile never breaks a dashboard)."""
    lf = df.lazy() if prepared else model.prepare(df)
    kind = chart.get("kind", "query")
    try:
        if kind == "query":
            q = merge_filters(chart["query"], global_filters, model)
            res = run(lf, model, q, prepared=True)
            out = {"rows": res.records(), "columns": res.columns, "sql": res.sql, "truncated": res.truncated,
                   "grain": next((d["grain"] for d in res.spec["dimensions"] if d.get("grain")), None), "partial": res.partial}
            dims = res.spec["dimensions"]
            if dims and model.column(dims[0]["column"]).role == "geo":
                _attach_places(out, model.column(dims[0]["column"]), res)
            if not dims and len(res.spec["measures"]) == 1:
                out["meta"] = _gauge_meta(lf, model, chart, res)
            return out
        if kind == "histogram":
            return _histogram(lf, model, chart, global_filters)
        if kind == "correlation":
            return _correlation(lf, model, chart, global_filters)
        if kind == "scatter":
            return _scatter(lf, model, chart, global_filters)
        if kind == "forecast":
            return _forecast(lf, model, chart, global_filters)
        if kind == "anomalies":
            return _anomalies(lf, model, chart, global_filters)
        if kind == "waterfall":
            return _waterfall(lf, model, chart, global_filters)
        if kind == "box":
            return _box(lf, model, chart, global_filters)
        if kind == "bubble":
            return _bubble(lf, model, chart, global_filters)
        raise QueryError(f"Unknown chart kind {kind!r}")
    except (QueryError, KeyError, ValueError) as exc:
        return {"error": str(exc.args[0] if exc.args else exc), "rows": [], "columns": []}


def _filtered(lf, model, global_filters, chart):
    from .query import apply_filters
    spec = validate(merge_filters({"dimensions": [], "measures": [{"column": "*", "agg": "count"}],
                                   **({"filters": chart.get("filters")} if chart.get("filters") else {})},
                                  global_filters, model), model)
    out, _ = apply_filters(lf, spec, model)
    return out


def _numeric(model: SemanticModel, col: str):
    c = model.column(col)
    if not any(x in c.dtype for x in ("Int", "Float", "UInt", "Decimal")):
        raise QueryError(f"{col!r} isn't numeric")
    return c


def _histogram(lf, model, chart, gf):
    c = _numeric(model, chart["column"])
    bins = int(max(5, min(int(chart.get("bins", 20)), 100)))
    vals = _filtered(lf, model, gf, chart).select(pl.col(c.name).drop_nulls()).collect().to_series().to_numpy().astype(float)
    if len(vals) == 0:
        return {"rows": [], "columns": [], "meta": {"n": 0}}
    cols = [{"name": "bin", "role": "dimension", "format": "text"}, {"name": "count", "role": "measure", "format": "integer"}]
    meta = {"n": int(len(vals)), "mean": float(vals.mean()), "median": float(np.median(vals))}
    uniq, ucounts = np.unique(vals, return_counts=True)
    if len(uniq) <= 30 and np.all(uniq == np.round(uniq)):
        # whole numbers with few values (quantities, ratings): one bar per value, never a fractional bin
        rows = [{"bin": model.fmt(u, c.format), "start": float(u), "end": float(u), "count": int(k)}
                for u, k in zip(uniq, ucounts)]
        return {"rows": rows, "columns": cols, "meta": {**meta, "discrete": True, "clipped_to_p0.5_p99.5": 0}}
    lo, hi = np.percentile(vals, [0.5, 99.5]) if len(vals) > 200 else (vals.min(), vals.max())
    clipped = int(((vals < lo) | (vals > hi)).sum())
    counts, edges = np.histogram(np.clip(vals, lo, hi), bins=bins, range=(lo, hi) if hi > lo else None)
    rows = [{"bin": f"{model.fmt(edges[i], c.format)} – {model.fmt(edges[i + 1], c.format)}", "start": float(edges[i]),
             "end": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]
    return {"rows": rows, "columns": [{"name": "bin", "role": "dimension", "format": "text"},
                                      {"name": "count", "role": "measure", "format": "integer"}],
            "meta": {"n": int(len(vals)), "mean": float(vals.mean()), "median": float(np.median(vals)),
                     "clipped_to_p0.5_p99.5": clipped}}


def _correlation(lf, model, chart, gf):
    cols = [_numeric(model, c).name for c in chart.get("columns", [])][:12]
    if len(cols) < 2:
        raise QueryError("A correlation needs at least two numeric columns")
    f = _filtered(lf, model, gf, chart).select([pl.col(c).cast(pl.Float64) for c in cols]).collect()
    rows = []
    for a in cols:
        for b in cols:
            r = f.select(pl.corr(a, b)).item() if a != b else 1.0
            rows.append({"x": model.column(a).label, "y": model.column(b).label,
                         "r": None if r is None or r != r else round(float(r), 3)})
    return {"rows": rows, "columns": [{"name": "x", "role": "dimension", "format": "text"},
                                      {"name": "y", "role": "dimension", "format": "text"},
                                      {"name": "r", "role": "measure", "format": "number"}], "meta": {"n": f.height}}


def _scatter(lf, model, chart, gf):
    x, y = _numeric(model, chart["x"]).name, _numeric(model, chart["y"]).name
    color = chart.get("color") if chart.get("color") in model else None
    sel = [pl.col(x), pl.col(y)] + ([pl.col(color).cast(pl.String)] if color else [])
    f = _filtered(lf, model, gf, chart).select(sel).drop_nulls([x, y]).collect()
    n = f.height
    if n > 1000:
        f = f.sample(1000, seed=0)
    rows = [{"x": r[x], "y": r[y], **({"color": r[color]} if color else {})} for r in f.to_dicts()]
    return {"rows": rows, "columns": [{"name": "x", "role": "measure", "format": model.column(x).format, "label": model.column(x).label},
                                      {"name": "y", "role": "measure", "format": model.column(y).format, "label": model.column(y).label}],
            "meta": {"n": n, "sampled": n > 1000}}


def _series(lf, model, chart, gf):
    q = chart["query"]
    # a forecast needs the whole history: the dashboard's time window doesn't apply to it
    res = run(lf, model, merge_filters(q, gf, model, pin_time=chart.get("kind") == "forecast"), prepared=True)
    if not res.spec["dimensions"] or model.column(res.spec["dimensions"][0]["column"]).role != "time":
        raise QueryError("This chart needs a measure by a date")
    dname = res.columns[0]["name"]
    mname = next(c["name"] for c in res.columns if c["role"] == "measure")
    f = res.frame.drop_nulls(dname)
    return res, f[dname].to_list(), [v if v is not None else 0.0 for v in f[mname].to_list()], mname


def _forecast(lf, model, chart, gf):
    res, periods, values, mname = _series(lf, model, chart, gf)
    grain = res.spec["dimensions"][0].get("grain", "month")
    # the last period is usually partial: leave it out of the fit when the data stops mid-period
    if len(values) >= 5 and model.time is not None:
        _, hi = date_bounds(lf, model.time.name)
        nxt = analytics.next_periods(periods[-1], grain, 1)[0]
        if hi is not None and hi < nxt - dt.timedelta(days=1):
            periods, values = periods[:-1], values[:-1]
    h = int(chart.get("horizon", 3))
    fc = analytics.forecast(values, h, grain=grain)
    future = analytics.next_periods(periods[-1], grain, h)
    rows = [{"period": p.isoformat(), "actual": v, "forecast": None, "lower": None, "upper": None}
            for p, v in zip(periods, values)]
    if rows:
        rows[-1]["forecast"] = rows[-1]["actual"]          # joins the two lines
    rows += [{"period": p.isoformat(), "actual": None, "forecast": f, "lower": lo, "upper": hi_}
             for p, f, lo, hi_ in zip(future, fc["forecast"], fc["lower"], fc["upper"])]
    fmt = next(c["format"] for c in res.columns if c["name"] == mname)
    return {"rows": rows, "columns": [{"name": "period", "role": "dimension", "format": "date"},
                                      {"name": "actual", "role": "measure", "format": fmt, "label": mname},
                                      {"name": "forecast", "role": "measure", "format": fmt, "label": "Forecast"}],
            "sql": res.sql, "meta": {k: fc[k] for k in ("method", "backtest_mape", "backtest_points")} | {"horizon": h, "grain": grain}}


def _anomalies(lf, model, chart, gf):
    res, periods, values, mname = _series(lf, model, chart, gf)
    flags = analytics.anomalies(values, threshold=float(chart.get("threshold", 3.5)))
    rows = [{"period": p.isoformat(), "value": v, "expected": f["expected"], "z": f["z"], "anomaly": f["anomaly"]}
            for p, v, f in zip(periods, values, flags)]
    fmt = next(c["format"] for c in res.columns if c["name"] == mname)
    return {"rows": rows, "columns": [{"name": "period", "role": "dimension", "format": "date"},
                                      {"name": "value", "role": "measure", "format": fmt, "label": mname},
                                      {"name": "expected", "role": "measure", "format": fmt, "label": "Typical"}],
            "sql": res.sql, "meta": {"anomalies": sum(1 for f in flags if f["anomaly"]), "method": "robust z-score (median, MAD), |z| >= "
                                     + str(chart.get("threshold", 3.5))}}


def _attach_places(out: dict, col, res) -> None:
    """Coordinates for the place names in a result (bubbles on a map), and registered shapes when they fit."""
    names = [r for r in res.frame.get_column(res.columns[0]["name"]).to_list() if r is not None]
    loc = geo.locate(names, col.business)
    if loc["points"]:
        out["points"] = loc["points"]
        out["unplaced"] = loc["missing"][:20]
    sh = geo.shapes_for(names)
    if sh is not None:
        out["shapes"] = sh


def _compare_windows(lf, model, spec: dict):
    """The window a chart shows and the one before it, by the same rules as the KPI cards: a time range is
    compared with the window of the same length before it; all time compares the latest full month with
    the month before. Returns ``((start, end, label), (start, end, label))``."""
    from .query import apply_filters
    t = model.time
    if t is None:
        raise QueryError("This chart compares two periods, and the data has no date column")
    flf, _ = apply_filters(lf, {**spec, "time_range": None}, model)
    lo, hi = date_bounds(flf, t.name)
    if hi is None:
        raise QueryError("No dated rows match these filters")
    tr = spec.get("time_range")
    if tr is None or tr.get("period") == "all":
        s, e = last_full_month(hi)
        pe = s - dt.timedelta(days=1)
        ps = dt.date(pe.year, pe.month, 1)
        cur, prev = (s, e, f"{s:%b %Y}"), (ps, pe, f"{ps:%b %Y}")
    else:
        s, e, ps, pe, label = window(tr, lo, hi)
        if ps is None:
            raise QueryError("There's no earlier period to compare with")
        cur = (s, e, label)
        prev = (ps, pe, "Previous " + label.lower().replace("last ", "") if label.startswith("Last") else f"{ps:%d %b %Y} – {pe:%d %b %Y}")
    if prev[1] < lo:
        raise QueryError("The data doesn't reach back to the previous period")
    return cur, prev


def _gauge_meta(lf, model, chart, res) -> dict:
    """What a single number is measured against: the chart's target, the KPI's target, else the previous period."""
    m = res.spec["measures"][0]
    target = chart.get("target")
    if target is None and "kpi" in m:
        target = model.kpi(m["kpi"]).target
    meta: dict = {"target": float(target) if isinstance(target, (int, float)) and not isinstance(target, bool) else None}
    if model.time is not None and res.spec.get("time_range") is not None:
        try:
            _, (ps, pe, plabel) = _compare_windows(lf, model, res.spec)
            spec = {k: v for k, v in res.spec.items() if k != "time_range"}
            prev = run(lf, model, spec, prepared=True, window_override=(ps, pe))
            meta["previous"] = prev.records()[0][res.columns[0]["name"]] if prev.records() else None
            meta["previous_label"] = plabel
        except QueryError:
            pass
    return meta


def _waterfall(lf, model, chart, gf):
    """From the previous period's total to this period's: each member's change, biggest movers first."""
    q = merge_filters(chart["query"], gf, model)
    spec = validate(q, model)
    if len(spec["measures"]) != 1 or len(spec["dimensions"]) != 1:
        raise QueryError("A waterfall needs one measure and one dimension")
    if not additive(spec["measures"][0], model):
        raise QueryError("A waterfall needs a measure that adds up (a sum or a count)")
    dcol = spec["dimensions"][0]["column"]
    if model.column(dcol).role == "time":
        raise QueryError("Split a waterfall by a category, not by the date")
    (s, e, clabel), (ps, pe, plabel) = _compare_windows(lf, model, spec)
    base = {k: v for k, v in spec.items() if k not in ("time_range", "limit", "sort")}
    base["limit"] = 5000
    cur = run(lf, model, base, prepared=True, window_override=(s, e))
    prev = run(lf, model, base, prepared=True, window_override=(ps, pe))
    mname = next(c["name"] for c in cur.columns if c["role"] == "measure")
    fmt = next(c["format"] for c in cur.columns if c["role"] == "measure")
    dname = cur.columns[0]["name"]
    a = {r[dname]: r[mname] or 0 for r in prev.records()}
    b = {r[dname]: r[mname] or 0 for r in cur.records()}
    deltas = sorted(((k, b.get(k, 0) - a.get(k, 0)) for k in set(a) | set(b)), key=lambda x: -abs(x[1]))
    n = max(2, min(int(chart.get("limit") or 8), 20))
    shown, rest = deltas[:n], deltas[n:]
    if rest:
        shown.append((f"Other ({len(rest)})", sum(d for _, d in rest)))
    total_a, total_b = sum(a.values()), sum(b.values())
    rows, run_total = [{"step": plabel, "value": total_a, "start": 0.0, "end": total_a, "type": "total"}], total_a
    for k, d in shown:
        rows.append({"step": "–" if k is None else str(k), "value": d, "start": run_total, "end": run_total + d,
                     "type": "increase" if d >= 0 else "decrease"})
        run_total += d
    rows.append({"step": clabel, "value": total_b, "start": 0.0, "end": total_b, "type": "total"})
    return {"rows": rows, "columns": [{"name": "step", "role": "dimension", "format": "text", "label": model.column(dcol).label},
                                      {"name": "value", "role": "measure", "format": fmt, "label": mname}],
            "sql": cur.sql, "meta": {"measure": mname, "previous": plabel, "current": clabel, "change": total_b - total_a,
                                     "change_pct": (total_b - total_a) / abs(total_a) if total_a else None,
                                     "periods": [[ps.isoformat(), pe.isoformat()], [s.isoformat(), e.isoformat()]]}}


def _box(lf, model, chart, gf):
    """Five-number summaries of single values (rows, not totals) per group, with Tukey whiskers."""
    c = _numeric(model, chart["column"])
    by = chart.get("by")
    if by is not None and (by not in model or model.column(by).role not in ("dimension", "geo", "target", "time")):
        raise QueryError(f"{by!r} isn't a column to group by")
    sel = [pl.col(c.name).cast(pl.Float64)] + ([pl.col(by).cast(pl.String).fill_null("–")] if by else [])
    f = _filtered(lf, model, gf, chart).select(sel).drop_nulls(c.name).collect()
    if f.height == 0:
        return {"rows": [], "columns": [], "meta": {"n": 0}}
    n_groups = max(2, min(int(chart.get("limit") or 12), 30))
    if by:
        # groups with fewer than 5 values have no meaningful quartiles
        top = (f.group_by(by).len().filter(pl.col("len") >= 5).sort("len", descending=True).head(n_groups)
               .get_column(by).to_list())
        groups = [(g, f.filter(pl.col(by) == g).get_column(c.name).to_numpy()) for g in top]
    else:
        groups = [("All", f.get_column(c.name).to_numpy())]
    rows = []
    for g, v in groups:
        q1, med, q3 = (float(x) for x in np.percentile(v, [25, 50, 75]))
        iqr = q3 - q1
        lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        inside = v[(v >= lo_f) & (v <= hi_f)]
        rows.append({"group": "–" if g is None else str(g), "n": int(len(v)), "min": float(v.min()), "q1": q1, "median": med,
                     "q3": q3, "max": float(v.max()), "lo": float(inside.min()) if len(inside) else q1,
                     "hi": float(inside.max()) if len(inside) else q3, "mean": float(v.mean()),
                     "outliers": int(((v < lo_f) | (v > hi_f)).sum())})
    rows.sort(key=lambda r: -r["median"])
    m = lambda name, label: {"name": name, "role": "measure", "format": c.format, "label": label}  # noqa: E731
    return {"rows": rows, "columns": [{"name": "group", "role": "dimension", "format": "text",
                                       "label": model.column(by).label if by else "All rows"},
                                      m("median", "Median"), m("q1", "Lower quartile"), m("q3", "Upper quartile"),
                                      m("lo", "Low whisker"), m("hi", "High whisker"), m("mean", "Mean"),
                                      {"name": "n", "role": "measure", "format": "integer", "label": "Rows"},
                                      {"name": "outliers", "role": "measure", "format": "integer", "label": "Outliers"}],
            "meta": {"n": f.height, "column": c.label, "groups_shown": len(rows), "method": "Tukey: whiskers at 1.5 × IQR"}}


def _bubble(lf, model, chart, gf):
    """One bubble per member: x and y from the first two measures, size from the third."""
    from .query import _measure_name
    q = merge_filters(chart["query"], gf, model)
    q.setdefault("limit", 30)
    if len(q.get("measures") or []) == 3:                  # the biggest bubbles when there are more than fit
        q.setdefault("sort", {"by": _measure_name(q["measures"][2], model), "desc": True})
    res = run(lf, model, q, prepared=True)
    meas = [c for c in res.columns if c["role"] == "measure"]
    if len(meas) != 3 or len(res.spec["dimensions"]) != 1:
        raise QueryError("A bubble chart needs one dimension and three measures (x, y and size)")
    return {"rows": res.records(), "columns": res.columns, "sql": res.sql, "truncated": res.truncated,
            "meta": {"x": meas[0]["name"], "y": meas[1]["name"], "size": meas[2]["name"]}}


def validate_chart(chart: dict, model: SemanticModel) -> dict:
    """Check a chart before it is saved: its type, its kind and its query (raises ``QueryError``/``ValueError``)."""
    if not isinstance(chart, dict):
        raise ValueError("A chart must be an object")
    out = {k: chart[k] for k in ("id", "type", "title", "subtitle", "w", "kind", "query", "column", "bins", "columns", "x", "y",
                                  "color", "horizon", "threshold", "reason", "score", "filters", "pinned", "by", "limit",
                                  "target") if k in chart}
    out.setdefault("id", new_id())
    out.setdefault("kind", "query")
    out["title"] = str(out.get("title") or "Untitled chart")[:120]
    out["w"] = 2 if out.get("w") == 2 else 1
    if out["type"] not in TYPES:
        raise ValueError(f"Unknown chart type {out['type']!r}")
    if out["kind"] not in ("query",) + SPECIAL:
        raise ValueError(f"Unknown chart kind {out['kind']!r}")
    if out["kind"] in ("query", "forecast", "anomalies", "waterfall", "bubble"):
        validate(out.get("query") or {}, model)
    if "target" in out and out["target"] is not None and (isinstance(out["target"], bool)
                                                         or not isinstance(out["target"], (int, float))):
        raise ValueError("A gauge's target must be a number")
    if "limit" in out and (isinstance(out["limit"], bool) or not isinstance(out["limit"], int) or not 1 <= out["limit"] <= 100):
        raise ValueError("limit must be a whole number from 1 to 100")
    if out["kind"] == "box":
        _numeric(model, out.get("column"))
        if out.get("by") is not None and out["by"] not in model:
            raise QueryError(f"Unknown column {out['by']!r}")
    if out["kind"] == "waterfall":
        wq = validate(out["query"], model)
        if len(wq["measures"]) != 1 or len(wq["dimensions"]) != 1:
            raise QueryError("A waterfall needs one measure and one dimension")
        if not additive(wq["measures"][0], model):
            raise QueryError("A waterfall needs a measure that adds up (a sum or a count)")
        if model.column(wq["dimensions"][0]["column"]).role == "time":
            raise QueryError("Split a waterfall by a category, not by the date")
    if out["kind"] == "bubble" and len((out.get("query") or {}).get("measures") or []) != 3:
        raise ValueError("A bubble chart needs three measures: x, y and size")
    if out["kind"] == "query" and out["type"] not in compatible_types(out, model):
        raise ValueError(f"A {out['type']} can't show this query; use one of {compatible_types(out, model)}")
    if out["kind"] == "histogram":
        _numeric(model, out.get("column"))
    if out["kind"] == "scatter":
        _numeric(model, out.get("x")), _numeric(model, out.get("y"))
    return out
