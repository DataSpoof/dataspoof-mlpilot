"""Dashboards: KPI cards, chart tiles, global filters, alerts, and the model-performance dashboard.

``auto_dashboard(df)`` profiles the data into a semantic model, picks the KPIs and the best charts and
returns an editable :class:`Dashboard`. ``render`` computes everything on it for a set of filters: KPI
values with the change against the previous window and a sparkline, every tile's rows, the insights,
and the alert rules that tripped. Tiles can be added, removed, moved, retyped and retitled; the spec is
plain JSON (``to_dict``/``from_dict``) so the Hub can version it.
"""

from __future__ import annotations

import copy
import datetime as dt
from dataclasses import dataclass, field

import polars as pl

from . import charts as C
from .insights import find as find_insights
from .query import GRAINS, QueryError, _agg_expr, plain, _date_col, date_bounds, last_full_month, validate, window
from .semantic import SemanticModel, infer

ALERT_OPS = ("lt", "gt", "change_lt", "change_gt")
ALERT_SEVERITIES = ("critical", "high", "medium", "low")


@dataclass
class Dashboard:
    name: str
    tiles: list = field(default_factory=list)
    kpis: list = field(default_factory=list)                 # KPI ids, in card order
    filters: dict = field(default_factory=dict)              # {"time_range": {...} | None, "filters": [...]}
    description: str = ""
    alerts: list = field(default_factory=list)               # [{"kpi", "op", "value"}]

    # ---- editing ------------------------------------------------------------------------------------------
    def tile(self, tile_id: str) -> dict:
        t = next((t for t in self.tiles if t["id"] == tile_id), None)
        if t is None:
            raise KeyError(f"No tile {tile_id!r}")
        return t

    def add_tile(self, chart: dict, model: SemanticModel, index: int | None = None) -> str:
        t = C.validate_chart(chart, model)
        if any(x["id"] == t["id"] for x in self.tiles):
            t["id"] = C.new_id()
        if len(self.tiles) >= 40:
            raise ValueError("A dashboard holds at most 40 tiles")
        self.tiles.insert(len(self.tiles) if index is None else max(0, min(index, len(self.tiles))), t)
        return t["id"]

    def remove_tile(self, tile_id: str) -> None:
        self.tiles.remove(self.tile(tile_id))

    def move_tile(self, tile_id: str, index: int) -> None:
        t = self.tile(tile_id)
        self.tiles.remove(t)
        self.tiles.insert(max(0, min(index, len(self.tiles))), t)

    def set_tile_type(self, tile_id: str, new_type: str, model: SemanticModel) -> None:
        i = self.tiles.index(self.tile(tile_id))
        self.tiles[i] = C.set_type(self.tiles[i], new_type, model)

    def update_tile(self, tile_id: str, model: SemanticModel, **changes) -> None:
        i = self.tiles.index(self.tile(tile_id))
        t = {**copy.deepcopy(self.tiles[i]), **changes, "id": tile_id}
        self.tiles[i] = C.validate_chart(t, model)

    def validate(self, model: SemanticModel) -> Dashboard:
        """Check every tile, KPI, filter and alert against ``model`` (raises ``ValueError``/``QueryError``)."""
        self.name = str(self.name or "Untitled dashboard")[:150]
        self.tiles = [C.validate_chart(t, model) for t in self.tiles][:40]
        ids = {k.id for k in model.kpis}
        bad = [k for k in self.kpis if k not in ids]
        if bad:
            raise QueryError(f"Unknown KPIs {bad}; this data has {sorted(ids)}")
        validate({"measures": [{"column": "*", "agg": "count"}], **_clean_filters(self.filters)}, model)
        for a in self.alerts:
            if (not isinstance(a, dict) or a.get("kpi") not in ids or a.get("op") not in ALERT_OPS
                    or isinstance(a.get("value"), bool) or not isinstance(a.get("value"), (int, float))
                    or a.get("severity", "medium") not in ALERT_SEVERITIES or set(a) - {"kpi", "op", "value", "severity", "name"}):
                raise QueryError(f"Bad alert rule {a}: needs a kpi of {sorted(ids)}, an op of {ALERT_OPS}, a number "
                                 f"and optionally a severity of {ALERT_SEVERITIES}")
        return self

    # ---- serialisation ------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "tiles": copy.deepcopy(self.tiles),
                "kpis": list(self.kpis), "filters": copy.deepcopy(self.filters), "alerts": copy.deepcopy(self.alerts)}

    @classmethod
    def from_dict(cls, d: dict) -> Dashboard:
        return cls(name=d.get("name") or "Untitled dashboard", tiles=copy.deepcopy(d.get("tiles") or []),
                   kpis=list(d.get("kpis") or []), filters=copy.deepcopy(d.get("filters") or {}),
                   description=d.get("description") or "", alerts=copy.deepcopy(d.get("alerts") or []))


def _clean_filters(f: dict | None) -> dict:
    f = f or {}
    return {k: v for k, v in (("filters", f.get("filters") or []), ("time_range", f.get("time_range"))) if v}


def default_period(df, model: SemanticModel) -> dict | None:
    """Last 90 days when there is at least six months of data; otherwise everything."""
    if model.time is None:
        return None
    lo, hi = date_bounds(model.prepare(df), model.time.name)
    if lo is None or hi is None or (hi - lo).days < 180:
        return None
    return {"period": "90d"}


def auto_dashboard(df: pl.DataFrame, *, name: str | None = None, target: str | None = None, currency: str | None = None,
                   model: SemanticModel | None = None, k: int = 10, period: dict | str | None = "auto") -> tuple:
    """Build a dashboard for ``df``. Returns ``(Dashboard, SemanticModel)``."""
    model = model or infer(df, target=target, currency=currency)
    tiles = C.recommend(model, df, k=k)
    tr = default_period(df, model) if period == "auto" else ({"period": period} if isinstance(period, str) else period)
    kpis = [kp.id for kp in model.kpis][:5]
    d = Dashboard(name=name or "Business overview", tiles=tiles, kpis=kpis,
                  filters={"time_range": tr, "filters": []},
                  description=f"Generated from {model.rows:,} rows and {len(model.columns)} columns.")
    return d, model


# ---------------------------------------------------------------------------------------------------------
# KPIs
# ---------------------------------------------------------------------------------------------------------

def _kpi_frame(lf: pl.LazyFrame, model: SemanticModel, ids: list[str]) -> dict:
    base = {}
    for kid in ids:
        k = model.kpi(kid)
        for kk in ([model.kpi(k.numerator), model.kpi(k.denominator)] if k.agg == "ratio" else [k]):
            base[kk.id] = _agg_expr(kk.column, kk.agg).alias(kk.id)
    row = lf.select(list(base.values())).collect().row(0, named=True) if base else {}
    out = {}
    for kid in ids:
        k = model.kpi(kid)
        if k.agg == "ratio":
            den = row.get(k.denominator)
            out[kid] = (row.get(k.numerator) / den) if den else None
        else:
            out[kid] = row.get(kid)
    return out


def kpis(df, model: SemanticModel, ids: list[str] | None = None, *, filters: dict | None = None, prepared: bool = False) -> dict:
    """KPI cards for a time window: ``{"period": {...}, "cards": [...]}``. Each card has the value, the value in
    the previous window of the same length, the change, and a sparkline of the KPI over the window."""
    from .query import apply_filters
    ids = ids or [k.id for k in model.kpis]
    lf = df.lazy() if prepared else model.prepare(df)
    f = _clean_filters(filters)
    spec = validate({"measures": [{"column": "*", "agg": "count"}], "filters": f.get("filters", [])}, model)
    lf, _ = apply_filters(lf, spec, model)               # dimension filters only; time handled below
    t = model.time
    period = {"label": "All time", "start": None, "end": None, "compare_label": None}
    cur, prev, spark_lf, grain = lf, None, lf, "month"
    if t is not None:
        tr = validate({"measures": [{"column": "*", "agg": "count"}], "time_range": f.get("time_range")}, model)["time_range"] \
            if f.get("time_range") else None
        lo, hi = date_bounds(lf, t.name)
        s, e, ps, pe, label = window(tr, lo, hi)
        dc = _date_col(lf, t.name)
        if tr is None or tr.get("period") == "all":
            # all time: the change is the latest full month against the month before
            if hi is not None and lo is not None and (hi - lo).days > 62:
                s2, e2 = last_full_month(hi)
                pe2 = s2 - dt.timedelta(days=1)
                ps2 = dt.date(pe2.year, pe2.month, 1)
                prev_month = lf.filter(dc.is_between(ps2, pe2))
                this_month = lf.filter(dc.is_between(s2, e2))
                period["compare_label"] = f"{s2:%b %Y} vs {ps2:%b %Y}"
                cur_cmp, prev_cmp = this_month, prev_month
            else:
                cur_cmp = prev_cmp = None
            period.update(start=lo.isoformat() if lo else None, end=hi.isoformat() if hi else None)
            grain = C.auto_grain(lo, hi)
        else:
            cur = lf.filter(dc.is_between(s, e))
            spark_lf = cur
            if ps is not None and lo is not None and pe >= lo:
                prev = lf.filter(dc.is_between(ps, pe))
                period["compare_label"] = "vs previous " + label.lower().replace("last ", "") if label.startswith("Last") \
                    else f"vs {ps:%d %b %Y} – {pe:%d %b %Y}"
            period.update(label=label, start=s.isoformat(), end=e.isoformat())
            grain = C.auto_grain(s, e)
            cur_cmp, prev_cmp = cur, prev
        period["label"] = label if tr and tr.get("period") != "all" else "All time"
    else:
        cur_cmp = prev_cmp = None
    values = _kpi_frame(cur, model, ids)
    a = _kpi_frame(cur_cmp, model, ids) if cur_cmp is not None and prev_cmp is not None else {}
    b = _kpi_frame(prev_cmp, model, ids) if cur_cmp is not None and prev_cmp is not None else {}
    sparks: dict = {kid: [] for kid in ids}
    if t is not None:
        g = (spark_lf.group_by(_date_col(spark_lf, t.name).dt.truncate(GRAINS[grain]).alias("p"))
             .agg(list(_spark_exprs(model, ids))).drop_nulls("p").sort("p").collect())
        if grain == "month" and g.height > 12:
            g = g.tail(12)
        for kid in ids:
            k = model.kpi(kid)
            if k.agg == "ratio":
                num, den = g[f"__{k.numerator}"], g[f"__{k.denominator}"]
                sparks[kid] = [(n / d) if d else None for n, d in zip(num.to_list(), den.to_list())]
            else:
                sparks[kid] = g[f"__{kid}"].to_list()
        spark_periods = [p.isoformat() for p in g["p"].to_list()]
    else:
        spark_periods = []
    cards = []
    for kid in ids:
        k = model.kpi(kid)
        v, cv, pv = values.get(kid), a.get(kid), b.get(kid)
        change = ((cv - pv) / abs(pv)) if (cv is not None and pv not in (None, 0)) else None
        good = None if change is None else ((change >= 0) == (k.good == "up"))
        cards.append({"id": kid, "label": k.label, "value": v, "display": model.fmt(v, k.format), "format": k.format,
                      "change": change, "previous": pv, "good": good, "spark": sparks.get(kid, [])})
    return plain({"period": period, "cards": cards, "spark_periods": spark_periods, "grain": grain})


def _spark_exprs(model: SemanticModel, ids: list[str]):
    seen = set()
    for kid in ids:
        k = model.kpi(kid)
        for kk in ([model.kpi(k.numerator), model.kpi(k.denominator)] if k.agg == "ratio" else [k]):
            if kk.id not in seen:
                seen.add(kk.id)
                yield _agg_expr(kk.column, kk.agg).alias(f"__{kk.id}")


def data_quality(df: pl.DataFrame) -> dict:
    """A simple, explainable score: completeness (non-missing cells) times the share of rows that aren't duplicates."""
    n, w = df.height, max(df.width, 1)
    if n == 0:
        return {"score": None, "completeness": None, "duplicate_rows": 0, "rows": 0, "columns": df.width}
    nulls = sum(df.null_count().row(0))
    completeness = 1 - nulls / (n * w)
    try:
        dups = n - df.unique().height
    except Exception:  # noqa: BLE001 - unhashable columns
        dups = 0
    score = completeness * (1 - dups / n)
    return {"score": round(score * 100, 1), "completeness": round(completeness * 100, 2), "duplicate_rows": int(dups),
            "rows": n, "columns": df.width}


def check_alerts(dash: Dashboard, cards: list[dict]) -> list[dict]:
    """AutoMonitor: the alert rules that tripped for these KPI cards."""
    by = {c["id"]: c for c in cards}
    out = []
    for a in dash.alerts:
        c = by.get(a.get("kpi"))
        if c is None:
            continue
        v = c["change"] if a["op"].startswith("change") else c["value"]
        if v is None:
            continue
        hit = v < a["value"] if a["op"] in ("lt", "change_lt") else v > a["value"]
        if hit:
            what = (f"changed {v * 100:+.1f}%" if a["op"].startswith("change") else f"is {c['display']}")
            limit = (f"{a['value'] * 100:+.1f}%" if a["op"].startswith("change") else str(a["value"]))
            out.append({"kpi": c["id"], "label": c["label"], "rule": a, "value": v,
                        "message": f"{c['label']} {what} ({'below' if a['op'].endswith('lt') else 'above'} {limit})"})
    return out


def render(dash: Dashboard, df, model: SemanticModel, *, filters: dict | None = None, with_insights: bool = True,
           prepared: bool = False) -> dict:
    """Everything a dashboard shows, computed for ``filters`` (default: the dashboard's own)."""
    lf = df.lazy() if prepared else model.prepare(df)
    f = {**dash.filters, **(filters or {})}
    f = _clean_filters(f)
    wanted, notices = list(dash.kpis or []), []
    known = [x.id for x in model.kpis]
    if any(x not in known for x in wanted):
        # KPIs come from what the columns mean, which can change (new data, a newer MLPilot): a dashboard saved
        # with a KPI the data no longer defines still opens, with today's headline numbers in the gaps
        kept = [x for x in wanted if x in known]
        wanted = kept + [x for x in known if x not in kept][:len(wanted) - len(kept)]
        notices.append("Some headline numbers saved with this dashboard no longer match the data; showing the "
                       "current ones. Use Rebuild to refresh the whole dashboard.")
    k = kpis(lf, model, wanted or None, filters=f, prepared=True)
    tiles = []
    for t in dash.tiles:
        data = C.materialize(t, lf, model, f, prepared=True)
        tiles.append({**t, "data": data, "types": C.compatible_types(t, model) if "error" not in data else [t["type"]]})
    out = {"name": dash.name, "description": dash.description, "filters": f, "period": k["period"],
           "kpis": k["cards"], "spark_periods": k["spark_periods"], "tiles": tiles,
           "alerts": check_alerts(dash, k["cards"]), "currency": model.currency,
           "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if notices:
        out["notices"] = notices
    if with_insights:
        from .query import apply_filters
        spec = validate({"measures": [{"column": "*", "agg": "count"}], "filters": f.get("filters", [])}, model)
        flf, _ = apply_filters(lf, spec, model)
        tr = validate({"measures": [{"column": "*", "agg": "count"}], "time_range": f.get("time_range")}, model)["time_range"] \
            if f.get("time_range") else None
        out["insights"] = [i.to_dict() for i in find_insights(None, model, lf=flf, time_range=tr)]
    return plain(out)


# ---------------------------------------------------------------------------------------------------------
# model performance
# ---------------------------------------------------------------------------------------------------------

_METRIC_LABELS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "precision": "Precision",
                  "recall": "Recall", "f1": "F1 score", "auc": "ROC AUC", "roc_auc": "ROC AUC", "log_loss": "Log loss",
                  "r2": "R²", "rmse": "RMSE", "mae": "MAE", "mape": "MAPE"}


def model_dashboard(name: str, version: int | None, metrics: dict, details: dict | None = None, *,
                    drift: list | None = None, history: list | None = None) -> dict:
    """A model performance dashboard from registry facts: metric cards, confusion matrix, ROC curve,
    feature importance, drift per feature and the metric across versions. Only what's recorded is shown."""
    det = details or {}
    m = {str(k).lower(): v for k, v in (metrics or {}).items() if isinstance(v, (int, float))}
    cards = []
    for key, label in _METRIC_LABELS.items():
        if key in m and not any(c["label"] == label for c in cards):
            v = float(m[key])
            pct = key in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "auc", "roc_auc") and 0 <= v <= 1
            cards.append({"id": key, "label": label, "value": v, "display": f"{v * 100:.1f}%" if pct else f"{v:,.4g}",
                          "format": "percent" if pct else "number", "change": None, "spark": []})
    tiles = []
    cm = det.get("confusion_matrix")
    if cm and isinstance(cm, list):
        labels = det.get("classes") or [str(i) for i in range(len(cm))]
        rows = [{"x": f"pred {labels[j]}", "y": f"actual {labels[i]}", "r": cm[i][j]} for i in range(len(cm)) for j in range(len(cm[i]))]
        tiles.append({"id": "cm", "type": "heatmap", "title": "Confusion matrix", "kind": "static", "w": 1,
                      "data": {"rows": rows, "columns": [{"name": "x", "role": "dimension"}, {"name": "y", "role": "dimension"},
                                                         {"name": "r", "role": "measure", "format": "integer"}]}})
        tp, fn, fp, tn = (cm[1][1], cm[1][0], cm[0][1], cm[0][0]) if len(cm) == 2 else (None,) * 4
        if tp is not None:
            tot = tp + fn + fp + tn
            for key, label, v in (("accuracy", "Accuracy", (tp + tn) / tot if tot else None),
                                  ("precision", "Precision", tp / (tp + fp) if tp + fp else None),
                                  ("recall", "Recall", tp / (tp + fn) if tp + fn else None)):
                if v is not None and not any(c["label"] == label for c in cards):
                    cards.append({"id": key, "label": label, "value": v, "display": f"{v * 100:.1f}%", "format": "percent",
                                  "change": None, "spark": [], "source": "confusion matrix"})
    roc = det.get("roc_curve")
    if roc and roc.get("fpr"):
        tiles.append({"id": "roc", "type": "line", "title": "ROC curve", "kind": "static", "w": 1,
                      "data": {"rows": [{"fpr": f, "tpr": t} for f, t in zip(roc["fpr"], roc["tpr"])],
                               "columns": [{"name": "fpr", "role": "dimension", "format": "number"},
                                           {"name": "tpr", "role": "measure", "format": "number", "label": "True positive rate"}]}})
    fi = det.get("feature_importance")
    if fi:
        tiles.append({"id": "fi", "type": "hbar", "title": "Feature importance", "kind": "static", "w": 1,
                      "data": {"rows": [{"feature": r["feature"], "importance": r["importance"]} for r in fi[:15]],
                               "columns": [{"name": "feature", "role": "dimension", "format": "text"},
                                           {"name": "importance", "role": "measure", "format": "number"}]}})
    if drift:
        tiles.append({"id": "drift", "type": "hbar", "title": "Drift by feature (PSI)", "kind": "static", "w": 1,
                      "data": {"rows": [{"feature": d["feature"], "psi": d["psi"]} for d in drift[:15]],
                               "columns": [{"name": "feature", "role": "dimension", "format": "text"},
                                           {"name": "psi", "role": "measure", "format": "number"}]}})
    if history and len(history) > 1:
        key = next((c["id"] for c in cards), None)
        if key:
            tiles.append({"id": "hist", "type": "line", "title": f"{_METRIC_LABELS.get(key, key)} by version", "kind": "static", "w": 1,
                          "data": {"rows": [{"version": f"v{h['version']}", "value": h["metrics"].get(key)} for h in history
                                            if isinstance(h.get("metrics", {}).get(key), (int, float))],
                                   "columns": [{"name": "version", "role": "dimension", "format": "text"},
                                               {"name": "value", "role": "measure", "format": "number", "label": key}]}})
    return plain({"name": f"{name}" + (f" v{version}" if version else ""), "kpis": cards, "tiles": tiles, "insights": [],
                  "period": {"label": "Holdout evaluation"}, "alerts": [],
                  "missing": [x for x, ok in (("confusion matrix", cm), ("ROC curve", roc), ("feature importance", fi),
                                              ("drift", drift)) if not ok]})
