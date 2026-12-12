"""AutoInsights: the findings a business reader should see first, each with the numbers behind it.

Every insight is computed from the data (growth against the previous window, the leading member of a
category and its share, the biggest movers, unusual days, customer concentration, weekly rhythm,
measures that move together, missing data). :func:`summary` turns them into a short narrative: with
Claude when it's configured (only the insight sentences and their aggregates are sent, never rows),
otherwise with a template.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from . import analytics
from .query import _date_col, date_bounds, last_full_month, window
from .semantic import SemanticModel


@dataclass
class Insight:
    kind: str
    headline: str
    detail: str = ""
    tone: str = "neutral"           # positive | negative | neutral | warning
    score: float = 0.5
    evidence: dict = field(default_factory=dict)
    ask: str | None = None          # a question that opens this insight as a chart

    def to_dict(self) -> dict:
        return {"kind": self.kind, "headline": self.headline, "detail": self.detail, "tone": self.tone,
                "score": round(self.score, 3), "evidence": self.evidence, "ask": self.ask}


def when(label: str) -> str:
    """``"Last 90 days"`` -> ``"in the last 90 days"``; ``"June 2026"`` -> ``"in June 2026"``."""
    if label.startswith("Last"):
        return "in the " + label.lower()
    if label.endswith("to date"):
        return label.lower()
    return "in " + label


def _pct(a, b):
    if b in (None, 0) or a is None:
        return None
    return (a - b) / abs(b)


def _agg(col):
    return pl.len() if col.name == "*" else {"sum": pl.col(col.name).sum(), "mean": pl.col(col.name).mean(),
                                             "count_distinct": pl.col(col.name).drop_nulls().n_unique()}.get(
        col.agg, pl.col(col.name).sum())


def find(df, model: SemanticModel, *, lf: pl.LazyFrame | None = None, time_range: dict | None = None,
         max_insights: int = 8) -> list[Insight]:
    """The top findings for ``df`` (optionally within a time window), best first."""
    lf = lf if lf is not None else model.prepare(df)
    out: list[Insight] = []
    p, t = model.primary_measure, model.time
    fmt = model.fmt
    cur = prev = None
    label = "All time"
    if t is not None:
        lo, hi = date_bounds(lf, t.name)
        s, e, ps, pe, label = window(time_range, lo, hi)
        if time_range is None or time_range.get("period") == "all":
            # compare the latest full month with the one before
            if hi is not None and lo is not None and (hi - lo).days > 62:
                s, e = last_full_month(hi)
                pe = s - dt.timedelta(days=1)
                ps = dt.date(pe.year, pe.month, 1)
                label = s.strftime("%B %Y")
        if s is not None:
            dc = _date_col(lf, t.name)
            cur = lf.filter(dc.is_between(s, e))
            if ps is not None and lo is not None and ps >= lo:
                prev = lf.filter(dc.is_between(ps, pe))
    base = cur if cur is not None and (time_range and time_range.get("period") != "all") else lf
    # 1. growth of the primary measure
    if p is not None and cur is not None and prev is not None:
        a = cur.select(_agg(p)).collect().item()
        b = prev.select(_agg(p)).collect().item()
        g = _pct(a, b)
        if g is not None:
            tone = "positive" if g > 0.02 else "negative" if g < -0.02 else "neutral"
            word = "grew" if g > 0 else "fell"
            out.append(Insight("growth", f"{p.label} {word} {abs(g) * 100:.1f}% {when(label)}",
                               f"{fmt(a, p.format)} against {fmt(b, p.format)} in the previous period of the same length.",
                               tone, 0.95 if abs(g) > 0.02 else 0.65, {"current": a, "previous": b, "change": g, "window": label},
                               ask=f"Monthly {p.label.lower()} trend"))
    # 2. leaders and their share, 3. movers
    if p is not None:
        for d in [c for c in model.dimensions() if c.role != "target" and 2 <= c.distinct <= 30][:4]:
            agg = base.group_by(d.name).agg(_agg(p).alias("v")).drop_nulls(d.name).sort("v", descending=True).collect()
            if agg.height < 2:
                continue
            total = agg["v"].sum()
            if not total:
                continue
            top, share = agg[d.name][0], agg["v"][0] / total
            if p.agg == "sum" and share >= max(0.2, 1.5 / agg.height):
                out.append(Insight("leader", f"{top} is the top {d.label.lower()} with {share * 100:.1f}% of {p.label.lower()}",
                                   f"{fmt(agg['v'][0], p.format)} of {fmt(total, p.format)} across {agg.height} {d.label.lower()} values.",
                                   "neutral", 0.55 + 0.3 * share, {"dimension": d.name, "member": str(top), "share": share,
                                                                   "value": agg["v"][0], "total": total},
                                   ask=f"{p.label} by {d.label.lower()}"))
            if cur is not None and prev is not None and p.agg == "sum":
                a = cur.group_by(d.name).agg(_agg(p).alias("a")).collect()
                b = prev.group_by(d.name).agg(_agg(p).alias("b")).collect()
                j = a.join(b, on=d.name, how="full", coalesce=True).fill_null(0).drop_nulls(d.name)
                if j.height:
                    j = j.with_columns((pl.col("a") - pl.col("b")).alias("delta")).sort(pl.col("delta").abs(), descending=True)
                    row = j.row(0, named=True)
                    if row["b"] > 0 and abs(row["delta"]) > 0.05 * max(abs(j["b"].sum()), 1):
                        g = row["delta"] / row["b"]
                        out.append(Insight("mover", f"{row[d.name]} {'up' if g > 0 else 'down'} {abs(g) * 100:.0f}% "
                                                    f"({d.label.lower()})",
                                           f"{fmt(row['a'], p.format)} against {fmt(row['b'], p.format)} in the previous period: "
                                           f"the biggest change of any {d.label.lower()}.",
                                           "positive" if g > 0 else "negative", 0.7,
                                           {"dimension": d.name, "member": str(row[d.name]), "current": row["a"],
                                            "previous": row["b"], "change": g}))
    # 4. unusual days
    if p is not None and t is not None:
        daily = (base.group_by(_date_col(lf, t.name).alias("d")).agg(_agg(p).alias("v")).drop_nulls("d").sort("d").collect())
        if daily.height >= 21:
            flags = analytics.anomalies(daily["v"].to_list())
            hits = [(daily["d"][i], daily["v"][i], f) for i, f in enumerate(flags) if f["anomaly"]]
            hits.sort(key=lambda h: -abs(h[2]["z"]))
            for d0, v, f in hits[:2]:
                ratio = v / f["expected"] if f["expected"] else None
                out.append(Insight("anomaly", f"Unusual {p.label.lower()} on {d0:%d %b %Y}" + (f": {ratio:.1f}x a typical day" if ratio else ""),
                                   f"{fmt(v, p.format)} against a typical {fmt(f['expected'], p.format)} (robust z {f['z']}).",
                                   "warning", 0.75, {"date": d0.isoformat(), "value": v, "expected": f["expected"], "z": f["z"]},
                                   ask="Detect anomalies"))
            if len(hits) > 2:
                out[-1].detail += f" {len(hits)} unusual days in all."
    # 5. concentration
    cust = model.business("customer_id")
    if p is not None and cust is not None and p.agg == "sum":
        per = base.group_by(cust.name).agg(_agg(p).alias("v")).drop_nulls(cust.name).sort("v", descending=True).collect()
        if per.height >= 20:
            k = max(1, int(round(per.height * 0.2)))
            total = per["v"].sum()
            if total:
                share = per["v"].head(k).sum() / total
                out.append(Insight("concentration", f"The top 20% of customers bring {share * 100:.0f}% of {p.label.lower()}",
                                   f"{k:,} of {per.height:,} customers.", "warning" if share > 0.8 else "neutral",
                                   0.6 + 0.2 * (share > 0.7), {"top_share": share, "customers": per.height, "top_n": k}))
    # 6. weekly rhythm
    if p is not None and t is not None and p.agg == "sum":
        daily = base.group_by(_date_col(lf, t.name).alias("d")).agg(_agg(p).alias("v")).drop_nulls("d").collect()
        if daily.height >= 56:
            wd = daily.with_columns(pl.col("d").dt.weekday().alias("w")).group_by("w").agg(pl.col("v").mean()).sort("w")
            means = dict(zip(wd["w"].to_list(), wd["v"].to_list()))
            weekend = np.mean([means.get(6, 0), means.get(7, 0)])
            weekday = np.mean([means.get(i, 0) for i in range(1, 6)])
            if weekday and abs(weekend / weekday - 1) > 0.1:
                r = weekend / weekday - 1
                out.append(Insight("seasonality", f"Weekend days bring {abs(r) * 100:.0f}% {'more' if r > 0 else 'less'} "
                                                  f"{p.label.lower()} than weekdays",
                                   f"{fmt(weekend, p.format)} per weekend day against {fmt(weekday, p.format)} per weekday.",
                                   "neutral", 0.5, {"weekend_mean": weekend, "weekday_mean": weekday, "ratio": r}))
    # 7. measures that move together
    nums = [c.name for c in model.measures()][:8]
    if len(nums) >= 2:
        f = base.select([pl.col(c).cast(pl.Float64) for c in nums]).collect()
        best = None
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                r = f.select(pl.corr(a, b)).item()
                if r is not None and r == r and (best is None or abs(r) > abs(best[2])):
                    best = (a, b, r)
        if best and abs(best[2]) >= 0.5:
            a, b, r = best
            out.append(Insight("correlation", f"{model.column(a).label} and {model.column(b).label} move "
                                              f"{'together' if r > 0 else 'in opposite directions'} (r = {r:.2f})",
                               "A correlation in this data, not proof that one causes the other.", "neutral", 0.45,
                               {"a": a, "b": b, "r": r}, ask=f"Correlation between {model.column(a).label.lower()} and {model.column(b).label.lower()}"))
    # 8. missing data
    gaps = sorted([c for c in model.columns.values() if c.null_pct >= 1], key=lambda c: -c.null_pct)
    if gaps:
        out.append(Insight("quality", f"{gaps[0].label} is missing in {gaps[0].null_pct:.1f}% of rows",
                           "Charts that use it leave those rows out." + (f" {len(gaps) - 1} other column(s) have gaps too." if len(gaps) > 1 else ""),
                           "warning", 0.4 + min(gaps[0].null_pct, 50) / 100, {"column": gaps[0].name, "null_pct": gaps[0].null_pct}))
    out.sort(key=lambda i: -i.score)
    return out[:max_insights]


class _Shim:                                   # what mlpilot.insights.narrate expects of an insight
    def __init__(self, i: Insight):
        self.headline, self.kind = i.headline, i.kind
        self.evidence = {k: v for k, v in i.evidence.items() if isinstance(v, (int, float, str))}


def summary(insights: list[Insight], *, context: dict | None = None, use_llm: bool | None = None, client=None) -> dict:
    """An executive summary of the insights: ``{"text", "source"}`` (``"llm:<model>"`` or ``"template"``)."""
    from ..insights.narrate import narrate, template_narrative
    shims = [_Shim(i) for i in insights]
    if use_llm is None:
        from .nl import llm_enabled
        use_llm = llm_enabled()
    if use_llm:
        text, source = narrate(shims, context=context, client=client)
    else:
        text, source = template_narrative(shims, context), "template"
    return {"text": text, "source": source}
