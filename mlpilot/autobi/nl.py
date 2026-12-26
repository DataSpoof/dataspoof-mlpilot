"""Ask MLPilot AI: a question in plain English becomes a chart, its data and a one-line answer.

Two ways to understand the question, and the same safety for both:

* **Claude** (when configured): it receives the question and the *schema* (column names, roles, KPI
  definitions, the most frequent labels of each category column, the date range) — never rows — and
  returns a structured chart spec (JSON schema enforced by the API).
* **Rules**: a deterministic parser for the common phrasings (top N, X by Y, trends, shares, growth,
  forecasts, anomalies, distributions, correlations, "in <value>", "last 6 months" ...). It is used
  when Claude isn't configured, can't be reached, declines, or returns a spec that fails validation.

Either way the spec is checked by :func:`mlpilot.autobi.charts.validate_chart` (allow-listed columns,
aggregations and operators, a row cap, the model's mandatory filters) and run by the Polars query
engine. The answer sentence is computed from the result, not written by the model.
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import os
import re
import warnings

from . import charts as C
from . import geo as G
from .query import GRAINS, QueryError, date_bounds, plain
from .semantic import SemanticModel, tokens

DEFAULT_MODEL = "claude-opus-5-5"
SUGGESTIONS = ("Top products by revenue", "Revenue by region", "Monthly growth", "Detect anomalies",
               "Forecast next 3 months", "Customer segments")


def suggestions_for(model: SemanticModel, limit: int = 6) -> list[str]:
    """Example questions written from this data's own columns ("Loan Amount by City", "Average Credit Score by
    Defaulted"), so the first thing someone clicks on a loan dashboard isn't "Top products by revenue"."""
    measures = sorted(model.measures(), key=lambda c: c is not model.primary_measure)
    dims = sorted((c for c in model.dimensions() if c.members),
                  key=lambda c: (c.role != "geo", c.role == "target", len(c.members)))
    if not measures or not dims:
        return list(SUGGESTIONS)
    main = measures[0]

    def by(m, d):
        return f"{'Average ' if m.agg == 'mean' else ''}{m.label} by {d.label}"

    out = [by(main, dims[0])]
    many = next((d for d in dims[1:] if len(d.members) > 2), None)
    if many is not None:
        out.append(f"Top 5 {many.label} by {main.label}")
    target = next((c for c in dims if c.role == "target"), None)
    other = next((c for c in measures[1:] if c.agg == "mean"), None)
    if target is not None and other is not None:
        out.append(f"Average {other.label} by {target.label}")
    if model.time is not None:
        out += [f"{main.label} trend", "Forecast next 3 months", "Detect anomalies"]
    place = next((d for d in dims if d.role == "geo" and len(d.members) >= 2), None)
    if place is not None:
        out.append(f"Compare {place.members[0]} vs {place.members[1]}")
    for d in dims[1:]:
        if len(out) >= limit:
            break
        if by(main, d) not in out:
            out.append(by(main, d))
    return list(dict.fromkeys(out))[:limit]

_INTENT_WORD = re.compile(r"\b(daily|weekly|monthly|quarterly|yearly|annual|annually|top|best|share|growth|trend|"
                          r"target|goal|quota|spread|split|mix|forecast|outlook)\b")

_INTENTS = [
    # a chart named in the question wins
    ("map", r"\bmaps?\b|\bgeographic(?:al)?ly\b"),
    ("funnel", r"\bfunnel\b|\bconversion\b|\bdrop[- ]?offs?\b"),
    ("treemap", r"\btree ?map\b|\bhierarch\w*\b"),
    ("waterfall", r"\bwaterfall\b|\bbridge\b|\bwhat (?:drove|moved|changed)\b|\bdrivers? of\b|\bwhy did\b|"
                  r"\bcontribut\w+ to (?:the )?(?:change|growth|drop|decline|increase|fall|rise)\b"),
    ("bubble", r"\bbubbles?\b"),
    ("box", r"\bbox ?(?:plot|chart)s?\b|\bbox and whiskers?\b|\bwhiskers?\b|\b(?:spread|variation|variability) of\b.+\b(?:by|across|per|for each)\b"),
    ("grouped", r"\bgrouped\b|\bside[- ]by[- ]side\b|\bclustered\b"),
    ("combo", r"\bcombo\b|\bcombination chart\b|\bdual[- ]axis\b|\b(?:with|and|plus) (?:its |the )?(?:growth|% change|percent change)\b"),
    ("gauge", r"\bgauges?\b|\b(?:target|goal|quota)\b"),
    ("forecast", r"\b(forecast|predict|prediction|projection|project(?:ed)?|outlook)\b|\bnext \d+ (?:days?|weeks?|months?|quarters?|years?)\b"),
    ("anomalies", r"\b(anomal\w*|outliers?|unusual|spikes?|abnormal|strange)\b"),
    ("correlation", r"\b(correlat\w*|relationship|related|vs\.? .* scatter)\b"),
    ("distribution", r"\b(distribution|histogram|spread|how .* (?:are|is) spread)\b"),
    ("share", r"\b(share|breakdown|split|proportion|mix|composition|percentage of|contribution)\b"),
    ("growth", r"\b(growth|grow|growing|month over month|mom|yoy|year over year|change over)\b"),
    ("trend", r"\b(trend|over time|monthly|weekly|daily|quarterly|yearly|annual|per (?:day|week|month|quarter|year)|by (?:day|week|month|quarter|year)|timeline|history)\b"),
    ("top", r"\b(top|best|highest|largest|biggest|most|leading|bottom|worst|lowest|least|smallest)\b"),
    ("compare", r"\b(compare|comparison|versus|vs\.?)\b"),
    ("segment", r"\b(segments?|segmentation|cohorts?)\b"),
]
_GRAIN_WORDS = {"daily": "day", "day": "day", "days": "day", "weekly": "week", "week": "week", "weeks": "week",
                "monthly": "month", "month": "month", "months": "month", "quarterly": "quarter", "quarter": "quarter",
                "quarters": "quarter", "yearly": "year", "annual": "year", "annually": "year", "year": "year", "years": "year"}
_MEASURE_WORDS = {
    "revenue": "revenue", "sales": "revenue", "turnover": "revenue", "gmv": "revenue", "income": "revenue",
    "amount": "revenue", "earnings": "revenue", "orders": "orders", "order": "orders", "transactions": "orders",
    "purchases": "orders", "customers": "customers", "buyers": "customers", "clients": "customers", "users": "customers",
    "aov": "aov", "basket": "aov", "units": "quantity", "quantity": "quantity", "qty": "quantity", "volume": "quantity",
    "profit": "profit", "margin": "profit", "cost": "cost", "costs": "cost", "spend": "cost",
}
_DIM_WORDS = {"product": "product", "products": "product", "item": "product", "items": "product", "sku": "product",
              "skus": "product", "category": "category", "categories": "category", "segment": "segment",
              "segments": "segment", "channel": "channel", "channels": "channel", "customer": "customer_id",
              "customers": "customer_id", "region": "geo", "regions": "geo", "city": "geo", "cities": "geo",
              "state": "geo", "states": "geo", "country": "geo", "countries": "geo", "regional": "geo",
              "geographic": "geo", "geography": "geo", "location": "geo", "locations": "geo", "territory": "geo",
              "territories": "geo", "zone": "geo", "zones": "geo", "brand": "product", "brands": "product"}
_STOP = {"the", "a", "an", "of", "by", "per", "in", "for", "and", "to", "show", "me", "what", "which", "is", "are",
         "was", "were", "how", "much", "many", "with", "on", "my", "our", "each", "every", "all", "total", "give", "list",
         "chart", "plot", "graph", "please", "last", "this", "next", "top", "best", "over", "time", "vs", "versus"}


class Answer(dict):
    """``{"question", "chart", "data", "answer", "source", "intent", "warnings", "sql"}``."""


def llm_enabled() -> bool:
    """Claude is used when credentials are configured and the process isn't offline (``AC_OFFLINE=1``).
    ``AC_AUTOBI_LLM=0`` turns it off, ``=1`` forces it on (e.g. with an ``ant auth login`` profile)."""
    flag = os.environ.get("AC_AUTOBI_LLM")
    if flag is not None:
        return flag == "1"
    if os.environ.get("AC_LLM_URL"):          # a private LLM on the company's own server: works offline too
        return True
    if os.environ.get("AC_OFFLINE") == "1":
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# ---------------------------------------------------------------------------------------------------------
# rules
# ---------------------------------------------------------------------------------------------------------

def _match_column(word_tokens: list[str], cols, *, cutoff: float = 0.84):
    """The column whose name or label best matches a phrase (exact tokens first, then fuzzy)."""
    phrase = " ".join(word_tokens)
    best = None
    for c in cols:
        names = {" ".join(tokens(c.name)), c.label.lower()}
        if phrase in names:
            return c
        ct = set(tokens(c.name))
        overlap = len(ct & set(word_tokens)) / max(len(ct), 1)
        ratio = max(difflib.SequenceMatcher(None, phrase, n).ratio() for n in names)
        sc = max(overlap, ratio)
        if sc >= cutoff and (best is None or sc > best[0]):
            best = (sc, c)
    return best[1] if best else None


def _find_measure(q: str, words: list[str], model: SemanticModel) -> tuple[dict | None, str | None]:
    """A measure item for the question (a KPI when there is one), and the agg word used."""
    kpi_ids = {k.id for k in model.kpis}
    agg = None
    if re.search(r"\b(average|avg|mean)\b", q):
        agg = "mean"
    elif re.search(r"\bmedian\b", q):
        agg = "median"
    if re.search(r"\b(average order value|aov|basket size)\b", q) and "aov" in kpi_ids:
        return {"kpi": "aov"}, None
    # a measure column named in the question
    for c in model.measures():
        ct = tokens(c.name)
        if all(t in words for t in ct) or c.label.lower() in q:
            if agg and c.agg != agg:
                return {"column": c.name, "agg": agg}, agg
            k = next((k for k in model.kpis if k.column == c.name and k.agg == c.agg), None)
            return ({"kpi": k.id} if k else {"column": c.name, "agg": c.agg}), agg
    for w in words:
        b = _MEASURE_WORDS.get(w)
        if b is None:
            continue
        if b in kpi_ids:
            k = model.kpi(b)
            if agg and k.column and k.column != "*" and k.agg == "sum":
                return {"column": k.column, "agg": agg}, agg
            return {"kpi": b}, agg
        col = model.business(b)
        if col is not None and col.role == "measure":
            return {"column": col.name, "agg": agg or col.agg}, agg
    if re.search(r"\bhow many\b|\bcount\b|\bnumber of\b", q):
        return ({"kpi": "orders"} if "orders" in kpi_ids else {"column": "*", "agg": "count"}), "count"
    return None, agg


def _singular(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def plural(word: str) -> str:
    w = re.sub(r"\s+id$", "", word.lower())            # "customer id" -> "customers"
    if w.endswith("y") and len(w) > 2 and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w if w.endswith("s") else w + "s"


def _find_dimension(q: str, words: list[str], model: SemanticModel, *, exclude: set | None = None):
    exclude = exclude or set()
    sing = {_singular(w) for w in words} | set(words)
    dims = [c for c in model.columns.values() if c.role in ("dimension", "geo", "target", "identifier") and c.name not in exclude]
    # "by X" / "per X" / "across X" / "for each X" / "top N X" / "which X"
    for pat in (r"\b(?:by|per|across|for each|each|which|what)\s+([a-z][a-z0-9 _]{1,40})",
                r"\b(?:top|bottom|best|worst)\s+(?:\d+\s+)?([a-z][a-z0-9 _]{1,40})"):
        for m in re.finditer(pat, q):
            phrase = [w for w in tokens(m.group(1)) if w not in _STOP][:3]
            for n in range(len(phrase), 0, -1):
                c = _match_column(phrase[:n], dims)
                if c is None and phrase[:n] and phrase[0] in _DIM_WORDS:
                    c = _by_business(model, _DIM_WORDS[phrase[0]], exclude)
                if c is not None:
                    return c
    # a column all of whose name words are in the question ("customer segment"), longest name first
    for c in sorted(dims, key=lambda c: -len(tokens(c.name))):
        if c.role in ("dimension", "geo") and all(t in sing for t in tokens(c.name)):
            return c
    for w in words:
        if w in _DIM_WORDS:
            c = _by_business(model, _DIM_WORDS[w], exclude)
            if c is not None:
                return c
    return None


def _by_business(model: SemanticModel, meaning: str, exclude: set):
    if meaning == "geo":
        geos = sorted([c for c in model.by_role("geo") if c.name not in exclude], key=lambda c: c.distinct)
        return geos[0] if geos else None
    c = model.business(meaning)
    return c if c is not None and c.name not in exclude else None


def _find_filters(q: str, model: SemanticModel, skip: set) -> list[dict]:
    out = []
    # words that name a measure aren't filter values ("average order VALUE" is not the "Value" segment)
    for phrase in sorted({"average order value", "order value", "basket size"} | {k.label.lower() for k in model.kpis}
                         | {c.label.lower() for c in model.measures()}, key=len, reverse=True):
        q = q.replace(phrase, " ")
    for c in model.columns.values():
        if c.role not in ("dimension", "geo", "target") or c.name in skip or not c.members:
            continue
        hits = [m for m in c.members if isinstance(m, str) and len(m) >= 3
                and re.search(r"(?<![a-z0-9])" + re.escape(m.lower()) + r"(?![a-z0-9])", q)]
        if hits:
            out.append({"column": c.name, "op": "in" if len(hits) > 1 else "eq", "value": hits if len(hits) > 1 else hits[0]})
    return out


def _find_time(q: str, model: SemanticModel) -> dict | None:
    if model.time is None:
        return None
    m = re.search(r"\b(?:last|past|previous)\s+(\d+)\s+(day|week|month|quarter|year)s?\b", q)
    if m:
        return {"last": int(m.group(1)), "unit": m.group(2)}
    if re.search(r"\b(this year|ytd|year to date)\b", q):
        return {"period": "ytd"}
    if re.search(r"\b(this quarter|qtd)\b", q):
        return {"period": "qtd"}
    if re.search(r"\b(this month|mtd)\b", q):
        return {"period": "mtd"}
    m = re.search(r"\b(?:last|past|previous)\s+(day|week|month|quarter|year)\b", q)
    if m:
        return {"last": 1, "unit": m.group(1)}
    m = re.search(r"\b(?:in|during|for)\s+(20\d\d|19\d\d)\b", q)
    if m:
        y = m.group(1)
        return {"start": f"{y}-01-01", "end": f"{y}-12-31"}
    return None


_SCALE = {"crore": 1e7, "crores": 1e7, "cr": 1e7, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5, "l": 1e5,
          "k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}
_NUM = r"(?:₹|rs\.?|inr|\$|usd|€|eur|£|gbp)?\s*(\d[\d,]*(?:\.\d+)?)\s*(%|crores?|cr|lakhs?|lacs?|l|k|thousand|mn|m|million|bn|b|billion)?\b"


def _target(q: str) -> float | None:
    """The number in "against a target of ₹7 crore", "goal 3,000 orders", "a 70 lakh target", "5% target"."""
    m = re.search(r"\b(?:target|goal|quota)\s*(?:of|is|at|=|:)?\s*" + _NUM, q) or \
        re.search(_NUM + r"\s*(?:\w+\s+)?(?:target|goal|quota)\b", q)
    if not m:
        return None
    v = float(m.group(1).replace(",", ""))
    unit = (m.group(2) or "").lower()
    return v / 100 if unit == "%" else v * _SCALE.get(unit, 1)


def _all_measures(q: str, words: list[str], model: SemanticModel) -> list[dict]:
    """Every measure the question names, in the order it names them (KPIs where there are)."""
    kpi_ids = {k.id for k in model.kpis}
    found: list[tuple[int, dict]] = []
    for c in model.measures():
        pos = q.find(c.label.lower()) if c.label.lower() in q else (
            q.find(tokens(c.name)[0]) if all(t in words for t in tokens(c.name)) else -1)
        if pos >= 0:
            k = next((k for k in model.kpis if k.column == c.name and k.agg == c.agg), None)
            found.append((pos, {"kpi": k.id} if k else {"column": c.name, "agg": c.agg}))
    if re.search(r"\b(average order value|aov|basket size)\b", q) and "aov" in kpi_ids:
        found.append((re.search(r"\b(average order value|aov|basket size)\b", q).start(), {"kpi": "aov"}))
    for mt in re.finditer(r"[a-z]+", q):
        b = _MEASURE_WORDS.get(mt.group(0))
        if b in kpi_ids and not (b == "orders" and "aov" in [x[1].get("kpi") for x in found]
                                 and "order value" in q[max(0, mt.start() - 8):mt.end() + 7]):
            found.append((mt.start(), {"kpi": b}))
    out: list[dict] = []
    for _, m in sorted(found, key=lambda x: x[0]):
        if m not in out:
            out.append(m)
    return out


def _parse_chart_named(intent: str, q: str, words: list[str], model: SemanticModel, m: dict, measure, m_label: str,
                       n: int | None, grain: str | None) -> dict:
    """Questions that name a chart: a map, funnel, treemap, waterfall, bubble, box plot, grouped bar, combo or gauge."""
    t = model.time
    if intent == "map":
        dim = _find_dimension(q, words, model)
        geos = [c for c in model.by_role("geo")]
        if dim is None or dim.role != "geo":
            dim = next((g for g in geos if G.mappable(g)), geos[0] if geos else None)
        if dim is None:
            raise QueryError("The data has no place column (city, state, region or country) to map")
        if not G.mappable(dim):
            return {"type": "geo", "title": f"{m_label} by {dim.label.lower()}",
                    "query": {"measures": [m], "dimensions": [{"column": dim.name}], "limit": 30}}
        return {"type": "map", "title": f"{m_label} by {dim.label.lower()}", "w": 2,
                "query": {"measures": [m], "dimensions": [{"column": dim.name}], "limit": 100}}
    if intent == "funnel":
        named = _all_measures(q, words, model)
        if len(named) >= 2 and not re.search(r"\b(by|per|across)\b", q):
            from .query import _measure_name
            return {"type": "funnel", "title": "Funnel: " + " → ".join(_measure_name(x, model).replace("Total ", "") for x in named),
                    "query": {"measures": named}}
        dim = _find_dimension(q, words, model)
        if dim is None or dim.role in ("identifier", "time") or (dim.distinct or 0) > 20:
            dim = model.business("stage")             # "customers by stage" names a measure, not the steps
        if dim is None:
            raise QueryError("A funnel needs a stage column (stage, step, phase) or the counts of each step, "
                             "e.g. 'funnel of visits, carts and orders'")
        cnt = measure or next(({"kpi": k.id} for k in model.kpis if k.id == "customers"), None) or {"column": "*", "agg": "count"}
        from .query import _measure_name
        default = measure is None                          # counted the usual way (customers, else rows): no need to say so
        return {"type": "funnel", "title": f"{dim.label} funnel" + ("" if default else f" ({_measure_name(cnt, model).replace('Total ', '').lower()})"),
                "query": {"measures": [cnt], "dimensions": [{"column": dim.name}], "limit": 12}}
    if intent == "treemap":
        if not C.additive(m, model):
            raise QueryError("A treemap shows parts of a whole, so it needs a measure that adds up (a sum or a count)")
        d1 = _find_dimension(q, words, model)
        if d1 is not None and d1.role == "time":
            d1 = None
        d2 = _find_dimension(q, words, model, exclude={d1.name}) if d1 is not None and re.search(r"\b(and|&|then|within|inside)\b", q) else None
        cat, prod = model.business("category"), model.business("product")
        if d1 is not None and d2 is not None:
            pos = lambda c: min((i for i in (q.find(c.label.lower()), q.find(c.name.replace("_", " "))) if i >= 0), default=99)  # noqa: E731
            if pos(d2) < pos(d1):
                d1, d2 = d2, d1                          # the outer grouping is the one named first
        if d1 is None:
            d1, d2 = (cat, prod) if cat is not None and prod is not None else (cat or prod, None)
        elif d2 is None and d1 is cat and prod is not None:
            d2 = prod
        if d1 is None:
            raise QueryError("A treemap needs a category to split by")
        dims = [{"column": d1.name}] + ([{"column": d2.name}] if d2 is not None and d2.role != "time" else [])
        return {"type": "treemap", "w": 2, "title": f"{m_label} by {d1.label.lower()}" + (f" and {d2.label.lower()}" if len(dims) > 1 else ""),
                "query": {"measures": [m], "dimensions": dims, "limit": 80}}
    if intent == "waterfall":
        if t is None:
            raise QueryError("A waterfall compares two periods, and the data has no date column")
        if not C.additive(m, model):
            raise QueryError("A waterfall needs a measure that adds up (a sum or a count)")
        dim = _find_dimension(q, words, model)
        if dim is None or dim.role in ("time", "identifier"):
            dim = model.business("category") or next((c for c in model.dimensions() if c.role in ("dimension", "geo")
                                                       and 2 <= c.distinct <= 30), None)
        if dim is None:
            raise QueryError("A waterfall needs a category to split the change by")
        return {"type": "waterfall", "kind": "waterfall", "w": 2, "title": f"What moved {m_label.lower()}: by {dim.label.lower()}",
                "query": {"measures": [m], "dimensions": [{"column": dim.name}]}, "limit": n or 8}
    if intent == "bubble":
        dim = _find_dimension(q, words, model) or model.business("product") or next(
            (c for c in model.dimensions() if c.role in ("dimension", "geo") and c.distinct >= 3), None)
        if dim is None:
            raise QueryError("A bubble chart needs a category to place: e.g. 'bubble chart of products'")
        named = _all_measures(q, words, model)
        kids = {k.id for k in model.kpis}
        defaults = ([{"kpi": "orders"}, {"kpi": "aov"}] if {"orders", "aov"} <= kids else []) + [m] +             [{"column": c.name, "agg": c.agg} for c in model.measures()]
        ms = list(named)
        for x in defaults:
            if len(ms) >= 3:
                break
            if x not in ms:
                ms.append(x)
        if len(ms) < 3:
            raise QueryError("A bubble chart needs three measures (x, y and size)")
        from .query import _measure_name
        lab = [_measure_name(x, model).replace("Total ", "") for x in ms[:3]]
        return {"type": "bubble", "kind": "bubble", "title": f"{plural(dim.label).capitalize()}: {lab[0].lower()} vs {lab[1].lower()} (size: {lab[2].lower()})",
                "query": {"measures": ms[:3], "dimensions": [{"column": dim.name}], "limit": n or 30}}
    if intent == "box":
        col = model.column(m["column"]) if "column" in m and m["column"] != "*" else (
            model.column(model.kpi(m["kpi"]).column) if "kpi" in m and model.kpi(m["kpi"]).column not in (None, "*") else model.primary_measure)
        if col is None:
            raise QueryError("There's no numeric column to show the spread of")
        dim = _find_dimension(q, words, model)
        if dim is not None and dim.role == "identifier":
            dim = None
        return {"type": "box", "kind": "box", "title": f"{col.label} spread" + (f" by {dim.label.lower()}" if dim is not None else ""),
                "column": col.name, **({"by": dim.name} if dim is not None else {})}
    if intent == "grouped":
        dim = _find_dimension(q, words, model)
        dim2 = _find_dimension(q, words, model, exclude={dim.name}) if dim is not None else None
        if dim is None or dim2 is None:
            raise QueryError("A grouped bar needs two groupings, e.g. 'revenue by region and channel, side by side'")
        pos = lambda c: min((i for i in (q.find(c.label.lower()), q.find(c.name.replace("_", " "))) if i >= 0), default=99)  # noqa: E731
        if pos(dim2) < pos(dim):
            dim, dim2 = dim2, dim
        return {"type": "grouped_bar", "title": f"{m_label} by {dim.label.lower()} and {dim2.label.lower()}",
                "query": {"measures": [m], "dimensions": [{"column": dim.name}, {"column": dim2.name}]}}
    if intent == "combo":
        named = _all_measures(q, words, model)
        dim = _find_dimension(q, words, model)
        if dim is None or dim.role == "time":
            if t is None:
                raise QueryError("A combo chart over time needs a date column; name a category instead, e.g. 'revenue and orders by region'")
            d = {"column": t.name, "grain": grain or "month"}
        else:
            d = {"column": dim.name}
        if len(named) >= 2:
            from .query import _measure_name
            a, b = (_measure_name(x, model).replace("Total ", "") for x in named[:2])
            return {"type": "combo", "w": 2, "title": f"{a} and {b.lower()}", "query": {"measures": named[:2], "dimensions": [d]}}
        return {"type": "combo", "w": 2, "title": f"{m_label} and growth", "query": {"measures": [m], "dimensions": [d], "derive": ["growth"]}}
    # gauge
    target = _target(q)
    base = m_label
    return {"type": "gauge", "title": f"{base} against " + ("target" if target is not None or ("kpi" in m and model.kpi(m["kpi"]).target)
                                                            else "the previous period"),
            "query": {"measures": [m]}, **({"target": target} if target is not None else {})}


def parse(question: str, model: SemanticModel, df=None) -> dict:
    """The rule parser: question -> chart dict (not yet validated)."""
    q = " ".join(question.lower().replace("’", "'").split())
    words = tokens(q)
    # a column named with an intent word ("Monthly Income", "Top Speed", "Market Share") is the column, not the
    # intent: "monthly income by city" groups by city ("monthly income trend" is still a trend)
    qi = q
    for c in sorted(model.columns.values(), key=lambda c: -len(c.label)):
        for lab in {c.label.lower(), c.name.lower(), c.name.lower().replace("_", " ")}:
            if len(lab) > 3 and " " in lab.replace("_", " ") and lab in qi and _INTENT_WORD.search(lab.replace("_", " ")):
                qi = qi.replace(lab, " ")
    intent = next((name for name, pat in _INTENTS if re.search(pat, qi)), None)
    if intent == "gauge" and not re.search(r"\bgauge", q) and any(c in model for c in ("target", "goal", "quota")):
        intent = next((name for name, pat in _INTENTS[9:] if re.search(pat, q)), None)  # "target" is a column here
    named_measures = sorted((c for c in model.measures() if all(w in words for w in tokens(c.name)) or c.label.lower() in q),
                            key=lambda c: q.find(c.label.lower()) if c.label.lower() in q else q.find(tokens(c.name)[0]))
    if intent == "compare" and len(named_measures) == 2 and re.search(r"\b(vs\.?|versus|against)\b", q):
        intent = "correlation"                   # "revenue vs quantity": two measures against each other
    measure, _ = _find_measure(q, words, model)
    p = model.primary_measure
    default_m = None
    if p is not None:
        k = next((k for k in model.kpis if k.column == p.name and k.agg == p.agg), None)
        default_m = {"kpi": k.id} if k else {"column": p.name, "agg": p.agg}
    if measure is None and re.search(r"\bsegment", q) and "customers" in {k.id for k in model.kpis}:
        measure = {"kpi": "customers"}
    m = measure or default_m or {"column": "*", "agg": "count"}
    t = model.time
    grain = next((_GRAIN_WORDS[w] for w in tokens(qi) if w in _GRAIN_WORDS and re.search(
        r"\b(daily|weekly|monthly|quarterly|yearly|annual|annually|by (day|week|month|quarter|year)|per (day|week|month|quarter|year))\b", qi)), None)
    tr = _find_time(q, model)
    compare_filter = None
    n_match = re.search(r"\b(?:top|bottom|best|worst|first|last)\s+(\d{1,3})\b", q)
    n = int(n_match.group(1)) if n_match and not re.search(r"\b(?:last|past)\s+\d+\s+(day|week|month|quarter|year)", q) else None
    from .query import _measure_name
    m_label = _measure_name(m, model).replace("Total ", "")
    chart: dict

    if intent in ("map", "funnel", "treemap", "waterfall", "bubble", "box", "grouped", "combo", "gauge"):
        chart = _parse_chart_named(intent, q, words, model, m, measure, m_label, n, grain)
    elif intent == "forecast":
        if t is None:
            raise QueryError("The data has no date column to forecast over")
        h = re.search(r"\bnext\s+(\d+)\s+(day|week|month|quarter|year)s?", q)
        horizon = int(h.group(1)) if h else 3
        g = (h.group(2) if h else None) or grain or "month"
        chart = {"type": "forecast", "kind": "forecast", "title": f"{m_label} forecast: next {horizon} {g}s", "w": 2,
                 "query": {"measures": [m], "dimensions": [{"column": t.name, "grain": g}]}, "horizon": min(horizon, 24)}
    elif intent == "anomalies":
        if t is None:
            raise QueryError("The data has no date column to look for unusual days in")
        chart = {"type": "anomalies", "kind": "anomalies", "title": f"Unusual {(grain or 'day')}s in {m_label.lower()}", "w": 2,
                 "query": {"measures": [m], "dimensions": [{"column": t.name, "grain": grain or "day"}]}}
    elif intent == "correlation":
        named = named_measures
        if len(named) == 2:
            chart = {"type": "scatter", "kind": "scatter", "title": f"{named[0].label} vs {named[1].label}", "x": named[0].name, "y": named[1].name}
        else:
            cols = [c.name for c in model.measures()][:10]
            if len(cols) < 2:
                raise QueryError("A correlation needs at least two numeric columns")
            chart = {"type": "heatmap", "kind": "correlation", "title": "Correlation between measures", "columns": cols}
    elif intent == "distribution":
        col = model.column(m["column"]) if "column" in m and m["column"] != "*" else (
            model.column(model.kpi(m["kpi"]).column) if "kpi" in m and model.kpi(m["kpi"]).column not in (None, "*") else p)
        if col is None:
            raise QueryError("There's no numeric column to show a distribution of")
        chart = {"type": "histogram", "kind": "histogram", "title": f"Distribution of {col.label.lower()}", "column": col.name, "bins": 20}
        by = _find_dimension(q, words, model) if re.search(r"\b(by|across|per|for each|in each)\b", q) else None
        if by is not None and by.role not in ("identifier", "time"):     # "distribution of revenue by category": a box plot
            chart = {"type": "box", "kind": "box", "title": f"{col.label} spread by {by.label.lower()}", "column": col.name, "by": by.name}
    else:
        dim = _find_dimension(q, words, model)
        if intent == "segment" and dim is None:
            dim = model.business("segment")
        if dim is None:                     # "compare Online vs Store": the column of the values named
            multi = [f for f in _find_filters(q, model, set()) if f["op"] == "in"]
            if multi:
                dim = model.column(multi[0]["column"])
                compare_filter = multi[0]
        if intent in ("trend", "growth") or (dim is None and grain and t is not None):
            if t is None:
                raise QueryError("The data has no date column, so there's no trend to show")
            dims = [{"column": t.name, "grain": grain or ("month" if intent == "growth" else "auto")}]
            title = f"{'Monthly ' if (grain or 'month') == 'month' and intent == 'growth' else ''}{m_label} {'growth' if intent == 'growth' else 'trend'}"
            if dim is not None and dim.role != "identifier" and dim.distinct <= 12:
                dims.append({"column": dim.name})
                title = f"{m_label} by {dim.label.lower()} over time"
            chart = {"type": "line", "title": title, "w": 2, "query": {"measures": [m], "dimensions": dims}}
            named = _all_measures(q, words, model)
            if len(dims) == 1 and len(named) >= 2:          # "revenue and orders by month": bars and a line
                a, b = (_measure_name(x, model).replace("Total ", "") for x in named[:2])
                chart = {"type": "combo", "title": f"{a} and {b.lower()} {'trend' if not grain else 'by ' + grain}", "w": 2,
                         "query": {"measures": named[:2], "dimensions": dims}}
            if intent == "growth" and len(dims) == 1 and chart["type"] != "combo":
                chart["query"]["derive"] = ["growth"]
                chart["type"] = "bar"
        elif dim is not None:
            bottom = bool(re.search(r"\b(bottom|worst|lowest|least|smallest)\b", q))
            if intent == "share" or (intent == "segment"):
                chart = {"type": "donut", "title": f"{m_label} by {dim.label.lower()}",
                         "query": {"measures": [m], "dimensions": [{"column": dim.name}], "limit": n or 6,
                                   "others": C.additive(m, model)}}
                if not C.additive(m, model):
                    chart["type"] = "bar"
            elif intent == "top" or n:
                k = n or (5 if dim.distinct > 5 else dim.distinct)
                name = m_label.replace("Total ", "")
                chart = {"type": "hbar", "title": f"{'Bottom' if bottom else 'Top'} {k} {plural(dim.label)} by {name.lower()}",
                         "query": {"measures": [m], "dimensions": [{"column": dim.name}], "limit": k}}
                if bottom:
                    chart["query"]["sort"] = {"by": "__m__", "desc": False}
            else:
                chart = {"type": "geo" if dim.role == "geo" else "bar", "title": f"{m_label} by {dim.label.lower()}",
                         "query": {"measures": [m], "dimensions": [{"column": dim.name}], "limit": 20 if dim.distinct > 20 else dim.distinct or 20}}
                dim2 = _find_dimension(q, words, model, exclude={dim.name}) if re.search(r"\b(and|&)\b", q) else None
                if dim2 is not None and dim2.role != "identifier" and dim2.distinct <= 12 and dim.distinct <= 50:
                    pos = lambda c: min((i for i in (q.find(c.label.lower()), q.find(c.name.replace("_", " "))) if i >= 0), default=99)  # noqa: E731
                    if pos(dim2) < pos(dim) and dim.distinct <= 12:
                        dim, dim2 = dim2, dim                # in the order the question names them
                    chart = {"type": "stacked_bar", "title": f"{m_label} by {dim.label.lower()} and {dim2.label.lower()}",
                             "query": {"measures": [m], "dimensions": [{"column": dim.name}, {"column": dim2.name}]}}
        elif measure is not None:
            chart = {"type": "kpi", "title": m_label, "query": {"measures": [m]}}
        else:
            raise QueryError("I couldn't tell what to measure or group by. Try e.g. 'revenue by region' or 'top 5 products'.")
    if "query" in chart:
        dims_used = {d["column"] for d in chart["query"].get("dimensions", [])}
        fl = _find_filters(q, model, dims_used) + ([compare_filter] if compare_filter else [])
        if fl:
            chart["query"]["filters"] = fl
            chart["title"] += " (" + ", ".join(str(f["value"]) if f["op"] == "eq" else " / ".join(f["value"]) for f in fl) + ")"
        if tr is not None and chart.get("kind") != "forecast":
            chart["query"]["time_range"] = tr
            chart["pinned"] = True
        if chart["query"].get("sort", {}).get("by") == "__m__":
            from .query import _measure_name
            chart["query"]["sort"]["by"] = _measure_name(m, model)
    chart["intent"] = intent or ("breakdown" if "query" in chart and chart["query"].get("dimensions") else "kpi")
    return chart


# ---------------------------------------------------------------------------------------------------------
# Claude
# ---------------------------------------------------------------------------------------------------------

_SYSTEM = """You turn a business question about one table into a chart specification for a BI tool.
Use ONLY the columns and KPI ids listed in the schema. Never invent columns, values or numbers.
Prefer a KPI ("kpi:<id>") over a raw column when one matches, so numbers agree with the dashboard.
Choose the chart: trend over time -> line; ranking -> hbar; share of a whole -> donut; comparison across a category -> bar;
one number -> kpi; one number against a goal -> gauge (put the goal in target); spread of one measure -> histogram, or box
when it is split by a category (put the category in dimensions); several measures moving together -> heatmap (correlation);
future values -> forecast; unusual days -> anomalies; places (cities, states, countries) -> map; steps of a process -> funnel;
parts inside parts (category then product) -> treemap with two dimensions; what changed between two periods and why ->
waterfall with one category; two groupings side by side -> grouped_bar; a measure with its growth, or two measures with
different scales -> combo; three measures per member (x, y, size) -> bubble with exactly three measures.
Use "auto" grain unless the question names one. Filters use exact values from the listed members.
If the question can't be answered from this table, set intent to "unanswerable" and explain why in explanation."""

_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["intent", "chart_type", "title", "measures", "dimensions", "filters", "time_range", "limit", "sort",
                 "horizon", "target", "explanation"],
    "properties": {
        "intent": {"type": "string", "enum": ["trend", "growth", "top", "share", "compare", "breakdown", "distribution",
                                              "correlation", "forecast", "anomalies", "kpi", "unanswerable"]},
        "chart_type": {"type": "string", "enum": ["line", "area", "bar", "hbar", "donut", "table", "kpi", "stacked_bar",
                                                  "geo", "histogram", "heatmap", "scatter", "forecast", "anomalies", "map",
                                                  "funnel", "treemap", "waterfall", "grouped_bar", "combo", "gauge", "box",
                                                  "bubble"]},
        "title": {"type": "string"},
        "measures": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["ref", "agg"],
            "properties": {"ref": {"type": "string", "description": "kpi:<id>, a column name, or * to count rows"},
                           "agg": {"type": "string", "enum": ["default", "sum", "mean", "median", "min", "max", "count",
                                                              "count_distinct"]}}}},
        "dimensions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["column", "grain"],
            "properties": {"column": {"type": "string"},
                           "grain": {"type": "string", "enum": ["none", "auto", "day", "week", "month", "quarter", "year"]}}}},
        "filters": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["column", "op", "values"],
            "properties": {"column": {"type": "string"},
                           "op": {"type": "string", "enum": ["eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "between", "contains"]},
                           "values": {"type": "array", "items": {"type": "string"}}}}},
        "time_range": {"type": "object", "additionalProperties": False, "required": ["kind", "last", "unit", "period", "start", "end"],
                       "properties": {"kind": {"type": "string", "enum": ["none", "last", "period", "between"]},
                                      "last": {"type": "integer"},
                                      "unit": {"type": "string", "enum": ["day", "week", "month", "quarter", "year"]},
                                      "period": {"type": "string", "enum": ["all", "7d", "30d", "90d", "6m", "12m", "ytd", "qtd", "mtd"]},
                                      "start": {"type": "string"}, "end": {"type": "string"}}},
        "limit": {"type": "integer"},
        "sort": {"type": "string", "enum": ["default", "desc", "asc"]},
        "horizon": {"type": "integer"},
        "target": {"type": "number", "description": "a gauge's goal in the measure's units; 0 when there is none"},
        "explanation": {"type": "string"},
    },
}


def schema_context(model: SemanticModel, df=None, *, max_members: int = 30) -> dict:
    """What Claude is told about the table: names, roles and labels of columns, KPI definitions, category labels
    (the most frequent ``max_members``) and the date range. No rows."""
    ctx = {"columns": [{"name": c.name, "label": c.label, "role": c.role, "business": c.business, "default_agg": c.agg,
                        **({"members": [str(m) for m in c.members[:max_members]]} if c.role in ("dimension", "geo", "target") else {})}
                       for c in model.columns.values() if c.role != "text"],
           "kpis": [{"id": k.id, "label": k.label, "definition": (f"{k.agg}({k.column})" if k.agg != "ratio"
                                                                   else f"{k.numerator} / {k.denominator}")} for k in model.kpis]}
    if model.time is not None and df is not None:
        lo, hi = date_bounds(model.prepare(df), model.time.name)
        ctx["date_range"] = {"column": model.time.name, "from": str(lo), "to": str(hi)}
    return ctx


def _from_llm(out: dict, model: SemanticModel) -> dict:
    """Claude's structured answer -> our chart dict (validated afterwards like any other)."""
    if out["intent"] == "unanswerable":
        raise QueryError(out.get("explanation") or "The question can't be answered from this data")
    measures = []
    for m in out["measures"]:
        ref = m["ref"]
        if ref.startswith("kpi:"):
            measures.append({"kpi": ref[4:]})
        elif ref == "*":
            measures.append({"column": "*", "agg": "count"})
        else:
            col = model.column(ref) if ref in model else None
            if col is None:
                raise QueryError(f"Unknown column {ref!r}")
            measures.append({"column": ref, "agg": col.agg if m["agg"] == "default" else m["agg"]})
    dims = [{"column": d["column"], **({"grain": d["grain"]} if d["grain"] != "none" else {})} for d in out["dimensions"]]
    for c in [d["column"] for d in dims] + [f["column"] for f in out["filters"]]:
        if c not in model:
            raise QueryError(f"Unknown column {c!r}")
    filters = []
    for f in out["filters"]:
        vals = f["values"]
        if f["op"] in ("in", "not_in", "between"):
            filters.append({"column": f["column"], "op": f["op"], "value": vals})
        else:
            filters.append({"column": f["column"], "op": f["op"], "value": vals[0] if vals else None})
    tr = out["time_range"]
    time_range = None
    if tr["kind"] == "last":
        time_range = {"last": tr["last"], "unit": tr["unit"]}
    elif tr["kind"] == "period":
        time_range = {"period": tr["period"]}
    elif tr["kind"] == "between":
        time_range = {k: tr[k] for k in ("start", "end") if tr.get(k)}
    ctype = out["chart_type"]
    t = model.time
    m0 = measures[0] if measures else None
    if ctype == "forecast":
        if t is None or m0 is None:
            raise QueryError("A forecast needs a measure and a date column")
        g = next((d.get("grain") for d in dims if d["column"] == t.name and d.get("grain") not in (None, "auto")), "month")
        return {"type": "forecast", "kind": "forecast", "title": out["title"], "w": 2, "horizon": max(1, min(out["horizon"] or 3, 24)),
                "query": {"measures": [m0], "dimensions": [{"column": t.name, "grain": g}], **({"filters": filters} if filters else {})}}
    if ctype == "anomalies":
        if t is None or m0 is None:
            raise QueryError("Anomaly detection needs a measure and a date column")
        return {"type": "anomalies", "kind": "anomalies", "title": out["title"], "w": 2,
                "query": {"measures": [m0], "dimensions": [{"column": t.name, "grain": "day"}], **({"filters": filters} if filters else {}),
                          **({"time_range": time_range} if time_range else {})}}
    if ctype == "histogram":
        col = m0.get("column") if m0 and "column" in m0 else (model.kpi(m0["kpi"]).column if m0 else None)
        return {"type": "histogram", "kind": "histogram", "title": out["title"], "column": col, "bins": 20}
    if ctype == "box":
        col = m0.get("column") if m0 and "column" in m0 else (model.kpi(m0["kpi"]).column if m0 else None)
        by = next((d["column"] for d in dims if model.column(d["column"]).role != "time"), None)
        return {"type": "box", "kind": "box", "title": out["title"], "column": col, **({"by": by} if by else {}),
                **({"filters": filters} if filters else {})}
    if ctype in ("waterfall", "bubble"):
        q = {"measures": measures[:3] if ctype == "bubble" else measures[:1], "dimensions": dims[:1],
             **({"filters": filters} if filters else {}), **({"time_range": time_range} if time_range else {})}
        ch = {"type": ctype, "kind": ctype, "title": out["title"], "w": 2 if ctype == "waterfall" else 1, "query": q}
        if out["limit"] and out["limit"] > 0:
            ch["limit"] = min(out["limit"], 30 if ctype == "bubble" else 20)
        return ch
    if ctype in ("heatmap", "scatter") and out["intent"] == "correlation":
        cols = [m["column"] for m in measures if "column" in m and m["column"] != "*"] or [c.name for c in model.measures()][:10]
        if ctype == "scatter" and len(cols) == 2:
            return {"type": "scatter", "kind": "scatter", "title": out["title"], "x": cols[0], "y": cols[1]}
        return {"type": "heatmap", "kind": "correlation", "title": out["title"], "columns": cols}
    q: dict = {"measures": measures, "dimensions": dims}
    if filters:
        q["filters"] = filters
    if time_range:
        q["time_range"] = time_range
    if dims and out["limit"] and out["limit"] > 0:
        q["limit"] = min(out["limit"], 5000)
    if out["sort"] in ("asc", "desc") and measures:
        from .query import _measure_name
        q["sort"] = {"by": _measure_name(measures[0], model), "desc": out["sort"] == "desc"}
    if out["intent"] == "growth" and dims and model.column(dims[0]["column"]).role == "time":
        q["derive"] = ["growth"]
    chart = {"type": ctype, "title": out["title"], "query": q, "w": 2 if ctype in ("line", "area", "map", "treemap", "combo") else 1}
    if ctype == "gauge" and out.get("target"):
        chart["target"] = float(out["target"])
    if time_range:
        chart["pinned"] = True
    if ctype not in C.compatible_types(chart, model):
        chart["type"] = C.compatible_types(chart, model)[0]
    return chart


def parse_llm(question: str, model: SemanticModel, df=None, *, client=None, llm_model: str = DEFAULT_MODEL) -> tuple:
    """Ask Claude (or the private LLM when ``AC_LLM_URL`` is set) for a chart spec. Returns ``(chart, source,
    explanation)``; raises on any failure."""
    ctx = schema_context(model, df)
    prompt = ("<schema>\n" + json.dumps(ctx, default=str) + "\n</schema>\n\n<question>\n" + question[:500] + "\n</question>")
    if client is None and os.environ.get("AC_LLM_URL"):
        from .. import llm as private_llm
        out = private_llm.complete_json(_SYSTEM, prompt, _SCHEMA)
        chart = _from_llm(out, model)
        chart["intent"] = out["intent"]
        return chart, f"llm:private:{private_llm.settings()['model'] or 'default'}", out.get("explanation", "")
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model=llm_model, max_tokens=4000, system=_SYSTEM, messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _SCHEMA}},
        # if the model declines, the API retries on a fallback model in the same call
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the model declined the request")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("the response was cut off")
    text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
    out = json.loads(text)
    chart = _from_llm(out, model)
    chart["intent"] = out["intent"]
    return chart, f"llm:{getattr(response, 'model', llm_model)}", out.get("explanation", "")


# ---------------------------------------------------------------------------------------------------------
# the answer
# ---------------------------------------------------------------------------------------------------------

def _when(v, grain: str | None) -> str:
    """A period for people: 'Jun 2026', '06 Jun 2026', 'Q2 2026', 'week of 01 Jun 2026'."""
    s = str(v)[:10]
    try:
        d = dt.date.fromisoformat(s)
    except ValueError:
        return s
    if grain == "month":
        return d.strftime("%b %Y")
    if grain == "quarter":
        return f"Q{(d.month - 1) // 3 + 1} {d.year}"
    if grain == "year":
        return str(d.year)
    if grain == "week":
        return "week of " + d.strftime("%d %b %Y")
    return d.strftime("%d %b %Y")


def _grain_of(chart: dict, data: dict) -> str | None:
    g = data.get("grain") or (data.get("meta") or {}).get("grain")
    if g:
        return g
    for dmn in (chart.get("query") or {}).get("dimensions") or []:
        if isinstance(dmn, dict) and dmn.get("grain") not in (None, "auto"):
            return dmn["grain"]
    return chart.get("grain") if chart.get("grain") not in (None, "auto") else None


def _sentence(chart: dict, data: dict, model: SemanticModel) -> str:
    rows, cols = data.get("rows") or [], data.get("columns") or []
    if data.get("error"):
        return data["error"]
    if not rows:
        return "No rows match this question."
    kind = chart.get("kind", "query")
    fmt = model.fmt
    if kind == "forecast":
        fut = [r for r in rows if r["actual"] is None]
        f = cols[1]["format"]
        meta = data.get("meta", {})
        err = f" Over the last {meta['backtest_points']} periods it was off by {meta['backtest_mape'] * 100:.0f}% on average." \
            if meta.get("backtest_mape") is not None else ""
        return ("Next " + ", ".join(f"{_when(r['period'], _grain_of(chart, data))}: {fmt(r['forecast'], f)}" for r in fut) +
                f" ({meta.get('method', 'forecast')}; 95% ranges on the chart).{err}")
    if kind == "anomalies":
        hits = sorted([r for r in rows if r["anomaly"]], key=lambda r: -abs(r["z"]))
        if not hits:
            return f"No unusual {'days' if len(rows) > 60 else 'periods'} in {len(rows)} periods (|z| < {chart.get('threshold', 3.5)})."
        h = hits[0]
        f = cols[1]["format"]
        return (f"{len(hits)} unusual period{'s' if len(hits) > 1 else ''}. The largest: {_when(h['period'], _grain_of(chart, data))} "
                f"at {fmt(h['value'], f)} "
                f"against a typical {fmt(h['expected'], f)}.")
    if kind == "histogram":
        meta = data.get("meta", {})
        c = model.column(chart["column"])
        return f"{meta.get('n', 0):,} values; median {fmt(meta.get('median'), c.format)}, mean {fmt(meta.get('mean'), c.format)}."
    if kind == "correlation":
        pairs = [r for r in rows if r["x"] < r["y"] and r["r"] is not None]
        if not pairs:
            return "Not enough data to measure correlations."
        b = max(pairs, key=lambda r: abs(r["r"]))
        return f"Strongest relationship: {b['x']} and {b['y']} (r = {b['r']:.2f}). Correlation isn't causation."
    if kind == "scatter":
        return f"{data.get('meta', {}).get('n', len(rows)):,} points" + (" (1,000 sampled)." if data.get("meta", {}).get("sampled") else ".")
    if kind == "waterfall":
        meta, f = data.get("meta", {}), cols[1]["format"]
        first, last = rows[0], rows[-1]
        pct = meta.get("change_pct")
        s = (f"{meta.get('measure', 'The total')} went from {fmt(first['value'], f)} ({first['step'].lower()}) to "
             f"{fmt(last['value'], f)} ({last['step'].lower()})" + (f", {pct * 100:+.1f}%" if pct is not None else "") + ".")
        movers = [r for r in rows[1:-1] if not str(r["step"]).startswith("Other (")]
        if movers:
            up, down = max(movers, key=lambda r: r["value"]), min(movers, key=lambda r: r["value"])
            if up["value"] > 0:
                s += f" Biggest rise: {up['step']} (+{fmt(up['value'], f)})."
            if down["value"] < 0:
                s += f" Biggest fall: {down['step']} ({fmt(down['value'], f)})."
        return s
    if kind == "box":
        meta, f = data.get("meta", {}), cols[1]["format"]
        what = str(meta.get("column", "value")).lower()
        top, low = rows[0], rows[-1]
        widest = max(rows, key=lambda r: r["q3"] - r["q1"])
        if len(rows) == 1:
            s = f"Median {what} per row: {fmt(top['median'], f)}; the middle half lies between {fmt(top['q1'], f)} and {fmt(top['q3'], f)}."
        else:
            s = (f"Median {what} per row is highest in {top['group']} ({fmt(top['median'], f)}) and lowest in {low['group']} "
                 f"({fmt(low['median'], f)}). Widest middle half: {widest['group']} ({fmt(widest['q1'], f)} – {fmt(widest['q3'], f)}).")
        out = sum(r["outliers"] for r in rows)
        return s + (f" {out:,} values lie beyond 1.5× the interquartile range." if out else "")
    if kind == "bubble":
        meta = data.get("meta", {})
        d = next(c for c in cols if c["role"] == "dimension")
        fm = {c["name"]: c["format"] for c in cols}
        big = max(rows, key=lambda r: r[meta["size"]] or 0)
        return (f"{len(rows)} {plural(d['name'])}. The largest by {meta['size'].replace('Total ', '').lower()} is {big[d['name']]} "
                f"({fmt(big[meta['size']], fm[meta['size']])}): {meta['x'].lower()} {fmt(big[meta['x']], fm[meta['x']])}, "
                f"{meta['y'].lower()} {fmt(big[meta['y']], fm[meta['y']])}.")
    dims = [c for c in cols if c["role"] == "dimension"]
    meas = [c for c in cols if c["role"] == "measure" and not c.get("derived")]
    if not meas:
        return f"{len(rows)} rows."
    if chart.get("type") == "gauge":
        meta, mc = data.get("meta") or {}, meas[0]
        v = rows[0][mc["name"]]
        if v is None:
            return f"{mc['name']}: no value for these filters."
        tgt, prev = meta.get("target"), meta.get("previous")
        if tgt:
            return (f"{mc['name']}: {fmt(v, mc['format'])}, {v / tgt * 100:.0f}% of the {fmt(tgt, mc['format'])} target"
                    + ("; reached." if v >= tgt else f"; {fmt(tgt - v, mc['format'])} to go."))
        if prev:
            return (f"{mc['name']}: {fmt(v, mc['format'])} against {fmt(prev, mc['format'])} in the "
                    f"{str(meta.get('previous_label', 'previous period')).lower()} ({(v / prev - 1) * 100:+.1f}%).")
        return f"{mc['name']}: {fmt(v, mc['format'])} (no target set)."
    if chart.get("type") == "funnel":
        if dims:
            steps = [(str(r[dims[0]["name"]]), r[meas[0]["name"]] or 0) for r in rows]
            f = meas[0]["format"]
        else:
            steps = [(c["name"].replace("Total ", ""), rows[0][c["name"]] or 0) for c in meas]
            f = meas[0]["format"]
        if len(steps) >= 2 and steps[0][1]:
            drops = [(steps[i][0], steps[i + 1][0], 1 - steps[i + 1][1] / steps[i][1]) for i in range(len(steps) - 1) if steps[i][1]]
            worst = max(drops, key=lambda x: x[2])
            ratio = steps[-1][1] / steps[0][1]
            s = (f"From {steps[0][0]} ({fmt(steps[0][1], f)}) to {steps[-1][0]} ({fmt(steps[-1][1], f)}): "
                 + (f"{ratio * 100:.1f}% make it through." if ratio <= 1 else f"the last step is {ratio * 100:.0f}% of the first."))
            return s + (f" Biggest drop: {worst[0]} → {worst[1]} ({worst[2] * 100:.0f}% lost)." if worst[2] > 0 else "")
    m = meas[0]
    if not dims:
        return f"{m['name']}: {fmt(rows[0][m['name']], m['format'])}."
    d = dims[0]
    vals = [r[m["name"]] for r in rows if r[m["name"]] is not None]
    grain = _grain_of(chart, data)
    if d["format"] == "date" and len(dims) > 1:          # one line per series: who leads in the latest period
        s2 = dims[1]["name"]
        last = max(str(r[d["name"]]) for r in rows)
        latest = sorted((r for r in rows if str(r[d["name"]]) == last and r[m["name"]] is not None), key=lambda r: -r[m["name"]])
        if latest:
            top = latest[0]
            return (f"In {_when(last, grain)}, {top[s2]} led {m['name'].lower()} with {fmt(top[m['name']], m['format'])}"
                    + (f", ahead of {latest[1][s2]} ({fmt(latest[1][m['name']], m['format'])})" if len(latest) > 1 else "")
                    + f"; {len({r[s2] for r in rows})} {plural(s2)} over {len({str(r[d['name']]) for r in rows})} periods.")
    partial = set(data.get("partial") or [])
    full = [r for r in rows if str(r[d["name"]])[:10] not in partial]
    note = ""
    if d["format"] == "date" and partial and len(full) >= 2:
        rows, note = full, f" (full {grain}s only)"
    if d["format"] == "date" and len(rows) >= 2:
        a, b = rows[0], rows[-1]
        best = max(rows, key=lambda r: r[m["name"]] or float("-inf"))
        ch = ((b[m["name"]] - a[m["name"]]) / abs(a[m["name"]])) if a[m["name"]] else None
        s = (f"{m['name']} went from {fmt(a[m['name']], m['format'])} ({_when(a[d['name']], grain)}) to "
             f"{fmt(b[m['name']], m['format'])} ({_when(b[d['name']], grain)})" + (f", {ch * 100:+.1f}%" if ch is not None else "") +
             f"{note}. Highest: {_when(best[d['name']], grain)} at {fmt(best[m['name']], m['format'])}.")
        g = next((c for c in cols if c["name"].endswith(" growth")), None)
        if g:
            gv = [r[g["name"]] for r in rows if r[g["name"]] is not None]
            if gv:
                s += f" Average growth per period: {sum(gv) / len(gv) * 100:+.1f}%."
        return s
    if len(dims) > 1 and d["format"] != "date":           # two groupings: the largest combination
        d2 = dims[1]
        top = max((r for r in rows if r[m["name"]] is not None), key=lambda r: r[m["name"]], default=None)
        if top is not None:
            return (f"{top[d['name']]} · {top[d2['name']]} leads with {fmt(top[m['name']], m['format'])}; "
                    f"{len({r[d['name']] for r in rows})} {plural(d['name'])} × {len({r[d2['name']] for r in rows})} {plural(d2['name'])}.")
    total = sum(vals) if vals else 0
    top = rows[0]
    share = ""
    if total and m["format"] in ("currency", "integer", "number") and chart.get("type") in ("donut", "bar", "hbar", "geo"):
        all_add = "kpi" not in (chart.get("query", {}).get("measures") or [{}])[0] or \
            model.kpi(chart["query"]["measures"][0]["kpi"]).agg in ("sum", "count")
        if all_add:
            share = f" ({top[m['name']] / total * 100:.1f}% of the {fmt(total, m['format'])} shown)"
    asc = (chart.get("query", {}).get("sort") or {}).get("desc") is False
    lead = f"Lowest: {top[d['name']]} with" if asc else f"{top[d['name']]} leads with"
    return f"{lead} {fmt(top[m['name']], m['format'])}{share}; {len(rows)} {plural(d['name'])} shown."


def ask(question: str, df, model: SemanticModel, *, filters: dict | None = None, use_llm: bool | None = None,
        client=None, llm_model: str = DEFAULT_MODEL) -> Answer:
    """Answer a question: a validated chart, its data and a sentence. ``filters`` are the dashboard's."""
    question = (question or "").strip()
    if not question:
        raise QueryError("Ask a question, e.g. 'revenue by region'")
    if len(question) > 500:
        raise QueryError("Keep the question under 500 characters")
    warns: list[str] = []
    use_llm = llm_enabled() if use_llm is None else use_llm
    chart = source = None
    explanation = ""
    if use_llm:
        try:
            chart, source, explanation = parse_llm(question, model, df, client=client, llm_model=llm_model)
            chart = {**C.validate_chart(chart, model), "intent": chart.get("intent")}
        except QueryError as exc:
            warns.append(f"The AI's query was rejected ({exc}); answered with the built-in parser instead.")
            chart = None
        except Exception as exc:  # noqa: BLE001 - no key, network, refusal: never fail the question
            warnings.warn(f"AutoBI AI unavailable ({type(exc).__name__}: {exc}); using the built-in parser.", stacklevel=2)
            warns.append("The AI service wasn't available; answered with the built-in parser.")
            chart = None
    if chart is None:
        chart = parse(question, model, df)
        intent = chart.pop("intent", None)
        if re.search(r"\b(as|in) an? (table|list)\b|\btable of\b", question.lower()) and chart.get("kind", "query") == "query":
            chart["type"] = "table"                   # "… as a table": the same query, shown as rows
        if intent == "map" and chart.get("type") == "geo":
            col = model.column(chart["query"]["dimensions"][0]["column"])
            warns.append(f"{col.label} values ({', '.join(str(x) for x in (col.members or [])[:3])}…) aren't places AutoBI can put "
                         "on a map, so they're shown as ranked bars.")
        try:
            chart = {**C.validate_chart(chart, model), "intent": intent}
        except ValueError:
            # the rule parser asked for a type this query can't take (a funnel over a non-additive measure, say):
            # keep the query and show it the nearest way rather than failing the question
            fits = C.compatible_types({**chart, "type": "table"}, model)
            alt = next((t for t in fits if t != "table"), "table")
            warns.append(f"A {C.TYPE_NAMES.get(chart['type'], chart['type'])} can't show this, so it's shown as a "
                         f"{C.TYPE_NAMES.get(alt, alt)}.")
            chart = {**C.validate_chart({**chart, "type": alt}, model), "intent": intent}
        source = "rules"
    chart.setdefault("id", C.new_id("a"))
    data = plain(C.materialize(chart, df, model, filters))
    return Answer(question=question, chart={k: v for k, v in chart.items() if k != "intent"}, data=data,
                  answer=_sentence(chart, data, model), source=source, intent=chart.get("intent"), warnings=warns,
                  sql=data.get("sql"), explanation=explanation, types=C.compatible_types(chart, model))


def grains() -> tuple:
    return tuple(GRAINS)
