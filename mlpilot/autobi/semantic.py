"""The semantic layer: what each column means to the business, and how its numbers are formatted.

A :class:`SemanticModel` is inferred from a (cleaned) table and can be corrected by hand. Every query,
chart, KPI and AI answer goes through it, so a KPI such as "Total Revenue" means the same thing on
every dashboard, in every report and in every answer.

Roles: ``time`` (dates), ``measure`` (numbers you add or average), ``dimension`` (categories you group
by), ``geo`` (a dimension that is a place), ``identifier`` (ids: counted, never summed), ``target`` (the
column a model predicts), ``text`` (free text: not charted).
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

import polars as pl

ROLES = ("time", "measure", "dimension", "geo", "identifier", "target", "text")
FORMATS = ("currency", "number", "integer", "percent", "date", "text")

_BUSINESS = {        # business meaning -> name tokens (checked in this order)
    "order_id": {"order", "orders", "invoice", "transaction", "txn", "receipt", "booking", "bill"},
    "customer_id": {"customer", "customers", "client", "user", "buyer", "account", "member", "shopper"},
    "revenue": {"revenue", "sales", "sale", "amount", "gmv", "turnover", "income", "value", "billing"},
    "profit": {"profit", "margin", "earnings", "ebit", "ebitda"},
    "cost": {"cost", "costs", "expense", "expenses", "spend", "cogs"},
    "quantity": {"qty", "quantity", "units", "unit", "volume", "pieces", "items"},
    "price": {"price", "mrp", "fare", "tariff"},
    "discount": {"discount", "rebate", "coupon"},
    "product": {"product", "item", "sku", "brand", "model", "article"},
    "category": {"category", "categories", "department", "dept", "class", "type", "group", "family", "line"},
    "segment": {"segment", "tier", "plan", "persona", "cohort"},
    "channel": {"channel", "source", "platform", "medium", "store", "outlet"},
    "stage": {"stage", "step", "funnel", "phase"},
}
_GEO = {"region", "country", "state", "city", "zone", "territory", "province", "district", "location", "area",
        "market", "geo", "geography", "continent", "county", "pincode", "zipcode", "zip", "postcode"}
_ID_TAIL = {"id", "key", "code", "no", "number", "num", "uuid", "guid"}
_MEAN_WORDS = {"age", "rating", "score", "rate", "ratio", "pct", "percent", "percentage", "avg", "average", "mean",
               "temperature", "temp", "duration", "tenure", "latency", "probability", "prob", "lat", "lon",
               "latitude", "longitude", "price", "discount", "nps", "satisfaction"}
_CURRENCY = {"inr": "INR", "rupee": "INR", "rupees": "INR", "rs": "INR", "usd": "USD", "dollar": "USD",
             "dollars": "USD", "eur": "EUR", "euro": "EUR", "gbp": "GBP", "pound": "GBP"}
_SYMBOL = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}
_SUM_BUSINESS = {"revenue", "profit", "cost", "quantity"}


def tokens(name: str) -> list[str]:
    """``"OrderDate"`` / ``"order_date"`` / ``"order-date"`` -> ``["order", "date"]``."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]


def label_of(name: str) -> str:
    """A readable label: ``"total_revenue_inr"`` -> ``"Total Revenue Inr"``; keeps short acronyms upper case."""
    return " ".join(t.upper() if len(t) <= 3 and t in {"id", "sku", "aov", "gmv", "kpi", "usd", "inr", "eur", "gbp"}
                    else t.capitalize() for t in tokens(name)) or name


@dataclass
class Column:
    name: str
    dtype: str
    role: str
    label: str = ""
    business: str | None = None          # revenue, quantity, customer_id, order_id, product, region ...
    agg: str = "count"                    # the default aggregation: sum | mean | count_distinct | count
    format: str = "number"
    distinct: int = 0
    null_pct: float = 0.0
    members: list = field(default_factory=list)      # the most frequent values of a dimension (<= 50)
    cast: str | None = None               # "date" when a text column holds dates

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"Unknown role {self.role!r}; use one of {ROLES}")
        self.label = self.label or label_of(self.name)


@dataclass
class KPI:
    """A named business metric: a measure with its aggregation, or the ratio of two KPIs."""
    id: str
    label: str
    column: str | None = None             # "*" counts rows
    agg: str = "sum"
    numerator: str | None = None          # ratio KPIs: ids of two other KPIs
    denominator: str | None = None
    format: str = "number"
    good: str = "up"                      # which direction is good news: up | down
    target: float | None = None           # a goal for the KPI (a gauge shows the value against it)


class SemanticModel:
    """Column roles, business meanings, default aggregations, KPI definitions and number formats."""

    def __init__(self, columns: dict[str, Column], *, rows: int = 0, currency: str | None = None,
                 target: str | None = None, kpis: list[KPI] | None = None, row_filters: list | None = None,
                 locale: str | None = None):
        self.columns = columns
        self.rows = rows
        self.currency = currency
        self.target = target
        self.locale = locale or ("en-IN" if currency == "INR" else "en-US")
        self.kpis = kpis if kpis is not None else default_kpis(self)
        # filters applied to every query, whatever the request says (row-level policies; see query.validate)
        self.row_filters = list(row_filters or [])

    # ---- lookups -----------------------------------------------------------------------------------------
    def __contains__(self, name: str) -> bool:
        return name in self.columns

    def column(self, name: str) -> Column:
        try:
            return self.columns[name]
        except KeyError:
            raise KeyError(f"Unknown column {name!r}") from None

    def by_role(self, *roles: str) -> list[Column]:
        return [c for c in self.columns.values() if c.role in roles]

    def measures(self) -> list[Column]:
        return self.by_role("measure")

    def dimensions(self) -> list[Column]:
        return self.by_role("dimension", "geo", "target")

    def business(self, meaning: str) -> Column | None:
        return next((c for c in self.columns.values() if c.business == meaning), None)

    @property
    def time(self) -> Column | None:
        return next(iter(self.by_role("time")), None)

    @property
    def primary_measure(self) -> Column | None:
        for b in ("revenue", "profit", "quantity", "cost"):
            c = self.business(b)
            if c is not None and c.role == "measure":
                return c
        sums = [c for c in self.measures() if c.agg == "sum"]
        return (sums or self.measures() or [None])[0]

    def kpi(self, kpi_id: str) -> KPI:
        k = next((k for k in self.kpis if k.id == kpi_id), None)
        if k is None:
            raise KeyError(f"Unknown KPI {kpi_id!r}")
        return k

    # ---- formatting --------------------------------------------------------------------------------------
    def fmt(self, value, format: str = "number") -> str:
        return format_value(value, format, self.currency)

    # ---- data preparation ----------------------------------------------------------------------------------
    def prepare(self, df: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
        """The table as the model sees it: text dates parsed. Columns the model doesn't know are kept."""
        lf = df.lazy()
        casts = [pl.col(c.name).str.to_date(strict=False).alias(c.name) for c in self.columns.values()
                 if c.cast == "date"]
        casts += [pl.col(c.name).str.to_datetime(strict=False).alias(c.name) for c in self.columns.values()
                  if c.cast == "datetime"]
        return lf.with_columns(casts) if casts else lf

    # ---- serialisation ---------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"rows": self.rows, "currency": self.currency, "target": self.target, "locale": self.locale,
                "columns": [asdict(c) for c in self.columns.values()], "kpis": [asdict(k) for k in self.kpis],
                "row_filters": self.row_filters}

    @classmethod
    def from_dict(cls, d: dict) -> SemanticModel:
        cols = {c["name"]: Column(**c) for c in d["columns"]}
        return cls(cols, rows=d.get("rows", 0), currency=d.get("currency"), target=d.get("target"),
                   kpis=[KPI(**k) for k in d.get("kpis", [])] if "kpis" in d else None,
                   row_filters=d.get("row_filters"), locale=d.get("locale"))

    def override(self, name: str, **changes) -> SemanticModel:
        """Correct one column (``role=``, ``business=``, ``agg=``, ``format=``, ``label=``). KPIs are re-derived
        unless they were customised."""
        _apply_override(self.column(name), changes)
        self.kpis = default_kpis(self)
        return self

    def describe(self) -> list[dict]:
        """One row per column for the UI's fields panel."""
        return [{"name": c.name, "label": c.label, "role": c.role, "business": c.business, "agg": c.agg,
                 "format": c.format, "distinct": c.distinct, "null_pct": c.null_pct, "dtype": c.dtype,
                 "members": [m for m in (c.members or [])[:50] if isinstance(m, (str, int, float, bool))] or None}
                for c in self.columns.values()]

    @classmethod
    def from_frame(cls, df: pl.DataFrame, *, target: str | None = None, currency: str | None = None,
                   overrides: dict | None = None, max_members: int = 50) -> SemanticModel:
        return infer(df, target=target, currency=currency, overrides=overrides, max_members=max_members)


# ---------------------------------------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------------------------------------

def _parses_as_date(s: pl.Series) -> str | None:
    sample = s.drop_nulls().head(500)
    if sample.len() == 0 or sample.dtype != pl.String:
        return None
    if not sample.str.contains(r"\d").all() or sample.str.len_chars().max() > 40:
        return None
    for kind, fn in (("date", lambda x: x.str.to_date(strict=False)), ("datetime", lambda x: x.str.to_datetime(strict=False))):
        try:
            ok = fn(sample).is_not_null().mean()
        except Exception:  # noqa: BLE001 - not a date
            continue
        if ok is not None and ok >= 0.9:
            return kind
    return None


# Words that make "income" or "amount" something other than the business's revenue: a person's income
# ("Monthly_Income", "Applicant_Income") and money owed or claimed ("Loan_Amount", "Claim_Amount", "EMI_Amount").
_NOT_REVENUE = {"monthly", "annual", "yearly", "applicant", "coapplicant", "household", "personal", "family", "salary",
                "loan", "claim", "claims", "debt", "emi", "deposit", "balance", "outstanding", "refund", "tax", "fine",
                "penalty", "sanctioned", "disbursed", "limit", "credit", "mortgage", "overdue", "due", "borrowed"}


def _dense_sequence(s: pl.Series, distinct: int) -> bool:
    """Nearly unique whole numbers are row numbers or IDs when they run as a dense sequence (1001..2500); amounts
    such as income or loan size are nearly unique too but spread over a wide range, and are measures."""
    v = s.drop_nulls()
    if v.len() == 0:
        return False
    span = float(v.max()) - float(v.min()) + 1
    return span > 0 and distinct / span >= 0.5


def _business(toks: list[str]) -> str | None:
    ts = set(toks)
    for meaning, words in _BUSINESS.items():
        if ts & words:
            # "order_value" is revenue, not an order id; "customer_age" is not a customer id
            if meaning in ("order_id", "customer_id") and not (ts & _ID_TAIL or len(toks) == 1):
                continue
            # "Sales_Amount" and "Total_Income" are revenue; "Loan_Amount" and "Monthly_Income" are not
            if meaning == "revenue" and not (ts & (words - {"amount", "income", "value"})) and ts & _NOT_REVENUE:
                continue
            return meaning
    return None


def infer(df: pl.DataFrame, *, target: str | None = None, currency: str | None = None,
          overrides: dict | None = None, max_members: int = 50) -> SemanticModel:
    """Infer a :class:`SemanticModel` from a table. ``overrides``: ``{column: {"role": ..., "business": ...}}``."""
    if target is not None and target not in df.columns:
        raise KeyError(f"Target {target!r} is not a column")
    n = max(df.height, 1)
    cols: dict[str, Column] = {}
    found_currency = currency
    for name in df.columns:
        s = df.get_column(name)
        toks = tokens(name)
        ts = set(toks)
        dtype = str(s.dtype)
        nulls = s.null_count()
        try:
            distinct = s.n_unique()
        except Exception:  # noqa: BLE001 - unhashable (lists, structs): treat as text
            cols[name] = Column(name, dtype, "text", format="text", null_pct=round(100 * nulls / n, 2))
            continue
        business = _business(toks)
        role, agg, fmt, cast = "dimension", "count_distinct", "text", None
        for t in toks:
            if t in _CURRENCY and found_currency is None:
                found_currency = _CURRENCY[t]
        if s.dtype == pl.Date or s.dtype == pl.Datetime:
            role, agg, fmt = "time", "count", "date"
        elif s.dtype == pl.String and (kind := _parses_as_date(s)):
            role, agg, fmt, cast = "time", "count", "date", kind
        elif s.dtype == pl.Boolean:
            role, fmt = "dimension", "text"
        elif s.dtype.is_numeric():
            is_int = s.dtype.is_integer()
            id_like = bool(ts & _ID_TAIL) or business in ("order_id", "customer_id")
            if id_like or (is_int and distinct > 0.95 * n and n > 50 and business not in _SUM_BUSINESS
                           and _dense_sequence(s, distinct)):
                role, agg, fmt = "identifier", "count_distinct", "text"
            elif "year" in ts and is_int:
                role, fmt = "dimension", "text"
            elif distinct <= 2 or (is_int and distinct <= 12 and not business):
                role, fmt = "dimension", "text"                 # flags (0/1) and small codes group, not sum
            else:
                role = "measure"
                # a person's income or salary is averaged ("Avg Monthly Income"); a business's income is revenue
                mean_like = bool(ts & _MEAN_WORDS) or business in ("price", "discount") or (
                    business is None and bool(ts & {"income", "salary", "wage", "wages", "ctc"}))
                agg = "sum" if (business in _SUM_BUSINESS and not mean_like) else ("mean" if mean_like else "sum")
                if business in ("revenue", "profit", "cost", "price"):
                    fmt = "currency"
                elif (ts & {"pct", "percent", "percentage", "ratio", "rate"} or business == "discount") and (
                        0 <= (s.drop_nulls().min() or 0) and (s.drop_nulls().max() or 0) <= 1.0):
                    fmt = "percent"
                elif is_int or business == "quantity":
                    fmt = "integer"
                else:
                    fmt = "number"
        else:                                               # text
            avg_len = s.drop_nulls().head(500).str.len_chars().mean() if s.dtype == pl.String else 0
            if bool(ts & _ID_TAIL) or business in ("order_id", "customer_id") or (distinct > 0.9 * n and n > 50 and (avg_len or 0) < 40):
                role, agg = "identifier", "count_distinct"
            elif (avg_len or 0) > 60 and distinct > 0.5 * n:
                role, agg = "text", "count"
            else:
                role = "geo" if ts & _GEO else "dimension"
        if role == "identifier" and business not in ("order_id", "customer_id"):
            business = business if business in ("product",) else None
        if role in ("measure",) and business in ("order_id", "customer_id", "product", "category", "segment", "channel", "stage"):
            business = None
        if role in ("dimension", "geo") and business in _SUM_BUSINESS | {"price", "discount"}:
            business = None
        if role == "geo":
            business = next((g for g in ("region", "country", "state", "city", "zone") if g in ts), "region")
        members: list = []
        if role in ("dimension", "geo") and distinct <= 5000:
            vc = s.drop_nulls().value_counts(sort=True).head(max_members)
            members = [v if isinstance(v, (int, float, str, bool)) else str(v) for v in vc.get_column(name).to_list()]
        cols[name] = Column(name, dtype, role, business=business, agg=agg, format=fmt, distinct=int(distinct),
                            null_pct=round(100 * nulls / n, 2), members=members, cast=cast)
    if target:
        cols[target].role = "target"
        cols[target].agg = "count"
    model = SemanticModel(cols, rows=df.height, currency=found_currency, target=target, kpis=[])
    for name, ch in (overrides or {}).items():
        _apply_override(model.column(name), ch)
    model.kpis = default_kpis(model)
    return model


_EDITABLE = {"role": ROLES, "format": FORMATS, "agg": ("sum", "mean", "count", "count_distinct", "min", "max", "median"),
             "business": None, "label": None}


def _apply_override(c: Column, changes: dict) -> None:
    """Set the fields a person may correct, each checked against its allowed values."""
    if not isinstance(changes, dict):
        raise ValueError(f"Overrides for {c.name!r} must be an object")
    for k, v in changes.items():
        if k not in _EDITABLE:
            raise ValueError(f"Column field {k!r} can't be changed (use one of {', '.join(_EDITABLE)})")
        allowed = _EDITABLE[k]
        if allowed is not None and v not in allowed:
            raise ValueError(f"Unknown {k} {v!r} for {c.name!r} (use one of {', '.join(allowed)})")
        if allowed is None and v is not None and (not isinstance(v, str) or len(v) > 80):
            raise ValueError(f"{k} for {c.name!r} must be a short text")
        setattr(c, k, v)


def default_kpis(model: SemanticModel) -> list[KPI]:
    """The business's headline numbers, from what the columns mean."""
    out: list[KPI] = []
    rev = model.business("revenue")
    rev = rev if rev is not None and rev.role == "measure" else None
    main = rev or model.primary_measure
    if main is not None:
        verb = "Total" if main.agg == "sum" else "Average"
        out.append(KPI("revenue" if main is rev else f"{main.agg}_{main.name}", f"{verb} {main.label}"
                       if main is not rev else "Total Revenue", main.name, main.agg, format=main.format))
    order = model.business("order_id")
    if order is not None:
        out.append(KPI("orders", "Orders", order.name, "count_distinct", format="integer"))
    else:
        out.append(KPI("records", "Records", "*", "count", format="integer"))
    cust = model.business("customer_id")
    if cust is not None:
        out.append(KPI("customers", "Customers", cust.name, "count_distinct", format="integer"))
    if rev is not None:
        denom = "orders" if order is not None else ("customers" if cust is not None else "records")
        label = {"orders": "Avg Order Value", "customers": "Revenue per Customer", "records": "Avg Revenue per Record"}[denom]
        out.append(KPI("aov", label, numerator=out[0].id, denominator=denom, format="currency", agg="ratio"))
    for b, lab, good in (("quantity", "Units Sold", "up"), ("profit", "Total Profit", "up"), ("cost", "Total Cost", "down")):
        c = model.business(b)
        if c is not None and c.role == "measure" and c is not main:
            out.append(KPI(b, lab, c.name, c.agg, format=c.format, good=good))
    # few headline numbers: add the averages people look at (price, age, rating …), so a dashboard has 4–5 cards
    taken = {k.column for k in out}
    from .charts import ranked_measures
    extra = [c for c in ranked_measures(model) if c is not main and c.name not in taken and c.distinct > 2]
    for c in extra[:max(0, 5 - len(out))]:
        out.append(KPI(("avg_" + re.sub(r"\W+", "_", c.name).strip("_").lower())[:60], f"Avg {c.label}", c.name, "mean", format=c.format))
    return out


# ---------------------------------------------------------------------------------------------------------
# number formatting
# ---------------------------------------------------------------------------------------------------------

def format_value(value, format: str = "number", currency: str | None = None) -> str:
    """Compact, locale-aware: ``₹48.6L`` / ``₹1.2Cr`` for INR, ``$4.2M`` for USD, ``12.4%``, ``8,420``."""
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "–"
    if format == "date" or isinstance(value, str):
        return str(value)
    v = float(value)
    if format == "percent":
        return f"{v * 100:.1f}%" if abs(v) <= 1.0 else f"{v:.1f}%"
    sym = _SYMBOL.get(currency or "", "") if format == "currency" else ""
    sign = "-" if v < 0 else ""
    a = abs(v)
    floor = 1e5 if format == "integer" else 1e3             # counts stay exact up to 99,999
    if currency == "INR" and format in ("currency", "number", "integer"):
        for div, suf in ((1e7, "Cr"), (1e5, "L"), (1e3, "K")):
            if a >= div and a >= floor:
                return f"{sign}{sym}{a / div:.{1 if a / div < 100 else 0}f}{suf}"
    else:
        for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
            if a >= div and a >= floor:
                return f"{sign}{sym}{a / div:.{1 if a / div < 100 else 0}f}{suf}"
    if format == "integer" or (a == int(a) and format != "currency"):
        return f"{sign}{sym}{int(round(a)):,}"
    return f"{sign}{sym}{a:,.2f}" if a < 100 else f"{sign}{sym}{a:,.0f}"
