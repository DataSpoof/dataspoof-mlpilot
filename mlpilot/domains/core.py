"""Domain packs: what MLPilot knows about an industry, and how it applies that knowledge to data.

A pack (one YAML file per domain, versioned) holds:

* ``concepts``   the data dictionary: canonical fields (``sku``, ``revenue``, ``order_date``), their
                 column-name synonyms, expected type and meaning; ``key: true`` marks the fields that
                 identify the domain
* ``entities``   business entities and how they relate (customer -> order -> order line -> product)
* ``kpis``       industry KPIs as formulas over concepts (see :mod:`mlpilot.domains.expr`)
* ``rules``      business rules: row conditions that must hold, with a severity
* ``recipes``    feature recipes (RFM, per-entity aggregates, rolling windows, ratios, tenure, ...)
* ``use_cases``  ML problems for the domain: task, target concept, required concepts, models, metrics
* ``metrics``    the evaluation metrics that matter for the domain's problems
* ``charts``     standard visual analytics; ``decisions`` how predictions turn into actions
* ``glossary``   terminology with full forms, definitions, related terms, columns, formulas, KPIs
                 and use cases, grouped in the standard sections (:data:`SECTIONS`)

Packs can extend each other (``extends: retail``) so a company can override definitions without
copying the industry standard, and extra pack folders can be added with ``MLPILOT_DOMAIN_PATH``.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import re
from importlib import resources
from pathlib import Path

import polars as pl
import yaml

from .expr import FormulaError, evaluate, names_in, row_mask, row_values

SECTIONS = {
    "fundamentals": "Industry fundamentals and terminology",
    "processes": "Business processes and workflows",
    "entities": "Business entities and data concepts",
    "data_fields": "Industry-specific data fields and column terminology",
    "kpis": "KPIs and performance metrics",
    "financial": "Financial and operational terminology",
    "statistics": "Statistics and analytical terminology",
    "data_engineering": "Data engineering terminology",
    "feature_engineering": "Feature engineering terminology",
    "machine_learning": "Machine learning terminology and use cases",
    "deep_learning": "Deep learning and AI terminology",
    "forecasting_optimization": "Forecasting and optimization terminology",
    "evaluation_metrics": "Industry-specific evaluation metrics",
    "risk_compliance": "Risk, compliance and regulatory terminology",
    "reporting": "Reporting and visualization terminology",
    "decisions": "Decision-making and business recommendations",
    "advanced": "Advanced domain-specific terminology",
}
RECIPE_KINDS = ("formula", "ratio", "date_parts", "rfm", "entity_aggregates", "rolling", "time_since_last", "tenure")
TASKS = ("binary", "multiclass", "classification", "regression", "forecasting", "clustering", "anomaly", "ranking",
         "recommendation", "optimization", "uplift", "survival")
_TYPES = ("id", "numeric", "category", "date", "bool", "text")
_ALLOWED = {
    "concepts": {"key", "type", "synonyms", "description"},
    "entities": {"name", "key", "description"},
    "processes": {"name", "steps", "description"},
    "kpis": {"name", "title", "formula", "fallbacks", "unit", "direction", "description"},
    "rules": {"name", "check", "severity", "message", "optional", "description"},
    "recipes": {"name", "kind", "params", "description"},
    "use_cases": {"name", "title", "task", "target", "requires", "models", "metrics", "description"},
    "metrics": {"name", "title", "formula", "use", "description"},
    "charts": {"name", "chart", "x", "y", "agg", "color", "title"},
    "decisions": {"when", "action"},
    "glossary": {"term", "full_form", "section", "definition", "formula", "related", "columns", "kpis", "use_cases"},
}
_CONCEPT_PARAMS = ("entity", "date", "amount", "order", "value", "numerator", "denominator", "start", "end")
_ENV = "MLPILOT_DOMAIN_PATH"


def _norm(name: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


@dataclasses.dataclass
class DomainPack:
    name: str
    title: str
    version: str = "1.0"
    group: str = ""
    description: str = ""
    aliases: list = dataclasses.field(default_factory=list)
    detectable: bool = True
    concepts: dict = dataclasses.field(default_factory=dict)
    entities: list = dataclasses.field(default_factory=list)
    processes: list = dataclasses.field(default_factory=list)
    kpis: list = dataclasses.field(default_factory=list)
    rules: list = dataclasses.field(default_factory=list)
    recipes: list = dataclasses.field(default_factory=list)
    use_cases: list = dataclasses.field(default_factory=list)
    metrics: list = dataclasses.field(default_factory=list)
    charts: list = dataclasses.field(default_factory=list)
    decisions: list = dataclasses.field(default_factory=list)
    glossary: list = dataclasses.field(default_factory=list)
    source: str | None = None

    @classmethod
    def from_dict(cls, d: dict, source: str | None = None) -> "DomainPack":
        fields = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - fields - {"extends"}
        if unknown:
            raise ValueError(f"Unknown keys in domain pack {d.get('name')!r}: {sorted(unknown)}")
        return cls(**{k: v for k, v in d.items() if k in fields}, source=source)

    def to_dict(self) -> dict:
        return {k: v for k, v in dataclasses.asdict(self).items() if k != "source"}

    def kpi(self, name: str) -> dict:
        for k in self.kpis:
            if k["name"] == name:
                return k
        raise KeyError(f"No KPI {name!r} in {self.name}")

    def __repr__(self) -> str:
        return (f"DomainPack({self.name!r} v{self.version}: {len(self.concepts)} concepts, {len(self.kpis)} KPIs, "
                f"{len(self.rules)} rules, {len(self.recipes)} recipes, {len(self.use_cases)} use cases, "
                f"{len(self.glossary)} terms)")


# ── loading ────────────────────────────────────────────────────────────────
_CACHE: dict = {}
_RUNTIME: dict = {}


def _merge(base: dict, over: dict) -> dict:
    """Deep-merge ``over`` onto ``base``; lists of named items merge by ``name`` (or ``term``)."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in ("name", "extends"):
            out[k] = v
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        elif isinstance(v, list) and isinstance(out.get(k), list) and all(isinstance(x, dict) for x in v + out[k]):
            key = "term" if k == "glossary" else "name"
            merged = {x.get(key): x for x in out[k]}
            for x in v:
                merged[x.get(key)] = _merge(merged[x.get(key)], x) if x.get(key) in merged else x
            out[k] = list(merged.values())
        else:
            out[k] = copy.deepcopy(v)
    return out


def _pack_files() -> dict:
    files: dict = {}
    for p in resources.files("mlpilot.domains").joinpath("packs").iterdir():
        if p.name.endswith((".yaml", ".yml")):
            files[p.name.rsplit(".", 1)[0]] = p
    for folder in filter(None, os.environ.get(_ENV, "").split(os.pathsep)):
        for p in sorted(Path(folder).glob("*.y*ml")):
            files[p.stem] = p                                     # user packs override built-ins
    return files


def _raw(name: str, files: dict, seen=()) -> dict:
    if name in _RUNTIME:
        d = copy.deepcopy(_RUNTIME[name])
    elif name in files:
        d = yaml.safe_load(files[name].read_text(encoding="utf-8")) or {}
    else:
        raise KeyError(f"Unknown domain {name!r}; available: {sorted(set(files) | set(_RUNTIME))}")
    parent = d.get("extends")
    if parent:
        if parent in seen:
            raise ValueError(f"Domain packs extend each other in a loop: {' -> '.join((*seen, name, parent))}")
        d = _merge(_raw(parent, files, (*seen, name)), d)
    return d


def _resolve(name: str) -> str:
    n = _norm(name)
    files = _pack_files()
    if n in files or n in _RUNTIME:
        return n
    for key in set(files) | set(_RUNTIME):
        try:
            if n in [_norm(a) for a in (_raw(key, files).get("aliases") or [])]:
                return key
        except Exception:
            continue
    return n


def load_domain(name_or_path) -> DomainPack:
    """A domain pack by name or alias (``"retail"``, ``"ecommerce"``) or from a YAML file."""
    p = Path(str(name_or_path))
    if p.suffix in (".yaml", ".yml") and p.is_file():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if d.get("extends"):
            d = _merge(_raw(d["extends"], _pack_files()), d)
        return DomainPack.from_dict(d, source=str(p))
    key = _resolve(str(name_or_path))
    env = os.environ.get(_ENV, "")
    if (key, env) not in _CACHE or key in _RUNTIME:
        files = _pack_files()
        _CACHE[(key, env)] = DomainPack.from_dict(_raw(key, files), source=str(files.get(key, "<runtime>")))
    return _CACHE[(key, env)]


def register_domain(pack) -> DomainPack:
    """Add or override a domain at run time (a :class:`DomainPack`, a dict or a YAML path)."""
    if isinstance(pack, (str, Path)):
        pack = yaml.safe_load(Path(pack).read_text(encoding="utf-8"))
    d = pack.to_dict() if isinstance(pack, DomainPack) else dict(pack)
    _RUNTIME[_norm(d["name"])] = d
    _CACHE.clear()
    return load_domain(d["name"])


def list_domains(*, include_general: bool = False) -> pl.DataFrame:
    rows = []
    names = sorted(set(_pack_files()) | set(_RUNTIME))
    for n in names:
        p = load_domain(n)
        if not p.detectable and not include_general:
            continue
        rows.append({"domain": p.name, "title": p.title, "group": p.group, "version": p.version,
                     "concepts": len(p.concepts), "kpis": len(p.kpis), "rules": len(p.rules), "recipes": len(p.recipes),
                     "use_cases": len(p.use_cases), "terms": len(p.glossary)})
    return pl.DataFrame(rows)


def validate_pack(pack: DomainPack) -> list:
    """Problems in a pack (formulas referring to unknown concepts, bad recipe kinds, ...); empty when valid."""
    problems = []
    concepts = set(pack.concepts)
    for section, allowed in _ALLOWED.items():
        items = getattr(pack, section) or {}
        for item in (items.values() if isinstance(items, dict) else items):
            extra = set(item or {}) - allowed
            if extra:
                label = (item or {}).get("name") or (item or {}).get("term") or (item or {}).get("when") or "?"
                problems.append(f"{section} {label!r}: unknown keys {sorted(map(str, extra))} "
                                "(a comma in an unquoted value? run scripts/normalize_domain_packs.py)")
    for c, spec in pack.concepts.items():
        if (spec or {}).get("type", "numeric") not in _TYPES:
            problems.append(f"concept {c}: type must be one of {_TYPES}")
    for k in pack.kpis:
        try:
            for f in [k["formula"], *k.get("fallbacks", [])]:
                miss = names_in(f) - concepts
                if miss:
                    problems.append(f"KPI {k['name']}: unknown concepts {sorted(miss)} in {f!r}")
        except (FormulaError, KeyError) as exc:
            problems.append(f"KPI {k.get('name')}: {exc}")
    for r in pack.rules:
        try:
            miss = (names_in(r["check"]) | set(r.get("optional") or [])) - concepts
            if miss:
                problems.append(f"rule {r['name']}: unknown concepts {sorted(miss)}")
            if r.get("severity", "medium") not in ("high", "medium", "low"):
                problems.append(f"rule {r['name']}: severity must be high, medium or low")
        except (FormulaError, KeyError) as exc:
            problems.append(f"rule {r.get('name')}: {exc}")
    for r in pack.recipes:
        if r.get("kind") not in RECIPE_KINDS:
            problems.append(f"recipe {r.get('name')}: kind must be one of {RECIPE_KINDS}")
        for k, v in (r.get("params") or {}).items():
            if k in _CONCEPT_PARAMS and v not in concepts:
                problems.append(f"recipe {r.get('name')}: unknown concept {v!r}")
        if r.get("kind") == "formula":
            miss = names_in(r["params"]["formula"]) - concepts
            if miss:
                problems.append(f"recipe {r.get('name')}: unknown concepts {sorted(miss)}")
    for u in pack.use_cases:
        if u.get("task") not in TASKS:
            problems.append(f"use case {u.get('name')}: task must be one of {TASKS}")
        for c in [*(u.get("requires") or []), *([u["target"]] if u.get("target") else [])]:
            if c not in concepts:
                problems.append(f"use case {u.get('name')}: unknown concept {c!r}")
    for t in pack.glossary:
        if t.get("section") not in SECTIONS:
            problems.append(f"term {t.get('term')}: section must be one of {list(SECTIONS)}")
        if not t.get("definition"):
            problems.append(f"term {t.get('term')}: no definition")
    return problems


# ── column mapping and detection ───────────────────────────────────────────
def _type_ok(kind: str, dtype, series: pl.Series) -> bool:
    if kind in ("id", "text", "category"):
        return True
    if kind == "numeric":
        if dtype.is_numeric():
            return True
        if dtype == pl.String:
            s = series.drop_nulls().head(200)
            return s.len() > 0 and s.str.replace_all(r"[\$₹€£,\s%]", "").cast(pl.Float64, strict=False).drop_nulls().len() >= 0.8 * s.len()
        return False
    if kind == "date":
        if dtype.is_temporal():
            return True
        if dtype == pl.String:
            s = series.drop_nulls().head(200)
            return s.len() > 0 and s.str.to_date(strict=False).drop_nulls().len() + \
                s.str.to_datetime(strict=False).drop_nulls().len() >= 0.8 * s.len()
        return False
    if kind == "bool":
        return dtype == pl.Boolean or series.drop_nulls().n_unique() <= 2
    return True


@dataclasses.dataclass
class ColumnMapping:
    """Which column holds each concept, with a confidence per match."""

    domain: str
    columns: dict                 # concept -> column
    confidence: dict              # concept -> 0..1
    reasons: dict                 # concept -> why it matched
    threshold: float = 0.8

    @property
    def needs_confirmation(self) -> list:
        """Concepts matched with low confidence: ask the user before relying on them."""
        return sorted(c for c, v in self.confidence.items() if v < self.threshold)

    def confirm(self, overrides: dict | None = None, *, drop=()) -> "ColumnMapping":
        """Set concepts explicitly (``{"revenue": "net_sales"}``), drop wrong matches, and mark the rest as
        confirmed (confidence 1)."""
        cols = {k: v for k, v in self.columns.items() if k not in drop}
        cols.update(overrides or {})
        return ColumnMapping(self.domain, cols, {k: 1.0 for k in cols},
                             {k: ("confirmed" if k not in (overrides or {}) else "set by user") for k in cols},
                             self.threshold)

    def to_frame(self) -> pl.DataFrame:
        return pl.DataFrame([{"concept": c, "column": col, "confidence": round(self.confidence[c], 3),
                              "reason": self.reasons[c]} for c, col in self.columns.items()])

    def __repr__(self) -> str:
        return f"ColumnMapping({self.domain}: {len(self.columns)} concepts mapped, " \
               f"{len(self.needs_confirmation)} to confirm)"


def map_columns(df: pl.DataFrame, domain, *, threshold: float = 0.8, overrides: dict | None = None) -> ColumnMapping:
    """Match the frame's columns to the domain's concepts.

    Exact synonym (1.0) > the column contains every token of a synonym (0.85) > fuzzy name match
    (0.7). A column whose type doesn't fit the concept (text for a numeric field) loses half its
    confidence. Each column backs at most one concept."""
    from rapidfuzz import fuzz
    pack = domain if isinstance(domain, DomainPack) else load_domain(domain)
    cols = {c: _norm(c) for c in df.columns}
    cands = []
    for concept, spec in pack.concepts.items():
        spec = spec or {}
        syns = [_norm(s) for s in [concept, *(spec.get("synonyms") or [])]]
        for col, ncol in cols.items():
            toks = set(ncol.split("_"))
            score, why = 0.0, ""
            for s in syns:
                if ncol == s:
                    score, why = 1.0, f"name = {s!r}"
                    break
                st = set(s.split("_"))
                if len(s) >= 3 and st <= toks and score < 0.85:
                    score, why = 0.85, f"name contains {s!r}"
                elif len(s) >= 4 and score < 0.7 and fuzz.ratio(ncol, s) >= 88:
                    score, why = 0.7, f"name close to {s!r}"
            if score and not _type_ok(spec.get("type", "numeric"), df.schema[col], df[col]):
                score, why = score * 0.5, why + f" (but not {spec.get('type', 'numeric')})"
            if score:
                cands.append((score, concept, col, why))
    columns, confidence, reasons, used = {}, {}, {}, set()
    for score, concept, col, why in sorted(cands, key=lambda x: (-x[0], x[1])):
        if concept in columns or col in used:
            continue
        columns[concept], confidence[concept], reasons[concept] = col, score, why
        used.add(col)
    m = ColumnMapping(pack.name, columns, confidence, reasons, threshold)
    return m.confirm(overrides) if overrides else m


@dataclasses.dataclass
class DomainMatch:
    domain: str
    title: str
    confidence: float
    matched: list
    key_matched: list

    def __repr__(self) -> str:
        return f"{self.title} ({self.confidence:.0%}): {', '.join(self.matched[:8])}"


def detect_domain(df: pl.DataFrame, *, text: str | None = None, top: int = 5) -> list:
    """Domains ranked by how well the columns (and an optional description, e.g. a goal) fit.

    Confidence mixes the share of the domain's *key* concepts found (70%) with how many other
    concepts matched (30%), plus a bonus when ``text`` names the domain."""
    hint = _norm(text or "")
    out = []
    for name in list_domains()["domain"].to_list():
        pack = load_domain(name)
        m = map_columns(df, pack)
        keys = [c for c, s in pack.concepts.items() if (s or {}).get("key")]
        key_hit = [c for c in keys if c in m.columns]
        key_score = sum(m.confidence[c] for c in key_hit) / len(keys) if keys else 0.0
        others = [c for c in m.columns if c not in keys]
        score = 0.7 * key_score + 0.3 * min(1.0, sum(m.confidence[c] for c in others) / 5)
        words = [_norm(w) for w in [pack.name, pack.title, *pack.aliases]]
        if hint and any(w and re.search(rf"(^|_){re.escape(w)}(_|$)", hint) for w in words):
            score = min(1.0, score + 0.25)
        if score > 0:
            out.append(DomainMatch(pack.name, pack.title, round(score, 3), sorted(m.columns), key_hit))
    return sorted(out, key=lambda d: -d.confidence)[:top]


# ── applying the knowledge ─────────────────────────────────────────────────
def _numeric_view(df: pl.DataFrame, pack: DomainPack, mapping: ColumnMapping) -> pl.DataFrame:
    """Cast mapped numeric / date / bool concepts that arrived as text, so formulas work."""
    exprs = []
    for concept, col in mapping.columns.items():
        kind = (pack.concepts.get(concept) or {}).get("type", "numeric")
        dtype = df.schema[col]
        if kind == "numeric" and dtype == pl.String:
            exprs.append(pl.col(col).str.replace_all(r"[\$₹€£,\s%]", "").cast(pl.Float64, strict=False))
        elif kind == "date" and dtype == pl.String:
            exprs.append(pl.coalesce(pl.col(col).str.to_datetime(strict=False),
                                     pl.col(col).str.to_date(strict=False).cast(pl.Datetime)).alias(col))
        elif kind == "bool" and dtype != pl.Boolean:
            v = pl.col(col).cast(pl.String).str.to_lowercase()
            exprs.append(v.is_in(["1", "true", "yes", "y", "t", "1.0"]).alias(col))
    return df.with_columns(exprs) if exprs else df


def compute_kpis(df: pl.DataFrame, domain, mapping: ColumnMapping | None = None) -> pl.DataFrame:
    """Every KPI of the domain that the data supports: value, unit, formula used, or why it was skipped."""
    pack = domain if isinstance(domain, DomainPack) else load_domain(domain)
    mapping = mapping or map_columns(df, pack)
    data = _numeric_view(df, pack, mapping)
    rows = []
    for k in pack.kpis:
        value, used, status = None, None, "skipped"
        missing: set = set()
        for f in [k["formula"], *k.get("fallbacks", [])]:
            need = names_in(f) - set(mapping.columns)
            if need:
                missing |= need
                continue
            try:
                value, used, status = evaluate(f, data, mapping.columns), f, "ok"
                break
            except Exception as exc:              # bad types etc.: report, don't crash the report
                status = f"error: {type(exc).__name__}: {exc}"[:160]
        rows.append({"kpi": k["name"], "title": k.get("title", k["name"]), "value": value if status == "ok" else None,
                     "unit": k.get("unit"), "direction": k.get("direction"), "formula": used or k["formula"],
                     "status": status if status != "skipped" else f"needs {', '.join(sorted(missing))}",
                     "description": k.get("description")})
    schema = {"kpi": pl.String, "title": pl.String, "value": pl.Float64, "unit": pl.String, "direction": pl.String,
              "formula": pl.String, "status": pl.String, "description": pl.String}
    return pl.DataFrame([{**r, "value": r["value"] if isinstance(r["value"], (int, float)) else None} for r in rows],
                        schema=schema)


def check_rules(df: pl.DataFrame, domain, mapping: ColumnMapping | None = None, *, examples: int = 5) -> pl.DataFrame:
    """Business-rule violations: one row per rule with the count, share and example row numbers."""
    pack = domain if isinstance(domain, DomainPack) else load_domain(domain)
    mapping = mapping or map_columns(df, pack)
    data = _numeric_view(df, pack, mapping)
    rows = []
    for r in pack.rules:
        optional = set(r.get("optional") or [])
        need = names_in(r["check"]) - set(mapping.columns) - optional
        if need:
            rows.append({"rule": r["name"], "severity": r.get("severity", "medium"), "violations": None, "share": None,
                         "examples": None, "status": f"needs {', '.join(sorted(need))}", "message": r.get("message")})
            continue
        try:
            cols, frame = dict(mapping.columns), data
            for o in optional - set(cols):         # absent optional concepts: False flags, empty values
                cols[o] = f"__absent_{o}"
                kind = (pack.concepts.get(o) or {}).get("type", "numeric")
                fill = pl.lit(False) if kind == "bool" else pl.lit(None, dtype=pl.Float64)
                frame = frame.with_columns(fill.alias(cols[o]))
            ok = row_mask(r["check"], frame, cols)
            bad = (~ok).arg_true()
            rows.append({"rule": r["name"], "severity": r.get("severity", "medium"), "violations": int(bad.len()),
                         "share": float(bad.len() / max(df.height, 1)), "examples": bad.head(examples).to_list(),
                         "status": "ok", "message": r.get("message")})
        except Exception as exc:
            rows.append({"rule": r["name"], "severity": r.get("severity", "medium"), "violations": None, "share": None,
                         "examples": None, "status": f"error: {type(exc).__name__}: {exc}"[:160],
                         "message": r.get("message")})
    schema: dict = {"rule": pl.String, "severity": pl.String, "violations": pl.Int64, "share": pl.Float64,
                    "examples": pl.List(pl.Int64), "status": pl.String, "message": pl.String}
    return pl.DataFrame(rows, schema=schema)


def _recipe(df: pl.DataFrame, r: dict, cols: dict) -> pl.DataFrame:
    kind, p, name = r["kind"], dict(r.get("params") or {}), r["name"]
    c = lambda key: cols[p[key]]             # noqa: E731 - concept param -> column
    if kind == "formula":
        return df.with_columns(row_values(p["formula"], df, cols, name))
    if kind == "ratio":
        den = pl.col(c("denominator"))
        return df.with_columns(pl.when(den != 0).then(pl.col(c("numerator")) / den).otherwise(None).alias(name))
    if kind == "date_parts":
        d = pl.col(c("date"))
        return df.with_columns(d.dt.year().alias(f"{name}_year"), d.dt.month().alias(f"{name}_month"),
                               d.dt.quarter().alias(f"{name}_quarter"), d.dt.weekday().alias(f"{name}_weekday"),
                               (d.dt.weekday() >= 6).alias(f"{name}_is_weekend"))
    if kind == "rfm":
        ent, date = c("entity"), c("date")
        ref = df[date].max()
        aggs = [((pl.lit(ref) - pl.col(date).max()).dt.total_seconds() / 86400.0).alias(f"{name}_recency_days"),
                (pl.col(c("order")).n_unique() if "order" in p else pl.len()).cast(pl.Float64).alias(f"{name}_frequency")]
        if "amount" in p:
            aggs.append(pl.col(c("amount")).sum().cast(pl.Float64).alias(f"{name}_monetary"))
        return df.join(df.group_by(ent).agg(aggs), on=ent, how="left")
    if kind == "entity_aggregates":
        ent, val = c("entity"), c("value")
        fns = p.get("aggs") or ["mean", "sum", "count"]
        table = {"mean": pl.col(val).mean(), "sum": pl.col(val).sum(), "count": pl.col(val).count(),
                 "max": pl.col(val).max(), "min": pl.col(val).min(), "std": pl.col(val).std()}
        return df.join(df.group_by(ent).agg([table[f].cast(pl.Float64).alias(f"{name}_{f}") for f in fns]), on=ent,
                       how="left")
    if kind == "rolling":
        ent, date, val = c("entity"), c("date"), c("value")
        windows = [int(w) for w in (p.get("windows") or [3, 7])]
        out = df.with_row_index("__row").sort(ent, date)
        out = out.with_columns([pl.col(val).cast(pl.Float64).shift(1).rolling_mean(w, min_samples=1).over(ent)
                                .alias(f"{name}_mean_{w}") for w in windows])      # past values only (no leakage)
        return out.sort("__row").drop("__row")
    if kind == "time_since_last":
        ent, date = c("entity"), c("date")
        out = df.with_row_index("__row").sort(ent, date)
        out = out.with_columns(((pl.col(date) - pl.col(date).shift(1).over(ent)).dt.total_seconds() / 86400.0)
                               .alias(name))
        return out.sort("__row").drop("__row")
    if kind == "tenure":
        start = pl.col(c("start"))
        end = pl.col(c("end")) if "end" in p and p["end"] in cols else pl.lit(df[c("start")].max())
        return df.with_columns(((end - start).dt.total_seconds() / 86400.0).alias(name))
    raise FormulaError(f"unknown recipe kind {kind!r}")


def add_domain_features(df: pl.DataFrame, domain, mapping: ColumnMapping | None = None, *, recipes=None,
                        report: list | None = None) -> pl.DataFrame:
    """Apply the domain's feature recipes the data supports (or the named ``recipes``).

    Per-entity aggregates (RFM and friends) summarise the whole frame: compute them on training
    data, or per time window, to avoid leaking the future into the past."""
    pack = domain if isinstance(domain, DomainPack) else load_domain(domain)
    mapping = mapping or map_columns(df, pack)
    out = _numeric_view(df, pack, mapping)
    for r in pack.recipes:
        if recipes is not None and r["name"] not in recipes:
            continue
        p = r.get("params") or {}
        need = (names_in(p["formula"]) if r["kind"] == "formula" else
                {v for k, v in p.items() if k in _CONCEPT_PARAMS and k != "end"}) - set(mapping.columns)
        if need:
            if report is not None:
                report.append({"recipe": r["name"], "status": f"needs {', '.join(sorted(need))}"})
            continue
        try:
            before = set(out.columns)
            out = _recipe(out, r, mapping.columns)
            if report is not None:
                report.append({"recipe": r["name"], "status": "ok", "columns": sorted(set(out.columns) - before)})
        except Exception as exc:
            if report is not None:
                report.append({"recipe": r["name"], "status": f"error: {type(exc).__name__}: {exc}"[:160]})
    return out


def recommend_use_cases(df: pl.DataFrame, domain, mapping: ColumnMapping | None = None) -> pl.DataFrame:
    """The domain's ML use cases, feasible ones first, with the target column and metrics to use."""
    pack = domain if isinstance(domain, DomainPack) else load_domain(domain)
    mapping = mapping or map_columns(df, pack)
    rows = []
    for u in pack.use_cases:
        need = [*(u.get("requires") or []), *([u["target"]] if u.get("target") else [])]
        missing = [c for c in need if c not in mapping.columns]
        rows.append({"use_case": u["name"], "title": u.get("title", u["name"]), "task": u["task"],
                     "feasible": not missing, "target_column": mapping.columns.get(u.get("target")) if u.get("target") else None,
                     "missing": ", ".join(missing) or None, "metrics": ", ".join(u.get("metrics") or []),
                     "models": ", ".join(u.get("models") or []), "description": u.get("description")})
    out = pl.DataFrame(rows) if rows else pl.DataFrame(schema={"use_case": pl.String, "feasible": pl.Boolean})
    return out.sort("feasible", descending=True, maintain_order=True) if rows else out


@dataclasses.dataclass
class DomainReport:
    domain: str
    title: str
    version: str
    confidence: float | None
    mapping: ColumnMapping
    kpis: pl.DataFrame
    rules: pl.DataFrame
    use_cases: pl.DataFrame
    charts: list
    decisions: list
    recipes: list
    alternatives: list

    @property
    def violations(self) -> pl.DataFrame:
        return self.rules.filter(pl.col("violations").fill_null(0) > 0)

    def summary(self) -> str:
        conf = f" ({self.confidence:.0%} confidence)" if self.confidence is not None else ""
        lines = [f"Domain: {self.title}{conf} · pack v{self.version}",
                 f"  {len(self.mapping.columns)} columns mapped to concepts"
                 + (f"; confirm: {', '.join(self.mapping.needs_confirmation)}" if self.mapping.needs_confirmation else "")]
        ok = self.kpis.filter(pl.col("status") == "ok")
        if ok.height:
            lines.append("  KPIs:")
            for r in ok.iter_rows(named=True):
                v = r["value"]
                shown = f"{v:.1%}" if r["unit"] == "ratio" and v is not None else f"{v:,.4g}"
                lines.append(f"    {r['title']}: {shown}")
        bad = self.violations
        if bad.height:
            lines.append("  Business-rule violations:")
            for r in bad.iter_rows(named=True):
                lines.append(f"    [{r['severity']}] {r['rule']}: {r['violations']} row(s) ({r['share']:.1%})"
                             + (f" - {r['message']}" if r["message"] else ""))
        feas = self.use_cases.filter(pl.col("feasible")) if self.use_cases.height else self.use_cases
        if feas.height:
            lines.append("  Recommended ML use cases: " + ", ".join(
                f"{r['title']} ({r['task']}" + (f", target {r['target_column']}" if r["target_column"] else "") + ")"
                for r in feas.head(6).iter_rows(named=True)))
        if self.alternatives:
            lines.append("  Other candidate domains: " + ", ".join(f"{a.title} {a.confidence:.0%}" for a in self.alternatives))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return {"domain": self.domain, "title": self.title, "version": self.version, "confidence": self.confidence,
                "mapping": self.mapping.to_frame().to_dicts(), "needs_confirmation": self.mapping.needs_confirmation,
                "kpis": self.kpis.to_dicts(), "rules": self.rules.to_dicts(), "use_cases": self.use_cases.to_dicts(),
                "charts": self.charts, "decisions": self.decisions, "recipes": self.recipes,
                "alternatives": [dataclasses.asdict(a) for a in self.alternatives]}

    def to_markdown(self) -> str:
        out = [f"# {self.title} analysis", "", f"Domain pack `{self.domain}` v{self.version}"
               + (f", detected with {self.confidence:.0%} confidence." if self.confidence is not None else "."), "",
               "## Column mapping", "", "| Concept | Column | Confidence | Why |", "|---|---|---|---|"]
        for r in self.mapping.to_frame().iter_rows(named=True):
            out.append(f"| {r['concept']} | `{r['column']}` | {r['confidence']:.0%} | {r['reason']} |")
        if self.mapping.needs_confirmation:
            out += ["", f"**Please confirm:** {', '.join(self.mapping.needs_confirmation)}."]
        out += ["", "## KPIs", "", "| KPI | Value | Formula |", "|---|---|---|"]
        for r in self.kpis.iter_rows(named=True):
            v = "–" if r["value"] is None else (f"{r['value']:.1%}" if r["unit"] == "ratio" else f"{r['value']:,.4g}")
            out.append(f"| {r['title']} | {v if r['status'] == 'ok' else r['status']} | `{r['formula']}` |")
        out += ["", "## Business rules", "", "| Rule | Severity | Violations |", "|---|---|---|"]
        for r in self.rules.iter_rows(named=True):
            out.append(f"| {r['rule']} | {r['severity']} | {r['violations'] if r['status'] == 'ok' else r['status']} |")
        out += ["", "## ML use cases", "", "| Use case | Task | Feasible | Target | Metrics |", "|---|---|---|---|---|"]
        for r in self.use_cases.iter_rows(named=True):
            out.append(f"| {r['title']} | {r['task']} | {'yes' if r['feasible'] else 'needs ' + (r['missing'] or '')} | "
                       f"{r['target_column'] or ''} | {r['metrics']} |")
        if self.decisions:
            out += ["", "## Decisions", ""] + [f"- **{d.get('when')}** → {d.get('action')}" for d in self.decisions]
        return "\n".join(out) + "\n"


def analyze(df, domain=None, *, text: str | None = None, mapping: dict | ColumnMapping | None = None) -> DomainReport:
    """Detect (or use) the domain, map columns, compute KPIs, check business rules and recommend
    use cases: ``mlpilot.domains.analyze(df).summary()``."""
    from ..ingestion import read
    df = read(df) if not isinstance(df, pl.DataFrame) else df
    if isinstance(df, pl.LazyFrame):
        df = df.collect()
    alternatives: list = []
    confidence = None
    if domain is None:
        ranked = detect_domain(df, text=text)
        if not ranked:
            raise ValueError("No domain matches these columns; pass domain= explicitly")
        domain, confidence, alternatives = ranked[0].domain, ranked[0].confidence, ranked[1:3]
    pack = domain if isinstance(domain, DomainPack) else load_domain(domain)
    if isinstance(mapping, ColumnMapping):
        cm = mapping
    else:
        cm = map_columns(df, pack, overrides=mapping)
    recipes: list = []
    add_domain_features(df, pack, cm, report=recipes)
    charts = [c for c in pack.charts if not ({v for k, v in c.items() if k in ("x", "y", "color")} - set(cm.columns))]
    return DomainReport(pack.name, pack.title, pack.version, confidence, cm, compute_kpis(df, pack, cm),
                        check_rules(df, pack, cm), recommend_use_cases(df, pack, cm), charts, pack.decisions, recipes,
                        alternatives)


# ── glossary ───────────────────────────────────────────────────────────────
def glossary(domain=None, *, section: str | None = None, include_general: bool = True) -> pl.DataFrame:
    """Terminology as a table: one domain (plus the shared data-science terms) or every domain."""
    names = [domain] if domain else list_domains(include_general=True)["domain"].to_list()
    if domain and include_general and _resolve(domain) != "general":
        names.append("general")
    rows = []
    for n in names:
        p = load_domain(n)
        for t in p.glossary:
            if section and t.get("section") != section:
                continue
            rows.append({"domain": p.name, "term": t["term"], "full_form": t.get("full_form"),
                         "section": t.get("section"), "definition": t.get("definition"),
                         "formula": t.get("formula"), "related": ", ".join(t.get("related") or []) or None,
                         "columns": ", ".join(t.get("columns") or []) or None,
                         "kpis": ", ".join(t.get("kpis") or []) or None,
                         "use_cases": ", ".join(t.get("use_cases") or []) or None})
    schema = {k: pl.String for k in ("domain", "term", "full_form", "section", "definition", "formula", "related",
                                     "columns", "kpis", "use_cases")}
    return pl.DataFrame(rows, schema=schema)


def define(term: str, domain=None) -> list:
    """Every definition of a term (case-insensitive; matches the term or its full form)."""
    t = term.strip().lower()
    g = glossary(domain)
    hits = g.filter((pl.col("term").str.to_lowercase() == t) | (pl.col("full_form").str.to_lowercase() == t))
    return hits.to_dicts()


def search_terms(query: str, domain=None, *, limit: int = 20) -> pl.DataFrame:
    """Terms whose name, full form or definition mention ``query``."""
    q = query.strip().lower()
    g = glossary(domain)
    hit = (pl.col("term").str.to_lowercase().str.contains(q, literal=True)
           | pl.col("full_form").fill_null("").str.to_lowercase().str.contains(q, literal=True)
           | pl.col("definition").fill_null("").str.to_lowercase().str.contains(q, literal=True))
    rank = pl.when(pl.col("term").str.to_lowercase() == q).then(0).when(
        pl.col("term").str.to_lowercase().str.contains(q, literal=True)).then(1).otherwise(2)
    return g.filter(hit).with_columns(rank.alias("_r")).sort("_r", "domain").drop("_r").head(limit)
