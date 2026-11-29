# Domain intelligence: API reference

Generated from the source docstrings. For a task-oriented introduction, read the [Domain intelligence guide](../guide/domain-intelligence.md).

**On this page:**

- [`mlpilot.domains`](#mlpilotdomains)
- [`mlpilot.domains.core`](#mlpilotdomainscore): `DomainPack`, `load_domain`, `register_domain`, `list_domains`, `validate_pack`, `ColumnMapping`, `map_columns`, `DomainMatch`, `detect_domain`, `compute_kpis`, `check_rules`, `add_domain_features`, `recommend_use_cases`, `DomainReport` …
- [`mlpilot.domains.expr`](#mlpilotdomainsexpr): `FormulaError`, `names_in`, `compile_formula`, `evaluate`, `row_mask`, `row_values`

---

## `mlpilot.domains`

<sub>Source: [`mlpilot/domains/__init__.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/domains/__init__.py)</sub>

Domain intelligence: industry knowledge MLPilot applies to your data.

```python
from mlpilot import domains
domains.list_domains()                      # 25 industries
rep = domains.analyze(sales_df)             # detect the domain, map columns, KPIs, rules, use cases
print(rep.summary())
rep.mapping.needs_confirmation              # low-confidence column matches to confirm
feats = domains.add_domain_features(sales_df, "retail")   # RFM, rolling demand, margins, ...
domains.define("RevPAR")                    # terminology with full forms, formulas, related KPIs
domains.glossary("banking", section="risk_compliance")
```

Each domain is a versioned YAML pack (`mlpilot/domains/packs`); a company pack can extend an
industry pack (`extends: retail`) and override KPI definitions or rules, and extra pack folders
are picked up from `MLPILOT_DOMAIN_PATH`. KPI formulas and rules use a safe expression language
(`mlpilot.domains.expr`): packs never run code.

---

## `mlpilot.domains.core`

<sub>Source: [`mlpilot/domains/core.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/domains/core.py)</sub>

Domain packs: what MLPilot knows about an industry, and how it applies that knowledge to data.

A pack (one YAML file per domain, versioned) holds:

* `concepts`   the data dictionary: canonical fields (`sku`, `revenue`, `order_date`), their
  column-name synonyms, expected type and meaning; `key: true` marks the fields that
  identify the domain
* `entities`   business entities and how they relate (customer -> order -> order line -> product)
* `kpis`       industry KPIs as formulas over concepts (see `mlpilot.domains.expr`)
* `rules`      business rules: row conditions that must hold, with a severity
* `recipes`    feature recipes (RFM, per-entity aggregates, rolling windows, ratios, tenure, ...)
* `use_cases`  ML problems for the domain: task, target concept, required concepts, models, metrics
* `metrics`    the evaluation metrics that matter for the domain's problems
* `charts`     standard visual analytics; `decisions` how predictions turn into actions
* `glossary`   terminology with full forms, definitions, related terms, columns, formulas, KPIs
  and use cases, grouped in the standard sections (:data:`SECTIONS`)

Packs can extend each other (`extends: retail`) so a company can override definitions without
copying the industry standard, and extra pack folders can be added with `MLPILOT_DOMAIN_PATH`.

### class `DomainPack`

```python
class DomainPack:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `title` | `str` | required |
| `version` | `str` | `'1.0'` |
| `group` | `str` | `''` |
| `description` | `str` | `''` |
| `aliases` | `list` | `list()` |
| `detectable` | `bool` | `True` |
| `concepts` | `dict` | `dict()` |
| `entities` | `list` | `list()` |
| `processes` | `list` | `list()` |
| `kpis` | `list` | `list()` |
| `rules` | `list` | `list()` |
| `recipes` | `list` | `list()` |
| `use_cases` | `list` | `list()` |
| `metrics` | `list` | `list()` |
| `charts` | `list` | `list()` |
| `decisions` | `list` | `list()` |
| `glossary` | `list` | `list()` |
| `source` | `str \| None` | `None` |

#### `DomainPack.from_dict()` *(classmethod)*

```python
from_dict(d: dict, source: str | None=None) -> 'DomainPack'
```

#### `DomainPack.to_dict()`

```python
to_dict() -> dict
```

#### `DomainPack.kpi()`

```python
kpi(name: str) -> dict
```

### `load_domain()`

```python
def load_domain(name_or_path) -> DomainPack
```

A domain pack by name or alias (`"retail"`, `"ecommerce"`) or from a YAML file.

### `register_domain()`

```python
def register_domain(pack) -> DomainPack
```

Add or override a domain at run time (a `DomainPack`, a dict or a YAML path).

### `list_domains()`

```python
def list_domains(*, include_general: bool=False) -> pl.DataFrame
```

### `validate_pack()`

```python
def validate_pack(pack: DomainPack) -> list
```

Problems in a pack (formulas referring to unknown concepts, bad recipe kinds, ...); empty when valid.

### class `ColumnMapping`

```python
class ColumnMapping:
```

Which column holds each concept, with a confidence per match.

| Field | Type | Default |
|---|---|---|
| `domain` | `str` | required |
| `columns` | `dict` | required |
| `confidence` | `dict` | required |
| `reasons` | `dict` | required |
| `threshold` | `float` | `0.8` |

#### `ColumnMapping.needs_confirmation` *(property)*

```python
needs_confirmation: list
```

Concepts matched with low confidence: ask the user before relying on them.

#### `ColumnMapping.confirm()`

```python
confirm(overrides: dict | None=None, *, drop=()) -> 'ColumnMapping'
```

Set concepts explicitly (`{"revenue": "net_sales"}`), drop wrong matches, and mark the rest as
confirmed (confidence 1).

#### `ColumnMapping.to_frame()`

```python
to_frame() -> pl.DataFrame
```

### `map_columns()`

```python
def map_columns(df: pl.DataFrame, domain, *, threshold: float=0.8, overrides: dict | None=None) -> ColumnMapping
```

Match the frame's columns to the domain's concepts.

Exact synonym (1.0) > the column contains every token of a synonym (0.85) > fuzzy name match
(0.7). A column whose type doesn't fit the concept (text for a numeric field) loses half its
confidence. Each column backs at most one concept.

### class `DomainMatch`

```python
class DomainMatch:
```

| Field | Type | Default |
|---|---|---|
| `domain` | `str` | required |
| `title` | `str` | required |
| `confidence` | `float` | required |
| `matched` | `list` | required |
| `key_matched` | `list` | required |

### `detect_domain()`

```python
def detect_domain(df: pl.DataFrame, *, text: str | None=None, top: int=5) -> list
```

Domains ranked by how well the columns (and an optional description, e.g. a goal) fit.

Confidence mixes the share of the domain's *key* concepts found (70%) with how many other
concepts matched (30%), plus a bonus when `text` names the domain.

### `compute_kpis()`

```python
def compute_kpis(df: pl.DataFrame, domain, mapping: ColumnMapping | None=None) -> pl.DataFrame
```

Every KPI of the domain that the data supports: value, unit, formula used, or why it was skipped.

### `check_rules()`

```python
def check_rules(df: pl.DataFrame, domain, mapping: ColumnMapping | None=None, *, examples: int=5) -> pl.DataFrame
```

Business-rule violations: one row per rule with the count, share and example row numbers.

### `add_domain_features()`

```python
def add_domain_features(df: pl.DataFrame, domain, mapping: ColumnMapping | None=None, *, recipes=None, report: list | None=None) -> pl.DataFrame
```

Apply the domain's feature recipes the data supports (or the named `recipes`).

Per-entity aggregates (RFM and friends) summarise the whole frame: compute them on training
data, or per time window, to avoid leaking the future into the past.

### `recommend_use_cases()`

```python
def recommend_use_cases(df: pl.DataFrame, domain, mapping: ColumnMapping | None=None) -> pl.DataFrame
```

The domain's ML use cases, feasible ones first, with the target column and metrics to use.

### class `DomainReport`

```python
class DomainReport:
```

| Field | Type | Default |
|---|---|---|
| `domain` | `str` | required |
| `title` | `str` | required |
| `version` | `str` | required |
| `confidence` | `float \| None` | required |
| `mapping` | `ColumnMapping` | required |
| `kpis` | `pl.DataFrame` | required |
| `rules` | `pl.DataFrame` | required |
| `use_cases` | `pl.DataFrame` | required |
| `charts` | `list` | required |
| `decisions` | `list` | required |
| `recipes` | `list` | required |
| `alternatives` | `list` | required |

#### `DomainReport.violations` *(property)*

```python
violations: pl.DataFrame
```

#### `DomainReport.summary()`

```python
summary() -> str
```

#### `DomainReport.to_dict()`

```python
to_dict() -> dict
```

#### `DomainReport.to_markdown()`

```python
to_markdown() -> str
```

### `analyze()`

```python
def analyze(df, domain=None, *, text: str | None=None, mapping: dict | ColumnMapping | None=None) -> DomainReport
```

Detect (or use) the domain, map columns, compute KPIs, check business rules and recommend
use cases: `mlpilot.domains.analyze(df).summary()`.

### `glossary()`

```python
def glossary(domain=None, *, section: str | None=None, include_general: bool=True) -> pl.DataFrame
```

Terminology as a table: one domain (plus the shared data-science terms) or every domain.

### `define()`

```python
def define(term: str, domain=None) -> list
```

Every definition of a term (case-insensitive; matches the term or its full form).

### `search_terms()`

```python
def search_terms(query: str, domain=None, *, limit: int=20) -> pl.DataFrame
```

Terms whose name, full form or definition mention `query`.

---

## `mlpilot.domains.expr`

<sub>Source: [`mlpilot/domains/expr.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/domains/expr.py)</sub>

A small, safe expression language for KPI formulas and business rules in domain packs.

Formulas are parsed with `ast` and translated to Polars expressions; only the operators and
functions below are accepted, so a domain pack (possibly written by a customer) can never run code.

* names: concepts of the domain (`revenue`, `order_id`), mapped to the user's columns
* numbers, strings, `True` / `False` / `None`
* arithmetic `+ - * / // % **`, comparisons, `and` / `or` / `not` (or `& | ~`)
* aggregations: `sum mean median min max std count n_unique first last share` (`share` = mean
  of a condition), `quantile(x, q)`
* row functions: ``abs log exp sqrt round clip(x, lo, hi) is_null(x) not_null(x) coalesce(a, b)
  year(d) month(d) day(d) weekday(d) days_between(a, b) today() if_else(cond, a, b)``
* `per(entity, aggregation)`: aggregate per entity first, then aggregate the results, e.g.
  `share(per(customer_id, n_unique(order_id)) > 1)` (repeat-customer rate)

### class `FormulaError`

```python
class FormulaError(ValueError):
```

### `names_in()`

```python
def names_in(formula: str) -> set
```

Concept names a formula refers to (function names excluded).

### `compile_formula()`

```python
def compile_formula(formula: str, mapping: dict) -> tuple
```

`(expr, per)` where `per` is `None` or `(entity_column, inner_expr)`.

### `evaluate()`

```python
def evaluate(formula: str, df: pl.DataFrame, mapping: dict)
```

A scalar (aggregated formula) from `df`.

### `row_mask()`

```python
def row_mask(formula: str, df: pl.DataFrame, mapping: dict) -> pl.Series
```

A boolean per row (a business rule): `True` where the rule holds; nulls count as holding.

### `row_values()`

```python
def row_values(formula: str, df: pl.DataFrame, mapping: dict, name: str) -> pl.Series
```
