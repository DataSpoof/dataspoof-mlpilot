# AutoBI (dashboards & AI business intelligence): API reference

Generated from the source docstrings. For a task-oriented introduction, read the [AutoBI (dashboards & AI business intelligence) guide](../guide/autobi.md).

**On this page:**

- [`mlpilot.autobi`](#mlpilotautobi)
- [`mlpilot.autobi.analytics`](#mlpilotautobianalytics): `forecast`, `next_periods`, `anomalies`
- [`mlpilot.autobi.charts`](#mlpilotautobicharts): `auto_grain`, `new_id`, `additive`, `compatible_types`, `set_type`, `recommend`, `merge_filters`, `materialize`, `validate_chart`
- [`mlpilot.autobi.dashboard`](#mlpilotautobidashboard): `Dashboard`, `default_period`, `auto_dashboard`, `kpis`, `data_quality`, `check_alerts`, `render`, `model_dashboard`
- [`mlpilot.autobi.demo`](#mlpilotautobidemo): `sales_data`, `funnel_data`
- [`mlpilot.autobi.geo`](#mlpilotautobigeo): `normalize`, `locate`, `mappable`, `register_shapes`, `shapes`, `clear_shapes`, `shapes_for`
- [`mlpilot.autobi.insights`](#mlpilotautobiinsights): `Insight`, `when`, `find`, `summary`
- [`mlpilot.autobi.nl`](#mlpilotautobinl): `Answer`, `llm_enabled`, `plural`, `parse`, `schema_context`, `parse_llm`, `ask`, `grains`
- [`mlpilot.autobi.query`](#mlpilotautobiquery): `QueryError`, `QueryResult`, `plain`, `validate`, `window`, `last_full_month`, `date_bounds`, `period_start`, `period_end`, `partial_periods`, `apply_filters`, `run`, `to_sql`
- [`mlpilot.autobi.report`](#mlpilotautobireport): `build`, `generate`, `treemap_layout`, `waterfall_range`, `svg_chart`, `to_html`, `to_excel`, `to_pdf`, `export`
- [`mlpilot.autobi.semantic`](#mlpilotautobisemantic): `tokens`, `label_of`, `Column`, `KPI`, `SemanticModel`, `infer`, `default_kpis`, `format_value`

---

## `mlpilot.autobi`

<sub>Source: [`mlpilot/autobi/__init__.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/__init__.py)</sub>

MLPilot AutoBI: AI-powered business intelligence and automatic dashboards.

Give it a cleaned table and it finds the business meaning of each column (dates, measures, categories,
places, ids), defines the KPIs, picks the charts, writes the insights, answers questions in plain
English, and builds reports you can export as HTML, Excel or PDF. Every number is computed from the
data by the Polars query engine; the AI (Claude, when configured) only ever proposes *query specs*,
which are validated against the semantic model before they run.

    import mlpilot.autobi as bi
    dash, model = bi.auto_dashboard(df)            # KPIs, charts, filters
    view = bi.render(dash, df, model)              # values, deltas, sparklines, tile rows, insights
    bi.ask("top 5 products by revenue in North", df, model)
    report = bi.generate_report(df, model, template="sales")
    open("sales.html", "w").write(bi.to_html(report))

The Hub serves it at `/api/workspaces/{ws}/autobi/...` and in the console under AutoBI.

---

## `mlpilot.autobi.analytics`

<sub>Source: [`mlpilot/autobi/analytics.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/analytics.py)</sub>

Small, dependable time-series tools for dashboards: a forecast with a backtest, and robust anomaly flags.

The forecast is Holt's linear method with a damped trend (smoothing parameters chosen by one-step
error), with multiplicative seasonal indices when there are at least two full seasons. It reports a
backtest on the last points it was not fitted on, so a dashboard can say how wrong it has been. For
heavier forecasting (many series, covariates, gradient boosting) use `mlpilot.forecast`.

### `forecast()`

```python
def forecast(values, horizon: int=3, *, grain: str='month', backtest: bool=True) -> dict
```

Forecast `horizon` steps after `values`. Returns ``{"forecast", "lower", "upper", "method",
"backtest_mape"}`` (95 % intervals from the one-step errors).

### `next_periods()`

```python
def next_periods(last: dt.date, grain: str, n: int) -> list[dt.date]
```

### `anomalies()`

```python
def anomalies(values, *, threshold: float=3.5, min_points: int=14) -> list[dict]
```

Points far from the typical level: robust z-scores (median and MAD) against a rolling baseline.
Returns one dict per point: `{"z", "expected", "anomaly"}`.

---

## `mlpilot.autobi.charts`

<sub>Source: [`mlpilot/autobi/charts.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/charts.py)</sub>

Chart recommendation and rendering.

A chart is a plain dict: a type, a title and either a query spec (see `mlpilot.autobi.query`) or one
of the special kinds below. `recommend` scores candidate charts from the semantic model (a date and
revenue make a trend line; a category and sales a bar or a share; a region a regional view; a product and
quantity a top-products list ...) and keeps the best `k` that don't repeat each other. `materialize`
runs a chart against the data with the dashboard's filters and returns rows ready to plot.

Query chart types: `kpi`, `gauge` (a number against a target), `line`, `area`, `bar`, `hbar`,
`stacked_bar`, `grouped_bar`, `combo` (bars plus a line on a second axis), `donut`, `treemap`,
`funnel`, `geo` (ranked places), `map` (places on a map), `heatmap` and `table`.

Special kinds: `histogram` (one numeric column), `correlation` (a heatmap of numeric columns),
`scatter` (two numeric columns, sampled), `forecast` (a measure over time plus the next periods),
`anomalies` (a measure per day with unusual days flagged), `waterfall` (what moved a measure between
two periods, by a dimension), `box` (the spread of single values per group) and `bubble` (each member
of a dimension placed by two measures and sized by a third).

### `auto_grain()`

```python
def auto_grain(lo: dt.date | None, hi: dt.date | None) -> str
```

### `new_id()`

```python
def new_id(prefix: str='t') -> str
```

### `additive()`

```python
def additive(measure: dict, model: SemanticModel) -> bool
```

True when the measure's group values add up to its total (a sum or a count).

Distinct counts, averages and ratios don't: a customer who buys in two segments is counted in
both, so their shares of a whole (a donut) would be wrong.

### `compatible_types()`

```python
def compatible_types(chart: dict, model: SemanticModel) -> list[str]
```

The chart types this chart can switch to without changing its data.

### `set_type()`

```python
def set_type(chart: dict, new_type: str, model: SemanticModel) -> dict
```

### `recommend()`

```python
def recommend(model: SemanticModel, df: pl.DataFrame | None=None, *, k: int=8) -> list[dict]
```

The `k` most useful charts for this data, scored and de-duplicated, best first.

### `merge_filters()`

```python
def merge_filters(query: dict, global_filters: dict | None, model: SemanticModel, *, pin_time: bool=False) -> dict
```

The chart's query with the dashboard's filters: the dashboard's time range unless the chart pins its
own, and the dashboard's filters added to the chart's (on columns the data has).

### `materialize()`

```python
def materialize(chart: dict, df, model: SemanticModel, global_filters: dict | None=None, *, prepared: bool=False) -> dict
```

Run one chart. Returns `{"rows", "columns", "sql"?, "meta"?}`, or `{"error"}` for a bad chart
(one broken tile never breaks a dashboard).

### `validate_chart()`

```python
def validate_chart(chart: dict, model: SemanticModel) -> dict
```

Check a chart before it is saved: its type, its kind and its query (raises `QueryError`/`ValueError`).

---

## `mlpilot.autobi.dashboard`

<sub>Source: [`mlpilot/autobi/dashboard.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/dashboard.py)</sub>

Dashboards: KPI cards, chart tiles, global filters, alerts, and the model-performance dashboard.

`auto_dashboard(df)` profiles the data into a semantic model, picks the KPIs and the best charts and
returns an editable `Dashboard`. `render` computes everything on it for a set of filters: KPI
values with the change against the previous window and a sparkline, every tile's rows, the insights,
and the alert rules that tripped. Tiles can be added, removed, moved, retyped and retitled; the spec is
plain JSON (`to_dict`/`from_dict`) so the Hub can version it.

### class `Dashboard`

```python
class Dashboard:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `tiles` | `list` | `list()` |
| `kpis` | `list` | `list()` |
| `filters` | `dict` | `dict()` |
| `description` | `str` | `''` |
| `alerts` | `list` | `list()` |

#### `Dashboard.tile()`

```python
tile(tile_id: str) -> dict
```

#### `Dashboard.add_tile()`

```python
add_tile(chart: dict, model: SemanticModel, index: int | None=None) -> str
```

#### `Dashboard.remove_tile()`

```python
remove_tile(tile_id: str) -> None
```

#### `Dashboard.move_tile()`

```python
move_tile(tile_id: str, index: int) -> None
```

#### `Dashboard.set_tile_type()`

```python
set_tile_type(tile_id: str, new_type: str, model: SemanticModel) -> None
```

#### `Dashboard.update_tile()`

```python
update_tile(tile_id: str, model: SemanticModel, **changes) -> None
```

#### `Dashboard.validate()`

```python
validate(model: SemanticModel) -> Dashboard
```

Check every tile, KPI, filter and alert against `model` (raises `ValueError`/`QueryError`).

#### `Dashboard.to_dict()`

```python
to_dict() -> dict
```

#### `Dashboard.from_dict()` *(classmethod)*

```python
from_dict(d: dict) -> Dashboard
```

### `default_period()`

```python
def default_period(df, model: SemanticModel) -> dict | None
```

Last 90 days when there is at least six months of data; otherwise everything.

### `auto_dashboard()`

```python
def auto_dashboard(df: pl.DataFrame, *, name: str | None=None, target: str | None=None, currency: str | None=None, model: SemanticModel | None=None, k: int=8, period: dict | str | None='auto') -> tuple
```

Build a dashboard for `df`. Returns `(Dashboard, SemanticModel)`.

### `kpis()`

```python
def kpis(df, model: SemanticModel, ids: list[str] | None=None, *, filters: dict | None=None, prepared: bool=False) -> dict
```

KPI cards for a time window: `{"period": {...}, "cards": [...]}`. Each card has the value, the value in
the previous window of the same length, the change, and a sparkline of the KPI over the window.

### `data_quality()`

```python
def data_quality(df: pl.DataFrame) -> dict
```

A simple, explainable score: completeness (non-missing cells) times the share of rows that aren't duplicates.

### `check_alerts()`

```python
def check_alerts(dash: Dashboard, cards: list[dict]) -> list[dict]
```

AutoMonitor: the alert rules that tripped for these KPI cards.

### `render()`

```python
def render(dash: Dashboard, df, model: SemanticModel, *, filters: dict | None=None, with_insights: bool=True, prepared: bool=False) -> dict
```

Everything a dashboard shows, computed for `filters` (default: the dashboard's own).

### `model_dashboard()`

```python
def model_dashboard(name: str, version: int | None, metrics: dict, details: dict | None=None, *, drift: list | None=None, history: list | None=None) -> dict
```

A model performance dashboard from registry facts: metric cards, confusion matrix, ROC curve,
feature importance, drift per feature and the metric across versions. Only what's recorded is shown.

---

## `mlpilot.autobi.demo`

<sub>Source: [`mlpilot/autobi/demo.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/demo.py)</sub>

A simulated retail sales table for demos and tests. Every value is generated (seeded); none is real.

It has what a BI tool should find on its own: a date, order and customer ids, revenue and quantity,
product, category, region, city, state, channel and segment, a seasonal trend, a few injected spikes, and a
handful of missing values.

### `sales_data()`

```python
def sales_data(n: int=20000, *, start: str='2025-01-01', end: str='2026-06-30', seed: int=0, customers: int=4000) -> pl.DataFrame
```

`n` simulated order lines between `start` and `end` (revenue in INR).

### `funnel_data()`

```python
def funnel_data(visitors: int=6000, *, start: str='2026-03-01', days: int=120, seed: int=0) -> pl.DataFrame
```

A web conversion funnel as an event log: one row for every stage a visitor reached, so counting
visitors by `stage` gives the funnel. Mobile visitors drop more at checkout, email visitors convert
best, and paid orders carry revenue (INR).

---

## `mlpilot.autobi.geo`

<sub>Source: [`mlpilot/autobi/geo.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/geo.py)</sub>

Places on a map: a small built-in gazetteer, and boundary shapes you supply.

AutoBI places a geographic column on a map in two ways:

* **Bubbles** (always available, offline). Indian states and union territories, Indian and world
  cities, countries and US states are in a built-in table of approximate centre points, with common
  aliases ("Bombay", "Bangalore", "Orissa", "USA", "UAE", "CA"). Each value becomes a bubble sized by
  the measure. `locate` matches a column's values against each table and uses the one that
  matches best, so "Georgia" in a column of US states is the state.
* **Shaded regions** (a choropleth) when you register boundary shapes with `register_shapes` or
  put `.geojson` files in the directory named by `AC_AUTOBI_SHAPES`. AutoBI ships no boundaries:
  use the ones your organisation is required to use (for India, the Survey of India's).

The coordinates are approximate centres for drawing, not survey data.

### `normalize()`

```python
def normalize(name) -> str
```

Lower case, accents and punctuation removed, "&" kept: `"São Paulo"` -> `"sao paulo"`.

### `locate()`

```python
def locate(values, business: str | None=None) -> dict
```

Place a column's values: `{"table", "points": {value: [lat, lon]}, "missing": [...], "coverage"}`.

Each built-in table is tried. The one that places the most values wins; on a tie, the one meant
for the column's business meaning (city, state, country ...).

### `mappable()`

```python
def mappable(column) -> bool
```

True when at least 60% of a column's known values can be placed on a map (built-in or registered).

### `register_shapes()`

```python
def register_shapes(name: str, geojson, *, key: str | None=None, max_points: int=300, attribution: str | None=None) -> int
```

Register boundary shapes (a GeoJSON FeatureCollection as a dict, a JSON string or a file path)
so a map of matching values is shaded by value. `key` is the feature property holding the place
name (default: the first of `name`, `st_nm`, `NAME_1`, `state` ... that the features have).
Rings are rounded to 3 decimals and thinned to `max_points` points. `attribution` (or an
`"attribution"` member of the FeatureCollection) is the credit shown under every map that uses
the shapes, as licences such as CC BY require. Returns the number of features.

### `shapes()`

```python
def shapes() -> dict
```

The registered shape sets, after loading any `.geojson` files in `AC_AUTOBI_SHAPES`.

### `clear_shapes()`

```python
def clear_shapes() -> None
```

### `shapes_for()`

```python
def shapes_for(values) -> dict | None
```

The registered shape set that matches these values best (60% or more), as
`{"name", "features": [{"value": <data value or None>, "name", "rings"}], "attribution"?}`, largest
places first; `None` when none fits.

---

## `mlpilot.autobi.insights`

<sub>Source: [`mlpilot/autobi/insights.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/insights.py)</sub>

AutoInsights: the findings a business reader should see first, each with the numbers behind it.

Every insight is computed from the data (growth against the previous window, the leading member of a
category and its share, the biggest movers, unusual days, customer concentration, weekly rhythm,
measures that move together, missing data). `summary` turns them into a short narrative: with
Claude when it's configured (only the insight sentences and their aggregates are sent, never rows),
otherwise with a template.

### class `Insight`

```python
class Insight:
```

| Field | Type | Default |
|---|---|---|
| `kind` | `str` | required |
| `headline` | `str` | required |
| `detail` | `str` | `''` |
| `tone` | `str` | `'neutral'` |
| `score` | `float` | `0.5` |
| `evidence` | `dict` | `dict()` |
| `ask` | `str \| None` | `None` |

#### `Insight.to_dict()`

```python
to_dict() -> dict
```

### `when()`

```python
def when(label: str) -> str
```

`"Last 90 days"` -> `"in the last 90 days"`; `"June 2026"` -> `"in June 2026"`.

### `find()`

```python
def find(df, model: SemanticModel, *, lf: pl.LazyFrame | None=None, time_range: dict | None=None, max_insights: int=8) -> list[Insight]
```

The top findings for `df` (optionally within a time window), best first.

### `summary()`

```python
def summary(insights: list[Insight], *, context: dict | None=None, use_llm: bool | None=None, client=None) -> dict
```

An executive summary of the insights: `{"text", "source"}` (`"llm:<model>"` or `"template"`).

---

## `mlpilot.autobi.nl`

<sub>Source: [`mlpilot/autobi/nl.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/nl.py)</sub>

Ask MLPilot AI: a question in plain English becomes a chart, its data and a one-line answer.

Two ways to understand the question, and the same safety for both:

* **Claude** (when configured): it receives the question and the *schema* (column names, roles, KPI
  definitions, the most frequent labels of each category column, the date range) — never rows — and
  returns a structured chart spec (JSON schema enforced by the API).
* **Rules**: a deterministic parser for the common phrasings (top N, X by Y, trends, shares, growth,
  forecasts, anomalies, distributions, correlations, "in <value>", "last 6 months" ...). It is used
  when Claude isn't configured, can't be reached, declines, or returns a spec that fails validation.

Either way the spec is checked by `mlpilot.autobi.charts.validate_chart` (allow-listed columns,
aggregations and operators, a row cap, the model's mandatory filters) and run by the Polars query
engine. The answer sentence is computed from the result, not written by the model.

### class `Answer`

```python
class Answer(dict):
```

`{"question", "chart", "data", "answer", "source", "intent", "warnings", "sql"}`.

### `llm_enabled()`

```python
def llm_enabled() -> bool
```

Claude is used when credentials are configured and the process isn't offline (`AC_OFFLINE=1`).
`AC_AUTOBI_LLM=0` turns it off, `=1` forces it on (e.g. with an `ant auth login` profile).

### `plural()`

```python
def plural(word: str) -> str
```

### `parse()`

```python
def parse(question: str, model: SemanticModel, df=None) -> dict
```

The rule parser: question -> chart dict (not yet validated).

### `schema_context()`

```python
def schema_context(model: SemanticModel, df=None, *, max_members: int=30) -> dict
```

What Claude is told about the table: names, roles and labels of columns, KPI definitions, category labels
(the most frequent `max_members`) and the date range. No rows.

### `parse_llm()`

```python
def parse_llm(question: str, model: SemanticModel, df=None, *, client=None, llm_model: str=DEFAULT_MODEL) -> tuple
```

Ask Claude for a chart spec. Returns `(chart, source, explanation)`; raises on any failure.

### `ask()`

```python
def ask(question: str, df, model: SemanticModel, *, filters: dict | None=None, use_llm: bool | None=None, client=None, llm_model: str=DEFAULT_MODEL) -> Answer
```

Answer a question: a validated chart, its data and a sentence. `filters` are the dashboard's.

### `grains()`

```python
def grains() -> tuple
```

---

## `mlpilot.autobi.query`

<sub>Source: [`mlpilot/autobi/query.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/query.py)</sub>

Safe analytical queries: a small JSON spec, validated against the semantic model, run with Polars.

Nothing here executes text written by a person or by an AI. A question becomes a `dict` spec
(measures, dimensions, filters, a time range, a sort, a limit); `validate` checks every column,
aggregation and operator against allow-lists and the semantic model, caps the row count and adds the
model's mandatory row filters; `run` compiles it to a Polars lazy query. The equivalent SQL is
rendered for people to read (`QueryResult.sql`); it is never executed.

Spec:

```
{"measures":   [{"column": "revenue", "agg": "sum"}, {"kpi": "aov"}],
 "dimensions": [{"column": "order_date", "grain": "month"}, {"column": "region"}],
 "filters":    [{"column": "region", "op": "in", "value": ["North", "South"]}],
 "time_range": {"last": 6, "unit": "month"},          # or {"period": "90d"} / {"start": ..., "end": ...}
 "sort": {"by": "Revenue", "desc": true}, "limit": 10, "others": false,
 "derive": ["share" | "growth" | "cumulative"]}
```

Relative time ranges are anchored to the latest date in the data, so a static extract still shows its
own "last 30 days".

### class `QueryError`

```python
class QueryError(ValueError):
```

The spec asks for something the semantic model doesn't allow (unknown column, bad aggregation ...).

### class `QueryResult`

```python
class QueryResult:
```

| Field | Type | Default |
|---|---|---|
| `frame` | `pl.DataFrame` | required |
| `spec` | `dict` | required |
| `columns` | `list` | `list()` |
| `sql` | `str` | `''` |
| `rows_scanned` | `int` | `0` |
| `truncated` | `bool` | `False` |
| `partial` | `list` | `list()` |

#### `QueryResult.records()`

```python
records() -> list[dict]
```

#### `QueryResult.to_dict()`

```python
to_dict() -> dict
```

### `plain()`

```python
def plain(obj)
```

`obj` with numpy scalars/arrays, dates, tuples and NaN made JSON-safe (for APIs and stored specs).

### `validate()`

```python
def validate(spec: dict, model: SemanticModel) -> dict
```

Return a normalised copy of `spec` or raise `QueryError`. Mandatory row filters are added.

### `window()`

```python
def window(tr: dict | None, lo: dt.date | None, hi: dt.date | None) -> tuple
```

`(start, end, prev_start, prev_end, label)` for a validated time range; `end` is inclusive.
`prev_*` is the window of the same length just before (`None` when the data doesn't reach it).

### `last_full_month()`

```python
def last_full_month(hi)
```

The latest calendar month the data covers completely.

### `date_bounds()`

```python
def date_bounds(lf: pl.LazyFrame, col: str) -> tuple
```

### `period_start()`

```python
def period_start(d: dt.date, grain: str) -> dt.date
```

### `period_end()`

```python
def period_end(d: dt.date, grain: str) -> dt.date
```

The last day of the period that starts at (or contains) `d`.

### `partial_periods()`

```python
def partial_periods(lo, hi, grain: str | None) -> list[str]
```

Start dates (ISO) of the first/last periods that `lo`..`hi` covers only in part.

### `apply_filters()`

```python
def apply_filters(lf: pl.LazyFrame, spec: dict, model: SemanticModel, *, window_override: tuple | None=None)
```

The filtered frame and the time window used (`(start, end)` or `None`).

### `run()`

```python
def run(df, model: SemanticModel, spec: dict, *, prepared: bool=False, validated: bool=False, window_override: tuple | None=None) -> QueryResult
```

Validate (unless `validated`) and run `spec` on `df` (a DataFrame or LazyFrame).

### `to_sql()`

```python
def to_sql(spec: dict, model: SemanticModel, table: str='data') -> str
```

The SQL a person would write for `spec` (shown next to AI answers; never executed).

---

## `mlpilot.autobi.report`

<sub>Source: [`mlpilot/autobi/report.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/report.py)</sub>

AutoReport: reports built from a dashboard, a template or a prompt, exported as HTML, Excel or PDF.

A report is plain JSON: a title, the period, KPI cards, an executive summary, sections (a chart's rows
and a one-line finding) and the insights. Exports:

* `to_html` — one self-contained, printable page (inline SVG charts, no scripts, no external files);
* `to_excel` — a Summary sheet plus one sheet per section with its table and a native Excel chart (openpyxl);
* `to_pdf` — one page of summary and one page per section (matplotlib; needs `matplotlib` installed).

### `build()`

```python
def build(rendered: dict, *, title: str | None=None, kind: str='executive', sections: list | None=None, narrative: dict | None=None, prompt: str | None=None, quality: dict | None=None) -> dict
```

A report from a rendered dashboard (see `mlpilot.autobi.dashboard.render`).

### `generate()`

```python
def generate(df, model: SemanticModel, *, dashboard: Dashboard | None=None, template: str | None=None, prompt: str | None=None, title: str | None=None, filters: dict | None=None, use_llm: bool | None=None, client=None) -> dict
```

Build a report: from a `template` (see `TEMPLATES`), from a `prompt` (each part of it becomes a
section through Ask MLPilot AI; parts it can't answer are listed, not invented), or from a `dashboard`.

### `treemap_layout()`

```python
def treemap_layout(items: list[tuple], x: float, y: float, w: float, h: float) -> list[tuple]
```

Rectangles for `[(key, value), ...]` filling `(x, y, w, h)`: split the sorted values into two halves
of near-equal sum, along the longer side, recursively. Returns `[(key, value, x, y, w, h), ...]`.

### `waterfall_range()`

```python
def waterfall_range(rows: list[dict]) -> tuple[float, float, bool]
```

The value axis of a waterfall: from zero, unless the changes would be slivers on top of the totals; then
zoomed to the part that moves (`zoomed` is True and the chart says so).

### `svg_chart()`

```python
def svg_chart(section: dict, currency: str | None=None, width: int=640, height: int=240) -> str
```

A small static SVG of a section (every chart type but the correlation heatmap, which is a table).
Empty string when there's nothing to draw.

### `to_html()`

```python
def to_html(report: dict) -> str
```

### `to_excel()`

```python
def to_excel(report: dict) -> bytes
```

### `to_pdf()`

```python
def to_pdf(report: dict) -> bytes
```

A PDF: a summary page, then one page per section. Needs `matplotlib`.

### `export()`

```python
def export(report: dict, fmt: str) -> tuple[bytes, str, str]
```

`(content, media_type, file extension)` for `fmt` in `html`, `xlsx`, `pdf`, `json`.

---

## `mlpilot.autobi.semantic`

<sub>Source: [`mlpilot/autobi/semantic.py`](https://github.com/DataSpoof/dataspoof-mlpilot/blob/main/mlpilot/autobi/semantic.py)</sub>

The semantic layer: what each column means to the business, and how its numbers are formatted.

A `SemanticModel` is inferred from a (cleaned) table and can be corrected by hand. Every query,
chart, KPI and AI answer goes through it, so a KPI such as "Total Revenue" means the same thing on
every dashboard, in every report and in every answer.

Roles: `time` (dates), `measure` (numbers you add or average), `dimension` (categories you group
by), `geo` (a dimension that is a place), `identifier` (ids: counted, never summed), `target` (the
column a model predicts), `text` (free text: not charted).

### `tokens()`

```python
def tokens(name: str) -> list[str]
```

`"OrderDate"` / `"order_date"` / `"order-date"` -> `["order", "date"]`.

### `label_of()`

```python
def label_of(name: str) -> str
```

A readable label: `"total_revenue_inr"` -> `"Total Revenue Inr"`; keeps short acronyms upper case.

### class `Column`

```python
class Column:
```

| Field | Type | Default |
|---|---|---|
| `name` | `str` | required |
| `dtype` | `str` | required |
| `role` | `str` | required |
| `label` | `str` | `''` |
| `business` | `str \| None` | `None` |
| `agg` | `str` | `'count'` |
| `format` | `str` | `'number'` |
| `distinct` | `int` | `0` |
| `null_pct` | `float` | `0.0` |
| `members` | `list` | `list()` |
| `cast` | `str \| None` | `None` |

### class `KPI`

```python
class KPI:
```

A named business metric: a measure with its aggregation, or the ratio of two KPIs.

| Field | Type | Default |
|---|---|---|
| `id` | `str` | required |
| `label` | `str` | required |
| `column` | `str \| None` | `None` |
| `agg` | `str` | `'sum'` |
| `numerator` | `str \| None` | `None` |
| `denominator` | `str \| None` | `None` |
| `format` | `str` | `'number'` |
| `good` | `str` | `'up'` |
| `target` | `float \| None` | `None` |

### class `SemanticModel`

```python
class SemanticModel:
```

Column roles, business meanings, default aggregations, KPI definitions and number formats.

**Constructor**

```python
SemanticModel(columns: dict[str, Column], *, rows: int=0, currency: str | None=None, target: str | None=None, kpis: list[KPI] | None=None, row_filters: list | None=None, locale: str | None=None)
```

#### `SemanticModel.column()`

```python
column(name: str) -> Column
```

#### `SemanticModel.by_role()`

```python
by_role(*roles: str) -> list[Column]
```

#### `SemanticModel.measures()`

```python
measures() -> list[Column]
```

#### `SemanticModel.dimensions()`

```python
dimensions() -> list[Column]
```

#### `SemanticModel.business()`

```python
business(meaning: str) -> Column | None
```

#### `SemanticModel.time` *(property)*

```python
time: Column | None
```

#### `SemanticModel.primary_measure` *(property)*

```python
primary_measure: Column | None
```

#### `SemanticModel.kpi()`

```python
kpi(kpi_id: str) -> KPI
```

#### `SemanticModel.fmt()`

```python
fmt(value, format: str='number') -> str
```

#### `SemanticModel.prepare()`

```python
prepare(df: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame
```

The table as the model sees it: text dates parsed. Columns the model doesn't know are kept.

#### `SemanticModel.to_dict()`

```python
to_dict() -> dict
```

#### `SemanticModel.from_dict()` *(classmethod)*

```python
from_dict(d: dict) -> SemanticModel
```

#### `SemanticModel.override()`

```python
override(name: str, **changes) -> SemanticModel
```

Correct one column (`role=`, `business=`, `agg=`, `format=`, `label=`). KPIs are re-derived
unless they were customised.

#### `SemanticModel.describe()`

```python
describe() -> list[dict]
```

One row per column for the UI's fields panel.

#### `SemanticModel.from_frame()` *(classmethod)*

```python
from_frame(df: pl.DataFrame, *, target: str | None=None, currency: str | None=None, overrides: dict | None=None, max_members: int=50) -> SemanticModel
```

### `infer()`

```python
def infer(df: pl.DataFrame, *, target: str | None=None, currency: str | None=None, overrides: dict | None=None, max_members: int=50) -> SemanticModel
```

Infer a `SemanticModel` from a table. `overrides`: `{column: {"role": ..., "business": ...}}`.

### `default_kpis()`

```python
def default_kpis(model: SemanticModel) -> list[KPI]
```

The business's headline numbers, from what the columns mean.

### `format_value()`

```python
def format_value(value, format: str='number', currency: str | None=None) -> str
```

Compact, locale-aware: `₹48.6L` / `₹1.2Cr` for INR, `$4.2M` for USD, `12.4%`, `8,420`.
