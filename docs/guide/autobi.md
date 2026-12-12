# AutoBI: automatic dashboards and AI business intelligence

AutoBI turns a table into a business dashboard. You don't pick charts first. AutoBI reads the columns,
finds the KPIs (revenue, orders, customers, average order value), chooses the charts most worth showing,
and computes every number from the data. Then anyone can ask questions in plain English ("revenue by
region last 90 days"), change a chart, filter, save versions, schedule reports, and get alerts when a KPI
moves.

```python
import polars as pl
import mlpilot.autobi as bi

df = pl.read_parquet("sales.parquet")
dash, model = bi.auto_dashboard(df, name="Sales overview", currency="INR")
view = bi.render(dash, df, model)                 # KPI cards, charts with their data, insights, alerts

for k in view["kpis"]:
    print(k["label"], k["display"], f"{k['change']:+.1%}", view["period"]["compare_label"])
# Total Revenue ₹6.4Cr +12.8% vs previous 90 days ...

answer = bi.ask("top 5 products by revenue", df, model)
print(answer["answer"])                           # Laptop Pro 14 leads with ₹2.3Cr (35.9% of the ₹6.4Cr shown) ...
dash.add_tile(answer["chart"], model)             # "Add to Dashboard"

report = bi.generate_report(df, model, prompt="Monthly sales report with top products, regional performance and anomalies")
pdf, media_type, ext = bi.export(report, "pdf")   # or "xlsx", "html", "json"
```

In the console, open **AutoBI** in the sidebar (under *Business Intelligence*).

## How it works

```
table ─► semantic model ─► KPIs + chart recommendations ─► dashboard spec (JSON, versioned)
          (roles, business        (scored, diverse)               │
           meanings, formats)                                     ▼
question ─► rules or Claude ─► chart spec ─► validated ─► Polars query ─► chart data + a sentence
```

1. **The semantic model** (`bi.infer`). Each column gets a role: time, measure, dimension, geo,
   identifier, target or text. It also gets a business meaning (revenue, order_id, customer_id, region,
   category, channel, segment, product…), a default aggregation and a format (currency, integer, percent…).
   Text dates are parsed. You can correct any column (`model.override("city", role="dimension")`). Every
   override is checked against the allowed values.
2. **KPIs** are defined once, on the model: Total Revenue (sum), Orders (distinct order ids), Customers
   (distinct customer ids), Average Order Value (revenue ÷ orders), Units Sold. Every chart, answer and
   report that says "revenue" uses the same definition. Custom KPIs are saved per dataset in the Hub.
3. **Chart recommendations** (`bi.recommend`). Each candidate gets a score: a trend for the main measure
   over time, category share, regions, top products, channels, segments, a forecast, unusual days, a
   distribution and correlations. Candidates are then picked for variety (no two donuts on the same
   dimension). Each tile carries the reason it was chosen. Only sums and counts are shown as shares of
   a whole (a donut). Distinct counts, averages and ratios don't add up across groups (a customer who
   buys in two segments counts in both), so they get bars instead. Whole-number columns with few
   values (quantities, ratings) get one histogram bar per value.
4. **Queries are specs, never SQL.** A chart is a JSON spec: measures, dimensions (with a time grain),
   filters, a time range, sort, limit, and derived columns (share, growth, running total).
   `bi.validate` checks every column, aggregation and operator against allow-lists and the model. It caps
   the rows (5,000) and the dimensions, measures and filters, and adds the model's mandatory row filters.
   The query runs in Polars. `QueryResult.sql` is the equivalent SQL, shown for people to read; it is
   never executed. Filter values are always treated as data, never as code.
5. **Time.** Relative ranges ("last 90 days", "ytd", "last 6 months") are anchored to the latest date in
   the data, so an old extract still shows its own last 90 days. The KPI change compares the window with
   the one before it. For "all time" it compares the latest full month with the one before. A trend picks
   its grain from the span (day, week or month). Periods the data covers only in part (the first and
   last week, for example) are flagged, and answers compare full periods only.

## Ask MLPilot AI

`bi.ask(question, df, model)` returns the chart, its data, a one-sentence answer computed from the rows,
the SQL to read, the chart types it can switch to, and where the understanding came from:

- **Rules** (always available, offline). They handle trends and growth, top and bottom N, share and
  breakdowns, two groupings ("revenue by region and category", a stacked bar), compare ("North vs
  South"), two measures ("revenue vs quantity", a scatter), forecasts, unusual days, distributions,
  correlations, segments, filters by value ("Electronics revenue"), and time ranges.
- **Claude** (when `ANTHROPIC_API_KEY` is set and `AC_OFFLINE` isn't). Only the schema is sent: column
  names, roles, KPI ids, the date range and up to 30 values per dimension. Rows are never sent. Claude returns a
  structured chart spec, and that spec passes the same validation as a hand-written one. A spec that
  names an unknown column, or any API error or refusal, falls back to the rules, with a warning.
  `AC_AUTOBI_LLM=0` turns Claude off; `=1` turns it on.

The answer sentence is written from the result rows, not by a model. A number in it always matches the
chart.

## Chart types

A chart can switch to any type that fits its data (`bi.compatible_types`), in the console's type picker
too, without a new query. Ask by name ("treemap of…", "…on a map") or by what you want to know:

| Type | Shows | Fits | Ask, for example |
|---|---|---|---|
| Number, Gauge | one value; a gauge against a target, or else the previous period | one measure, no grouping | "revenue against a target of 7 crore", "orders gauge" |
| Line, Area | a trend | a date grouping | "monthly revenue trend" |
| Bar, Horizontal bar | a ranking | one grouping | "top products by revenue" |
| Stacked bar, Grouped bar | two groupings, as parts or side by side | two groupings | "revenue by region and channel side by side" |
| Combo | bars and a line on a second axis | two measures, or a measure and its growth | "monthly revenue with growth", "revenue and orders by month" |
| Donut, Treemap | parts of a whole (sums and counts only) | one grouping; a treemap nests two | "treemap of revenue by category and product" |
| Funnel | how much survives each step | a stage column, or several counts in order | "conversion funnel", "funnel of visits, carts and orders" |
| Waterfall | what moved a total between two periods | a sum or count and a category | "what drove revenue in the last 90 days" |
| Map | values at places | a geo column AutoBI can place | "revenue by city on a map" |
| Heatmap, Table | a grid of values; the rows | any | "revenue by region and category as a table" |
| Histogram, Box plot | a distribution; distributions by group | a numeric column | "distribution of revenue", "box plot of revenue by category" |
| Scatter, Bubble | two measures; three, with size | two or three measures | "revenue vs quantity", "bubble chart of products" |
| Forecast, Anomalies | the next periods with a 95% range; unusual days | a date column | "forecast next 3 months", "unusual days" |

A few rules keep these honest:

- **Waterfall.** The bridge goes from the previous period's total to this one's, one bar per category's
  change, the biggest movers first; the rest are summed into "Other". With a time range the previous
  period is the window of the same length before it; with all time it's the latest full month against
  the month before. When the changes would be slivers on top of the totals, the value axis is zoomed
  and the chart says "Axis doesn't start at zero".
- **Gauge.** The target comes from the chart ("a target of 7 crore", "target 95%") or from the KPI
  (`KPI.target`, set per dataset in the Hub). With no target, the gauge compares with the previous period.
- **Box plot.** Quartiles per group, whiskers at 1.5 × the interquartile range (Tukey); values beyond
  them are counted as outliers. Groups with fewer than 5 rows are left out.
- **Funnel.** Steps are ordered from the largest; the answer gives the share that makes it through and
  the biggest drop. Without a stage column (stage, step, phase, funnel), name the step counts instead.

### Maps

Places are found in built-in gazetteers: Indian states and union territories, about 120 Indian and world
cities, about 70 countries and the US states, with common spellings ("Bengaluru", "Bangalore",
"New Delhi", "UP", "CA"). A column is mappable when at least 60% of its values are found; the rest are
listed under the map. Without boundary shapes, a map draws a circle per place, its area proportional to
the value, at the place's approximate centre. Values that aren't places (North, South…) stay ranked bars,
and an answer that asked for a map says why.

To shade regions, register boundary shapes, a GeoJSON `FeatureCollection` of polygons with a name
property:

```python
from mlpilot.autobi import geo

geo.register_shapes("india_states", "india_states.geojson")     # or a dict, or a JSON string; key= picks the name property
```

or point `AC_AUTOBI_SHAPES` at a folder of `*.geojson` files (read the first time a map needs them).
Names are matched through the same aliases as the gazetteers, so a file's "Jammu & Kashmir" or "Orissa"
shades data that says "J&K" or "Odisha". Shapes are
simplified to at most 300 points per ring, and a map uses the set that matches at least 60% of its values.
AutoBI ships no boundaries: choose a source whose borders are right for your audience. For Indian
states, the [DataMeet](https://github.com/datameet/maps) `States/Admin2` shapefile (CC BY 4.0, current
to the 2019–2020 changes: Ladakh, and Dadra and Nagar Haveli and Daman and Diu) works once converted
to GeoJSON (`ogr2ogr -f GeoJSON states.geojson Admin2.shp`, or mapshaper) and simplified; credit
DataMeet wherever the map is shown.

## Dashboards

`Dashboard` is a plain spec: name, tiles, KPI ids, default filters and alert rules. It can be edited
like data:

```python
tile_id = dash.add_tile(chart, model, index=0)
dash.set_tile_type(tile_id, "donut", model)  # only types that fit the query (bi.compatible_types)
dash.move_tile(tile_id, 2); dash.remove_tile(tile_id)
dash.alerts = [{"kpi": "revenue", "op": "change_lt", "value": -0.10, "severity": "high"}]
dash.validate(model)                        # every tile, KPI, filter and alert rule is checked
view = bi.render(dash, df, model, filters={"filters": [{"column": "region", "op": "eq", "value": "North"}],
                                           "time_range": {"period": "90d"}})
```

One broken tile shows its error and never breaks the dashboard.

**Alert rules (AutoMonitor):** `lt` / `gt` compare a KPI's value; `change_lt` / `change_gt` compare its
change against the previous period (a fraction: -0.10 is a 10% drop). In the Hub, a refresh checks the
rules. Auto refresh does the same on a schedule. A rule that trips opens an alert under **Monitoring →
Alerts & Incidents**, at most once a day per rule.

## Insights

`bi.find_insights` returns ranked findings, each with the numbers behind it:

- growth against the previous period, and the leading category or product with its share;
- the biggest movers between the two windows, and unusual days (a robust z-score);
- customer concentration (the share of revenue from the top 20% of customers);
- weekday against weekend, strong correlations, and data-quality gaps.

`bi.summary` turns them into a short narrative. It uses Claude when enabled, otherwise a template. The
narrative says that patterns in historical data are associations, not proven causes.

## Forecasts and anomalies

- `bi.forecast` uses Holt's damped trend, chosen by grid search. It adds seasonal indices when there are
  at least two seasons, gives 95% intervals and a backtest error (MAPE).
- `bi.anomalies` uses a rolling median and MAD (robust z ≥ 3.5).
- A forecast tile always uses the full history, even when the dashboard shows 90 days, and drops a
  partial last period.

## Reports

```python
bi.generate_report(df, model, template="executive")        # executive, sales, customer, product, forecast, quality
bi.generate_report(df, model, prompt="Customer analysis by segment and channel")
bi.generate_report(df, model, dashboard=dash)              # the dashboard's own tiles
```

A prompt is split into parts, and each part goes through Ask MLPilot AI. A part that can't be answered
is listed under `skipped`; it is never made up. Every report has the KPIs, the sections (each a chart
spec with its data) and the insights. Exports:

- **HTML**: self-contained, escaped, no scripts.
- **Excel**: a summary sheet, then one sheet per section with a native chart.
- **PDF**: through matplotlib.

## In the Hub and the console

Every route is workspace-scoped and checked by role:

| Route | What it does | Role |
|---|---|---|
| `GET /api/workspaces/{ws}/autobi/datasets` | datasets AutoBI can read (latest versions) | viewer |
| `GET/PUT …/autobi/datasets/{id}/model` | the semantic model: currency, target, column overrides, custom KPIs; **row filters are admin-only** and always applied | viewer / data scientist / admin |
| `POST …/autobi/overview`, `/query`, `/render`, `/ask` | the automatic dashboard, a validated query, a dashboard spec rendered with filters, a question (audited) | viewer |
| `GET/POST …/autobi/dashboards`, `/folders` | saved dashboards: folders, search, owners, favourites, "shared with me" | viewer / data scientist |
| `/api/autobi/dashboards/{id}` and `/view`, `/tiles`, `/star`, `/duplicate`, `/versions`, `/restore`, `/refresh` | open, filter, add a tile, favourite, copy, the version history (30 kept, with who and why), restore, refresh and check alerts | by visibility |
| `GET/POST …/autobi/reports`, `/api/autobi/reports/{id}` and `/run`, `/export` | reports from templates, prompts or dashboards, on a schedule (daily, weekly, monthly or cron), exported as HTML, Excel, PDF or JSON | viewer / data scientist |
| `GET …/autobi/models`, `…/autobi/models/{name}` | the model performance dashboard: metrics, confusion matrix, ROC, feature importance, drift by feature, the metric across versions | viewer |

**Who can see and change a dashboard.** A dashboard is visible to the whole workspace (`access:
"workspace"`), or `private` to its owner and the people it's shared with. Owners, approvers and admins can
edit it, and so can data scientists it's shared with. Only the owner or an admin can change who sees it or
delete it. Every dataset, dashboard and report belongs to one workspace; asking for another workspace's
dataset returns 404.

**Scheduling.** The Hub's scheduler runs due reports and dashboard auto refreshes every minute. Approvers
can trigger the same pass with `POST …/autobi/reports/run-due`. The recipients stored on a report are for
your delivery integration; the Hub doesn't send email.

The console has five AutoBI views:

- **Overview**: KPI cards with sparklines and deltas, the trend with a Revenue / Orders / Customers
  switch, category share, regions, AI insights, top products, Ask MLPilot AI, Save as Dashboard, Export.
- **Interactive Analysis**: a fields panel, rows and values shelves, Chart / Table / Pivot / Correlation /
  Distribution / Geo Map / Advanced (SQL and spec), and an AI Co-Pilot that loads its answers into the
  builder.
- **Reports**: the AI Report Builder, templates, recent reports with downloads, a preview, and scheduled
  reports you can pause.
- **Saved Dashboards**: folders with counts, search, an owner filter and sorting, grid or list, favourites,
  and a details panel (auto refresh, tags, sharing, versions with restore). Opening a dashboard gives
  filters, edit mode (chart type, rename, resize, reorder, remove), alert rules, and Ask → add a tile.
- **Model Performance**: the registry's models as dashboards.

The demo (`mlpilot hub demo`) seeds a simulated sales dataset (`sales_analytics`, INR). The seed adds
six dashboards in five folders, favourites, a private dashboard shared with one person, an alert rule and
six reports. The data is labelled as simulated in the audit log.

## Limits

- Maps place cities, states and countries from built-in gazetteers. Shaded regions need boundary shapes
  that you register (see [Maps](#maps)); AutoBI doesn't ship any. Positions are approximate centres.
- Queries run in memory with Polars on the dataset version stored in the Hub. Very large tables belong in
  [ZeroGPU](zerogpu.md) or a warehouse first.
- Reports are generated on demand and on schedule. Delivery (email, Slack) is up to your integration.
