# Domain intelligence

MLPilot ships knowledge of **25 industries**. Give it a dataset and it recognises the industry,
maps your columns to the business concepts it knows, computes the industry's KPIs, checks its
business rules, adds industry feature recipes and recommends the ML problems worth solving - and it
asks for confirmation instead of guessing when a column match is weak.

```python
import mlpilot as ac

rep = ac.domains.analyze(sales_df)          # or analyze(df, "banking")
print(rep.summary())
```

```text
Domain: Retail and E-commerce (82% confidence) · pack v1.0
  8 columns mapped to concepts
  KPIs:
    Total revenue: 8,489
    Average order value (AOV): 84.89
    Repeat-customer rate: 100.0%
  Business-rule violations:
    [high] quantity_not_negative: 3 row(s) (1.0%) - Negative quantities must be flagged as returns
  Recommended ML use cases: Demand forecasting (forecasting, target Qty), Customer churn (lapse) (binary), …
```

`rep.to_markdown()` writes the report; `rep.mapping.needs_confirmation` lists low-confidence
matches; `rep.mapping.confirm({"revenue": "net_sales"}, drop=["discount"])` fixes them.

## The industries

| Group | Domains |
|---|---|
| Commerce & business | Retail & e-commerce, Banking & financial services, Insurance, Marketing & advertising, Sales & CRM |
| Industrial & supply chain | Manufacturing, Transportation & logistics, Textile & apparel, Warehousing & supply chain, Automotive, Construction & real estate |
| Healthcare & life sciences | Healthcare & hospitals, Pharmaceuticals & diagnostics |
| Technology | Software & SaaS, Cybersecurity, Telecommunications, IT & cloud operations |
| Other | Energy & utilities, Agriculture, Education, Hospitality & travel, Food & beverage, Media & entertainment, Government, Mining / oil & gas |

Retail, banking, manufacturing, transportation and healthcare are the deepest packs (15+ concepts,
10+ KPIs, 40+ glossary terms each). A shared `general` pack holds 116 data-science terms every
industry uses. `ac.domains.list_domains()` shows the counts.

## What a pack contains

Each pack is a versioned YAML file (`mlpilot/domains/packs/<name>.yaml`):

| Section | What it is |
|---|---|
| `concepts` | the data dictionary: canonical fields, their column-name synonyms, type and meaning; `key: true` marks the fields that identify the industry |
| `entities`, `processes` | business entities and how they relate; end-to-end business processes |
| `kpis` | KPI formulas over concepts, with fallbacks (e.g. revenue = `sum(revenue)` or `sum(quantity * unit_price)`) |
| `rules` | business rules that must hold per row, with a severity |
| `recipes` | feature recipes: RFM, per-entity aggregates, past-only rolling windows, ratios, tenure, time since last event, date parts, formulas |
| `use_cases` | ML problems: task, target concept, required concepts, suitable models, evaluation metrics |
| `metrics`, `charts`, `decisions` | the right metrics, standard charts, and how predictions become actions |
| `glossary` | terminology with full forms, definitions, related terms, columns, formulas, KPIs and use cases, in 17 standard sections |

## Feature recipes

```python
feats = ac.domains.add_domain_features(df, "retail")     # rfm_recency_days, sku_rolling_demand_mean_7, …
```

Rolling windows use past values only. Per-entity aggregates (RFM and friends) summarise the frame
you pass: compute them on training data (or per time window) to avoid leaking the future.

## Glossary

```python
ac.domains.define("RevPAR")              # term or full form, every industry that defines it
ac.domains.search_terms("stock", "retail")
ac.domains.glossary("banking", section="risk_compliance")
```

CLI: `mlpilot domains`, `mlpilot domain-report data.csv --out report.md`, `mlpilot define OEE`.

## Your own definitions

Industries, countries and companies define KPIs differently. A company pack extends an industry
pack and overrides only what differs:

```yaml
# acme_retail.yaml - put the folder on MLPILOT_DOMAIN_PATH
name: acme_retail
extends: retail
version: "2.0"
kpis:
  - {name: average_order_value, title: "AOV (net of discount)", formula: "(sum(revenue) - sum(discount)) / n_unique(order_id)"}
```

`ac.domains.register_domain(dict_or_path)` adds one at run time; `ac.domains.validate_pack(pack)`
checks it (unknown concepts, bad sections, typos in keys).

### The formula language

KPI formulas, rules and recipes are parsed and translated to Polars expressions - a pack, even one
written by a customer, never runs code. Allowed: concept names, numbers, arithmetic, comparisons,
`and / or / not`, aggregations (`sum mean median min max std count n_unique first last share
quantile`), row functions (`abs log exp sqrt round clip is_null not_null coalesce year month day
weekday days_between today if_else`) and `per(entity, aggregation)` to aggregate per entity first
(`share(per(customer_id, n_unique(order_id)) > 1)` is the repeat-customer rate).

## In the autonomous engine

Goals take a `domain` (or `"auto"`); requests that name an industry set it automatically
("predict churn for our **telecom** subscribers"). The run then has a `domain_analysis` step that
writes `domain_report.md`, records KPIs and rule violations, and - with
`max_rule_violations: 0.01` - stops before training when high-severity business rules break on more
than 1% of rows. The Command Center shows the same analysis for every uploaded dataset.
