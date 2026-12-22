"""MLPilot AutoBI: AI-powered business intelligence and automatic dashboards.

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

The Hub serves it at ``/api/workspaces/{ws}/autobi/...`` and in the console under AutoBI.
"""

from . import geo
from .analytics import anomalies, forecast
from .charts import compatible_types, materialize, recommend, validate_chart
from .dashboard import Dashboard, auto_dashboard, check_alerts, data_quality, kpis, model_dashboard, render
from .insights import Insight, summary
from .insights import find as find_insights
from .nl import SUGGESTIONS, ask, llm_enabled, parse, suggestions_for
from .query import QueryError, QueryResult, to_sql, validate
from .query import run as run_query
from .report import TEMPLATES, export, to_excel, to_html, to_pdf
from .report import build as build_report
from .report import generate as generate_report
from .semantic import KPI, Column, SemanticModel, format_value, infer

__all__ = ["KPI", "SUGGESTIONS", "suggestions_for", "TEMPLATES", "Column", "Dashboard", "Insight", "QueryError", "QueryResult", "SemanticModel",
           "anomalies", "ask", "auto_dashboard", "build_report", "check_alerts", "compatible_types", "data_quality", "export",
           "find_insights", "forecast", "format_value", "generate_report", "geo", "infer", "kpis", "llm_enabled", "materialize",
           "model_dashboard", "parse", "recommend", "run_query", "render", "summary", "to_excel", "to_html", "to_pdf", "to_sql",
           "validate", "validate_chart"]
