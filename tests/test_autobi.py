"""mlpilot.autobi: semantic model, safe queries, charts, KPIs, insights, Ask AI, reports."""

import datetime as dt
import io
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

import mlpilot.autobi as bi
from mlpilot.autobi import query as Q
from mlpilot.autobi.demo import sales_data


@pytest.fixture(scope="module")
def df():
    return sales_data(8000, seed=1)


@pytest.fixture(scope="module")
def model(df):
    return bi.infer(df, currency="INR")


def test_semantic_roles_kpis_and_formats(df, model):
    roles = {c.name: (c.role, c.business) for c in model.columns.values()}
    assert roles["order_date"][0] == "time" and roles["revenue"] == ("measure", "revenue")
    assert roles["order_id"] == ("identifier", "order_id") and roles["customer_id"] == ("identifier", "customer_id")
    assert roles["region"][0] == "geo" and roles["category"] == ("dimension", "category")
    assert roles["quantity"] == ("measure", "quantity") and model.column("discount").agg == "mean"
    assert [k.id for k in model.kpis][:4] == ["revenue", "orders", "customers", "aov"]
    assert model.column("discount").format == "percent" and model.column("revenue").format == "currency"
    assert bi.format_value(4_860_000, "currency", "INR") == "₹48.6L" and bi.format_value(12_000_000, "currency", "INR") == "₹1.2Cr"
    assert bi.format_value(4_200_000, "currency", "USD") == "$4.2M" and bi.format_value(8420, "integer") == "8,420"
    assert bi.format_value(0.124, "percent") == "12.4%" and bi.format_value(None) == "–"
    # text dates are parsed; round trip; overrides
    m2 = bi.infer(df.with_columns(pl.col("order_date").cast(pl.String)))
    assert m2.time.name == "order_date" and m2.time.cast == "date"
    again = bi.SemanticModel.from_dict(model.to_dict())
    assert again.to_dict() == model.to_dict()
    m3 = bi.SemanticModel.from_dict(model.to_dict()).override("city", role="dimension")
    assert m3.column("city").role == "dimension"
    with pytest.raises(ValueError):
        bi.SemanticModel.from_dict(model.to_dict()).override("city", role="nonsense")


def test_query_matches_polars_and_kpis_are_consistent(df, model):
    r = bi.run_query(df, model, {"measures": [{"kpi": "revenue"}, {"kpi": "orders"}, {"kpi": "aov"}], "dimensions": ["region"]})
    direct = df.group_by("region").agg(pl.col("revenue").sum().alias("rev"), pl.col("order_id").n_unique().alias("orders"))
    got = {row["Region"]: row for row in r.records()}
    for row in direct.to_dicts():
        g = got[row["region"]]
        assert g["Total Revenue"] == pytest.approx(row["rev"]) and g["Orders"] == row["orders"]
        assert g["Avg Order Value"] == pytest.approx(row["rev"] / row["orders"])
    assert r.records() == sorted(r.records(), key=lambda x: -x["Total Revenue"])          # default: biggest first
    assert 'COUNT(DISTINCT "order_id")' in r.sql and "GROUP BY 1" in r.sql
    # filters, a time window anchored to the data's last date, "others", share and growth
    r = bi.run_query(df, model, {"measures": [{"column": "revenue", "agg": "sum"}], "dimensions": ["category"], "limit": 2,
                             "others": True, "derive": ["share"], "time_range": {"last": 3, "unit": "month"},
                             "filters": [{"column": "region", "op": "in", "value": ["North", "South"]}]})
    hi = df["order_date"].max()
    start = dt.date(hi.year, hi.month, 1) - dt.timedelta(days=1)
    start = dt.date(2026, 4, 1)
    exp = df.filter(pl.col("order_date").is_between(start, hi) & pl.col("region").is_in(["North", "South"]))["revenue"].sum()
    rows = r.records()
    assert len(rows) == 3 and rows[-1]["Category"] == "Other"
    assert sum(x["Revenue"] for x in rows) == pytest.approx(exp) and sum(x["Revenue share"] for x in rows) == pytest.approx(1)
    g = bi.run_query(df, model, {"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "order_date", "grain": "quarter"}],
                             "derive": ["growth"]}).records()
    assert g[0]["Total Revenue growth"] is None
    assert g[1]["Total Revenue growth"] == pytest.approx(g[1]["Total Revenue"] / g[0]["Total Revenue"] - 1)
    # a missing category is shown, not dropped
    ch = bi.run_query(df, model, {"measures": [{"column": "*", "agg": "count"}], "dimensions": ["channel"]}).records()
    assert "(missing)" in {x["Channel"] for x in ch} and sum(x["Records"] for x in ch) == df.height


@pytest.mark.parametrize("spec,msg", [
    ({"measures": [{"column": "region", "agg": "sum"}]}, "isn't numeric"),
    ({"measures": [{"column": "nope", "agg": "sum"}]}, "Unknown column"),
    ({"measures": [{"column": "revenue", "agg": "sum; DROP TABLE x"}]}, "not allowed"),
    ({"measures": [{"column": "order_id", "agg": "sum"}]}, "isn't numeric"),
    ({"measures": [{"column": "quantity", "agg": "sum"}], "dimensions": [{"column": "region", "grain": "month"}]}, "isn't a date"),
    ({"dimensions": ["category"], "limit": 100000}, "limit"),
    ({"measures": [{"kpi": "made_up"}]}, "Unknown KPI"),
    ({"measures": [{"column": "revenue"}], "filters": [{"column": "region", "op": "regex", "value": ".*"}]}, "not allowed"),
    ({"measures": [{"column": "revenue"}], "filters": [{"column": "revenue", "op": "gt", "value": "abc"}]}, "isn't a number"),
    ({"measures": [{"column": "revenue"}], "sql": "SELECT 1"}, "Unknown query fields"),
    ({"measures": [{"column": "revenue"}], "time_range": {"period": "forever"}}, "Unknown period"),
])
def test_query_validation_rejects(model, spec, msg):
    with pytest.raises(Q.QueryError, match=msg):
        Q.validate(spec, model)


def test_values_are_data_not_code_and_row_filters_always_apply(df, model):
    evil = "North' OR '1'='1"
    r = bi.run_query(df, model, {"measures": [{"column": "*", "agg": "count"}], "filters": [{"column": "region", "op": "eq", "value": evil}]})
    assert r.records()[0]["Records"] == 0 and "'North'' OR ''1''=''1'" in r.sql
    locked = bi.SemanticModel.from_dict({**model.to_dict(), "row_filters": [{"column": "region", "op": "eq", "value": "West"}]})
    rows = bi.run_query(df, locked, {"measures": [{"kpi": "revenue"}], "dimensions": ["region"],
                                 "filters": [{"column": "region", "op": "in", "value": ["North", "West"]}]}).records()
    assert [x["Region"] for x in rows] == ["West"]                       # the request can't widen the policy


def test_time_windows():
    lo, hi = dt.date(2025, 1, 1), dt.date(2026, 6, 30)
    assert Q.window({"period": "90d"}, lo, hi)[:2] == (dt.date(2026, 4, 2), hi)
    s, e, ps, pe, _ = Q.window({"last": 3, "unit": "month"}, lo, hi)
    assert (s, e, ps, pe) == (dt.date(2026, 4, 1), hi, dt.date(2026, 1, 1), dt.date(2026, 3, 31))
    assert Q.window({"period": "ytd"}, lo, hi)[0] == dt.date(2026, 1, 1)
    assert Q.window(None, lo, hi)[2] is None
    assert Q.last_full_month(dt.date(2026, 6, 30)) == (dt.date(2026, 6, 1), dt.date(2026, 6, 30))
    assert Q.last_full_month(dt.date(2026, 6, 12)) == (dt.date(2026, 5, 1), dt.date(2026, 5, 31))


def test_recommendations_and_chart_types(df, model):
    tiles = bi.recommend(model, df, k=8)
    kinds = {(t["type"], tuple(d["column"] for d in t.get("query", {}).get("dimensions", []))) for t in tiles}
    assert ("line", ("order_date",)) in kinds and ("donut", ("category",)) in kinds
    assert ("geo", ("region",)) in kinds and ("hbar", ("product",)) in kinds
    assert tiles[0]["type"] == "line" and all(t["score"] > 0 for t in tiles)
    assert len({t["id"] for t in tiles}) == len(tiles)
    bar = next(t for t in tiles if t["type"] == "donut")
    assert set(bi.compatible_types(bar, model)) >= {"bar", "hbar", "donut", "table"}
    with pytest.raises(ValueError):
        from mlpilot.autobi.charts import set_type
        set_type(bar, "line", model)


def test_special_charts(df, model):
    h = bi.materialize({"kind": "histogram", "type": "histogram", "column": "revenue", "bins": 10}, df, model)
    assert sum(r["count"] for r in h["rows"]) == df["revenue"].drop_nulls().len() and len(h["rows"]) == 10
    c = bi.materialize({"kind": "correlation", "type": "heatmap", "columns": ["revenue", "quantity", "discount"]}, df, model)
    assert all(r["r"] == 1.0 for r in c["rows"] if r["x"] == r["y"]) and len(c["rows"]) == 9
    f = bi.materialize({"kind": "forecast", "type": "forecast", "horizon": 3,
                        "query": {"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "order_date", "grain": "month"}]}},
                       df, model, {"time_range": {"period": "30d"}})          # the window doesn't cut a forecast's history
    fut = [r for r in f["rows"] if r["actual"] is None]
    assert len(fut) == 3 and fut[0]["period"] == "2026-07-01" and all(r["lower"] <= r["forecast"] <= r["upper"] for r in fut)
    assert len([r for r in f["rows"] if r["actual"] is not None]) == 18
    a = bi.materialize({"kind": "anomalies", "type": "anomalies",
                        "query": {"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "order_date", "grain": "day"}]}}, df, model)
    assert a["meta"]["anomalies"] >= 1 and any(r["anomaly"] for r in a["rows"])
    bad = bi.materialize({"kind": "query", "type": "bar", "query": {"measures": [{"column": "nope"}]}}, df, model)
    assert "Unknown column" in bad["error"]


def test_forecast_and_anomaly_maths():
    y = [100 + 10 * i for i in range(24)]
    fc = bi.forecast(y, 3, grain="quarter")
    assert fc["forecast"][0] == pytest.approx(340, rel=0.03) and fc["backtest_mape"] < 0.05
    with pytest.raises(ValueError):
        bi.forecast([1, 2, 3])
    rng = np.random.default_rng(0)
    s = list(rng.normal(100, 5, 60))
    s[40] = 200
    flags = bi.anomalies(s)
    assert flags[40]["anomaly"] and sum(f["anomaly"] for f in flags) <= 2


def test_dashboard_render_and_editing(df, model):
    dash, m = bi.auto_dashboard(df, model=model)
    assert dash.filters["time_range"] == {"period": "90d"} and dash.kpis == ["revenue", "orders", "customers", "aov", "quantity"]
    view = bi.render(dash, df, m)
    hi = df["order_date"].max()
    s, ps = hi - dt.timedelta(days=89), hi - dt.timedelta(days=179)
    cur = df.filter(pl.col("order_date").is_between(s, hi))
    prev = df.filter(pl.col("order_date").is_between(ps, s - dt.timedelta(days=1)))
    card = next(c for c in view["kpis"] if c["id"] == "revenue")
    assert card["value"] == pytest.approx(cur["revenue"].sum())
    assert card["change"] == pytest.approx(cur["revenue"].sum() / prev["revenue"].sum() - 1)
    assert card["spark"] and view["period"]["compare_label"] == "vs previous 90 days"
    orders = next(c for c in view["kpis"] if c["id"] == "orders")
    assert orders["value"] == cur["order_id"].n_unique()
    trend = view["tiles"][0]
    assert trend["type"] == "line" and trend["data"]["columns"][0]["name"] == "Order Date (week)"  # auto grain for 90 days
    assert all("error" not in t["data"] for t in view["tiles"]) and view["insights"]
    # dimension filters apply to KPIs and tiles alike
    north = bi.render(dash, df, m, filters={"filters": [{"column": "region", "op": "eq", "value": "North"}]}, with_insights=False)
    nr = next(c for c in north["kpis"] if c["id"] == "revenue")
    assert nr["value"] == pytest.approx(cur.filter(pl.col("region") == "North")["revenue"].sum())
    # editing
    tid = dash.add_tile({"type": "bar", "title": "By channel", "query": {"measures": [{"kpi": "revenue"}], "dimensions": ["channel"]}}, m, 0)
    assert dash.tiles[0]["id"] == tid
    dash.move_tile(tid, 3)
    assert dash.tiles[3]["id"] == tid
    dash.set_tile_type(tid, "donut", m)
    assert dash.tile(tid)["type"] == "donut"
    with pytest.raises(ValueError):
        dash.set_tile_type(tid, "line", m)
    dash.update_tile(tid, m, title="Channel mix")
    assert dash.tile(tid)["title"] == "Channel mix"
    dash.remove_tile(tid)
    with pytest.raises(KeyError):
        dash.tile(tid)
    again = bi.Dashboard.from_dict(json.loads(json.dumps(dash.to_dict())))
    assert again.to_dict() == dash.to_dict() and again.validate(m)
    with pytest.raises(Q.QueryError):
        bi.Dashboard("x", kpis=["nope"]).validate(m)
    # alerts (AutoMonitor)
    dash.alerts = [{"kpi": "revenue", "op": "gt", "value": 1}, {"kpi": "orders", "op": "lt", "value": 1}]
    tripped = bi.check_alerts(dash, view["kpis"])
    assert [a["kpi"] for a in tripped] == ["revenue"] and "above" in tripped[0]["message"]


def test_all_time_compares_the_latest_full_month(df, model):
    dash, m = bi.auto_dashboard(df, model=model, period="all")
    v = bi.render(dash, df, m, with_insights=False)
    june = df.filter(pl.col("order_date") >= dt.date(2026, 6, 1))["revenue"].sum()
    may = df.filter(pl.col("order_date").is_between(dt.date(2026, 5, 1), dt.date(2026, 5, 31)))["revenue"].sum()
    card = v["kpis"][0]
    assert card["value"] == pytest.approx(df["revenue"].sum()) and card["change"] == pytest.approx(june / may - 1)
    assert v["period"]["compare_label"] == "Jun 2026 vs May 2026"


def test_insights_carry_their_numbers(df, model):
    ins = bi.find_insights(df, model, time_range={"period": "90d"})
    kinds = [i.kind for i in ins]
    assert "growth" in kinds and "leader" in kinds and "anomaly" in kinds
    g = next(i for i in ins if i.kind == "growth")
    assert g.evidence["change"] == pytest.approx(g.evidence["current"] / g.evidence["previous"] - 1)
    lead = next(i for i in ins if i.kind == "leader")
    assert lead.evidence["share"] == pytest.approx(lead.evidence["value"] / lead.evidence["total"])
    assert bi.summary(ins, use_llm=False)["source"] == "template"


@pytest.mark.parametrize("question,ctype,dims,check", [
    ("Top products by revenue", "hbar", ["product"], lambda c: c["query"]["limit"] == 5),
    ("Revenue by region", "geo", ["region"], None),
    ("Monthly growth", "bar", ["order_date"], lambda c: c["query"]["derive"] == ["growth"]),
    ("Detect anomalies", "anomalies", ["order_date"], None),
    ("Forecast next 3 months", "forecast", ["order_date"], lambda c: c["horizon"] == 3),
    ("Customer segments", "bar", ["customer_segment"], lambda c: c["query"]["measures"] == [{"kpi": "customers"}]),
    ("revenue by category in North last 6 months", "bar", ["category"],
     lambda c: c["query"]["filters"][0]["value"] == "North" and c["query"]["time_range"] == {"last": 6, "unit": "month"}),
    ("bottom 3 categories by units", "hbar", ["category"], lambda c: c["query"]["sort"]["desc"] is False),
    ("how many orders", "kpi", [], None),
    ("average discount by channel", "bar", ["channel"], lambda c: c["query"]["measures"][0]["agg"] == "mean"),
    ("compare Online vs Store revenue", "bar", ["channel"], lambda c: set(c["query"]["filters"][0]["value"]) == {"Online", "Store"}),
    ("distribution of revenue", "histogram", [], None),
    ("correlation between quantity and revenue", "scatter", [], None),
    ("which city has the highest sales", "hbar", ["city"], None),
])
def test_ask_rules(df, model, question, ctype, dims, check):
    a = bi.ask(question, df, model, use_llm=False)
    c = a["chart"]
    assert a["source"] == "rules" and c["type"] == ctype and not a["data"].get("error"), a
    assert [d["column"] for d in c.get("query", {}).get("dimensions", [])] == dims
    assert a["answer"] and (check is None or check(c))


def test_ask_rejects_what_it_cant_answer(df, model):
    with pytest.raises(Q.QueryError):
        bi.ask("what is the weather", df, model, use_llm=False)
    with pytest.raises(Q.QueryError):
        bi.ask("", df, model, use_llm=False)


class _FakeClient:
    """Stands in for anthropic.Anthropic(): returns a fixed structured answer and records the request."""
    def __init__(self, payload=None, stop_reason="end_turn", error=None):
        self.payload, self.stop_reason, self.error, self.requests = payload, stop_reason, error, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        if self.error:
            raise self.error
        return SimpleNamespace(stop_reason=self.stop_reason, model="claude-opus-5-5",
                               content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])


def _llm(**over):
    base = {"intent": "top", "chart_type": "hbar", "title": "Top cities", "measures": [{"ref": "kpi:revenue", "agg": "default"}],
            "dimensions": [{"column": "city", "grain": "none"}], "filters": [{"column": "region", "op": "eq", "values": ["South"]}],
            "time_range": {"kind": "none", "last": 0, "unit": "month", "period": "all", "start": "", "end": ""},
            "limit": 3, "sort": "desc", "horizon": 0, "explanation": "Revenue by city in the South"}
    return {**base, **over}


def test_ask_with_claude_is_validated_and_sends_no_rows(df, model):
    fake = _FakeClient(_llm())
    a = bi.ask("best southern cities", df, model, use_llm=True, client=fake)
    assert a["source"] == "llm:claude-opus-5-5" and a["chart"]["type"] == "hbar" and len(a["data"]["rows"]) == 3
    assert {r["City"] for r in a["data"]["rows"]} <= {"Bengaluru", "Chennai", "Hyderabad"}
    req = fake.requests[0]
    assert req["model"] == "claude-opus-5-5" and req["output_config"]["format"]["type"] == "json_schema"
    sent = req["messages"][0]["content"]
    assert "ORD-" not in sent and "C0" not in sent            # ids and rows never leave; only schema and labels
    # a spec naming a column that doesn't exist is rejected, and the rules answer instead
    bad = bi.ask("revenue by region", df, model, use_llm=True, client=_FakeClient(_llm(dimensions=[{"column": "salary", "grain": "none"}])))
    assert bad["source"] == "rules" and bad["warnings"] and "rejected" in bad["warnings"][0]
    # refusals and outages fall back too
    with pytest.warns(UserWarning):
        r = bi.ask("revenue by region", df, model, use_llm=True, client=_FakeClient(_llm(), stop_reason="refusal"))
    assert r["source"] == "rules"
    with pytest.warns(UserWarning):
        r = bi.ask("revenue by region", df, model, use_llm=True, client=_FakeClient(error=ConnectionError("offline")))
    assert r["source"] == "rules" and r["chart"]["type"] == "geo"


def test_reports_and_exports(df, model):
    rep = bi.generate_report(df, model, prompt="Create a monthly sales report with top products, regional performance, "
                                               "anomalies and key insights", use_llm=False)
    heads = [s["heading"] for s in rep["sections"]]
    assert "Top 5 products by revenue" in heads and "Revenue by region" in heads and len(heads) == 4
    assert rep["summary"]["source"] == "template" and rep["kpis"] and rep["insights"]
    for tpl in bi.TEMPLATES:
        r = bi.generate_report(df, model, template=tpl, use_llm=False)
        assert r["title"] == bi.TEMPLATES[tpl]["name"] and (r["sections"] or tpl == "executive")
    page = bi.to_html(rep)
    assert "<script" not in page and rep["title"] in page and "<svg" in page
    xl = bi.to_excel(rep)
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(xl))
    assert wb.sheetnames[0] == "Summary" and len(wb.sheetnames) == 1 + len(rep["sections"])
    assert wb["Summary"]["A5"].value == rep["kpis"][0]["label"]
    pytest.importorskip("matplotlib")
    pdf = bi.to_pdf(rep)
    assert pdf[:5] == b"%PDF-" and pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") + pdf.count(b"/Type/Page") >= 1
    with pytest.raises(ValueError):
        bi.export(rep, "docx")
    # names with markup are escaped
    rep2 = {**rep, "title": "<img src=x onerror=alert(1)>"}
    assert "<img src=x" not in bi.to_html(rep2)


def test_model_performance_dashboard():
    d = bi.model_dashboard("churn", 3, {"auc": 0.91, "f1": 0.7},
                           {"confusion_matrix": [[80, 10], [5, 25]], "roc_curve": {"fpr": [0, 0.1, 1], "tpr": [0, 0.8, 1]},
                            "feature_importance": [{"feature": "tenure", "importance": 0.3}]},
                           drift=[{"feature": "tenure", "psi": 0.12}],
                           history=[{"version": 1, "metrics": {"auc": 0.85}}, {"version": 3, "metrics": {"auc": 0.91}}])
    labels = {c["label"]: c for c in d["kpis"]}
    assert labels["ROC AUC"]["display"] == "91.0%" and labels["Precision"]["value"] == pytest.approx(25 / 35)
    assert labels["Recall"]["value"] == pytest.approx(25 / 30) and labels["Accuracy"]["value"] == pytest.approx(105 / 120)
    assert {t["id"] for t in d["tiles"]} == {"cm", "roc", "fi", "drift", "hist"} and d["missing"] == []
    empty = bi.model_dashboard("m", 1, {"rmse": 3.2}, {})
    assert empty["kpis"][0]["label"] == "RMSE" and set(empty["missing"]) == {"confusion matrix", "ROC curve", "feature importance", "drift"}


def test_outputs_are_plain_json_and_edits_are_checked(df, model):
    dash, _ = bi.auto_dashboard(df, model=model)
    for obj in (bi.render(dash, df, model), bi.ask("revenue anomalies", df, model, use_llm=False),
                bi.generate_report(df, model, template="forecast", use_llm=False)):
        json.dumps(obj, allow_nan=False)            # no numpy scalars, NaN or dates left
    assert Q.plain({"a": np.bool_(True), "b": np.float64("nan"), "c": (np.int64(2), dt.date(2026, 1, 2))}) == \
        {"a": True, "b": None, "c": [2, "2026-01-02"]}
    for bad in ({"role": "wizard"}, {"format": "emoji"}, {"cast": "x"}, {"label": 5}):
        with pytest.raises(ValueError):
            bi.infer(df, overrides={"city": bad})
    for rule in ({"kpi": "revenue", "op": "gt", "value": 1, "severity": "apocalyptic"},
                 {"kpi": "revenue", "op": "gt", "value": True}, {"kpi": "revenue", "op": "gt", "value": 1, "exec": "x"}):
        with pytest.raises(bi.QueryError):
            bi.Dashboard.from_dict({**dash.to_dict(), "alerts": [rule]}).validate(model)


def test_partial_periods_and_answer_wording(df, model):
    d = dt.date
    assert Q.partial_periods(d(2025, 1, 1), d(2026, 6, 30), "month") == []
    assert Q.partial_periods(d(2025, 1, 1), d(2026, 6, 30), "week") == ["2024-12-30", "2026-06-29"]
    assert Q.partial_periods(d(2026, 4, 2), d(2026, 6, 30), "quarter") == ["2026-04-01"]
    assert Q.period_end(d(2024, 2, 10), "month") == d(2024, 2, 29) and Q.period_end(d(2026, 6, 29), "week") == d(2026, 7, 5)
    a = bi.ask("weekly orders", df, model, use_llm=False)
    assert a["data"]["grain"] == "week" and a["data"]["partial"] and "(full weeks only)" in a["answer"]
    assert "week of" in a["answer"] and "Jan 2025" in a["answer"]
    m = bi.ask("monthly revenue by region", df, model, use_llm=False)
    assert m["answer"].startswith("In Jun 2026, ") and "led" in m["answer"]
    # measure words aren't filter values ("average order value" must not filter a "Value" segment)
    aov = bi.ask("average order value by channel", df, model, use_llm=False)
    assert not aov["chart"]["query"].get("filters") and "(Value)" not in aov["chart"]["title"]
    assert bi.ask("top 10 customers by revenue", df, model, use_llm=False)["chart"]["title"] == "Top 10 customers by revenue"


def test_two_measures_and_two_groupings(df, model):
    s = bi.ask("revenue vs quantity", df, model, use_llm=False)
    assert s["chart"]["type"] == "scatter" and (s["chart"]["x"], s["chart"]["y"]) == ("revenue", "quantity")
    t = bi.ask("revenue by region and category", df, model, use_llm=False)
    assert t["chart"]["type"] == "stacked_bar" and [d["column"] for d in t["chart"]["query"]["dimensions"]] == ["region", "category"]
    total = sum(r["Total Revenue"] for r in t["data"]["rows"])
    assert total == pytest.approx(df["revenue"].sum()) and " · " in t["answer"] and "4 regions × 5 categories" in t["answer"]


def test_no_shares_of_non_additive_measures(df, model):
    """A distinct count, an average or a ratio doesn't add up across groups, so it is never a donut."""
    from mlpilot.autobi.charts import additive
    assert additive({"kpi": "revenue"}, model) and additive({"column": "*", "agg": "count"}, model)
    assert not additive({"kpi": "customers"}, model) and not additive({"kpi": "aov"}, model)
    assert not additive({"column": "revenue", "agg": "mean"}, model)
    seg = next(c for c in bi.recommend(model, df) if "segment" in c["title"].lower())
    assert seg["type"] == "bar"
    chart = {"type": "bar", "query": {"measures": [{"kpi": "customers"}], "dimensions": [{"column": "region"}]}}
    assert "donut" not in bi.compatible_types(chart, model)
    for q in ("share of customers by region", "average order value by channel"):
        assert bi.ask(q, df, model, use_llm=False)["chart"]["type"] != "donut"
    # in the demo data a customer's segment belongs to the customer, so per-segment customers add up
    assert df.group_by("customer_id").agg(pl.col("customer_segment").n_unique())["customer_segment"].max() == 1


def test_whole_number_histograms_have_one_bar_per_value(df, model):
    h = bi.materialize({"kind": "histogram", "type": "histogram", "column": "quantity", "bins": 20}, df, model)
    labels = [r["bin"] for r in h["rows"]]
    assert labels[:3] == ["1", "2", "3"] and len(labels) == len(set(labels)) and h["meta"]["discrete"]
    assert sum(r["count"] for r in h["rows"]) == df["quantity"].drop_nulls().len()
    r = bi.materialize({"kind": "histogram", "type": "histogram", "column": "revenue", "bins": 10}, df, model)
    assert len(r["rows"]) == 10 and " – " in r["rows"][0]["bin"]


def test_new_chart_types_offered_where_they_fit(df, model):
    t = lambda q, **kw: bi.compatible_types({"type": "table", "query": q, **kw}, model)  # noqa: E731
    one = t({"measures": [{"kpi": "revenue"}]})
    assert "gauge" in one and "funnel" not in one
    assert "funnel" in t({"measures": [{"kpi": "orders"}, {"kpi": "customers"}]})
    assert "gauge" not in t({"measures": [{"kpi": "orders"}, {"kpi": "customers"}]})
    cat = t({"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "category"}]})
    assert "treemap" in cat and "funnel" not in cat and "map" not in cat
    assert "treemap" not in t({"measures": [{"kpi": "aov"}], "dimensions": [{"column": "category"}]})   # a ratio isn't a whole
    assert {"geo", "map"} <= set(t({"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "city"}]}))
    two = t({"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "region"}, {"column": "channel"}]})
    assert {"stacked_bar", "grouped_bar", "treemap"} <= set(two)
    month = {"column": "order_date", "grain": "month"}
    assert "combo" in t({"measures": [{"kpi": "revenue"}, {"kpi": "orders"}], "dimensions": [month]})
    assert "combo" in t({"measures": [{"kpi": "revenue"}], "dimensions": [month], "derive": "growth"})
    assert "combo" not in t({"measures": [{"kpi": "revenue"}], "dimensions": [month]})


def test_waterfall_box_bubble_gauge_maths(df, model):
    w = bi.materialize({"kind": "waterfall", "type": "waterfall", "query": {"measures": [{"kpi": "revenue"}],
                        "dimensions": [{"column": "category"}]}}, df, model, {"time_range": {"period": "90d"}})
    rows = w["rows"]
    assert rows[0]["type"] == rows[-1]["type"] == "total" and len(rows) >= 3
    assert rows[0]["value"] + sum(r["value"] for r in rows[1:-1]) == pytest.approx(rows[-1]["value"])
    for a, b in zip(rows[1:-1], rows[2:-1]):                   # each step starts where the last ended
        assert b["start"] == pytest.approx(a["end"])
    assert all(r["type"] == ("increase" if r["value"] >= 0 else "decrease") for r in rows[1:-1])
    assert w["meta"]["change"] == pytest.approx(rows[-1]["value"] - rows[0]["value"])
    with pytest.raises(Exception):                              # a ratio has no additive bridge
        bi.validate_chart({"kind": "waterfall", "type": "waterfall", "query": {"measures": [{"kpi": "aov"}],
                           "dimensions": [{"column": "category"}]}}, model)
    b = bi.materialize({"kind": "box", "type": "box", "column": "revenue", "by": "category"}, df, model)
    for r in b["rows"]:
        v = df.filter(pl.col("category") == r["group"])["revenue"].drop_nulls().to_numpy()
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        assert r["median"] == pytest.approx(med, rel=1e-6) and r["q1"] == pytest.approx(q1, rel=0.01) and r["q3"] == pytest.approx(q3, rel=0.01)
        assert r["n"] == len(v) and r["lo"] >= v.min() and r["hi"] <= v.max()
        assert r["outliers"] == int(((v < r["q1"] - 1.5 * (r["q3"] - r["q1"])) | (v > r["q3"] + 1.5 * (r["q3"] - r["q1"]))).sum())
    assert [r["median"] for r in b["rows"]] == sorted((r["median"] for r in b["rows"]), reverse=True)
    bub = bi.materialize({"kind": "bubble", "type": "bubble", "query": {"measures": [{"kpi": "orders"}, {"kpi": "aov"}, {"kpi": "revenue"}],
                          "dimensions": [{"column": "product"}]}}, df, model)
    assert bub["meta"] == {"x": "Orders", "y": "Avg Order Value", "size": "Total Revenue"}
    sizes = [r["Total Revenue"] for r in bub["rows"]]
    assert sizes == sorted(sizes, reverse=True) and len(bub["rows"]) <= 30
    with pytest.raises(ValueError):
        bi.validate_chart({"kind": "bubble", "type": "bubble", "query": {"measures": [{"kpi": "orders"}], "dimensions": [{"column": "product"}]}}, model)
    g = bi.materialize({"type": "gauge", "target": 5e7, "query": {"measures": [{"kpi": "revenue"}]}}, df, model, {"time_range": {"period": "90d"}})
    assert g["meta"]["target"] == 5e7 and g["meta"]["previous"] > 0 and "Previous 90 days" in g["meta"]["previous_label"]
    with pytest.raises(ValueError):
        bi.validate_chart({"type": "gauge", "target": "lots", "query": {"measures": [{"kpi": "revenue"}]}}, model)


def test_map_points_and_registered_shapes(df, model):
    from mlpilot.autobi import geo
    loc = geo.locate(["Mumbai", "bengaluru", "New Delhi", "Atlantis"], "city")
    assert set(loc["points"]) == {"Mumbai", "bengaluru", "New Delhi"} and loc["missing"] == ["Atlantis"]
    lat, lon = loc["points"]["Mumbai"]
    assert 18 < lat < 20 and 72 < lon < 74
    assert geo.mappable(model.column("city")) and not geo.mappable(model.column("region"))   # North/South aren't places
    m = bi.materialize({"type": "map", "query": {"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "city"}]}}, df, model)
    assert set(m["points"]) == {r["City"] for r in m["rows"]} and "shapes" not in m
    sq = lambda x, y: [[[x, y], [x + 1, y], [x + 1, y + 1], [x, y + 1], [x, y]]]  # noqa: E731
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"NAME_1": n}, "geometry": {"type": "Polygon", "coordinates": sq(i, 0)}}
        for i, n in enumerate(["North", "South", "East", "West", "Central"])]}
    try:
        geo.register_shapes("zones", gj)
        assert geo.mappable(model.column("region"))
        r = bi.materialize({"type": "map", "query": {"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "region"}]}}, df, model)
        feats = {f["name"]: f for f in r["shapes"]["features"]}
        assert r["shapes"]["name"] == "zones" and feats["Central"]["value"] is None and feats["North"]["value"] == "North"
        assert feats["North"]["rings"][0][0] == [0, 0]
        with pytest.raises(ValueError):
            geo.register_shapes("bad", {"type": "FeatureCollection", "features": [{"properties": {"x": 1}, "geometry": None}]})
        # shape files and data spell places differently; both go through the gazetteers' aliases
        geo.clear_shapes()
        big = [[[0, 5], [3, 5], [3, 8], [0, 8], [0, 5]]]               # drawn first, so the small ones stay visible
        geo.register_shapes("states", {"type": "FeatureCollection", "attribution": "Example boundaries, CC BY 4.0", "features": [
            {"type": "Feature", "properties": {"ST_NM": n}, "geometry": {"type": "Polygon", "coordinates": big if i == 3 else sq(i, 5)}}
            for i, n in enumerate(["Jammu & Kashmir", "Andaman & Nicobar", "Orissa", "NCT of Delhi"])]})
        sf = geo.shapes_for(["J&K", "Andaman and Nicobar Islands", "Odisha", "Delhi"])
        assert sf["attribution"] == "Example boundaries, CC BY 4.0" and sf["features"][0]["name"] == "NCT of Delhi"
        page = bi.report.svg_chart({"heading": "m", "chart": "map", "kind": "query", "rows": [{"State": "Odisha", "Revenue": 5}],
                                    "columns": [{"name": "State", "role": "dimension"}, {"name": "Revenue", "role": "measure"}],
                                    "shapes": sf}, None)
        assert "Boundaries: Example boundaries, CC BY 4.0" in page
        assert {f["name"]: f["value"] for f in sf["features"]} == {
            "Jammu & Kashmir": "J&K", "Andaman & Nicobar": "Andaman and Nicobar Islands", "Orissa": "Odisha", "NCT of Delhi": "Delhi"}
        st = bi.materialize({"type": "map", "query": {"measures": [{"kpi": "revenue"}], "dimensions": [{"column": "state"}]}}, df, model)
        assert set(st["points"]) == {r["State"] for r in st["rows"]} and "shapes" not in st      # only 1 of 4 shapes is a demo state
    finally:
        geo.clear_shapes()


@pytest.mark.parametrize("question,ctype,kind", [
    ("revenue by city on a map", "map", "query"),
    ("map of revenue by region", "geo", "query"),
    ("treemap of revenue by category and product", "treemap", "query"),
    ("what drove revenue in the last 90 days", "waterfall", "waterfall"),
    ("bubble chart of products", "bubble", "bubble"),
    ("box plot of revenue by category", "box", "box"),
    ("revenue against a target of 7 crore", "gauge", "query"),
    ("funnel of orders, customers and units sold", "funnel", "query"),
    ("monthly revenue with growth", "combo", "query"),
    ("revenue and orders by month", "combo", "query"),
    ("revenue by region and channel side by side", "grouped_bar", "query"),
    ("revenue by region and category as a table", "table", "query"),
])
def test_ask_new_chart_types(df, model, question, ctype, kind):
    a = bi.ask(question, df, model, use_llm=False)
    assert a["chart"]["type"] == ctype and a["chart"].get("kind", "query") == kind and ctype in a["types"]
    assert a["answer"] and not a["data"].get("error")
    if ctype == "gauge":
        assert a["chart"]["target"] == 7e7 and "target" in a["answer"]
    if question.startswith("map of"):
        assert any("aren't places" in w for w in a["warnings"])
    if ctype == "treemap":
        assert [d["column"] for d in a["chart"]["query"]["dimensions"]] == ["category", "product"]


def test_funnel_by_stage_and_graceful_fallbacks(df, model):
    f = pl.DataFrame({"stage": ["Visit"] * 500 + ["Cart"] * 200 + ["Checkout"] * 90 + ["Paid"] * 60, "user": list(range(850))})
    m = bi.infer(f)
    a = bi.ask("conversion funnel", f, m, use_llm=False)
    assert a["chart"]["type"] == "funnel" and [r["Stage"] for r in a["data"]["rows"]] == ["Visit", "Cart", "Checkout", "Paid"]
    assert "12.0% make it through" in a["answer"] and "Visit → Cart (60% lost)" in a["answer"]
    with pytest.raises(Q.QueryError, match="stage column"):                     # no stages in the sales data
        bi.ask("funnel of customers by stage", df, model, use_llm=False)


def test_reports_draw_the_new_types(df, model):
    qs = ["revenue by city on a map", "treemap of revenue by category and product", "what drove revenue in the last 90 days",
          "bubble chart of products", "box plot of revenue by category", "revenue against a target of 7 crore",
          "monthly revenue with growth", "revenue by region and channel side by side"]
    secs = []
    for q in qs:
        a = bi.ask(q, df, model, use_llm=False, filters={"time_range": {"period": "90d"}})
        secs.append({"heading": a["chart"]["title"], "chart": a["chart"]["type"], "kind": a["chart"].get("kind", "query"),
                     "columns": a["data"]["columns"], "rows": a["data"]["rows"], "note": a["answer"], "meta": a["data"].get("meta") or {},
                     **{k: a["data"][k] for k in ("points", "shapes") if a["data"].get(k)}})
    from mlpilot.autobi.report import svg_chart, treemap_layout, waterfall_range
    for s in secs:
        svg = svg_chart(s, "INR")
        assert svg.startswith("<svg") and svg.count("<rect") + svg.count("<circle") + svg.count("<path") + svg.count("<line") >= 3, s["chart"]
    rects = treemap_layout([("a", 6), ("b", 3), ("c", 1)], 0, 0, 100, 50)
    assert sum(w * h for *_, w, h in rects) == pytest.approx(5000) and rects[0][0] == "a" and rects[0][4] * rects[0][5] == pytest.approx(3000)
    lo, hi, zoomed = waterfall_range([{"type": "total", "value": 100}, {"type": "increase", "value": 5, "start": 100, "end": 105},
                                      {"type": "total", "value": 105}])
    assert zoomed and 0 < lo < 100 and hi > 105
    assert waterfall_range([{"type": "total", "value": 10}, {"type": "increase", "value": 90, "start": 10, "end": 100},
                            {"type": "total", "value": 100}])[2] is False
    rep = {"title": "New types", "kpis": [], "summary": {"text": ""}, "sections": secs, "insights": [], "currency": "INR", "period": {},
           "generated_at": "2026-12-06T10:00:00+00:00"}
    assert bi.to_html(rep).count("<svg") >= len(secs)
    from openpyxl import load_workbook
    wb = load_workbook(io.BytesIO(bi.to_excel(rep)))
    charts = {ws.title: [type(c).__name__ for c in ws._charts] for ws in wb.worksheets[1:]}
    assert any("BubbleChart" in v for v in charts.values()) and sum(bool(v) for v in charts.values()) >= 6
    gauge_sheet = wb.worksheets[1 + [s["chart"] for s in secs].index("gauge")]
    assert "Target" in [c.value for c in gauge_sheet[1]] or any("Target" == c.value for row in gauge_sheet.iter_rows() for c in row)
    pytest.importorskip("matplotlib")
    assert bi.to_pdf(rep)[:5] == b"%PDF-"


def test_loan_data_kpis_name_amounts_honestly():
    """A lender's data has no revenue: "Monthly_Income" is an applicant's salary (averaged) and "Loan_Amount" is
    money lent, and both are nearly unique whole numbers that are measures, not IDs (found in an end-to-end test:
    the overview showed "Total Revenue" as the sum of applicants' incomes, then dropped both columns as IDs)."""
    import random
    from mlpilot.autobi.semantic import default_kpis, infer
    random.seed(1)
    n = 1500
    df = pl.DataFrame({"Application_ID": [f"LN{i:06d}" for i in range(n)], "row_no": list(range(1, n + 1)),
                       "Monthly_Income": random.sample(range(18000, 300000), n),
                       "Loan_Amount": random.sample(range(50000, 3000000), n),
                       "Credit_Score": [random.randint(300, 900) for _ in range(n)],
                       "Age": [random.randint(21, 65) for _ in range(n)],
                       "Defaulted": [random.choice(["Yes", "No"]) for _ in range(n)]})
    m = infer(df, target="Defaulted")
    assert m.columns["row_no"].role == "identifier"
    assert (m.columns["Monthly_Income"].role, m.columns["Monthly_Income"].agg) == ("measure", "mean")
    assert (m.columns["Loan_Amount"].role, m.columns["Loan_Amount"].agg) == ("measure", "sum")
    labels = [k.label for k in default_kpis(m)]
    assert "Total Loan Amount" in labels and "Avg Monthly Income" in labels
    assert not any("Revenue" in lab for lab in labels)
    # sales data keeps its revenue
    sales = infer(pl.DataFrame({"Sales_Amount": [float(x) for x in range(100, 160)], "Region": ["N", "S"] * 30}))
    assert default_kpis(sales)[0].label == "Total Revenue"


def test_dashboard_saved_with_an_outdated_kpi_still_renders():
    """KPIs come from what the columns mean, which can change with new data or a newer MLPilot; a saved dashboard
    naming a KPI the data no longer defines must still open (found in an end-to-end test: the page went blank)."""
    from mlpilot.autobi.dashboard import Dashboard, render
    from mlpilot.autobi.semantic import infer
    df = pl.DataFrame({"Sales_Amount": [float(x) for x in range(100, 160)], "Region": ["N", "S"] * 30})
    m = infer(df)
    dash = Dashboard(name="Old", kpis=["mean_Credit_Score", m.kpis[0].id], tiles=[])
    out = render(dash, df, m)
    assert [c["id"] for c in out["kpis"]][0] == m.kpis[0].id and len(out["kpis"]) == 2
    assert out["notices"] and "Rebuild" in out["notices"][0]


def test_questions_about_a_monthly_column_are_not_read_as_trends():
    """"Monthly Spend by City" groups by city; the "monthly" belongs to the column's name (found in an end-to-end
    test: the question failed with "no date column, so there's no trend")."""
    from mlpilot.autobi.nl import ask, suggestions_for
    from mlpilot.autobi.semantic import infer
    df = pl.DataFrame({"City": ["Pune", "Delhi", "Mumbai"] * 20, "Plan": ["Basic", "Plus", "Premium", "Basic"] * 15,
                       "Monthly_Spend": [float(500 + i * 7) for i in range(60)], "Age": [20 + i % 40 for i in range(60)],
                       "Churn": ["Yes", "No"] * 30})
    m = infer(df, target="Churn")
    a = ask("Monthly Spend by City", df, m, use_llm=False)
    assert a["chart"]["type"] != "line" and "City" in str(a["chart"])
    qs = suggestions_for(m)
    assert qs[0] == "Monthly Spend by City" and not any("revenue" in q.lower() or "products" in q.lower() for q in qs)
    for q in qs:                                    # every suggestion is a question the data can answer
        assert ask(q, df, m, use_llm=False)["data"]
