"""AutoBI in the Hub: overview, Ask AI, saved dashboards (versions, sharing, stars), reports, schedules,
model dashboards, roles and workspace isolation."""

import io

import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.autobi.demo import sales_data  # noqa: E402
from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    d = tmp_path_factory.mktemp("bi")
    url = f"sqlite:///{d}/hub.db"
    admin = bootstrap_admin(url, name="root", email="root@corp.com")
    c = TestClient(create_app(database_url=url, artifact_root=str(d / "art")))
    H = lambda tok: {"Authorization": f"Bearer {tok}"}          # noqa: E731
    for ws in ("shop", "other"):
        assert c.post("/api/workspaces", json={"name": ws}, headers=H(admin)).status_code == 201
    T = {"root": admin}
    ids = {}
    for name, role in [("alice", "data_scientist"), ("bob", "approver"), ("carol", "viewer"), ("erin", "data_scientist")]:
        sa = c.post("/api/service-accounts", json={"name": name}, headers=H(admin)).json()
        T[name], ids[name] = sa["token"], sa["id"]
        assert c.put("/api/workspaces/shop/members", json={"user": sa["id"], "role": role}, headers=H(admin)).status_code == 200
    df = sales_data(6000, seed=3)
    buf = io.BytesIO()
    df.write_parquet(buf)
    r = c.post("/api/workspaces/shop/datasets", files={"file": ("sales.parquet", buf.getvalue(), "application/octet-stream")},
               data={"name": "sales"}, headers=H(T["alice"]))
    assert r.status_code == 201, r.text
    other = c.post("/api/workspaces/other/datasets", files={"file": ("s.parquet", buf.getvalue(), "application/octet-stream")},
                   data={"name": "sales"}, headers=H(admin)).json()
    return c, H, T, ids, r.json()["id"], other["id"], df, url


def test_overview_query_and_semantic_layer(hub):
    c, H, T, _, ds, _, df, _ = hub
    W = "/api/workspaces/shop/autobi"
    lst = c.get(f"{W}/datasets", headers=H(T["carol"])).json()
    assert [x["name"] for x in lst] == ["sales"]
    o = c.post(f"{W}/overview", json={"dataset_id": ds}, headers=H(T["carol"]))
    assert o.status_code == 200, o.text
    o = o.json()
    assert [k["label"] for k in o["view"]["kpis"]] == ["Total Revenue", "Orders", "Customers", "Avg Order Value", "Units Sold"]
    assert o["view"]["tiles"][0]["type"] == "line" and o["quality"]["rows"] == df.height and o["view"]["insights"]
    assert o["currency"] is None and o["kpis"][0]["id"] == "revenue"
    # the semantic layer: currency for everyone, a KPI everyone shares
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR"}, headers=H(T["carol"])).status_code == 403
    r = c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR", "overrides": {"city": {"role": "dimension"}}}, headers=H(T["alice"]))
    assert r.status_code == 200, r.text
    m = c.get(f"{W}/datasets/{ds}/model", headers=H(T["carol"])).json()
    assert m["currency"] == "INR" and next(x for x in m["columns"] if x["name"] == "city")["role"] == "dimension"
    o2 = c.post(f"{W}/overview", json={"dataset_id": ds, "filters": {"time_range": {"period": "all"}}}, headers=H(T["carol"])).json()
    assert o2["view"]["kpis"][0]["display"].startswith("₹") and o2["view"]["kpis"][0]["value"] == pytest.approx(df["revenue"].sum())
    bad = c.put(f"{W}/datasets/{ds}/model", json={"overrides": {"revenue": {"role": "wizard"}}}, headers=H(T["alice"]))
    assert bad.status_code == 422
    # a KPI target drives the gauge; it must be a number
    ks = m["kpis"]
    nan_target = [{**k, "target": "lots"} if k["id"] == "revenue" else k for k in ks]
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR", "overrides": {"city": {"role": "dimension"}}, "kpis": nan_target},
                 headers=H(T["alice"])).status_code == 422
    with_target = [{**k, "target": 5e6} if k["id"] == "revenue" else k for k in ks]
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR", "overrides": {"city": {"role": "dimension"}}, "kpis": with_target},
                 headers=H(T["alice"])).status_code == 200
    g = c.post(f"{W}/ask", json={"dataset_id": ds, "question": "revenue gauge"}, headers=H(T["carol"])).json()
    assert g["chart"]["type"] == "gauge" and g["data"]["meta"]["target"] == 5e6 and "of the ₹50.0L target" in g["answer"]
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR", "overrides": {"city": {"role": "dimension"}}, "kpis": ks},
                 headers=H(T["alice"])).status_code == 200
    # safe query: validated, never SQL
    q = c.post(f"{W}/query", json={"dataset_id": ds, "spec": {"measures": [{"kpi": "revenue"}], "dimensions": ["region"]}},
               headers=H(T["carol"])).json()
    assert sum(r["Total Revenue"] for r in q["rows"]) == pytest.approx(df["revenue"].sum()) and q["sql"].startswith("SELECT")
    for spec in ({"measures": [{"column": "region", "agg": "sum"}]}, {"sql": "DROP TABLE datasets"}):
        assert c.post(f"{W}/query", json={"dataset_id": ds, "spec": spec}, headers=H(T["carol"])).status_code == 422


def test_row_filters_are_admin_only_and_always_apply(hub):
    c, H, T, _, ds, _, df, _ = hub
    W = "/api/workspaces/shop/autobi"
    rf = [{"column": "region", "op": "eq", "value": "South"}]
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR", "row_filters": rf}, headers=H(T["alice"])).status_code == 403
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR", "row_filters": rf}, headers=H(T["root"])).status_code == 200
    q = c.post(f"{W}/query", json={"dataset_id": ds, "spec": {"measures": [{"kpi": "revenue"}], "dimensions": ["region"],
                                                               "filters": [{"column": "region", "op": "ne", "value": "South"}]}},
               headers=H(T["carol"])).json()
    assert q["rows"] == []
    a = c.post(f"{W}/ask", json={"dataset_id": ds, "question": "revenue by region"}, headers=H(T["carol"])).json()
    assert [r["Region"] for r in a["data"]["rows"]] == ["South"]
    # a data scientist saving settings keeps the admin's row filters
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR"}, headers=H(T["alice"])).status_code == 200
    assert c.get(f"{W}/datasets/{ds}/model", headers=H(T["carol"])).json()["row_filters"] == rf
    assert c.put(f"{W}/datasets/{ds}/model", json={"currency": "INR", "row_filters": []}, headers=H(T["root"])).status_code == 200
    q = c.post(f"{W}/query", json={"dataset_id": ds, "spec": {"measures": [{"kpi": "revenue"}], "dimensions": ["region"]}},
               headers=H(T["carol"])).json()
    assert len(q["rows"]) == 4


def test_ask_and_dashboard_lifecycle(hub):
    c, H, T, ids, ds, _, df, _ = hub
    W = "/api/workspaces/shop/autobi"
    a = c.post(f"{W}/ask", json={"dataset_id": ds, "question": "Top products by revenue"}, headers=H(T["carol"]))
    assert a.status_code == 200, a.text
    a = a.json()
    assert a["source"] == "rules" and a["chart"]["type"] == "hbar" and len(a["data"]["rows"]) == 5 and a["answer"]
    assert c.post(f"{W}/ask", json={"dataset_id": ds, "question": "what is the weather"}, headers=H(T["carol"])).status_code == 422
    # viewers can't create; data scientists generate one
    assert c.post(f"{W}/dashboards", json={"dataset_id": ds, "name": "x"}, headers=H(T["carol"])).status_code == 403
    r = c.post(f"{W}/dashboards", json={"dataset_id": ds, "name": "Sales Overview", "folder": "Sales", "tags": ["sales", "kpi"]},
               headers=H(T["alice"]))
    assert r.status_code == 201, r.text
    dash = r.json()
    assert dash["version"] == 1 and dash["tiles"] >= 6 and dash["preview"]["kpis"] and dash["folder"] == "Sales"
    D = f"/api/autobi/dashboards/{dash['id']}"
    full = c.get(D, headers=H(T["carol"])).json()
    assert full["view"]["kpis"] and not full["can_edit"]
    # Ask -> Add to Dashboard (owner), not by a viewer
    assert c.post(f"{D}/tiles", json={"chart": a["chart"]}, headers=H(T["carol"])).status_code == 403
    t = c.post(f"{D}/tiles", json={"chart": a["chart"], "index": 0}, headers=H(T["alice"]))
    assert t.status_code == 201 and t.json()["version"] == 2
    spec = c.get(D, headers=H(T["alice"])).json()["spec"]
    assert spec["tiles"][0]["title"] == "Top 5 products by revenue"
    # change a chart type, remove a tile, set an alert: a new version each time
    spec["tiles"][0]["type"] = "donut"
    spec["tiles"].pop()
    spec["alerts"] = [{"kpi": "revenue", "op": "gt", "value": 1}]
    p = c.patch(D, json={"spec": spec, "note": "donut + alert"}, headers=H(T["alice"]))
    assert p.status_code == 200 and p.json()["version"] == 3
    bad = {**spec, "tiles": [{**spec["tiles"][0], "type": "line"}]}
    assert c.patch(D, json={"spec": bad}, headers=H(T["alice"])).status_code == 422
    vs = c.get(f"{D}/versions", headers=H(T["carol"])).json()
    assert [v["version"] for v in vs] == [3, 2, 1] and vs[0]["current"] and vs[1]["note"] == "added Top 5 products by revenue"
    assert vs[0]["note"] == "donut + alert" and vs[2]["note"] == "created" and vs[1]["by"]["name"] == "alice"
    rs = c.post(f"{D}/restore", json={"version": 1}, headers=H(T["alice"])).json()
    assert rs["version"] == 4
    assert c.get(D, headers=H(T["alice"])).json()["spec"]["tiles"][0]["title"] != "Top 5 products by revenue"
    # filtered view, star, duplicate, folders
    v = c.post(f"{D}/view", json={"filters": {"filters": [{"column": "region", "op": "eq", "value": "North"}]}}, headers=H(T["carol"])).json()
    assert v["kpis"][0]["value"] < full["view"]["kpis"][0]["value"]
    assert c.post(f"{D}/star", headers=H(T["carol"])).json() == {"starred": True}
    favs = c.get(f"{W}/dashboards?folder=favorites", headers=H(T["carol"])).json()
    assert [x["id"] for x in favs] == [dash["id"]] and favs[0]["starred"]
    assert c.get(f"{W}/dashboards?folder=favorites", headers=H(T["alice"])).json() == []
    dup = c.post(f"{D}/duplicate", json={}, headers=H(T["erin"])).json()
    assert dup["name"] == "Copy of Sales Overview" and dup["owner"]["name"] == "erin"
    assert c.post(f"{W}/folders", json={"name": "Finance"}, headers=H(T["alice"])).status_code == 201
    f = c.get(f"{W}/folders", headers=H(T["alice"])).json()
    counts = {x["id"]: x["count"] for x in f["system"] + f["folders"]}
    assert counts["all"] == 2 and counts["mine"] == 1 and counts["Sales"] == 2 and counts["Finance"] == 0
    assert [x["name"] for x in c.get(f"{W}/dashboards?q=copy", headers=H(T["alice"])).json()] == ["Copy of Sales Overview"]
    # refresh: KPIs snapshot and the alert rule -> one Alert (not two on a second refresh)
    c.patch(D, json={"spec": spec}, headers=H(T["alice"]))
    r1 = c.post(f"{D}/refresh", headers=H(T["carol"])).json()
    c.post(f"{D}/refresh", headers=H(T["carol"]))
    assert r1["alerts"] and r1["alerts"][0]["kpi"] == "revenue"
    alerts = c.get("/api/workspaces/shop/console/incidents", headers=H(T["root"]))
    assert alerts.status_code == 200 and sum("AutoBI:" in a["title"] for a in alerts.json()["recent_alerts"]) == 1
    # sharing: private dashboards are invisible to others until shared
    assert c.patch(D, json={"access": "private"}, headers=H(T["bob"])).status_code == 403          # only owner/admin change access
    assert c.patch(D, json={"access": "private"}, headers=H(T["alice"])).status_code == 200
    assert c.get(D, headers=H(T["carol"])).status_code == 404
    assert c.patch(D, json={"shared_with": [ids["carol"]]}, headers=H(T["alice"])).status_code == 200
    assert c.get(D, headers=H(T["carol"])).status_code == 200
    assert [x["id"] for x in c.get(f"{W}/dashboards?folder=shared", headers=H(T["carol"])).json()] == [dash["id"]]
    assert c.get(D, headers=H(T["erin"])).status_code == 404
    # delete: owner only (or admin)
    assert c.delete(f"/api/autobi/dashboards/{dup['id']}", headers=H(T["alice"])).status_code == 403
    assert c.delete(f"/api/autobi/dashboards/{dup['id']}", headers=H(T["erin"])).status_code == 200


def test_workspace_isolation(hub):
    c, H, T, _, ds, other_ds, _, _ = hub
    # alice has no role in "other", and "shop" can't reach the other workspace's dataset
    assert c.post("/api/workspaces/other/autobi/overview", json={"dataset_id": other_ds}, headers=H(T["alice"])).status_code in (403, 404)
    assert c.post("/api/workspaces/shop/autobi/overview", json={"dataset_id": other_ds}, headers=H(T["alice"])).status_code == 404
    assert c.post("/api/workspaces/shop/autobi/ask", json={"dataset_id": other_ds, "question": "revenue"},
                  headers=H(T["alice"])).status_code == 404
    mine = c.post("/api/workspaces/shop/autobi/dashboards", json={"dataset_id": ds, "name": "Iso"}, headers=H(T["alice"])).json()
    assert c.get(f"/api/autobi/dashboards/{mine['id']}", headers=H(T["root"])).status_code == 200
    assert c.get("/api/workspaces/other/autobi/dashboards", headers=H(T["root"])).json() == []


def test_reports_schedules_and_exports(hub):
    c, H, T, _, ds, _, _, _ = hub
    W = "/api/workspaces/shop/autobi"
    tpl = c.get(f"{W}/templates", headers=H(T["carol"])).json()
    assert {"executive", "sales", "customer", "product", "forecast", "quality", "model"} <= {t["id"] for t in tpl}
    assert c.post(f"{W}/reports", json={"dataset_id": ds, "template": "sales"}, headers=H(T["carol"])).status_code == 403
    r = c.post(f"{W}/reports", json={"dataset_id": ds, "prompt": "Monthly sales report with top products, regional performance "
                                                                  "and anomalies", "cron": "weekly"}, headers=H(T["alice"]))
    assert r.status_code == 201, r.text
    rep = r.json()
    assert rep["status"] == "ready" and rep["source"] == "ai" and rep["generated_by"] == "AI" and rep["sections"] == 4
    assert rep["cron"] == "0 9 * * 1" and rep["schedule"] == "Weekly, Monday 09:00" and rep["next_run_at"]
    s = c.post(f"{W}/reports", json={"dataset_id": ds, "template": "sales"}, headers=H(T["alice"])).json()
    assert s["sections"] == 4 and s["schedule"] == "Manual" and s["generated_by"] == "You"
    assert c.post(f"{W}/reports", json={"dataset_id": ds, "template": "nope"}, headers=H(T["alice"])).status_code == 422
    assert c.post(f"{W}/reports", json={"dataset_id": ds, "template": "sales", "cron": "whenever"}, headers=H(T["alice"])).status_code == 422
    lst = c.get(f"{W}/reports", headers=H(T["carol"])).json()
    assert lst["stats"]["total"] == 2 and lst["stats"]["ai"] == 1 and lst["stats"]["scheduled"] == 1
    R = f"/api/autobi/reports/{rep['id']}"
    full = c.get(R, headers=H(T["carol"])).json()
    assert full["content"]["kpis"] and full["content"]["sections"][0]["rows"]
    h = c.get(f"{R}/export?format=html", headers=H(T["carol"]))
    assert h.status_code == 200 and h.headers["content-type"].startswith("text/html") and b"<script" not in h.content
    assert "attachment" in h.headers["content-disposition"] and "default-src 'none'" in h.headers["content-security-policy"]
    x = c.get(f"{R}/export?format=xlsx", headers=H(T["carol"]))
    assert x.status_code == 200 and x.content[:2] == b"PK"
    p = c.get(f"{R}/export?format=pdf", headers=H(T["carol"]))
    assert p.status_code == 200 and p.content[:5] == b"%PDF-"
    assert c.get(f"{R}/export?format=exe", headers=H(T["carol"])).status_code == 422
    # schedules: pause, run-due fires an overdue report
    assert c.patch(R, json={"enabled": False}, headers=H(T["alice"])).json()["next_run_at"] is None
    c.patch(R, json={"enabled": True, "cron": "daily"}, headers=H(T["alice"]))
    runs_before = c.get(R, headers=H(T["alice"])).json()["runs"]
    _age_report(hub[-1], rep["id"], days=2)
    assert c.post(f"{W}/reports/run-due", headers=H(T["alice"])).status_code == 403
    ran = c.post(f"{W}/reports/run-due", headers=H(T["bob"])).json()["ran"]
    assert rep["id"] in ran and c.get(R, headers=H(T["alice"])).json()["runs"] == runs_before + 1
    assert rep["id"] not in c.post(f"{W}/reports/run-due", headers=H(T["bob"])).json()["ran"]       # not due again yet
    assert c.delete(R, headers=H(T["erin"])).status_code == 403
    assert c.delete(R, headers=H(T["alice"])).status_code == 200


def _age_report(url, rid, days):
    """Pretend a report was created and last ran ``days`` ago."""
    import datetime as dt

    from mlpilot.hub.db import BIReport, init_db
    with init_db(url)() as s:
        r = s.get(BIReport, rid)
        r.created_at = r.created_at - dt.timedelta(days=days)
        r.last_run_at = r.created_at
        s.commit()


def test_model_performance_dashboard(hub):
    c, H, T, _, _, _, _, _ = hub
    import json
    import tempfile
    from pathlib import Path

    from mlpilot.automl import AutoML
    from mlpilot.hub.console_api import publish_details
    from mlpilot.hub.storage import tar_directory
    rng = __import__("numpy").random.default_rng(0)
    n = 800
    x = rng.normal(size=n)
    df = pl.DataFrame({"x": x, "z": rng.normal(size=n), "y": (x + rng.normal(0, 0.5, n) > 0).astype(int)})
    m = AutoML("y", time_budget=3, include=["logistic_regression"], cv=3, ensemble=False, verbose=False).fit(df[:600])
    with tempfile.TemporaryDirectory() as tmp:
        blob = tar_directory(m.save(Path(tmp) / "model"))
    metrics = {k: v for k, v in m.evaluate(df[600:]).items() if isinstance(v, float)}
    assert c.post("/api/workspaces/shop/models/demo_clf/versions", files={"artifact": ("m.tar.gz", blob, "application/gzip")},
                  data={"metrics": json.dumps(metrics)}, headers=H(T["alice"])).status_code == 201
    det = publish_details(m, holdout=df[600:])
    assert c.put("/api/workspaces/shop/models/demo_clf/versions/1/details", json={"details": det}, headers=H(T["alice"])).status_code == 200
    listed = c.get("/api/workspaces/shop/autobi/models", headers=H(T["carol"])).json()
    assert [(x["name"], x["has_details"]) for x in listed] == [("demo_clf", True)]
    md = c.get("/api/workspaces/shop/autobi/models/demo_clf", headers=H(T["carol"])).json()
    labels = {k["label"] for k in md["kpis"]}
    assert {"Accuracy", "Precision", "Recall"} <= labels and {t["id"] for t in md["tiles"]} >= {"cm", "roc", "fi"}
    assert c.get("/api/workspaces/shop/autobi/models/nope", headers=H(T["carol"])).status_code == 404


def test_raw_and_cleaned_dashboards(hub):
    c, H, T, _, _, _, df, _ = hub
    dirty = df.head(1500)
    dirty = dirty.with_columns(pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(pl.col("revenue")).alias("revenue"))
    dirty = pl.concat([dirty, dirty.head(60)])                                  # 60 duplicate rows
    buf = io.BytesIO()
    dirty.write_parquet(buf)
    up = c.post("/api/workspaces/other/datasets", files={"file": ("d.parquet", buf.getvalue(), "application/octet-stream")},
                data={"name": "orders"}, headers=H(T["root"]))
    assert up.status_code == 201, up.text
    raw_id = up.json()["id"]
    W = "/api/workspaces/other/autobi"
    assert c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": raw_id}, headers=H(T["carol"])).status_code in (403, 404)
    r = c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": raw_id}, headers=H(T["root"]))
    assert r.status_code == 201, r.text
    out = r.json()
    assert out["created"] == ["raw", "cleaned"]
    assert out["raw"]["name"] == "Orders: Raw data" and out["cleaned"]["name"] == "Orders: Cleaned data"
    assert out["raw"]["stage"] == "raw" and out["cleaned"]["stage"] == "cleaned"
    assert out["raw"]["dataset"]["id"] == raw_id and out["cleaned"]["dataset"]["version"] == 2
    assert out["before"]["rows"] == dirty.height and out["after"]["rows"] == dirty.height - 60
    assert out["before"]["missing_pct"] > out["after"]["missing_pct"] == 0
    assert {s["step"] for s in out["report"]} >= {"drop_duplicates", "impute"}
    # each dashboard knows what it shows and links to the other one
    rawd = c.get(f"/api/autobi/dashboards/{out['raw']['id']}", headers=H(T["root"])).json()
    cl = c.get(f"/api/autobi/dashboards/{out['cleaned']['id']}", headers=H(T["root"])).json()
    assert rawd["data_stage"]["kind"] == "raw" and rawd["data_stage"]["counterpart"]["id"] == out["cleaned"]["id"]
    assert rawd["data_stage"]["after"]["version"] == 2 and rawd["view"]["kpis"]
    st = cl["data_stage"]
    assert st["kind"] == "cleaned" and st["counterpart"]["id"] == out["raw"]["id"] and st["before"]["version"] == 1
    assert "impute" in st["steps"] and st["added_columns"] == []          # no "was missing" flag columns on a dashboard
    assert st["removed_columns"] == []                                     # ID columns stay: KPIs count them
    assert [k["label"] for k in cl["view"]["kpis"]] == [k["label"] for k in rawd["view"]["kpis"]]
    # asking again reuses the cleaned version and the dashboards; so does starting from the cleaned version
    again = c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": raw_id}, headers=H(T["root"])).json()
    assert again["created"] == [] and again["raw"]["id"] == out["raw"]["id"] and again["report"] is None
    from_clean = c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": out["cleaned"]["dataset"]["id"]}, headers=H(T["root"])).json()
    assert from_clean["cleaned"]["id"] == out["cleaned"]["id"] and from_clean["raw"]["id"] == out["raw"]["id"]
    vers = c.get("/api/workspaces/other/datasets", headers=H(T["root"])).json()
    assert sum(1 for x in vers if x.get("name") == "orders") <= 2
    # a version cleaned by an older pipeline is cleaned again, and the cleaned dashboard moves to the new version
    from mlpilot.hub.db import Dataset
    with c.app.state.Session() as s:
        old = s.get(Dataset, out["cleaned"]["dataset"]["id"])
        old.transform = [x for x in old.transform if x["step"] != "fix_category_typos"]
        s.commit()
    redo = c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": raw_id}, headers=H(T["root"])).json()
    assert redo["report"] and redo["created"] == [] and redo["cleaned"]["id"] == out["cleaned"]["id"]
    assert redo["cleaned"]["dataset"]["version"] == 3
    moved = c.get(f"/api/autobi/dashboards/{out['cleaned']['id']}", headers=H(T["root"])).json()
    assert moved["data_stage"]["data"]["version"] == 3 and "fix_category_typos" in moved["data_stage"]["steps"] and moved["view"]["kpis"]


def test_uploading_the_same_data_again_moves_its_dashboards_forward(hub):
    """An end-to-end test uploaded one file six times and was left with six pairs of identical dashboards: each
    upload is a new version, and dashboards were looked up on that version only."""
    c, H, T, _, _, _, df, _ = hub
    W = "/api/workspaces/other/autobi"

    def upload(frame):
        buf = io.BytesIO()
        frame.write_parquet(buf)
        r = c.post("/api/workspaces/other/datasets", files={"file": ("m.parquet", buf.getvalue(), "application/octet-stream")},
                   data={"name": "monthly"}, headers=H(T["root"]))
        assert r.status_code == 201, r.text
        return r.json()["id"]

    first = c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": upload(df.head(800))}, headers=H(T["root"])).json()
    assert first["created"] == ["raw", "cleaned"]
    v2 = upload(df.head(1200))                                     # next month's file, same dataset name
    second = c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": v2}, headers=H(T["root"]))
    assert second.status_code == 201, second.text
    second = second.json()
    assert second["created"] == [] and second["moved"] == ["raw", "cleaned"]
    assert second["raw"]["id"] == first["raw"]["id"] and second["cleaned"]["id"] == first["cleaned"]["id"]
    assert second["raw"]["dataset"]["id"] == v2
    names = [x["name"] for x in c.get(f"{W}/dashboards", headers=H(T["root"])).json()
             if x["name"].startswith("Monthly")]
    assert sorted(names) == ["Monthly: Cleaned data", "Monthly: Raw data"]
    raw = c.get(f"/api/autobi/dashboards/{first['raw']['id']}", headers=H(T["root"])).json()
    assert raw["data_stage"]["data"]["rows"] == 1200 and raw["view"]["kpis"]
    vers = c.get(f"/api/autobi/dashboards/{first['raw']['id']}/versions", headers=H(T["root"])).json()
    assert any("moved to monthly" in (v.get("note") or "") for v in vers)
    # asking for a differently named pair still makes a new one
    named = c.post(f"{W}/dashboards/raw-and-cleaned", json={"dataset_id": upload(df.head(900)), "name": "Board pack"},
                   headers=H(T["root"])).json()
    assert named["created"] == ["raw", "cleaned"] and named["raw"]["name"] == "Board pack: Raw data"
