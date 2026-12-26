"""The Command Center API (Hub 2.4): projects, datasets, Data Studio, workflows, AutoPilot runs with
approvals, experiments, deployments, monitoring, governance and platform settings."""

import io
import json

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jwt")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402

FAST = {"time_budget": 8, "include": ["logistic_regression"], "robustness": False, "explain": False}


def _telco(n=300, seed=0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, n)
    charges = rng.uniform(20, 110, n).round(2)
    churn = (rng.random(n) < 1 / (1 + np.exp(0.06 * tenure - 0.02 * charges))).astype(int)
    return pl.DataFrame({"customerID": [f"C{i}" for i in range(n)], "tenure": tenure, "MonthlyCharges": charges,
                         "TotalCharges": (charges * np.maximum(tenure, 1)).round(2),
                         "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n).tolist(),
                         "Churn": churn})


def _csv(df: pl.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.write_csv(buf)
    return buf.getvalue()


@pytest.fixture()
def cc(tmp_path, monkeypatch):
    monkeypatch.setenv("AC_HUB_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("AC_HUB_AUTOPILOT_SYNC", "1")
    url = f"sqlite:///{tmp_path / 'hub.db'}"
    admin = bootstrap_admin(url, name="root", email="root@corp.com")
    client = TestClient(create_app(database_url=url, artifact_root=str(tmp_path / "artifacts")))
    H = lambda tok: {"Authorization": f"Bearer {tok}"}          # noqa: E731
    assert client.post("/api/workspaces", json={"name": "telco"}, headers=H(admin)).status_code == 201
    assert client.post("/api/workspaces", json={"name": "other"}, headers=H(admin)).status_code == 201
    tokens = {"root": admin}
    for name, role in [("alice", "data_scientist"), ("bob", "approver"), ("carol", "viewer"), ("dave", "admin")]:
        sa = client.post("/api/service-accounts", json={"name": name}, headers=H(admin)).json()
        tokens[name] = sa["token"]
        assert client.put("/api/workspaces/telco/members", json={"user": sa["id"], "role": role},
                          headers=H(admin)).status_code == 200
    return client, tokens, H


def _upload(client, H, tok, df, name="telco", project_id=None):
    data = {"name": name}
    if project_id:
        data["project_id"] = project_id
    return client.post("/api/workspaces/telco/datasets", files={"file": ("telco.csv", _csv(df), "text/csv")},
                       data=data, headers=H(tok))


def test_projects_datasets_and_studio(cc):
    client, T, H = cc
    r = client.post("/api/workspaces/telco/projects", json={"name": "churn", "description": "Reduce churn",
                                                            "domain": "telecom"}, headers=H(T["alice"]))
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    assert client.post("/api/workspaces/telco/projects", json={"name": "churn"}, headers=H(T["alice"])).status_code == 409
    assert client.post("/api/workspaces/telco/projects", json={"name": "x", "domain": "nope"},
                       headers=H(T["alice"])).status_code == 422
    assert client.post("/api/workspaces/telco/projects", json={"name": "y"}, headers=H(T["carol"])).status_code == 403

    df = _telco()
    r = _upload(client, H, T["alice"], df, project_id=pid)
    assert r.status_code == 201, r.text
    ds = r.json()
    assert ds["version"] == 1 and ds["rows"] == df.height and ds["quality_score"] > 50
    assert ds["domain"]["domain"] == "telecom" and ds["domain"]["kpis"]          # domain detected, KPIs computed
    assert _upload(client, H, T["carol"], df).status_code == 403                 # viewers can't upload

    detail = client.get(f"/api/datasets/{ds['id']}", headers=H(T["carol"])).json()
    assert detail["profile"]["rows"] == df.height and detail["schema"]["tenure"].startswith("Int")
    prev = client.get(f"/api/datasets/{ds['id']}/preview?rows=5", headers=H(T["carol"])).json()
    assert len(prev["rows"]) == 5 and "Churn" in prev["columns"]

    steps = [{"step": "standardize_column_names"}, {"step": "drop_id_like_columns"}]
    p = client.post(f"/api/datasets/{ds['id']}/studio/preview", json={"steps": steps}, headers=H(T["carol"])).json()
    assert "customer_id" not in p["columns"] and p["after"]["columns"] < p["before"]["columns"]
    assert [s["step"] for s in p["report"]] == ["standardize_column_names", "drop_id_like_columns"]
    bad = client.post(f"/api/datasets/{ds['id']}/studio/preview", json={"steps": [{"step": "no_such_step"}]},
                      headers=H(T["carol"]))
    assert bad.status_code == 422
    assert client.post(f"/api/datasets/{ds['id']}/studio/save", json={"steps": steps},
                       headers=H(T["carol"])).status_code == 403
    v2 = client.post(f"/api/datasets/{ds['id']}/studio/save", json={"steps": steps}, headers=H(T["alice"])).json()
    assert v2["version"] == 2 and v2["parent_id"] == ds["id"] and v2["transform"] == steps
    cmp_ = client.get(f"/api/datasets/{ds['id']}/compare/{v2['id']}", headers=H(T["carol"])).json()
    assert cmp_["schema"]["removed"] and not cmp_["schema"]["identical"]
    listed = client.get("/api/workspaces/telco/datasets", headers=H(T["carol"])).json()
    assert len(listed) == 1 and listed[0]["versions"] == 2 and listed[0]["version"] == 2

    proj = client.get(f"/api/projects/{pid}", headers=H(T["carol"])).json()
    assert len(proj["datasets"]) == 2
    upd = client.patch(f"/api/projects/{pid}", json={"status": "paused"}, headers=H(T["alice"])).json()
    assert upd["status"] == "paused"
    # tenant isolation: a telco dataset is invisible from a workspace the user isn't in
    assert client.get(f"/api/datasets/{ds['id']}", headers=H(T["root"])).status_code == 200
    other = client.post("/api/service-accounts", json={"name": "eve"}, headers=H(T["root"])).json()
    client.put("/api/workspaces/other/members", json={"user": other["id"], "role": "admin"}, headers=H(T["root"]))
    assert client.get(f"/api/datasets/{ds['id']}", headers=H(other["token"])).status_code in (403, 404)


def test_workflows_and_tools(cc):
    client, T, H = cc
    tools = client.get("/api/tools", headers=H(T["carol"])).json()
    assert {"ingest", "automl", "domain_analysis", "promote"} <= {t["name"] for t in tools}
    goal = {"name": "churn", "target": "Churn", "data": None, "domain": "telecom", **FAST}
    v = client.post("/api/workflows/validate", json={"goal": goal}, headers=H(T["carol"])).json()
    assert v["valid"] and "domain_analysis" in v["plan"]
    assert client.post("/api/workflows/validate", json={"goal": {"name": "x"}}, headers=H(T["carol"])).status_code == 422
    r = client.post("/api/workspaces/telco/workflows", json={"name": "churn-flow", "goal": goal}, headers=H(T["alice"]))
    assert r.status_code == 201 and "target: Churn" in r.json()["yaml"]
    r2 = client.post("/api/workspaces/telco/workflows", json={"name": "churn-flow", "goal": goal}, headers=H(T["alice"]))
    assert r2.json()["version"] == 2
    wfs = client.get("/api/workspaces/telco/workflows", headers=H(T["carol"])).json()
    assert len(wfs) == 1 and wfs[0]["versions"] == 2


def test_autopilot_end_to_end_with_approval(cc):
    client, T, H = cc
    ds = _upload(client, H, T["alice"], _telco()).json()
    plan = client.post("/api/workspaces/telco/autopilot/plan",
                       json={"text": "Predict Churn with AUC above 0.55; deploy to production", "dataset_id": ds["id"],
                             "overrides": FAST}, headers=H(T["alice"]))
    assert plan.status_code == 200, plan.text
    goal = plan.json()["goal"]
    assert goal["target"] == "Churn" and goal["deploy"] == "production" and goal["domain"] == "telecom"
    assert "promote" in plan.json()["plan"]
    r = client.post("/api/workspaces/telco/autopilot/runs", json={"goal": goal, "dataset_id": ds["id"]},
                    headers=H(T["alice"]))
    assert r.status_code == 202, r.text
    run = r.json()
    assert run["status"] == "waiting_approval", run           # production needs a second person
    detail = client.get(f"/api/autopilot/runs/{run['id']}", headers=H(T["carol"])).json()
    assert any(s["id"] == "promote" and s["status"] == "waiting_approval" for s in detail["steps"])
    assert detail["events"] and detail["domain_report"].startswith("# Telecommunications")
    # the requester can't approve (four-eyes), a viewer can't approve (role)
    assert client.post(f"/api/autopilot/runs/{run['id']}/approve", json={"step": "promote"},
                       headers=H(T["carol"])).status_code == 403
    bob = client.post(f"/api/autopilot/runs/{run['id']}/approve", json={"step": "promote", "note": "looks good"},
                      headers=H(T["bob"]))
    assert bob.status_code == 200, bob.text
    done = client.get(f"/api/autopilot/runs/{run['id']}", headers=H(T["carol"])).json()
    assert done["status"] == "succeeded", done.get("error") or done["steps"]
    assert done["model_name"] == "Churn" and done["model_version"] == 1 and done["metrics"]["roc_auc"] > 0.5
    # the model landed in the Hub registry and the run in experiments
    models = client.get("/api/workspaces/telco/models", headers=H(T["carol"])).json()
    assert models and models[0]["name"] == "Churn" and models[0]["production"] == 1     # the approved promotion is mirrored
    exps = client.get("/api/workspaces/telco/experiments", headers=H(T["carol"])).json()
    assert exps and exps[0]["experiment"] == "Churn" and "test_roc_auc" in exps[0]["best"]
    cmp_ = client.get("/api/workspaces/telco/experiments/Churn/compare", headers=H(T["carol"])).json()
    assert "test_roc_auc" in cmp_["metrics"] and cmp_["runs"][0]["tags"]["autopilot_run"] == run["id"]
    mf = client.get(f"/api/autopilot/runs/{run['id']}/manifest", headers=H(T["carol"])).json()
    assert mf["data_fingerprint"]
    # reproduce: same goal, same dataset version -> same data fingerprint
    rep = client.post(f"/api/autopilot/runs/{run['id']}/reproduce", headers=H(T["alice"])).json()
    mf2 = client.get(f"/api/autopilot/runs/{rep['id']}/manifest", headers=H(T["carol"])).json()
    assert mf2["data_fingerprint"] == mf["data_fingerprint"]
    impact = client.get(f"/api/datasets/{ds['id']}/impact", headers=H(T["carol"])).json()
    assert impact["revalidate"] and {r_["id"] for r_ in impact["runs"]} == {run["id"], rep["id"]}
    ov = client.get("/api/workspaces/telco/overview", headers=H(T["carol"])).json()
    assert ov["counts"]["autopilot_runs"] == 2 and ov["counts"]["models"] == 1
    assert client.post("/api/workspaces/telco/autopilot/runs", json={"goal": {**goal, "data": "/etc/passwd"}},
                       headers=H(T["alice"])).status_code == 422          # never reads server paths


def test_deployments_governance_and_monitoring(cc, tmp_path):
    client, T, H = cc
    ds = _upload(client, H, T["alice"], _telco()).json()
    goal = {"name": "churn", "target": "Churn", "data": None, "deploy": "none", "monitor": False, **FAST}
    for _ in range(2):
        r = client.post("/api/workspaces/telco/autopilot/runs", json={"goal": goal, "dataset_id": ds["id"]},
                        headers=H(T["alice"])).json()
        assert r["status"] == "succeeded", r.get("error")
    # deploy needs the right stage
    bad = client.post("/api/workspaces/telco/deployments", json={"model_name": "churn", "version": 1,
                                                                 "environment": "production"}, headers=H(T["bob"]))
    assert bad.status_code == 422 and "stage" in bad.text
    dev = client.post("/api/workspaces/telco/deployments", json={"model_name": "churn", "version": 1,
                                                                 "environment": "dev"}, headers=H(T["alice"]))
    assert dev.status_code == 201 and dev.json()["status"] == "active"
    for v in (1, 2):
        client.post(f"/api/workspaces/telco/models/churn/versions/{v}/transitions", json={"stage": "staging"},
                    headers=H(T["alice"]))
    s1 = client.post("/api/workspaces/telco/deployments", json={"model_name": "churn", "version": 1,
                                                                "environment": "staging"}, headers=H(T["alice"])).json()
    canary = client.post("/api/workspaces/telco/deployments",
                         json={"model_name": "churn", "version": 2, "environment": "staging", "strategy": "canary",
                               "traffic_pct": 10}, headers=H(T["alice"])).json()
    assert canary["status"] == "canary" and canary["traffic_pct"] == 10
    assert client.post("/api/workspaces/telco/deployments",
                       json={"model_name": "churn", "version": 2, "environment": "staging", "strategy": "canary",
                             "traffic_pct": 100}, headers=H(T["alice"])).status_code == 422
    promoted = client.post(f"/api/deployments/{canary['id']}/promote", headers=H(T["alice"])).json()
    assert promoted["status"] == "active" and promoted["replaces_id"] == s1["id"]
    deps = {d["id"]: d for d in client.get("/api/workspaces/telco/deployments", headers=H(T["carol"])).json()}
    assert deps[s1["id"]]["status"] == "retired"
    rb = client.post(f"/api/deployments/{canary['id']}/rollback", headers=H(T["alice"])).json()
    assert rb["rolled_back"]["status"] == "rolled_back" and rb["restored"]["version"] == 1
    # governance: policy engine + risk classification
    assert client.put("/api/workspaces/telco/policy", json={"policy": {"bogus": 1}}, headers=H(T["dave"])).status_code == 422
    assert client.put("/api/workspaces/telco/policy", json={"policy": {"require_risk_review": True}},
                      headers=H(T["alice"])).status_code == 403
    assert client.put("/api/workspaces/telco/policy",
                      json={"policy": {"require_risk_review": True, "max_risk": "medium",
                                       "min_metrics": {"test_roc_auc": 0.5}}}, headers=H(T["dave"])).status_code == 200
    gov = client.get("/api/workspaces/telco/governance", headers=H(T["carol"])).json()
    assert gov["models"] and not gov["models"][0]["compliant"]
    assert any("risk classification" in f for f in gov["models"][0]["failures"])
    assert client.put("/api/workspaces/telco/models/churn/versions/1/risk", json={"risk": "high"},
                      headers=H(T["alice"])).status_code == 403
    assert client.put("/api/workspaces/telco/models/churn/versions/1/risk", json={"risk": "high"},
                      headers=H(T["bob"])).status_code == 200
    gov = client.get("/api/workspaces/telco/governance", headers=H(T["carol"])).json()
    v1 = next(m for m in gov["models"] if m["version"] == 1)
    assert any("above the workspace limit" in f for f in v1["failures"]) and gov["risk_counts"]["high"] == 1
    audit_actions = {a["action"] for a in gov["audit"]}
    assert {"policy.updated", "model.risk_classified", "deployment.rolled_back", "deployment.promoted"} <= audit_actions
    # monitoring summary with a root-cause hint
    client.post("/api/workspaces/telco/models/churn/monitoring",
                json={"version": 1, "rows": 500, "drift_share": 0.6, "metric": "roc_auc", "metric_value": 0.61,
                      "alerts": [{"severity": "critical", "kind": "data_drift", "message": "4/6 columns drifted"}],
                      "retrain_recommended": True}, headers=H(T["alice"]))
    summ = client.get("/api/workspaces/telco/monitoring/summary", headers=H(T["carol"])).json()
    assert summ[0]["latest"]["retrain"] and summ[0]["diagnosis"]["cause"] != "healthy"
    deps = client.get("/api/workspaces/telco/deployments", headers=H(T["carol"])).json()
    assert any(d["health"] == "critical" for d in deps)


def test_platform_glossary_and_ui(cc):
    client, T, H = cc
    info = client.get("/api/platform", headers=H(T["carol"])).json()
    assert {e["engine"] for e in info["engines"]} >= {"tabular", "image", "video", "multimodal"}
    assert len(info["domains"]) == 25 and info["capabilities"]
    pack = client.get("/api/domains/retail", headers=H(T["carol"])).json()
    assert pack["kpis"] and pack["glossary"]
    assert client.get("/api/domains/nope", headers=H(T["carol"])).status_code == 404
    hits = client.get("/api/glossary?q=revpar", headers=H(T["carol"])).json()
    assert hits and hits[0]["term"] == "RevPAR"
    steps = client.get("/api/studio/steps", headers=H(T["carol"])).json()
    names = {s["name"] for s in steps}
    assert {"impute_missing", "standardize_column_names", "winsorize"} <= names
    page = client.get("/classic").text          # the classic Command Center (the console is at /)
    for screen in ("Dashboard", "AutoPilot", "Projects", "Data Studio", "Datasets", "Workflow Builder", "Experiments",
                   "Model Registry", "Deployments", "Monitoring", "Governance", "Settings"):
        assert screen in page, screen
    js = client.get("/ui.js").text
    assert "/autopilot/plan" in js and "/studio/preview" in js and "/governance" in js
    assert client.get("/api/workspaces/telco/overview").status_code == 401


def test_autopilot_target_matches_the_column_whatever_the_case(cc):
    client, T, H = cc
    ds = _upload(client, H, T["alice"], _telco()).json()
    plan = client.post("/api/workspaces/telco/autopilot/plan",       # typed in lower case; the column is "Churn"
                       json={"text": "predict churn with AUC above 0.55", "dataset_id": ds["id"], "overrides": FAST},
                       headers=H(T["alice"]))
    assert plan.status_code == 200, plan.text
    assert plan.json()["goal"]["target"] == "Churn"
    bad = client.post("/api/workspaces/telco/autopilot/plan",
                      json={"text": "predict chrun", "dataset_id": ds["id"], "overrides": FAST}, headers=H(T["alice"]))
    assert bad.status_code == 422 and "no column 'chrun'" in bad.json()["detail"] and "Churn" in bad.json()["detail"]
    goal = {**plan.json()["goal"], "target": "churn", "deploy": "none"}            # a hand-edited goal is matched too
    r = client.post("/api/workspaces/telco/autopilot/runs", json={"goal": goal, "dataset_id": ds["id"]}, headers=H(T["alice"]))
    assert r.status_code == 202, r.text
    assert r.json()["goal"]["target"] == "Churn" and r.json()["status"] != "failed", r.json()


def test_uploads_read_number_columns_with_gap_markers_as_numbers():
    from mlpilot.hub.platform import _read_upload
    df = _read_upload("t.csv", b"spend,label,rate,dash,count\n10,x,1.5,-,1\n-,y,N/A,-,2\n12,-,2.5,-,NA\n")
    assert df.schema["spend"] == pl.Int64 and df["spend"].to_list() == [10, None, 12]     # one "-" doesn't make it text
    assert df.schema["rate"] == pl.Float64 and df["rate"].null_count() == 1
    assert df["label"].to_list() == ["x", "y", "-"]                                          # real text keeps its "-"
    assert df.schema["dash"] == pl.String and df.schema["count"] == pl.Int64


def test_dataset_journey_follows_the_data_end_to_end(cc):
    client, T, H = cc
    ds = _upload(client, H, T["alice"], _telco()).json()
    j = client.get(f"/api/datasets/{ds['id']}/journey", headers=H(T["carol"])).json()
    st = {s["key"]: s for s in j["stages"]}
    assert j["project"] is None and j["dataset"]["name"] == ds["name"]
    assert st["data"]["status"] == "done" and st["quality"]["status"] in ("done", "warning")
    assert st["training"]["status"] == "none" and "AutoPilot" in st["training"]["next"]
    # put it in a project (every version), which only data scientists can do
    p = client.post("/api/workspaces/telco/projects", json={"name": "churn-programme"}, headers=H(T["alice"])).json()
    assert client.put(f"/api/datasets/{ds['id']}/project", json={"project_id": p["id"]}, headers=H(T["carol"])).status_code == 403
    assert client.put(f"/api/datasets/{ds['id']}/project", json={"project_id": p["id"]}, headers=H(T["alice"])).status_code == 200
    # a run that fails, then one that succeeds
    plan = client.post("/api/workspaces/telco/autopilot/plan", json={"text": "predict churn", "dataset_id": ds["id"],
                                                                     "overrides": {**FAST, "deploy": "none"}}, headers=H(T["alice"])).json()
    bad = {**plan["goal"], "min_metrics": {"roc_auc": 0.999}}
    assert client.post("/api/workspaces/telco/autopilot/runs", json={"goal": bad, "dataset_id": ds["id"]}, headers=H(T["alice"])).json()["status"] == "failed"
    good = client.post("/api/workspaces/telco/autopilot/runs", json={"goal": plan["goal"], "dataset_id": ds["id"]}, headers=H(T["alice"])).json()
    assert good["status"] == "succeeded", good
    j = client.get(f"/api/datasets/{ds['id']}/journey", headers=H(T["carol"])).json()
    st = {s["key"]: s for s in j["stages"]}
    assert j["project"]["name"] == "churn-programme"
    assert st["training"]["status"] == "done" and st["training"]["count"] == 2      # one success is enough
    failed = [e for e in j["events"] if e["stage"] == "training" and e["status"] == "failed"]
    assert failed and "below the goal" in failed[0]["detail"]
    assert st["models"]["status"] == "done" and any(e["title"].startswith("Model registered: ") and e["link"]["page"] == "model" for e in j["events"])
    assert [e["at"] for e in j["events"]] == sorted(e["at"] for e in j["events"])          # one timeline, in order
    # the model AutoPilot registered opens in the registry, with the dataset it was trained on in its lineage
    name = next(e["link"]["id"] for e in j["events"] if e["link"] and e["link"]["page"] == "model")
    reg = client.get("/api/workspaces/telco/console/models", params={"selected": name}, headers=H(T["carol"]))
    assert reg.status_code == 200, reg.text
    assert reg.json()["selected"]["lineage"][0] == {"kind": "dataset", "label": ds["name"]}


def test_sample_workspaces_are_reported_apart(cc, tmp_path):
    from sqlalchemy import select

    from mlpilot.hub.app import bootstrap_admin
    from mlpilot.hub.db import Workspace, init_db
    client, T, H = cc
    admin = bootstrap_admin(f"sqlite:///{tmp_path / 'hub.db'}", name="root")      # the platform admin sees every workspace
    me = client.get("/api/me", headers=H(admin)).json()
    assert me["sample_workspaces"] == []                           # nothing is sample data unless marked
    Session = init_db(f"sqlite:///{tmp_path / 'hub.db'}")
    with Session() as s:
        s.scalar(select(Workspace).where(Workspace.name == "other")).sample = True
        s.commit()
    me = client.get("/api/me", headers=H(admin)).json()
    assert me["sample_workspaces"] == ["other"] and "telco" in me["workspaces"]


def test_upload_reads_currency_amounts_as_numbers():
    """Indian and other currency formats in an upload are numbers, not text (found in an end-to-end test: a
    "₹1,20,000" loan amount made the whole column text in the raw data and its dashboard)."""
    import polars as pl
    from mlpilot.hub.platform import _numbers_with_gaps
    df = pl.DataFrame({"inr": ["₹1,20,000", "Rs. 5,000", "INR 2500", "NA", "75,000/-", "3,00,000 ₹"],
                       "other": ["$1,200.50", "€ 3", "£4", "", "5", "-"],
                       "city": ["Mumbai", "Rs", "₹", "Delhi", "Pune", "Goa"],
                       "code": ["LN001", "LN002", "LN003", "LN004", "LN005", "LN006"]})
    out = _numbers_with_gaps(df)
    assert out["inr"].to_list() == [120000, 5000, 2500, None, 75000, 300000]
    assert out["other"].to_list() == [1200.5, 3.0, 4.0, None, 5.0, None]
    assert out.schema["city"] == pl.String and out.schema["code"] == pl.String     # real text stays text


def test_training_runs_cap_their_threads(monkeypatch):
    """Each AutoPilot run in the Hub caps OpenMP/BLAS threads, so concurrent runs, notebooks and other work on
    the machine don't starve each other (found in an end-to-end test: a 2 s fit took 11 min on a busy machine)."""
    from mlpilot.hub import platform as plat
    monkeypatch.setenv("AC_HUB_RUN_THREADS", "3")
    assert plat.run_threads() == 3
    monkeypatch.setenv("AC_HUB_RUN_THREADS", "zero")               # nonsense falls back to the computed default
    assert 1 <= plat.run_threads() <= max(1, (__import__("os").cpu_count() or 2) // 4)
    from threadpoolctl import threadpool_info
    with plat._thread_cap(1):
        assert all(p["num_threads"] == 1 for p in threadpool_info() if p["user_api"] == "openmp")


def test_run_interrupted_by_a_hub_restart_is_marked_failed(tmp_path, monkeypatch):
    """A run that was in progress when the Hub stopped doesn't spin as "running" forever after a restart (found in
    an end-to-end test); a run whose owner process is still alive (another Hub worker) is left alone. With resuming
    switched off (it is on by default: see test_performance), the interrupted run is marked failed."""
    import os
    monkeypatch.setenv("AC_HUB_AUTOPILOT_RESUME", "0")
    from mlpilot.hub.db import AutopilotRun, Workspace
    monkeypatch.setenv("AC_HUB_RUNS", str(tmp_path / "runs"))
    url = f"sqlite:///{tmp_path / 'hub.db'}"
    bootstrap_admin(url, name="root", email="root@corp.com")
    app = create_app(database_url=url, artifact_root=str(tmp_path / "art"))
    S = app.state.Session
    with S() as s:
        from sqlalchemy import select
        from mlpilot.hub.db import User
        ws = Workspace(name="w"); s.add(ws); s.flush()
        uid = s.scalars(select(User)).first().id
        gone, alive = tmp_path / "runs" / "gone", tmp_path / "runs" / "alive"
        gone.mkdir(parents=True); alive.mkdir(parents=True)
        (gone / "owner.json").write_text(json.dumps({"pid": 999_999_999, "host": __import__("socket").gethostname()}))
        (alive / "owner.json").write_text(json.dumps({"pid": os.getppid(), "host": __import__("socket").gethostname()}))
        for name, d in (("gone", gone), ("alive", alive)):
            s.add(AutopilotRun(id=name, workspace_id=ws.id, goal={"name": "m", "target": "y"}, status="running", run_dir=str(d), requested_by=uid))
        s.commit()
    create_app(database_url=url, artifact_root=str(tmp_path / "art"))     # the Hub starts again
    with S() as s:
        g, a = s.get(AutopilotRun, "gone"), s.get(AutopilotRun, "alive")
        assert g.status == "failed" and "Interrupted" in g.error
        assert a.status == "running"


def test_run_thread_cap_reaches_models_that_manage_their_own_threads():
    """Random forests, LightGBM and XGBoost take n_jobs from the run's cap, not every core (LightGBM with
    n_jobs=-1 took 30 minutes for a 9-second fit on a busy machine in an end-to-end test)."""
    from mlpilot.automl.models import model_specs, train_threads
    from mlpilot.hub import platform as plat
    specs = {s.name: s for s in model_specs("classification")}
    names = [n for n in ("random_forest", "extra_trees", "lightgbm", "xgboost") if n in specs]
    assert names
    with plat._thread_cap(2):
        assert train_threads() == 2
        for n in names:
            assert specs[n].build(dict(specs[n].defaults), 0, True).get_params()["n_jobs"] == 2, n
    assert train_threads() == -1                                          # outside a run: all cores again
