"""MLPilot Console API (mlpilot.hub.console_api): every screen's endpoint, on real computations."""

import io
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402


def churn(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    amount = rng.lognormal(8 + shift, 0.5, n)
    seg = np.where(tenure < 12, "new", "returning")
    z = -0.5 - 0.08 * tenure + rng.normal(0, 0.4, n)
    return pl.DataFrame({"customer_id": [f"c{i}" for i in range(n)], "tenure": tenure, "amount": amount,
                         "plan": rng.choice(["a", "b"], n), "segment": seg, "churn": (1 / (1 + np.exp(-z)) > rng.random(n)).astype(int)})


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    d = tmp_path_factory.mktemp("hub")
    url = f"sqlite:///{d}/hub.db"
    tok = bootstrap_admin(url)
    c = TestClient(create_app(database_url=url, artifact_root=str(d / "art")))
    H = {"Authorization": f"Bearer {tok}"}
    assert c.post("/api/workspaces", json={"name": "w"}, headers=H).status_code == 201

    def upload(df, name):
        buf = io.BytesIO()
        df.write_parquet(buf)
        r = c.post("/api/workspaces/w/datasets", files={"file": (f"{name}.parquet", buf.getvalue(), "application/octet-stream")},
                   data={"name": name}, headers=H)
        assert r.status_code == 201, r.text
        return r.json()["id"]
    ref, cur = churn(1200, 1), churn(1200, 2, shift=0.8)
    ids = {"ref": upload(ref, "tx"), "cur": upload(cur, "tx")}
    # a real AutoML model in the registry
    from mlpilot.automl import AutoML
    from mlpilot.hub.console_api import publish_details
    from mlpilot.hub.storage import tar_directory
    m = AutoML("churn", time_budget=3, include=["logistic_regression"], cv=3, ensemble=False, verbose=False).fit(ref.drop("customer_id")[:900])
    with tempfile.TemporaryDirectory() as tmp:
        blob = tar_directory(m.save(Path(tmp) / "model"))
    metrics = {k: v for k, v in m.evaluate(ref.drop("customer_id")[900:]).items() if isinstance(v, float)}
    r = c.post("/api/workspaces/w/models/churn/versions", files={"artifact": ("m.tar.gz", blob, "application/gzip")},
               data={"metrics": json.dumps(metrics), "description": "v1"}, headers=H)
    assert r.status_code == 201, r.text
    det = publish_details(m, holdout=ref.drop("customer_id")[900:], train_seconds=3.0)
    assert det["algorithm"] == "logistic_regression" and det["roc_curve"]["fpr"][0] == 0.0
    assert c.put("/api/workspaces/w/models/churn/versions/1/details", json={"details": det}, headers=H).status_code == 200
    return c, H, ids, d


def test_spa_and_auth(hub):
    c, H, _, _ = hub
    assert c.get("/api/workspaces/w/console/compute").status_code == 401
    assert c.get("/data-lake").status_code == 200 and c.get("/classic").status_code == 200
    assert c.get("/api/does-not-exist", headers=H).status_code == 404
    for ep in ("compute", "lake", "drift", "incidents", "batch-jobs", "ab-tests", "releases", "deployments", "models", "models/compare",
               "model-monitoring", "data-monitoring", "notifications", "search?q=tx", "deploy/models",
               "clusters", "jobs", "scheduling", "images", "governance", "tabular"):
        assert c.get(f"/api/workspaces/w/console/{ep}", headers=H).status_code == 200, ep


def test_compute_local_cluster(hub):
    c, H, _, _ = hub
    r = c.post("/api/workspaces/w/compute/clusters", json={"name": "local", "kind": "dev", "backend": "local"}, headers=H)
    assert r.status_code == 201
    cid = r.json()["id"]
    d = c.get("/api/workspaces/w/console/compute", headers=H).json()
    row = next(x for x in d["clusters"] if x["id"] == cid)
    assert row["vcpus"] >= 1 and row["utilization"] is not None          # sampled from this machine
    assert d["kpis"]["clusters"] == 1 and d["health"]["status"] == "healthy"
    assert c.post(f"/api/compute/clusters/{cid}/action", json={"action": "stop"}, headers=H).json()["status"] == "stopped"
    assert c.post(f"/api/compute/clusters/{cid}/action", json={"action": "start"}, headers=H).json()["status"] == "running"


def test_lake_register_in_place_and_connectors(hub, tmp_path):
    c, H, _, _ = hub
    lake = tmp_path / "events"
    lake.mkdir()
    for i in range(3):
        churn(500, 10 + i).write_parquet(lake / f"p{i}.parquet")
    r = c.post("/api/workspaces/w/lake/datasets", json={"name": "events", "uri": str(lake), "zone": "silver"}, headers=H)
    assert r.status_code == 201, r.text
    assert r.json()["rows"] == 1500 and r.json()["size_bytes"] > 0
    again = c.post("/api/workspaces/w/lake/datasets", json={"name": "events", "uri": str(lake), "zone": "silver"}, headers=H).json()
    assert again.get("unchanged")                                          # same fingerprint: no new version
    bad = c.post("/api/workspaces/w/connectors", json={"name": "pg", "kind": "postgresql", "config": {"password": "hunter2"}}, headers=H)
    assert bad.status_code == 422                                          # plaintext secrets refused
    ok = c.post("/api/workspaces/w/connectors", json={"name": "files", "kind": "local", "config": {"uri": str(tmp_path)}}, headers=H).json()
    assert ok["status"] == "connected"
    lk = c.get("/api/workspaces/w/console/lake", headers=H).json()
    assert lk["zones"]["silver"]["datasets"] >= 1 and lk["kpis"]["sources"] >= 1


def test_drift_report_alert_and_root_cause(hub):
    c, H, ids, _ = hub
    r = c.post("/api/workspaces/w/drift/reports", json={"reference_dataset_id": ids["ref"], "current_dataset_id": ids["cur"],
                                                        "entity_name": "tx", "segment_column": "segment"}, headers=H).json()
    assert r["level"] == "high" and "amount" in r["drifted_features"]
    d = c.get("/api/workspaces/w/console/drift", headers=H).json()
    assert d["alert"]["feature"] == "amount" and d["distribution"]["hist"]["x"]
    assert {s["segment"] for s in d["segments"]} == {"new", "returning"}
    assert c.get("/api/workspaces/w/console/data-monitoring", headers=H).json()["kpis"]["drift_detected"] >= 1
    # a critical model alert opens an incident; analysis finds the drift
    a = c.post("/api/workspaces/w/alerts", json={"severity": "critical", "category": "model", "title": "AUC dropped",
                                                 "details": {"model": "churn"}}, headers=H).json()
    inc = a["incident_id"]
    assert inc
    c.put("/api/workspaces/w/models/churn/versions/1/details", json={"details": {"training_dataset": "tx"}}, headers=H)   # lineage
    rc = c.post(f"/api/incidents/{inc}/analyze", headers=H).json()
    assert rc["cause"] == "data_drift" and rc["confidence"] > 0.5
    rem = c.post(f"/api/incidents/{inc}/remediate", headers=H).json()
    assert rem["job_id"]                                                   # a retraining job was queued
    r = c.patch(f"/api/incidents/{inc}", json={"status": "resolved", "comment": "retrained"}, headers=H).json()
    assert r["status"] == "resolved" and any(t.get("comment") == "retrained" for t in r["timeline"])
    ov = c.get("/api/workspaces/w/console/incidents", headers=H).json()
    assert ov["kpis"]["critical"] >= 1 and ov["metrics"]["mttr_min"] is not None


def test_batch_job_scores_for_real(hub):
    c, H, ids, _ = hub
    j = c.post("/api/workspaces/w/batch-jobs", json={"name": "score", "model_name": "churn", "version": 1, "dataset_id": ids["cur"],
                                                     "batch_size": 300, "keep": ["customer_id"]}, headers=H).json()
    for _ in range(120):
        st = c.get(f"/api/compute/jobs/{j['id']}", headers=H).json()
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.25)
    assert st["status"] == "completed", st.get("error")
    assert st["records_done"] == 1200 and st["output"].startswith("dataset:score-predictions")
    ds = next(x for x in c.get("/api/workspaces/w/datasets", headers=H).json() if x["name"] == "score-predictions")
    assert ds["rows"] == 1200 and ds["zone"] == "gold"
    b = c.get("/api/workspaces/w/console/batch-jobs", headers=H).json()
    assert b["kpis"]["completed"] >= 1 and b["selected"]["id"] == j["id"]


def test_deploy_wizard_lifecycle_and_telemetry(hub):
    c, H, _, _ = hub
    chk = c.post("/api/workspaces/w/console/deploy/checks", json={"model_name": "churn", "version": 1, "environment": "dev"}, headers=H).json()
    assert chk["ready"], chk
    assert {x["key"] for x in chk["checks"]} >= {"compatibility", "dependencies", "container", "health", "resources", "policy"}
    prod = c.post("/api/workspaces/w/console/deploy/checks", json={"model_name": "churn", "version": 1, "environment": "production"}, headers=H).json()
    assert not prod["ready"]                                                # a dev-stage model can't go to production
    dep = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-dev",
                                                                 "environment": "dev"}, headers=H).json()
    assert dep["estimate"]["monthly"] > 0
    pts = [{"name": "requests", "value": 100}, {"name": "latency_p95_ms", "value": 80}, {"name": "uptime_pct", "value": 99.9}]
    req = [{"status": 200, "latency_ms": 12, "prediction": "1", "confidence": 0.9}]
    assert c.post(f"/api/deployments/{dep['id']}/telemetry", json={"points": pts, "requests": req}, headers=H).json()["accepted"] == 4
    d = c.get(f"/api/workspaces/w/console/deployments?selected={dep['id']}", headers=H).json()
    assert d["selected"]["requests_24h"] == 100 and d["selected"]["recent_requests"][0]["prediction"] == "1"
    assert d["selected"]["config"]["pipeline"]["build"] >= 0                 # real check timings recorded
    assert c.post(f"/api/deployments/{dep['id']}/action", json={"action": "pause"}, headers=H).json()["status"] == "paused"
    assert c.post(f"/api/deployments/{dep['id']}/action", json={"action": "resume"}, headers=H).json()["status"] == "running"
    rel = c.get("/api/workspaces/w/console/releases?deployment=churn-dev", headers=H).json()
    assert rel["current"]["version"] == 1 and rel["kpis"]["success_rate"] == 100.0


def test_the_hub_serves_its_deployments(hub):
    c, H, _, _ = hub
    dep = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-live",
                                                                 "environment": "dev"}, headers=H)
    assert dep.status_code == 201, dep.text
    dep = dep.json()
    # opened in a browser (no token): an explanation, not the Console's "page not found"
    r = c.get("/v1/predict/churn-live")
    assert r.status_code == 401 and "prediction endpoint" in r.json()["detail"]
    # a browser gets a page that signs in with the Console's token; the page itself says nothing about the model
    page = c.get("/v1/predict/churn-live", headers={"Accept": "text/html,application/xhtml+xml"})
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "/v1/predict/_page.js" in page.text and "churn" not in page.text.lower().replace("churn-live", "")
    js = c.get("/v1/predict/_page.js")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"] and "mlpilot_csrf" in js.text \
        and "sessionStorage" not in js.text          # signs in with the HttpOnly session cookie, holds no token
    info = c.get("/v1/predict/churn-live", headers=H).json()
    assert info["model"] == "churn" and info["version"] == 1 and info["status"] == "running"
    assert set(info["input_columns"]) >= {"tenure", "amount"} and info["example"]["records"][0].keys() == set(info["input_columns"])
    ex = info["example"]["records"][0]
    assert 1 <= ex["tenure"] <= 72 and ex["amount"] > 0 and ex["plan"] in ("a", "b")     # a typical record, not zeros
    assert c.post("/v1/predict/churn-live", json=info["example"], headers=H).status_code == 200
    rows = churn(5, 9).drop("customer_id", "churn").to_dicts()
    r = c.post("/v1/predict/churn-live", json={"records": rows}, headers=H)
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["predictions"]) == 5 and len(out["probabilities"]) == 5 and out["variant"] == "primary" and out["n"] == 5
    assert abs(sum(out["probabilities"][0].values()) - 1) < 1e-6
    # the same Hub token works as X-API-Key (what the old snippets sent); a single record works too
    r = c.post("/v1/predict/churn-live", json=rows[0], headers={"X-API-Key": H["Authorization"][7:]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 1
    assert c.post("/v1/predict/churn-live", json={"records": rows}, headers={"X-API-Key": "ach_wrong"}).status_code == 401
    assert c.post("/v1/predict/churn-live", json={"records": []}, headers=H).status_code == 422
    assert c.post("/v1/predict/churn-live", content=b"not json", headers=H).status_code == 422
    r = c.post("/v1/predict/churn-live", json={"records": [{"tenure": "abc", "amount": 1.0, "plan": "a", "segment": "new"}]}, headers=H)
    assert r.status_code == 200 and any("not a number" in w for w in r.json()["warnings"])
    assert c.post("/v1/predict/no-such-model", json={"records": rows}, headers=H).status_code == 404
    assert c.get("/v1/elsewhere").status_code == 404                     # unknown API paths aren't the Console page
    # the calls are the deployment's telemetry
    d = c.get(f"/api/workspaces/w/console/deployments?selected={dep['id']}", headers=H).json()["selected"]
    assert d["requests_24h"] == 4 and d["recent_requests"][0]["status"] == 200 and d["recent_requests"][0]["prediction"] in ("0", "1")
    # paused: 503; resumed: answers again; stopped: 404
    assert c.post(f"/api/deployments/{dep['id']}/action", json={"action": "pause"}, headers=H).status_code == 200
    assert c.post("/v1/predict/churn-live", json={"records": rows}, headers=H).status_code == 503
    assert c.post(f"/api/deployments/{dep['id']}/action", json={"action": "resume"}, headers=H).status_code == 200
    assert c.post("/v1/predict/churn-live", json={"records": rows}, headers=H).status_code == 200
    # a canary at 100% takes the traffic
    can = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-live",
                                                                 "environment": "dev", "strategy": "canary", "traffic_pct": 100}, headers=H)
    assert can.status_code == 201, can.text
    assert c.post("/v1/predict/churn-live", json={"records": rows}, headers=H).json()["variant"] == "canary"
    for x in (can.json()["id"], dep["id"]):
        assert c.post(f"/api/deployments/{x}/action", json={"action": "stop"}, headers=H).status_code == 200
    r = c.post("/v1/predict/churn-live", json={"records": rows}, headers=H)
    assert r.status_code == 404 and "was stopped on" in r.json()["detail"]


def test_ab_test_significance_and_policy(hub):
    c, H, _, _ = hub
    r = c.post("/api/workspaces/w/ab-tests", json={"name": "churn-ab", "model_name": "churn", "control_version": 1, "treatment_version": 1}, headers=H)
    assert r.status_code == 201
    tid = r.json()["id"]
    rng = np.random.default_rng(0)
    obs = [{"variant": v, "requests": 100, "metrics": {"auc": base + rng.normal(0, 0.003), "latency_p95_ms": 100}}
           for v, base in (("A", 0.80), ("B", 0.82)) for _ in range(30)]
    c.post(f"/api/ab-tests/{tid}/observations", json={"observations": obs}, headers=H)
    s = c.get(f"/api/workspaces/w/console/ab-tests?selected={tid}", headers=H).json()["selected"]
    assert s["stats"]["significant"] and s["stats"]["improvement_pct"] > 2 and s["recommendation"]["action"] == "rollout"
    roll = c.post(f"/api/ab-tests/{tid}/action", json={"action": "rollout"}, headers=H)
    assert roll.status_code == 422                                          # v1 isn't in production: policy refuses


def test_models_views(hub):
    c, H, _, _ = hub
    m = c.get("/api/workspaces/w/console/models", headers=H).json()
    assert m["selected"]["name"] == "churn" and m["selected"]["roc_curve"] and m["selected"]["feature_importance"]
    cmp_ = c.get("/api/workspaces/w/console/models/compare?versions=churn:1", headers=H).json()
    assert cmp_["kpis"]["best"]["name"] == "churn"
    s = c.get("/api/workspaces/w/console/search?q=chu", headers=H).json()
    assert any(x["kind"] == "model" for x in s)


def _wait_job(c, H, job_id):
    for _ in range(160):
        st = c.get(f"/api/compute/jobs/{job_id}", headers=H).json()
        if st["status"] in ("completed", "failed"):
            return st
        time.sleep(0.25)
    return st


def test_clusters_and_jobs_views(hub):
    c, H, _, _ = hub
    r = c.post("/api/workspaces/w/compute/clusters", json={"name": "etl-pool", "kind": "etl", "backend": "dask", "nodes": 2, "vcpus": 16,
                                                         "memory_gb": 64, "hourly_cost": 2.0, "config": {"environment": "python-3.11"}}, headers=H)
    assert r.status_code == 201
    cid = r.json()["id"]
    assert c.patch(f"/api/compute/clusters/{cid}", json={"autoscaling": {"enabled": True, "min_nodes": 5, "max_nodes": 2}}, headers=H).status_code == 422
    ok = c.patch(f"/api/compute/clusters/{cid}", json={"autoscaling": {"enabled": True, "min_nodes": 1, "max_nodes": 4}}, headers=H).json()
    assert ok["autoscaling"]["max_nodes"] == 4 and ok["config"]["environment"] == "python-3.11"
    c.post(f"/api/compute/clusters/{cid}/metrics", json={"points": [{"name": "cpu_pct", "value": 61.0}, {"name": "disk_pct", "value": 40.0}]}, headers=H)
    assert c.post(f"/api/compute/clusters/{cid}/action", json={"action": "restart"}, headers=H).json()["status"] == "running"
    v = c.get(f"/api/workspaces/w/console/clusters?selected={cid}", headers=H).json()
    sel = v["selected"]
    assert sel["name"] == "etl-pool" and sel["utilization"]["cpu"]["current"] == 61.0 and sel["utilization"]["disk"]["current"] == 40.0
    assert [e["action"] for e in sel["events"]][:2] == ["compute.cluster_restart", "compute.cluster_updated"]
    assert v["kpis"]["clusters"] >= 1 and any(x["name"] == "etl-pool" and x["utilization"] == 61.0 for x in v["clusters"])
    j = c.get("/api/workspaces/w/console/jobs?per_page=2", headers=H).json()
    assert j["per_page"] == 2 and len(j["jobs"]) <= 2 and set(j["kpis"]) >= {"total", "running", "failed", "avg_runtime_s", "cost"}
    assert all(r["short_id"].startswith("J-") for r in j["jobs"])
    if j["jobs"]:
        one = c.get(f"/api/workspaces/w/console/jobs?selected={j['jobs'][0]['id']}&q={j['jobs'][0]['name']}", headers=H).json()
        assert one["selected"]["id"] == j["jobs"][0]["id"] and one["selected"]["log"][0]["event"] == "Job created"
    assert c.get("/api/workspaces/w/console/jobs?status=no-such", headers=H).json()["total"] == 0


def test_schedules_fire_run_and_report(hub):
    import datetime as dt
    c, H, ids, _ = hub
    W = "/api/workspaces/w"
    bad = c.post(f"{W}/schedules", json={"name": "bad", "kind": "etl", "cron": "61 25 * * *", "target": "x"}, headers=H)
    assert bad.status_code == 422 and "cron" in bad.json()["detail"]
    assert c.post(f"{W}/schedules", json={"name": "nothing", "kind": "etl", "target": "x"}, headers=H).status_code == 422
    etl = c.post(f"{W}/schedules", json={"name": "nightly-etl", "kind": "etl", "cron": "0 23 * * *", "target": "etl-prep"}, headers=H).json()
    assert etl["next_run"].endswith("T23:00:00+00:00")
    run = c.post(f"/api/schedules/{etl['id']}/action", json={"action": "run_now"}, headers=H).json()
    assert run["runs_in_hub"] is False and run["status"] == "queued"          # dispatched for the cluster's worker
    assert c.get(f"/api/compute/jobs/{run['job_id']}", headers=H).json()["schedule_id"] == etl["id"]
    assert c.post(f"/api/schedules/{etl['id']}/action", json={"action": "pause"}, headers=H).json()["status"] == "paused"
    assert c.post(f"/api/schedules/{etl['id']}/action", json={"action": "pause"}, headers=H).status_code == 409
    assert c.post(f"/api/schedules/{etl['id']}/action", json={"action": "resume"}, headers=H).json()["status"] == "active"
    assert c.patch(f"/api/schedules/{etl['id']}", json={"cron": "0 */6 * * *"}, headers=H).json()["next_run"]
    # a batch schedule really runs in the Hub
    sc = c.post(f"{W}/schedules", json={"name": "score-nightly", "kind": "batch", "cron": "@daily", "target": "score-nightly",
                                        "batch": {"model_name": "churn", "version": 1, "dataset_id": ids["cur"], "batch_size": 400}}, headers=H).json()
    r = c.post(f"/api/schedules/{sc['id']}/action", json={"action": "run_now"}, headers=H).json()
    assert r["runs_in_hub"] is True
    st = _wait_job(c, H, r["job_id"])
    assert st["status"] == "completed" and st["records_done"] == 1200
    # a one-time schedule in the past fires on the tick; a dependent one waits for its dependency
    past = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=5)).isoformat()
    once = c.post(f"{W}/schedules", json={"name": "backfill", "kind": "training", "run_at": past, "target": "train-x"}, headers=H).json()
    c.post(f"{W}/schedules", json={"name": "after-etl", "kind": "etl", "run_at": past, "target": "y", "depends_on": ["nightly-etl"]}, headers=H)
    c.post(f"{W}/schedules", json={"name": "gone-data", "kind": "batch", "run_at": past, "target": "z",
                                   "batch": {"model_name": "churn", "version": 1, "dataset_id": "missing"}}, headers=H)
    fired = c.post(f"{W}/schedules/tick", headers=H).json()["fired"]          # gone-data can't fire: recorded, not a crash
    assert any(e["action"] == "schedule.failed_to_fire" and e["target"] == "gone-data"
               for e in c.get("/api/audit?workspace_name=w", headers=H).json())
    jobs = {c.get(f"/api/compute/jobs/{x}", headers=H).json()["name"] for x in fired}
    assert "train-x" in jobs and "y" not in jobs                    # nightly-etl's last run is still queued
    v = c.get(f"{W}/console/scheduling?selected={once['id']}", headers=H).json()
    assert v["selected"]["status"] == "done" and v["selected"]["runs"][0]["label"].startswith("R-")
    names = {x["name"]: x for x in v["schedules"]}
    assert names["nightly-etl"]["cron_text"] == "Every 6 hours" and names["score-nightly"]["runs_in_hub"]
    assert v["kpis"]["total"] >= 4 and v["kpis"]["completed"] >= 1 and v["health"]["sla_pct"] == 100.0
    today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    assert v["calendar"]["days"][today]["success"] >= 1
    # a batch job submitted with a schedule becomes a schedule too
    bj = c.post(f"{W}/batch-jobs", json={"name": "weekly-score", "model_name": "churn", "version": 1, "dataset_id": ids["cur"],
                                         "schedule": "@weekly", "run_now": False}, headers=H).json()
    assert bj["schedule_id"]


def test_images_and_environments(hub):
    import shutil
    c, H, _, _ = hub
    W = "/api/workspaces/w"
    e = c.post(f"{W}/environments", json={"name": "ts-env", "kind": "time_series", "python": "3.11",
                                          "requirements": "statsmodels==0.14.4\npolars==1.17.1  # frames\nprophet>=1.1\n-e ./local\n"}, headers=H)
    assert e.status_code == 201 and e.json()["packages"] == 3
    assert c.post(f"{W}/environments", json={"name": "ts-env", "packages": ["x==1"]}, headers=H).status_code == 409
    assert c.post(f"{W}/environments", json={"name": "empty"}, headers=H).status_code == 422
    df = c.get(f"/api/environments/{e.json()['id']}/dockerfile", headers=H).text
    assert "FROM python:3.11-slim" in df and '"prophet>=1.1"' in df and '"statsmodels==0.14.4"' in df
    assert c.get(f"/api/environments/{e.json()['id']}/dockerfile?base=bad base;rm", headers=H).status_code == 422
    cap = c.post(f"{W}/environments", json={"name": "hub-env", "capture": True}, headers=H).json()
    assert cap["packages"] > 10 and cap["python"].startswith("3.")
    im = c.post(f"{W}/images", json={"name": "train", "tag": "v1", "kind": "training", "registry": "registry.example.com/team",
                                     "size_bytes": 2_000_000_000, "environment_id": e.json()["id"], "signed": True}, headers=H).json()
    assert im["ref"] == "registry.example.com/team/train:v1" and im["scan"]["status"] == "not_scanned"
    sc = c.put(f"/api/images/{im['id']}/scan", json={"scanner": "ci", "findings": [{"id": "CVE-1", "severity": "HIGH", "package": "openssl"}]}, headers=H).json()
    assert sc["scan"]["status"] == "failed" and sc["scan"]["high"] == 1
    c.post(f"/api/images/{im['id']}/events", json={"kind": "pull", "count": 7}, headers=H)
    det = c.get(f"/api/images/{im['id']}", headers=H).json()
    assert det["environment"]["name"] == "ts-env" and det["findings"][0]["id"] == "CVE-1" and "pip install" in det["dockerfile"]
    if shutil.which("trivy") is None:
        assert c.post(f"/api/images/{im['id']}/scan/run", headers=H).status_code == 422
    v = c.get(f"{W}/console/images?selected={im['id']}", headers=H).json()
    k = v["kpis"]
    assert k["images"] == 1 and k["environments"] == 2 and k["pulls"] == 7 and k["builds"] == 1 and k["vulnerabilities"] == 1
    assert k["secure"] == 0 and v["selected"]["id"] == im["id"] and v["activity"][0]["action"] == "image.scanned"


def test_governance_and_tabular_views(hub):
    c, H, ids, _ = hub
    W = "/api/workspaces/w"
    c.post(f"{W}/models/churn/versions/1/transitions", json={"stage": "staging"}, headers=H)
    assert c.put(f"{W}/policy", json={"policy": {"min_metrics": {"roc_auc": 0.999}}}, headers=H).status_code == 200
    g = c.get(f"{W}/console/governance", headers=H).json()
    assert g["kpis"]["compliance_pct"] == 0.0 and g["models"][0]["status"] != "compliant"
    assert any(v["asset"] == "churn:v1" and v["policy"] == "Model policy" for v in g["violations"])
    blocked = c.post(f"{W}/models/churn/versions/1/transitions", json={"stage": "production", "reason": "try"}, headers=H)
    assert blocked.status_code >= 400
    g = c.get(f"{W}/console/governance", headers=H).json()
    assert g["violations"][0]["status"] == "blocked" and g["violations"][0]["policy"] == "Promotion gates"
    assert {f["name"] for f in g["frameworks"]} >= {"ISO/IEC 27001", "SOC 2", "GDPR", "EU AI Act"}
    assert all(f["in_place"] <= f["total"] for f in g["frameworks"]) and g["health"]["total"] >= 2
    assert any(p["name"] == "Minimum roc_auc" for p in g["policies"]) and g["lifecycle"][2]["count"] >= 1
    assert g["lineage"][0]["model"] == "churn"
    c.put(f"{W}/policy", json={"policy": {}}, headers=H)
    t = c.get(f"{W}/console/tabular", headers=H).json()
    assert t["kpis"]["datasets"] >= 1 and t["kpis"]["versions"] >= 2 and t["quality_score"] is not None
    assert t["storage"]["total"][-1] >= t["storage"]["active"][-1] > 0
    assert t["top_usage"] and t["profiling"]["completeness"] is not None
    assert all(i["severity"] in ("critical", "high", "medium", "low") for i in t["issues"])


def test_demo_seed_small(tmp_path, monkeypatch):
    """The demo seed end to end on small data (real training, approvals, checks, drift, batch job, A/B)."""
    monkeypatch.chdir(tmp_path)
    from mlpilot.hub.demo import seed_demo
    out = seed_demo(f"sqlite:///{tmp_path}/hub.db", str(tmp_path / "art"), rows=1200, train_budget=2, log=lambda *_: None)
    c = TestClient(create_app(database_url=f"sqlite:///{tmp_path}/hub.db", artifact_root=str(tmp_path / "art")))
    H = {"Authorization": f"Bearer {out['token']}"}
    dep = c.get("/api/workspaces/demo/console/deployments", headers=H).json()
    assert dep["kpis"]["running"] >= 3 and dep["selected"]["environment"] == "production"
    mm = c.get("/api/workspaces/demo/console/model-monitoring", headers=H).json()
    assert mm["selected"] == "customer_churn_xgb" and mm["kpis"]["auc"]["value"]
    ab = c.get("/api/workspaces/demo/console/ab-tests", headers=H).json()
    assert ab["selected"]["stats"]["n_a"] > 50
    sch = c.get("/api/workspaces/demo/console/scheduling", headers=H).json()
    assert sch["kpis"]["total"] >= 8 and sch["kpis"]["completed"] > 10 and sch["calendar"]["days"]
    img = c.get("/api/workspaces/demo/console/images", headers=H).json()
    assert img["kpis"]["images"] == 9 and img["kpis"]["environments"] == 9
    gov = c.get("/api/workspaces/demo/console/governance", headers=H).json()
    assert any(v["status"] == "blocked" for v in gov["violations"]) and gov["assets"][3]["total"] == 2
    ex = c.get("/api/workspaces/demo/console/experiments", params={"experiment": "customer-churn"}, headers=H).json()
    assert ex["summary"]["runs"] >= 6 and ex["best"]["metric"] in ("roc_auc", "auc", "accuracy")
    names = {e["name"] for e in ex["experiments"]}
    try:
        import torch  # noqa: F401
        assert "deep-learning" in names
        dl_run = c.get("/api/workspaces/demo/console/experiments", params={"experiment": "deep-learning"}, headers=H).json()["runs"][0]
        assert dl_run["job_id"] and len(c.get(f"/api/runs/{dl_run['id']}/metrics", headers=H).json()["val_loss"]) >= 3
        assert any(n["name"] == "Churn exploration" for n in c.get("/api/workspaces/demo/notebooks", headers=H).json())
    except ImportError:
        pass
