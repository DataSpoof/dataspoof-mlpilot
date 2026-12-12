"""Compute and business intelligence in the Hub against a live server: a goal planned with pilots and
approved into a real job (prediction next to the result), a training estimate before a job runs, cost
attribution with idle / over-sized clusters, and a model's business value with a retraining advisor."""

import datetime as dt
import io
import socket
import threading
import time

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytest.importorskip("torch")
import httpx  # noqa: E402


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    import uvicorn

    from mlpilot.hub.app import bootstrap_admin, create_app
    d = tmp_path_factory.mktemp("intel")
    url = f"sqlite:///{d}/hub.db"
    tok = bootstrap_admin(url)
    app = create_app(database_url=url, artifact_root=str(d / "art"))
    port = _port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(base + "/health").status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    c = httpx.Client(base_url=base, headers={"Authorization": f"Bearer {tok}"}, timeout=180)
    assert c.post("/api/workspaces", json={"name": "w"}).status_code == 201
    rng = np.random.default_rng(0)
    n = 800
    df = pl.DataFrame({"age": rng.integers(18, 80, n), "amount": rng.lognormal(3, 1, n), "plan": rng.choice(["a", "b", "c"], n)})
    df = df.with_columns(churn=pl.Series((((df["age"] < 35) & (df["plan"] != "c")).to_numpy() ^ (rng.random(n) < 0.05)).astype(int)))
    buf = io.BytesIO()
    df.write_parquet(buf)
    ds = c.post("/api/workspaces/w/datasets", files={"file": ("churn.parquet", buf.getvalue(), "application/octet-stream")},
                data={"name": "churn"}).json()
    yield c, ds
    server.should_exit = True


def _wait(c, job_id, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/compute/jobs/{job_id}").json()
        if j["status"] in ("completed", "failed", "cancelled"):
            return j
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} still {j['status']}")


def test_goal_is_planned_approved_and_compared_with_the_result(hub):
    c, ds = hub
    r = c.post("/api/workspaces/w/goals", json={"name": "churn goal", "dataset_id": ds["id"], "target": "churn", "metric": "auc",
                                                "threshold": 0.7, "budget_usd": 5, "time_limit_s": 600, "pilot_seconds": 10})
    assert r.status_code == 202, r.text
    plan_job = _wait(c, r.json()["id"])
    assert plan_job["status"] == "completed", plan_job.get("error")
    view = c.get("/api/workspaces/w/console/goals").json()
    sel = view["selected"]
    plans = sel["plans"]["plans"]
    assert {p["name"] for p in plans} >= {"linear-baseline", "gbm-cpu"}
    base = next(p for p in plans if p["name"] == "linear-baseline")
    lo, hi = base["expected_metric"]
    assert 0.5 <= lo <= hi <= 1.0 and base["expected_seconds"] > 0 and set(base["checks"]) >= {"quality", "budget", "time"}

    assert c.post(f"/api/compute/jobs/{sel['id']}/approve", json={"plan": "nope"}).status_code == 404
    a = c.post(f"/api/compute/jobs/{sel['id']}/approve", json={"plan": "linear-baseline", "register_as": "churn-goal"})
    assert a.status_code == 202, a.text
    job = _wait(c, a.json()["id"])
    assert job["status"] == "completed", job.get("error")
    ex = c.get("/api/workspaces/w/console/goals", params={"selected": sel["id"]}).json()["selected"]["executions"]
    assert len(ex) == 1 and ex[0]["plan"] == "linear-baseline"
    assert ex[0]["actual_metric"] is not None and ex[0]["expected"]["range"] == [lo, hi]
    assert ex[0]["met_goal"] == (ex[0]["actual_metric"] >= 0.7)
    versions = c.get("/api/workspaces/w/models/churn-goal/versions").json()
    assert versions, "the approved plan registers its model"


def test_allocation_decides_learns_and_trains_the_winner(hub):
    c, ds = hub
    req = {"name": "churn, cheap", "dataset_id": ds["id"], "target": "churn", "budget_usd": 0.02, "usd_per_point": 50,
           "usd_per_hour": 2, "families": ["linear", "hist_gradient_boosting"]}
    r = c.post("/api/workspaces/w/allocations", json=req)
    assert r.status_code == 202, r.text
    job = _wait(c, r.json()["id"])
    assert job["status"] == "completed", job.get("error")
    assert job["kind"] == "allocate" and job["config"]["ledger"] and job["cost_usd"] is not None
    view = c.get("/api/workspaces/w/console/allocations").json()
    sel = view["selected"]
    res = sel["result"]
    assert sel["id"] == job["id"] and res["metric"] == "auc" and res["decisions"] and res["stop_reason"]
    assert res["test"] > 0.6 and len(sel["decisions"]) == len(res["decisions"]) == len(job["config"]["ledger"])
    d0 = res["decisions"][0]
    assert d0["reason"] and d0["predicted"]["low"] <= d0["predicted"]["high"] and d0["actual"]["seconds"] >= 0
    assert view["ledger"]["records"] == len(res["decisions"]) and view["allocations"][0]["test"] == res["test"]
    rec = sel["recommend"]
    assert set(rec["include"]) <= {"logistic_regression", "hist_gradient_boosting"} and rec["expected"]["metric"] == "auc"

    # the second allocation learns from the first: its ledger starts with the workspace's decisions
    r2 = c.post("/api/workspaces/w/allocations", json={**req, "name": "again"})
    job2 = _wait(c, r2.json()["id"])
    assert job2["status"] == "completed", job2.get("error")
    learned = [d["predicted"]["learned"] for d in job2["config"]["result"]["decisions"]]
    assert any(x.get("similar", 0) > 0 for x in learned)
    assert c.get("/api/workspaces/w/console/allocations").json()["ledger"]["records"] == len(res["decisions"]) + len(learned)

    # approving "best" registers the model the allocation chose, as it is: no retraining
    assert c.post(f"/api/compute/jobs/{job['id']}/approve", json={"plan": "nope"}).status_code == 404
    assert rec["artifact"]["bytes"] > 0 and "artifact_problem" not in rec
    a = c.post(f"/api/compute/jobs/{job['id']}/approve", json={"plan": "best", "register_as": "churn-allocated"})
    assert a.status_code == 202, a.text
    assert a.json()["id"] is None and a.json()["version"] == 1
    sel2 = c.get("/api/workspaces/w/console/allocations", params={"selected": job["id"]}).json()["selected"]
    assert sel2["registered"][0]["model"] == "churn-allocated" and sel2["registered"][0]["test"] == res["test"]
    v = c.get("/api/workspaces/w/models/churn-allocated/versions").json()
    assert v and v[0]["metrics"]["test_roc_auc"] == res["test"]
    blob = c.get(f"/api/workspaces/w/models/churn-allocated/versions/{v[0]['version']}/artifact")
    assert blob.status_code == 200
    import tarfile
    import tempfile

    from mlpilot import load_model
    with tempfile.TemporaryDirectory() as tmp:                # the registered artifact loads as an AutoML model and predicts
        with tarfile.open(fileobj=io.BytesIO(blob.content)) as tar:
            tar.extractall(tmp, filter="data")
        m = load_model(tmp)
        rows = pl.DataFrame({"age": [25, 60], "amount": [20.0, 30.0], "plan": ["a", "c"]})
        assert m.target == "churn" and m.predict(rows).len() == 2

    # "automl" retrains the winning families with AutoML instead, compared with the expectation
    a2 = c.post(f"/api/compute/jobs/{job['id']}/approve", json={"plan": "automl", "register_as": "churn-retrained"})
    assert a2.status_code == 202, a2.text
    tj = _wait(c, a2.json()["id"])
    assert tj["status"] == "completed", tj.get("error")
    ex = c.get("/api/workspaces/w/console/allocations", params={"selected": job["id"]}).json()["selected"]["executions"]
    assert len(ex) == 1 and ex[0]["actual_metric"] is not None and ex[0]["expected"]["range"] == rec["expected"]["range"]
    assert c.get("/api/workspaces/w/models/churn-retrained/versions").json()


def test_allocation_validates_its_request(hub):
    c, ds = hub
    base = {"dataset_id": ds["id"], "target": "churn", "budget_usd": 1}
    assert c.post("/api/workspaces/w/allocations", json={**base, "target": "nope"}).status_code == 422
    assert c.post("/api/workspaces/w/allocations", json={**base, "budget_usd": None}).status_code == 422
    assert c.post("/api/workspaces/w/allocations", json={**base, "families": ["quantum"]}).status_code == 422
    assert c.post("/api/workspaces/w/allocations", json={**base, "budget_usd": -1}).status_code == 422
    assert c.post("/api/workspaces/w/allocations", json={**base, "name": "<b>x</b>"}).status_code == 422


def test_goal_rejects_unknown_target(hub):
    c, ds = hub
    r = c.post("/api/workspaces/w/goals", json={"dataset_id": ds["id"], "target": "nope"})
    assert r.status_code == 422


def test_training_estimate_before_running(hub):
    c, ds = hub
    r = c.post("/api/workspaces/w/training-jobs/estimate", json={
        "dataset_id": ds["id"], "target": "churn", "spec": {"architecture": "mlp", "config": {"epochs": 10, "batch_size": 64},
                                                             "resources": {"device": "cpu"}}})
    assert r.status_code == 200, r.text
    e = r.json()
    assert e["ok"] and e["parameters"] > 0 and e["peak_gb"] > 0 and e["oom_risk"] in ("low", "medium", "high")
    lo, hi = e["seconds_range"]
    assert 0 < lo <= hi and e["seconds_per_epoch"] > 0
    bad = c.post("/api/workspaces/w/training-jobs/estimate", json={"dataset_id": ds["id"], "target": "churn", "spec": {"architecture": "nope"}}).json()
    assert bad["ok"] is False and bad["error"]


def test_costs_attribute_spend_and_find_waste(hub):
    c, _ = hub
    cl = c.post("/api/workspaces/w/compute/clusters", json={"name": "idle-pool", "kind": "training", "backend": "kubernetes", "nodes": 4,
                                                            "vcpus": 32, "gpus": 0, "memory_gb": 128, "hourly_cost": 2.0}).json()
    now = dt.datetime.now(dt.UTC)
    pts = [{"name": "cpu_pct", "value": 3.0 + (i % 3), "ts": (now - dt.timedelta(hours=i)).isoformat()} for i in range(1, 7 * 24, 2)]
    assert c.post(f"/api/compute/clusters/{cl['id']}/metrics", json={"points": pts}).json()["accepted"] == len(pts)
    v = c.get("/api/workspaces/w/console/costs", params={"days": 30}).json()
    idle = [i for i in v["idle"] if i["cluster"] == "idle-pool"]
    assert idle and idle[0]["waste_per_day_usd"] == 48.0
    over = [o for o in v["oversized"] if o["cluster"] == "idle-pool"]
    assert over and over[0]["suggested_nodes"] < 4 and over[0]["saving_per_day_usd"] > 0
    assert set(v["groups"]) == {"project", "user", "experiment", "cluster", "kind"}
    kinds = {g["key"] for g in v["groups"]["kind"]}
    assert "plan" in kinds or v["jobs"] >= 1
    assert v["projected_month_usd"] == pytest.approx(v["per_day_usd"] * 30, abs=0.05)


def test_business_value_and_retrain_advice(hub):
    from mlpilot.hub.console_api.intelligence import cm_from_rates, value_per_prediction
    c, _ = hub
    model = "churn-goal"
    assert c.get(f"/api/workspaces/w/models/{model}/value").json()["configured"] is False
    case = {"value_true_positive": 100, "cost_false_positive": 10, "cost_false_negative": 100, "predictions_per_day": 1000, "horizon_days": 30}
    assert c.put(f"/api/workspaces/w/models/{model}/business", json=case).status_code == 200
    v = c.get(f"/api/workspaces/w/models/{model}/value").json()
    assert "confusion matrix" in v["message"]
    ver = c.get(f"/api/workspaces/w/models/{model}/versions").json()[-1]["version"]
    cm = [[700, 50], [40, 210]]
    assert c.put(f"/api/workspaces/w/models/{model}/versions/{ver}/details", json={"details": {"confusion_matrix": cm}}).status_code == 200
    v = c.get(f"/api/workspaces/w/models/{model}/value").json()
    per = (210 * 100 - 50 * 10 - 40 * 100) / 1000
    assert v["baseline"]["value"] == pytest.approx(per) and v["value_per_day"] == pytest.approx(per * 1000)
    assert v["action"] == "monitor" and v["loss_per_day"] == 0
    # live recall drops: the value falls, the loss is priced, and retraining is weighed against it
    now = dt.datetime.now(dt.UTC)
    c.post("/api/workspaces/w/lake/metrics", json={"points": [
        {"entity": f"model:{model}", "name": "precision", "value": 0.8, "ts": now.isoformat()},
        {"entity": f"model:{model}", "name": "recall", "value": 0.5, "ts": now.isoformat()}]})
    v = c.get(f"/api/workspaces/w/models/{model}/value").json()
    live = value_per_prediction(cm_from_rates(0.8, 0.5, 0.25), case)["value"]
    assert v["series"][-1]["value_per_prediction"] == pytest.approx(live, abs=1e-3)
    assert v["loss_per_day"] == pytest.approx((per - live) * 1000, rel=1e-3)
    assert v["action"] == "retrain" and ("pays back" in v["advice"] or "no past training cost" in v["advice"])


def test_value_helpers():
    from mlpilot.hub.console_api.intelligence import cm_from_rates, value_per_prediction
    (tn, fp), (fn, tp) = cm_from_rates(precision=0.84, recall=0.84, positive_rate=0.25)
    assert tp + fn == pytest.approx(0.25) and tp / (tp + fp) == pytest.approx(0.84) and tn + fp + fn + tp == pytest.approx(1)
    assert value_per_prediction([[0, 0], [0, 10]], {"value_true_positive": 5})["value"] == 5


def test_experiment_insights_find_repeats_and_what_matters(hub):
    c, _ = hub
    rng = np.random.default_rng(1)
    ids = []
    for i in range(12):
        lr, depth, opt = [0.001, 0.01, 0.1][i % 3], [3, 6][i % 2], ["adam", "sgd"][(i // 2) % 2]
        auc = 0.7 + 0.2 * (lr == 0.01) + rng.normal(0, 0.005)        # only the learning rate matters
        r = c.post("/api/workspaces/w/runs", json={"experiment": "sweep", "name": f"r{i}", "params": {"lr": lr, "depth": depth, "opt": opt},
                                                   "tags": {"git_commit": "abc", "env.numpy": "2.0" if i else "1.26"}}).json()
        c.patch(f"/api/runs/{r['id']}", json={"metrics": {"auc": auc}, "status": "finished"})
        ids.append(r["id"])
    for i in range(2):                                                  # the same run twice more: nothing new to learn
        r = c.post("/api/workspaces/w/runs", json={"experiment": "sweep", "name": f"again{i}", "params": {"lr": 0.001, "depth": 3, "opt": "adam"},
                                                   "tags": {"git_commit": "abc"}}).json()
        c.patch(f"/api/runs/{r['id']}", json={"metrics": {"auc": 0.7}, "status": "finished"})
    v = c.get("/api/workspaces/w/console/experiments", params={"experiment": "sweep"}).json()
    ins = v["insights"]
    assert ins["duplicate_runs"] == 2 and ins["duplicates"][0]["first"]["name"] == "r0"
    pi = ins["parameter_importance"]
    assert pi["metric"] == "auc" and pi["items"][0]["param"] == "lr" and pi["items"][0]["importance"] > 0.6
    cmp_ = c.get("/api/workspaces/w/console/experiments/compare", params={"ids": f"{ids[0]},{ids[1]}"}).json()
    env = {e["key"]: e for e in cmp_["environment"]}
    assert env["env.numpy"]["differs"] is True and env["git_commit"]["differs"] is False
    man = c.get(f"/api/runs/{ids[1]}/manifest").json()
    assert man["environment"]["numpy"] == "2.0"


def test_model_retrain_endpoint(hub):
    c, _ = hub
    assert c.post("/api/workspaces/w/models/unknown-model/retrain").status_code in (404, 409)
