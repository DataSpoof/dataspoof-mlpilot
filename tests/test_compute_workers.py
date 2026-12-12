"""Compute orchestration against a live Hub: deep-learning training jobs (in the Hub and on a worker),
the worker protocol (claim, progress, cancel, finish, heartbeat), batch scoring and commands on a
worker, schedules that dispatch commands, and the Kubernetes backend."""

import io
import json
import socket
import sys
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
    from mlpilot.hub.client import HubClient
    d = tmp_path_factory.mktemp("workers")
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
    c = httpx.Client(base_url=base, headers={"Authorization": f"Bearer {tok}"}, timeout=120)
    assert c.post("/api/workspaces", json={"name": "w"}).status_code == 201
    rng = np.random.default_rng(0)
    n = 600
    df = pl.DataFrame({"age": rng.integers(18, 80, n), "amount": rng.lognormal(3, 1, n), "plan": rng.choice(["a", "b", "c"], n)})
    df = df.with_columns(churn=pl.Series((((df["age"] < 35) & (df["plan"] != "c")).to_numpy() ^ (rng.random(n) < 0.05)).astype(int)))
    buf = io.BytesIO()
    df.write_parquet(buf)
    ds = c.post("/api/workspaces/w/datasets", files={"file": ("churn.parquet", buf.getvalue(), "application/octet-stream")},
                data={"name": "churn"}).json()
    remote = c.post("/api/workspaces/w/compute/clusters", json={"name": "gpu-pool", "kind": "training", "backend": "kubernetes",
                                                                "nodes": 2, "vcpus": 16, "gpus": 2, "memory_gb": 64, "hourly_cost": 8.0}).json()
    yield c, HubClient(base, tok), ds, remote
    server.should_exit = True


def _wait(c, job_id, done=("completed", "failed", "cancelled"), timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/compute/jobs/{job_id}").json()
        if j["status"] in done:
            return j
        time.sleep(0.3)
    raise AssertionError(f"job still {j['status']}")


SPEC = {"architecture": "mlp", "config": {"epochs": 5, "batch_size": 64, "lr": 0.003, "patience": 0}, "resources": {"device": "cpu"}}


def test_training_job_runs_in_the_hub(hub):
    c, _, ds, _ = hub
    assert c.post("/api/workspaces/w/training-jobs", json={"name": "x", "dataset_id": ds["id"], "target": "nope"}).status_code == 422
    assert c.post("/api/workspaces/w/training-jobs", json={"name": "x", "dataset_id": ds["id"], "target": "churn",
                                                           "spec": {"bogus": 1}}).status_code == 422
    r = c.post("/api/workspaces/w/training-jobs", json={"name": "churn-mlp", "dataset_id": ds["id"], "target": "churn", "spec": SPEC,
                                                        "experiment": "dl", "register_as": "churn-dl"}).json()
    assert r["runs_in"] == "hub"
    j = _wait(c, r["id"])
    assert j["status"] == "completed", j.get("error")
    assert j["output"] == "model:churn-dl:v1" and j["progress"] == 1.0
    hist = c.get(f"/api/runs/{r['run_id']}/metrics").json()
    assert [p["step"] for p in hist["val_loss"]] == [0, 1, 2, 3, 4] and "val_auc" in hist
    run = c.get(f"/api/runs/{r['run_id']}").json()
    assert run["status"] == "finished" and run["metrics"]["auc"] > 0.7 and run["tags"]["job_id"] == r["id"] and run["tags"]["device"] == "cpu"
    names = {a["name"] for a in c.get(f"/api/runs/{r['run_id']}/artifacts").json()}
    assert {"checkpoints/best.pt", "train_manifest.json", "history.json"} <= names
    v = c.get("/api/workspaces/w/models/churn-dl/versions").json()[0]
    assert v["run_id"] == r["run_id"]
    # the registered model scores in a batch job like any other
    b = c.post("/api/workspaces/w/batch-jobs", json={"name": "score-dl", "model_name": "churn-dl", "version": 1, "dataset_id": ds["id"]}).json()
    assert _wait(c, b["id"])["status"] == "completed"
    logs = c.get(f"/api/compute/jobs/{r['id']}/logs").json()["lines"]
    assert any("epoch 5/5" in line for line in logs) and any("registered churn-dl v1" in line for line in logs)
    man = c.get(f"/api/runs/{r['run_id']}/manifest").json()
    assert man["compute"]["job_id"] == r["id"] and any("retrain" in step for step in man["reproduce"])
    again = c.post(f"/api/compute/jobs/{r['id']}/retrain").json()
    assert again["rerun_of"] == r["id"] and again["run_id"] != r["run_id"]
    assert _wait(c, again["id"])["output"] == "model:churn-dl:v2"


def test_worker_claims_runs_and_costs(hub):
    from mlpilot.hub.worker import Worker
    c, client, ds, remote = hub
    spec = {**SPEC, "resources": {"device": "cpu", "gpus": 1}}
    r = c.post("/api/workspaces/w/training-jobs", json={"name": "remote-train", "dataset_id": ds["id"], "target": "churn", "spec": spec,
                                                        "cluster_id": remote["id"], "experiment": "dl"}).json()
    assert r["runs_in"] == "gpu-pool" and c.get(f"/api/compute/jobs/{r['id']}").json()["status"] == "queued"
    w = Worker(client, "w", "gpu-pool", name="test-worker")
    w.beat()
    view = c.get("/api/workspaces/w/console/clusters", params={"selected": remote["id"]}).json()
    assert "test-worker" in view["selected"]["workers"]
    assert w.once() == "completed"
    j = c.get(f"/api/compute/jobs/{r['id']}").json()
    assert j["status"] == "completed" and j["cost_usd"] > 0 and j["gpu_hours"] > 0        # half of a 2-GPU, $8/h cluster
    assert w.once() is None                                                               # nothing left
    # two workers racing for one job: exactly one gets it
    r2 = c.post("/api/workspaces/w/training-jobs", json={"name": "race", "dataset_id": ds["id"], "target": "churn", "spec": SPEC,
                                                         "cluster_id": remote["id"]}).json()
    got = [client.claim(remote["id"], "a"), client.claim(remote["id"], "b")]
    assert sum(1 for g in got if g) == 1
    claimed = next(g for g in got if g)
    assert claimed["id"] == r2["id"] and claimed["config"]["spec"]["architecture"] == "mlp"
    client.job_finish(r2["id"], "failed", error="test")


def test_cancel_stops_a_running_training_job(hub):
    from mlpilot.hub.worker import Worker
    c, client, ds, remote = hub
    spec = {**SPEC, "config": {**SPEC["config"], "epochs": 200}}
    r = c.post("/api/workspaces/w/training-jobs", json={"name": "long", "dataset_id": ds["id"], "target": "churn", "spec": spec,
                                                        "cluster_id": remote["id"]}).json()
    w = Worker(client, "w", "gpu-pool", name="cancel-worker")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("status", w.once()))
    t.start()
    for _ in range(200):
        if c.get(f"/api/compute/jobs/{r['id']}/logs").json()["lines"][-1:] and "epoch" in c.get(f"/api/compute/jobs/{r['id']}/logs").json()["lines"][-1]:
            break
        time.sleep(0.1)
    assert c.post(f"/api/compute/jobs/{r['id']}/action", json={"action": "cancel"}).json()["status"] == "cancelled"
    t.join(60)
    assert out["status"] == "cancelled" and c.get(f"/api/compute/jobs/{r['id']}").json()["status"] == "cancelled"
    assert c.get(f"/api/compute/jobs/{r['id']}").json()["progress"] < 0.5


def test_worker_batch_and_commands(hub):
    from mlpilot.hub.worker import Worker
    c, client, ds, remote = hub
    b = c.post("/api/workspaces/w/batch-jobs", json={"name": "remote-score", "model_name": "churn-dl", "version": 1, "dataset_id": ds["id"],
                                                     "cluster_id": remote["id"], "run_now": False, "batch_size": 200}).json()
    w = Worker(client, "w", "gpu-pool", name="batch-worker")
    assert w.once() == "completed"
    j = c.get(f"/api/compute/jobs/{b['id']}").json()
    assert j["output"].startswith("dataset:remote-score-predictions:v1") and j["records_done"] == 600
    # a schedule's command runs only on workers that allow commands
    sc = c.post("/api/workspaces/w/schedules", json={"name": "etl-step", "kind": "etl", "cron": "@daily", "target": "etl",
                                                     "cluster_id": remote["id"], "command": [sys.executable, "-c", "print('etl ok')"]}).json()
    run = c.post(f"/api/schedules/{sc['id']}/action", json={"action": "run_now"}).json()
    assert w.once() == "failed"
    assert "--allow-commands" in c.get(f"/api/compute/jobs/{run['job_id']}").json()["error"]
    run2 = c.post(f"/api/schedules/{sc['id']}/action", json={"action": "run_now"}).json()
    w2 = Worker(client, "w", "gpu-pool", name="etl-worker", allow_commands=True)
    assert w2.once() == "completed"
    assert any("etl ok" in line for line in c.get(f"/api/compute/jobs/{run2['job_id']}/logs").json()["lines"])
    sched = c.get("/api/workspaces/w/console/scheduling", params={"selected": sc["id"]}).json()
    assert sched["selected"]["runs"][0]["status"] == "completed"


def test_kubernetes_backend(hub, tmp_path):
    from mlpilot.hub.worker import Worker, k8s_manifest
    c, client, ds, remote = hub
    spec = {**SPEC, "resources": {"device": "auto", "gpus": 2}}
    r = c.post("/api/workspaces/w/training-jobs", json={"name": "k8s-train", "dataset_id": ds["id"], "target": "churn", "spec": spec,
                                                        "cluster_id": remote["id"]}).json()
    capture = tmp_path / "manifest.json"
    fake = tmp_path / "kubectl.py"
    fake.write_text(f"import sys; open(r'{capture}', 'w').write(sys.stdin.read()); print('job.batch/x created')")
    w = Worker(client, "w", "gpu-pool", backend="kubernetes", image="registry.example.com/mlpilot:2.5", namespace="ml")
    w.kubectl = sys.executable
    import mlpilot.hub.worker as wm
    orig = wm.subprocess.run
    wm.subprocess.run = lambda args, **kw: orig([sys.executable, str(fake)], **kw)
    try:
        assert w.once() == "submitted"
    finally:
        wm.subprocess.run = orig
    man = json.loads(capture.read_text())
    ctr = man["spec"]["template"]["spec"]["containers"][0]
    assert man["metadata"]["namespace"] == "ml" and ctr["args"] == ["mlpilot", "hub", "run-job", r["id"]]
    assert ctr["resources"]["limits"]["nvidia.com/gpu"] == "2" and ctr["securityContext"]["runAsNonRoot"] is True
    assert ctr["env"][1]["valueFrom"]["secretKeyRef"]["name"] == "mlpilot-worker-token"
    # the pod's side: `mlpilot hub run-job` runs the claimed job
    from mlpilot.hub.worker import run_job
    assert run_job(client, client._request("GET", f"/api/compute/jobs/{r['id']}/claimed")) == "completed"
    cpu_only = k8s_manifest({"id": "abc", "config": {"spec": {"resources": {"device": "cpu", "gpus": 1}}}}, image="i", namespace="n",
                            token_secret="s", hub_url="https://hub")
    assert "nvidia.com/gpu" not in cpu_only["spec"]["template"]["spec"]["containers"][0]["resources"]["limits"]


def test_incident_remediation_retrains_for_real(hub):
    import tempfile
    from pathlib import Path

    from mlpilot.automl import AutoML
    from mlpilot.hub.console_api import publish_details
    c, client, ds, _ = hub
    # a deep-learning model (from test_training_job_runs_in_the_hub): retrained with its training spec
    inc = c.post("/api/workspaces/w/alerts", json={"severity": "critical", "category": "model", "title": "AUC dropped", "entity": "churn-dl",
                                                   "details": {"model": "churn-dl"}}).json()
    r = c.post(f"/api/incidents/{inc['incident_id']}/remediate").json()
    assert r["job_id"] and "training spec" in r["action"]
    j = _wait(c, r["job_id"])
    assert j["status"] == "completed" and j["output"].startswith("model:churn-dl:v")
    # an AutoML model with a recorded training dataset: re-fitted with AutoML on the newest data
    df = client.dataset_by_id(ds["id"])
    m = AutoML("churn", time_budget=2, include=["logistic_regression"], cv=3, ensemble=False, verbose=False).fit(df)
    with tempfile.TemporaryDirectory() as tmp:
        m.save(Path(tmp) / "m")
        client.register("w", "churn-automl", Path(tmp) / "m", metrics={"accuracy": 0.9})
    det = {**publish_details(m, holdout=df.tail(100), train_seconds=2.0), "training_dataset": "churn"}
    c.put("/api/workspaces/w/models/churn-automl/versions/1/details", json={"details": det})
    inc2 = c.post("/api/workspaces/w/alerts", json={"severity": "critical", "category": "model", "title": "drift", "entity": "churn-automl",
                                                    "details": {"model": "churn-automl"}}).json()
    r2 = c.post(f"/api/incidents/{inc2['incident_id']}/remediate").json()
    assert "AutoML" in r2["action"]
    j2 = _wait(c, r2["job_id"])
    assert j2["status"] == "completed", j2.get("error")
    assert j2["output"] == "model:churn-automl:v2"
    v2 = c.get("/api/workspaces/w/models/churn-automl/versions").json()
    assert {v["version"] for v in v2} == {1, 2} and next(v for v in v2 if v["version"] == 2)["stage"] == "dev"
    log = c.get("/api/audit", params={"workspace_name": "w"}).json()
    rem = next(e for e in log if e["action"] == "incident.remediated" and e["target"] == f"INC-{inc2['incident_id']}")
    assert rem["details"]["job_id"] == r2["job_id"] and "Retraining churn-automl" in rem["details"]["action"]


def test_lost_worker_job_is_requeued_and_resumes(hub, monkeypatch):
    from mlpilot.hub.client import HubClient
    from mlpilot.hub.worker import Worker, run_job
    c, client, ds, remote = hub
    monkeypatch.setenv("AC_HUB_JOB_LEASE", "2")
    spec = {**SPEC, "config": {**SPEC["config"], "epochs": 6}}
    r = c.post("/api/workspaces/w/training-jobs", json={"name": "fragile", "dataset_id": ds["id"], "target": "churn", "spec": spec,
                                                        "cluster_id": remote["id"], "experiment": "dl"}).json()

    class Dies(HubClient):                       # a worker that disappears in the middle of epoch 3's report
        def job_progress(self, job_id, **f):
            if f.get("step") == 2:
                raise KeyboardInterrupt("worker killed")
            return super().job_progress(job_id, **f)
    a = Dies(client.url, client.token)
    job = a.claim(remote["id"], "worker-a")
    assert job["id"] == r["id"] and job["config"]["attempts"] == 1
    with pytest.raises(KeyboardInterrupt):
        run_job(a, job)
    assert c.get(f"/api/compute/jobs/{r['id']}").json()["status"] == "running"       # nobody knows yet
    time.sleep(2.5)                                                                   # the lease runs out
    w = Worker(client, "w", "gpu-pool", name="worker-b")
    assert w.once() == "completed"
    j = c.get(f"/api/compute/jobs/{r['id']}").json()
    logs = c.get(f"/api/compute/jobs/{r['id']}/logs").json()["lines"]
    assert j["status"] == "completed" and any("re-queued (attempt 2 of 3)" in x for x in logs) and any("resuming from the last checkpoint" in x for x in logs)
    hist = json.loads(client.download_artifact(r["run_id"], "history.json"))
    assert [h["epoch"] for h in hist] == list(range(6))                                # epochs 0-2 on A, 3-5 on B
    assert sum(1 for x in logs if x.split(" ", 1)[1].startswith("epoch 1/")) == 1    # epoch 1 wasn't trained twice
