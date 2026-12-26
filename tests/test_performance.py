"""Performance and reliability: the Performance Doctor, benchmarks, fast scoring, SLOs and error budgets,
capacity and cost, GPUs and quotas, the private LLM, and AutoPilot runs that resume after a crash."""

from __future__ import annotations

import datetime as dt
import functools
import io
import json
import os
import socket

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402

FAST = {"time_budget": 8, "include": ["logistic_regression"], "robustness": False, "explain": False}


def _churn(n, seed):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    z = -0.5 - 0.08 * tenure + rng.normal(0, 0.4, n)
    return pl.DataFrame({"tenure": tenure, "amount": rng.lognormal(8, 0.5, n), "plan": rng.choice(["self-employed", "salaried"], n),
                         "churn": (1 / (1 + np.exp(-z)) > rng.random(n)).astype(int)})


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    from mlpilot.automl import AutoML
    m = AutoML("churn", time_budget=3, include=["random_forest"], cv=3, ensemble=False, verbose=False)
    m.fit(_churn(600, 1))
    m.save(tmp_path_factory.mktemp("m") / "model")
    return m


# ── the Doctor, as a library ────────────────────────────────────────────────
def test_doctor_finds_where_a_prediction_spends_its_time(model):
    from mlpilot.mci.doctor import diagnose_model, explain
    d = diagnose_model(model, _churn(50, 2).drop("churn"), batches=(1, 10, 100), repeats=3)
    assert [b["batch"] for b in d["batches"]] == [1, 10, 100]
    assert all(b["total_ms"] > 0 and b["estimator_ms"] >= 0 for b in d["batches"])
    assert d["max_rows_per_s"] >= d["batches"][0]["rows_per_s"]
    assert d["bottleneck"] in ("per-request overhead", "preprocessing", "estimator", "JSON to table conversion")
    assert set(d["shares_large_batch"]) == {"parse", "preprocess", "estimator"}
    ids = [r["id"] for r in d["recommendations"]]
    assert "batch_requests" in ids                          # one record per request wastes the fixed cost
    for r in d["recommendations"]:
        assert r["title"] and r["why"] and r["expected_gain"] and r["severity"] in ("high", "medium", "low")
    e = explain(d, subject="churn")
    assert e["source"] == "rules" and "records a second" in e["summary"]


def test_doctor_finds_wasted_memory_and_useless_columns():
    from mlpilot.mci.doctor import anomalies, diagnose_dataset
    n = 5000
    df = pl.DataFrame({"qty": np.arange(n) % 50, "city": np.random.default_rng(1).choice(["Pune", "Delhi", "Agra"], n),
                       "price": np.round(np.random.default_rng(2).uniform(10, 99, n), 2), "flag": [1] * n,
                       "empty": pl.Series([None] * n, dtype=pl.Float64)})
    d = diagnose_dataset(df)
    ids = {r["id"] for r in d["recommendations"]}
    assert {"optimize_dtypes", "useless_columns"} <= ids
    assert d["memory_after_bytes"] < d["memory_bytes"] and "qty" in d["dtype_plan"]
    assert set(d["constant_columns"]) >= {"flag"} and d["empty_columns"] == ["empty"]
    series = [100, 102, 98, 101, 99, 103, 97, 100, 450, 101]
    assert anomalies(series) == [8]
    assert anomalies([1, 2, 3]) == []                       # too few points to judge


def test_benchmarks_flag_real_slowdowns_not_noise(tmp_path):
    from mlpilot.deploy.cli import main
    from mlpilot.mci import bench
    r = bench.run_benchmark("sum", lambda: sum(range(1000)), repeats=5)
    assert r["runs"] == 5 and r["p50_ms"] > 0 and r["env"]["cpus"]
    base = [{"name": "score-1", "p50_ms": 10.0, "stdev_ms": 0.2}, {"name": "score-1000", "p50_ms": 40.0, "stdev_ms": 1},
            {"name": "tiny", "p50_ms": 0.05, "stdev_ms": 0.01}, {"name": "gone", "p50_ms": 1.0}]
    cur = [{"name": "score-1", "p50_ms": 13.0, "stdev_ms": 0.2}, {"name": "score-1000", "p50_ms": 30.0, "stdev_ms": 1},
           {"name": "tiny", "p50_ms": 0.09, "stdev_ms": 0.01}, {"name": "new", "p50_ms": 2.0}]
    rep = bench.compare(base, cur, tolerance=0.1)
    assert [x["name"] for x in rep["regressions"]] == ["score-1"]
    assert [x["name"] for x in rep["improvements"]] == ["score-1000"]
    assert "tiny" in [x["name"] for x in rep["unchanged"]]          # +80% of 0.05 ms is timer noise
    assert rep["new"] == ["new"] and rep["missing"] == ["gone"] and not rep["ok"]
    bench.save(base, tmp_path / "base.json")
    bench.save(cur, tmp_path / "cur.json")
    assert main(["bench", "compare", str(tmp_path / "base.json"), str(tmp_path / "cur.json")]) == 1
    assert main(["bench", "compare", str(tmp_path / "base.json"), str(tmp_path / "base.json")]) == 0


def test_fast_scoring_only_switches_when_the_answers_match(model):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("skl2onnx")
    from mlpilot.deploy.fastscore import accelerate, onnx_scorer
    from mlpilot.deploy.server import _scorer
    sample = _churn(300, 3).drop("churn")
    rep, onnx = accelerate(model, sample, repeats=3, min_speedup=0.0)      # accept any speed, so it converts
    assert rep["agreement"] >= 0.999 and rep["max_proba_diff"] <= 2e-3, rep
    assert rep["chosen"] == "onnx" and onnx and set(rep["speedup"]) == {"1", "100", "1000"}
    records = sample.head(20).to_dicts()
    fast, slow = onnx_scorer(model, onnx)(records), _scorer(model)(records)
    assert fast["predictions"] == slow["predictions"]
    for a, b in zip(fast["probabilities"], slow["probabilities"]):
        assert a.keys() == b.keys() and all(abs(a[k] - b[k]) < 2e-3 for k in a)
    rep2, onnx2 = accelerate(model, sample, repeats=3, min_speedup=1000.0)  # can't be 1000x faster: stays original
    assert rep2["chosen"] == "original" and onnx2 is None and "isn't worth switching" in rep2["reason"]


# ── a Hub with a deployed model ─────────────────────────────────────────────
@pytest.fixture(scope="module")
def hub(tmp_path_factory, model):
    from mlpilot.hub.storage import tar_directory
    d = tmp_path_factory.mktemp("hub")
    url = f"sqlite:///{d}/hub.db"
    tok = bootstrap_admin(url)
    H = {"Authorization": f"Bearer {tok}"}
    c = TestClient(create_app(database_url=url, artifact_root=str(d / "art")))
    assert c.post("/api/workspaces", json={"name": "w"}, headers=H).status_code == 201
    mdir = tmp_path_factory.mktemp("m2") / "model"
    model.save(mdir)
    assert c.post("/api/workspaces/w/models/churn/versions", files={"artifact": ("m.tar.gz", tar_directory(mdir), "application/gzip")},
                  data={"metrics": "{}"}, headers=H).status_code == 201
    r = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-api",
                                                               "environment": "dev"}, headers=H)
    assert r.status_code == 201, r.text
    sa = c.post("/api/service-accounts", json={"name": "viewer-bot"}, headers=H).json()
    assert c.put("/api/workspaces/w/members", json={"user": sa["id"], "role": "viewer"}, headers=H).status_code in (200, 201)
    return {"url": url, "c": c, "H": H, "dep": r.json()["id"], "V": {"Authorization": f"Bearer {sa['token']}"}}


def test_doctor_diagnoses_a_deployment_and_applies_fast_scoring(hub, monkeypatch):
    pytest.importorskip("onnxruntime")
    c, H = hub["c"], hub["H"]
    rows = _churn(5, 9).drop("churn").to_dicts()
    before = c.post("/v1/predict/churn-api", json={"records": rows}, headers=H)
    assert before.status_code == 200, before.text
    d = c.post(f"/api/deployments/{hub['dep']}/doctor", headers=H)
    assert d.status_code == 200, d.text
    d = d.json()
    assert d["subject"]["name"] == "churn-api" and d["batches"] and d["explanation"]["summary"]
    assert any(r["id"] == "batch_requests" for r in d["recommendations"])
    assert c.post(f"/api/deployments/{hub['dep']}/doctor", headers=hub["V"]).status_code == 403     # viewers can't
    assert c.post("/api/doctor/apply", json={"target": "deployment", "id": hub["dep"], "action": "fast_scoring"},
                  headers=hub["V"]).status_code == 403
    from mlpilot.deploy import fastscore
    monkeypatch.setattr(fastscore, "accelerate", functools.partial(fastscore.accelerate, min_speedup=0.0, repeats=3))
    a = c.post("/api/doctor/apply", json={"target": "deployment", "id": hub["dep"], "action": "fast_scoring"}, headers=H)
    assert a.status_code == 200, a.text
    a = a.json()
    assert a["applied"] and a["before"]["latency_ms"] and a["after"]["latency_ms"] and a["report"]["agreement"] >= 0.999
    after = c.post("/v1/predict/churn-api", json={"records": rows}, headers=H).json()
    assert after["predictions"] == before.json()["predictions"]           # same answers from ONNX Runtime
    again = c.post(f"/api/deployments/{hub['dep']}/doctor", headers=H).json()
    assert again["fast_scoring"]["enabled"] and not any(r["id"] == "fast_scoring" for r in again["recommendations"])
    assert c.delete(f"/api/deployments/{hub['dep']}/fast-scoring", headers=H).json() == {"enabled": False}
    assert c.post("/v1/predict/churn-api", json={"records": rows}, headers=H).status_code == 200
    log = c.get("/api/audit?limit=50", headers=H)
    if log.status_code == 200:
        actions = {e["action"] for e in (log.json() if isinstance(log.json(), list) else log.json().get("entries", []))}
        assert {"doctor.diagnosed", "doctor.applied"} <= actions


def test_doctor_shrinks_a_dataset_into_a_new_version(hub):
    c, H = hub["c"], hub["H"]
    n = 4000
    df = pl.DataFrame({"qty": np.arange(n) % 40, "city": ["Pune", "Delhi"] * (n // 2), "constant": [7] * n})
    buf = io.BytesIO()
    df.write_csv(buf)
    ds = c.post("/api/workspaces/w/datasets", files={"file": ("orders.csv", buf.getvalue(), "text/csv")},
                data={"name": "orders"}, headers=H)
    assert ds.status_code == 201, ds.text
    ds = ds.json()
    d = c.post(f"/api/datasets/{ds['id']}/doctor", headers=H).json()
    assert any(r["id"] == "optimize_dtypes" for r in d["recommendations"]), d
    a = c.post("/api/doctor/apply", json={"target": "dataset", "id": ds["id"], "action": "optimize_dtypes"}, headers=H).json()
    assert a["applied"] and a["dataset"]["version"] == 2 and a["after"]["memory_bytes"] < a["before"]["memory_bytes"]
    assert "qty" in a["columns"]
    assert c.post("/api/doctor/apply", json={"target": "dataset", "id": ds["id"], "action": "fast_scoring"},
                  headers=H).status_code == 422


# ── reliability ─────────────────────────────────────────────────────────────
def _requests(url, dep_id, *, n, errors, slow, minutes_ago=0, latency=20.0):
    from mlpilot.hub.db import RequestLog, make_engine
    from sqlalchemy.orm import sessionmaker
    eng = make_engine(url)
    with sessionmaker(eng)() as s:
        now = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=minutes_ago)
        for i in range(n):
            status = 500 if i < errors else 200
            ms = 900.0 if errors <= i < errors + slow else latency
            s.add(RequestLog(deployment_id=dep_id, ts=now - dt.timedelta(seconds=i % 120), status=status, latency_ms=ms))
        s.commit()


def test_slo_error_budget_burn_alerts_capacity_and_cost(hub, monkeypatch):
    c, H = hub["c"], hub["H"]
    r = c.put(f"/api/deployments/{hub['dep']}/slo", json={"latency_ms": 300, "latency_target": 0.99,
                                                           "availability_target": 0.995, "window_days": 30}, headers=H)
    assert r.status_code == 200, r.text
    assert c.put(f"/api/deployments/{hub['dep']}/slo", json={"latency_ms": 300, "latency_target": 2, "availability_target": 0.9},
                 headers=H).status_code == 422
    _requests(hub["url"], hub["dep"], n=1000, errors=100, slow=30)              # 10% errors in the last 2 minutes
    rel = c.get(f"/api/deployments/{hub['dep']}/reliability", headers=H).json()
    assert rel["window_requests"] >= 1000 and rel["sli"]["availability"] < 0.95
    assert rel["budget"]["availability"]["remaining_pct"] < 0 and rel["status"] == "breached"
    assert rel["burn"]["5m"]["availability"] > 14.4 and rel["burning"]["availability"] == "fast"
    assert rel["latency_ms"]["p99"] >= 300
    cap = rel["capacity"]
    assert cap["peak_requests_per_minute"] > 0 and cap["servers_needed"] >= 1 and cap["message"]
    assert rel["cost"]["configured"] is False
    monkeypatch.setenv("AC_HUB_SERVER_COST_PER_HOUR", "50")
    cost = c.get(f"/api/deployments/{hub['dep']}/reliability", headers=H).json()["cost"]
    assert cost["configured"] and cost["cost_per_1000"] > 0 and cost["currency"] == "INR"
    overview = c.get("/api/workspaces/w/reliability", headers=hub["V"]).json()       # viewers can see it
    assert overview["summary"]["breached"] >= 1
    # the scheduler raises one alert per kind, not one per tick
    from mlpilot.hub import slo
    from mlpilot.hub.db import Alert, make_engine
    from sqlalchemy import select
    from sqlalchemy.orm import sessionmaker
    S = sessionmaker(make_engine(hub["url"]))
    first = slo.check_alerts(S)
    assert first >= 1 and slo.check_alerts(S) == 0
    with S() as s:
        titles = [a.title for a in s.scalars(select(Alert).where(Alert.entity == f"deployment:{hub['dep']}"))]
    assert any("burning fast" in t for t in titles) and any("used up" in t for t in titles)


# ── GPUs ────────────────────────────────────────────────────────────────────
def test_gpu_detection_findings_and_quota(hub, monkeypatch):
    from mlpilot.hub import gpus as G
    monkeypatch.setattr(G.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)

    def fake_smi(args):
        if args[0].startswith("--query-gpu"):
            return [["0", "NVIDIA L4", "GPU-aaa", "23034", "20000", "97", "71", "68.5"],
                    ["1", "NVIDIA L4", "GPU-bbb", "23034", "300", "0", "35", "16.0"]]
        return [["GPU-aaa", "4242", "/usr/bin/python3", "19800"]]
    monkeypatch.setattr(G, "_smi", fake_smi)
    found = G.detect()
    assert [g["name"] for g in found] == ["NVIDIA L4"] * 2 and found[0]["processes"][0]["name"] == "python3"
    assert found[0]["memory_pct"] == pytest.approx(86.8, abs=0.1)
    s = G.summary(found)
    assert s["count"] == 2 and s["idle"] == 1 and s["busy"] == 1
    f = G.idle_findings({"GPU 0": [97, 95, 99, 98, 96, 97], "GPU 1": [0, 1, 0, 2, 0, 0], "GPU 2": [3, 50]}, hourly_cost=60)
    assert {x["gpu"]: x["kind"] for x in f} == {"GPU 0": "saturated", "GPU 1": "idle"}
    c, H = hub["c"], hub["H"]
    r = c.get("/api/workspaces/w/gpus", headers=H).json()
    assert r["summary"]["count"] == 2 and r["hub"][0]["utilization_pct"] == 97 and r["quota"]["gpus"] is None
    assert c.put("/api/workspaces/w/gpu-quota", json={"gpus": 1}, headers=hub["V"]).status_code == 403
    assert c.put("/api/workspaces/w/gpu-quota", json={"gpus": 1}, headers=H).json()["gpus"] == 1
    # a running job on a GPU cluster holds the quota
    from mlpilot.hub.db import ComputeCluster, ComputeJob, User, Workspace, make_engine
    from mlpilot.hub.security import AuthError
    from sqlalchemy import select
    from sqlalchemy.orm import sessionmaker
    with sessionmaker(make_engine(hub["url"]))() as s:
        ws = s.scalar(select(Workspace).where(Workspace.name == "w"))
        uid = s.scalar(select(User.id).limit(1))
        cl = ComputeCluster(workspace_id=ws.id, name="gpu-box", kind="training", gpus=2, vcpus=16, memory_gb=64, created_by=uid)
        s.add(cl)
        s.flush()
        s.add(ComputeJob(workspace_id=ws.id, cluster_id=cl.id, name="t", kind="training", status="running", user_id=uid,
                         config={"spec": {"resources": {"device": "cuda", "gpus": 1, "nodes": 1}}}))
        s.flush()
        assert G.workspace_gpu_use(s, ws.id) == 1
        with pytest.raises(AuthError) as e:
            G.check_gpu_quota(s, ws, 1)
        assert e.value.status == 429 and "quota of 1" in str(e.value)
        G.check_gpu_quota(s, ws, 0)                                   # CPU jobs are never limited
        s.rollback()


# ── the private LLM ─────────────────────────────────────────────────────────
class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _fake_llm(calls):
    def opener(req, timeout):
        calls.append(req.full_url)
        if req.full_url.endswith("/models"):
            return _Resp(json.dumps({"data": [{"id": "mlpilot-llm"}]}).encode())
        body = json.loads(req.data)
        if body.get("stream"):
            chunks = "".join(f'data: {json.dumps({"choices": [{"delta": {"content": w}}]})}\n\n' for w in ["Sales ", "rose ", "12%."])
            chunks += 'data: {"choices": [], "usage": {"completion_tokens": 3, "prompt_tokens": 40}}\n\ndata: [DONE]\n\n'
            return _Resp(chunks.encode())
        if body.get("response_format"):
            content = json.dumps({"answer": "ok", "n": 3})
        else:
            content = "Pune sold the most."
        return _Resp(json.dumps({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}).encode())
    return opener


def test_private_llm_chat_cache_json_benchmark_and_privacy(monkeypatch):
    from mlpilot import llm
    calls: list = []
    monkeypatch.setattr(llm, "_open", _fake_llm(calls))
    monkeypatch.setenv("AC_LLM_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("AC_LLM_MODEL", raising=False)
    llm.clear_cache()
    llm._default_model = None
    assert llm.configured() and llm.models() == ["mlpilot-llm"]
    msgs = [{"role": "user", "content": "Which city sold the most?"}]
    assert llm.chat(msgs) == "Pune sold the most."
    n = len(calls)
    assert llm.chat(msgs) == "Pune sold the most." and len(calls) == n        # served from the cache
    assert llm.status()["cache"]["hits"] == 1
    assert llm.complete_json("sys", "q", {"type": "object"}) == {"answer": "ok", "n": 3}
    s = llm.chat(msgs, stream=True)
    assert s["text"] == "Sales rose 12%." and s["ttft_ms"] is not None and s["completion_tokens"] == 3
    b = llm.benchmark(requests=4, concurrency=2, max_tokens=8)
    assert b["requests"] == 4 and b["ttft_ms"]["p50"] is not None and "prefix_cache" in b and isinstance(b["findings"], list)
    st = llm.status()
    assert st["reachable"] and st["private"] is True and st["model"] == "mlpilot-llm"
    assert llm.is_private("http://10.1.2.3:8000/v1") and not llm.is_private("http://8.8.8.8/v1")
    monkeypatch.setenv("AC_LLM_URL", "http://8.8.8.8/v1")
    monkeypatch.setenv("AC_LLM_REQUIRE_PRIVATE", "1")
    with pytest.raises(llm.LLMError, match="private network"):
        llm.chat(msgs, cache=False)
    from mlpilot.autobi.nl import llm_enabled
    monkeypatch.setenv("AC_OFFLINE", "1")
    monkeypatch.delenv("AC_AUTOBI_LLM", raising=False)
    assert llm_enabled()                     # a private LLM works without internet


def test_llm_routes_are_admin_only(hub, monkeypatch):
    from mlpilot import llm
    monkeypatch.setattr(llm, "_open", _fake_llm([]))
    monkeypatch.setenv("AC_LLM_URL", "http://127.0.0.1:8000/v1")
    llm._default_model = None
    c, H = hub["c"], hub["H"]
    st = c.get("/api/llm/status", headers=H).json()
    assert st["reachable"] and st["url"] == "http://127.0.0.1:8000/v1"
    assert set(c.get("/api/llm/status", headers=hub["V"]).json()) == {"configured", "reachable", "model", "private"}
    assert c.post("/api/llm/benchmark", json={"requests": 2}, headers=hub["V"]).status_code == 403
    b = c.post("/api/llm/benchmark", json={"requests": 2, "concurrency": 1}, headers=H)
    assert b.status_code == 200 and b.json()["requests"] == 2
    t = c.post("/api/llm/test", json={"prompt": "hello"}, headers=H).json()
    assert t["text"] == "Sales rose 12%."


# ── AutoPilot runs resume after the Hub dies ────────────────────────────────
def test_an_interrupted_autopilot_run_resumes_from_its_last_step(tmp_path, monkeypatch):
    monkeypatch.setenv("AC_HUB_AUTOPILOT_SYNC", "1")
    url = f"sqlite:///{tmp_path / 'hub.db'}"
    art = str(tmp_path / "art")
    tok = bootstrap_admin(url)
    H = {"Authorization": f"Bearer {tok}"}
    c = TestClient(create_app(database_url=url, artifact_root=art))
    assert c.post("/api/workspaces", json={"name": "w"}, headers=H).status_code == 201
    buf = io.BytesIO()
    _churn(400, 4).write_csv(buf)
    ds = c.post("/api/workspaces/w/datasets", files={"file": ("churn.csv", buf.getvalue(), "text/csv")},
                data={"name": "churn"}, headers=H).json()
    goal = {"name": "churn", "target": "churn", "task": "binary", **FAST}
    run = c.post("/api/workspaces/w/autopilot/runs", json={"goal": goal, "dataset_id": ds["id"]}, headers=H).json()
    assert run["status"] == "succeeded", run
    # simulate a crash in the middle: the run is "running" and its owner process is gone
    from mlpilot.hub.db import AutopilotRun, make_engine
    from sqlalchemy.orm import sessionmaker
    S = sessionmaker(make_engine(url))
    with S() as s:
        r = s.get(AutopilotRun, run["id"])
        r.status, run_dir = "running", r.run_dir
        s.commit()
    owner = os.path.join(run_dir, "owner.json")
    with open(owner, "w") as f:
        json.dump({"pid": 2 ** 22 + 12345, "host": socket.gethostname(), "heartbeat": 0}, f)
    c2 = TestClient(create_app(database_url=url, artifact_root=art))         # the Hub starts again
    done = c2.get(f"/api/autopilot/runs/{run['id']}", headers=H).json()
    assert done["status"] == "succeeded", done.get("error")
    state = json.load(open(os.path.join(run_dir, "state.json")))
    assert any(v.get("reused") for v in state["steps"].values())             # finished steps weren't redone
    assert len(json.load(open(os.path.join(run_dir, "resumes.json")))) == 1
    # a run on another server is left alone while its heartbeat is fresh, and recovered when it goes stale
    from mlpilot.hub.platform import _owner_alive
    with open(owner, "w") as f:
        json.dump({"pid": 1, "host": "another-server", "heartbeat": __import__("time").time()}, f)
    assert _owner_alive(run_dir)
    with open(owner, "w") as f:
        json.dump({"pid": 1, "host": "another-server", "heartbeat": 0}, f)
    assert not _owner_alive(run_dir)
    # with resuming off, an interrupted run fails with the reason
    monkeypatch.setenv("AC_HUB_AUTOPILOT_RESUME", "0")
    with S() as s:
        s.get(AutopilotRun, run["id"]).status = "running"
        s.commit()
    TestClient(create_app(database_url=url, artifact_root=art))
    failed = c2.get(f"/api/autopilot/runs/{run['id']}", headers=H).json()
    assert failed["status"] == "failed" and "Interrupted" in failed["error"]
