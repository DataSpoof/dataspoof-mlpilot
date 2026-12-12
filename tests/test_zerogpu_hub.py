"""ZeroGPU in the Hub against a live server: plan a dataset under a memory budget, refuse a fit that needs an
unapproved substitution, approve one, train, and read predicted vs actual from the console view."""

import io
import socket
import threading
import time

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
import httpx  # noqa: E402

from mlpilot.zerogpu.resources import tree_rss  # noqa: E402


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
    d = tmp_path_factory.mktemp("zg")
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
    n = 30_000
    df = pl.DataFrame({"amount": rng.lognormal(3, 1, n), "hour": rng.integers(0, 24, n), "channel": rng.choice(["web", "pos", "atm"], n)})
    risk = (df["amount"].to_numpy() > 60) & (df["channel"].to_numpy() == "web")
    df = df.with_columns(fraud=pl.Series((risk ^ (rng.random(n) < 0.05)).astype(int)))
    buf = io.BytesIO()
    df.write_parquet(buf)
    ds = c.post("/api/workspaces/w/datasets", files={"file": ("tx.parquet", buf.getvalue(), "application/octet-stream")},
                data={"name": "tx"}).json()
    yield c, ds
    server.should_exit = True


def _wait(c, job_id, timeout=400):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/api/compute/jobs/{job_id}").json()
        if j["status"] in ("completed", "failed", "cancelled"):
            return j
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} still {j['status']}")


def test_zerogpu_plan_substitution_and_fit(hub):
    c, ds = hub
    budget = f"{int((tree_rss() + 1_500e6) / 1e6)}MB"
    r = c.post("/api/workspaces/w/zerogpu/plans", json={"dataset_id": ds["id"], "target": "fraud", "max_memory": budget,
                                                        "max_disk": "2GB", "workers": 2})
    assert r.status_code == 202, r.text
    pj = _wait(c, r.json()["id"])
    assert pj["status"] == "completed", c.get("/api/workspaces/w/console/zerogpu").json()["selected"].get("error")
    view = c.get("/api/workspaces/w/console/zerogpu").json()
    sel = view["selected"]
    ps = sel["planset"]
    assert len(ps["answers"]) == 8 and ps["recommended"] and ps["plans"]
    assert ps["substitution"] is None
    fit = c.post(f"/api/compute/jobs/{sel['id']}/zerogpu-fit", json={})
    assert fit.status_code == 202, fit.text
    fj = _wait(c, fit.json()["id"])
    assert fj["status"] == "completed", fj.get("error")
    sel = c.get("/api/workspaces/w/console/zerogpu", params={"selected": sel["id"]}).json()["selected"]
    res = sel["fits"][0]["result"]
    assert res["within_budget"] and res["metrics"]["auc"] > 0.7
    assert {"peak_ram", "runtime_s", "auc"} <= set(res["predicted_vs_actual"])
    assert sel["fits"][0]["model_uri"]

    # a requested algorithm that can't run as asked (a random forest can't stream; the memory-driven case is covered
    # in test_zerogpu.py, where the process size is predictable): the plan carries a proposal, an unapproved fit is refused
    r = c.post("/api/workspaces/w/zerogpu/plans", json={"dataset_id": ds["id"], "target": "fraud", "algorithm": "random_forest",
                                                        "execution": "streaming", "max_memory": budget, "workers": 1})
    assert r.status_code == 202, r.text
    pj = _wait(c, r.json()["id"])
    sel = c.get("/api/workspaces/w/console/zerogpu", params={"selected": pj["id"]}).json()["selected"]
    assert pj["status"] == "completed", sel.get("error")
    sub = sel["planset"]["substitution"]
    assert sub and sub["requested"] == "random_forest" and sub["alternatives"]
    refused = c.post(f"/api/compute/jobs/{pj['id']}/zerogpu-fit", json={})
    assert refused.status_code == 409 and "approve" in refused.text
    alt = sub["alternatives"][0]["algorithm"]
    ok = c.post(f"/api/compute/jobs/{pj['id']}/zerogpu-fit", json={"approve_substitution": alt})
    assert ok.status_code == 202
    fj = _wait(c, ok.json()["id"])
    assert fj["status"] == "completed", fj.get("error")
    sel = c.get("/api/workspaces/w/console/zerogpu", params={"selected": pj["id"]}).json()["selected"]
    assert sel["fits"][0]["result"]["substitution"]["approved_by"]
    audit = c.get("/api/audit", params={"workspace": "w"})
    if audit.status_code == 200:
        assert any(e.get("action") == "zerogpu.fit" for e in (audit.json() if isinstance(audit.json(), list) else audit.json().get("events", [])))
