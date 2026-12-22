"""Data Science Workspace (notebooks on real Jupyter kernels, SQL, EDA) and the Experiments studio,
against a live Hub: the kernel calls back to the Hub as the signed-in user."""

import io
import socket
import threading
import time

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")
pytest.importorskip("jupyter_client")
pytest.importorskip("ipykernel")
pytest.importorskip("duckdb")

import httpx  # noqa: E402


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    import os

    import uvicorn

    from mlpilot.hub.app import bootstrap_admin, create_app
    d = tmp_path_factory.mktemp("studio")
    os.environ["AC_HUB_NOTEBOOKS"] = "1"
    os.environ["AC_HUB_NOTEBOOK_DIR"] = str(d / "nb")
    url = f"sqlite:///{d}/hub.db"
    tok = bootstrap_admin(url)
    app = create_app(database_url=url, artifact_root=str(d / "art"))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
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
    df = pl.DataFrame({"id": range(500), "segment": rng.choice(["a", "b", "c"], 500), "amount": rng.lognormal(3, 1, 500),
                       "age": rng.integers(18, 80, 500)})
    buf = io.BytesIO()
    df.write_parquet(buf)
    ds = c.post("/api/workspaces/w/datasets", files={"file": ("sales.parquet", buf.getvalue(), "application/octet-stream")},
                data={"name": "sales"}).json()
    yield c, ds, app
    for k in c.get("/api/kernels").json():
        c.post(f"/api/kernels/{k['id']}/shutdown")
    server.should_exit = True
    os.environ.pop("AC_HUB_NOTEBOOKS", None)


def _run(c, sid, code, timeout=120):
    ex = c.post(f"/api/kernels/{sid}/execute", json={"code": code}).json()
    t0 = time.time()
    while ex["status"] in ("queued", "running") and time.time() - t0 < timeout:
        time.sleep(0.2)
        ex = c.get(f"/api/kernels/{sid}/executions/{ex['id']}").json()
    return ex


def test_sql_is_sandboxed_and_eda(live):
    c, ds, _ = live
    r = c.post("/api/workspaces/w/sql", json={"query": "select segment, count(*) n, round(avg(amount), 2) a from sales group by 1 order by 1"}).json()
    assert [x["name"] for x in r["columns"]] == ["segment", "n", "a"] and r["row_count"] == 3 and r["tables"] == ["sales"]
    assert c.post("/api/workspaces/w/sql", json={"query": "select * from read_csv('/etc/passwd')"}).status_code == 422
    assert c.post("/api/workspaces/w/sql", json={"query": "select * from no_such_table"}).status_code == 422
    capped = c.post("/api/workspaces/w/sql", json={"query": "select * from sales", "limit": 10}).json()
    assert capped["row_count"] == 10 and capped["truncated"] is True
    tables = c.get("/api/workspaces/w/sql/tables").json()
    assert tables[0]["name"] == "sales" and {"amount", "segment"} <= {x["name"] for x in tables[0]["columns"]}
    e = c.get(f"/api/datasets/{ds['id']}/eda").json()
    amount = next(x for x in e["columns"] if x["name"] == "amount")
    assert amount["kind"] == "numeric" and sum(b["count"] for b in amount["hist"]) == 500
    assert next(x for x in e["columns"] if x["name"] == "segment")["kind"] == "categorical" and len(e["correlation"]) == len(e["numeric"])
    sc = c.get(f"/api/datasets/{ds['id']}/eda/scatter", params={"x": "age", "y": "amount", "color": "segment", "n": 100}).json()
    assert len(sc["points"]) == 100
    # a dataset with one numeric column plots it against itself (the Explorer's default then)
    same = c.get(f"/api/datasets/{ds['id']}/eda/scatter", params={"x": "amount", "y": "amount", "n": 50})
    assert same.status_code == 200 and all(p[0] == p[1] for p in same.json()["points"])
    g = c.get(f"/api/datasets/{ds['id']}/eda/groupby", params={"by": "segment", "value": "amount", "agg": "mean"}).json()
    assert len(g["groups"]) == 3
    assert c.get(f"/api/datasets/{ds['id']}/download").content[:4] == b"PAR1"


def test_notebook_kernel_logs_to_experiments(live):
    c, ds, _ = live
    nb = c.post("/api/workspaces/w/notebooks", json={"name": "churn eda", "experiment": "nb-exp", "dataset_id": ds["id"]}).json()
    assert len(nb["content"]["cells"]) == 4 and "hub.dataset" in nb["content"]["cells"][2]["source"]
    k = c.post("/api/workspaces/w/kernels", json={"key": nb["id"]}).json()
    assert k["state"] in ("idle", "busy")
    assert c.post("/api/workspaces/w/kernels", json={"key": nb["id"]}).json()["id"] == k["id"]          # one kernel per notebook
    pre = _run(c, k["id"], "ws, type(hub).__name__")                        # ready before any cell runs
    assert pre["outputs"][0]["data"]["text/plain"] == "('w', 'HubClient')"
    setup = _run(c, k["id"], nb["content"]["cells"][1]["source"])
    assert setup["status"] == "ok", setup
    load = _run(c, k["id"], "df = hub.dataset(ws, 'sales')\nprint(df.height)\ndf.head(3)")
    assert load["status"] == "ok", load["outputs"]
    assert load["outputs"][0]["text"].strip() == "500" and "text/html" in load["outputs"][1]["data"]
    sql = _run(c, k["id"], "hub.sql(ws, 'select count(*) as n from sales')['n'][0]")
    assert sql["outputs"][0]["data"]["text/plain"] == "500"
    code = ("with hub.run(ws, name='baseline', params={'lr': 0.1}) as run:\n"
            "    for step in range(3):\n"
            "        run.log(metrics={'loss': 1.0 / (step + 1)}, step=step)\n"
            "    run.log(metrics={'auc': 0.81})\n"
            "    run.artifact('notes.txt', 'hello')\n"
            "print(run.id)")
    out = _run(c, k["id"], code)
    assert out["status"] == "ok", out
    run_id = out["outputs"][0]["text"].strip()
    err = _run(c, k["id"], "1/0")
    assert err["status"] == "error" and err["outputs"][0]["ename"] == "ZeroDivisionError"
    comp = c.post(f"/api/kernels/{k['id']}/complete", json={"code": "df.hea", "cursor": 6}).json()
    assert "head" in comp["matches"] and comp["cursor_start"] == 3 and comp["cursor_end"] == 6
    # the run landed in the notebook's experiment, with lineage, history and the artifact
    got = c.get(f"/api/notebooks/{nb['id']}").json()
    assert got["runs"][0]["id"] == run_id and got["kernel"]["id"] == k["id"]
    ev = c.get("/api/workspaces/w/console/experiments", params={"experiment": "nb-exp"}).json()
    r0 = ev["runs"][0]
    assert r0["notebook_id"] == nb["id"] and r0["metrics"]["auc"] == 0.81 and r0["status"] == "finished"
    assert ev["best"]["metric"] == "auc" and ev["summary"]["from_notebooks"] == 1
    hist = c.get(f"/api/runs/{run_id}/metrics").json()
    assert [p["step"] for p in hist["loss"]] == [0, 1, 2]
    arts = c.get(f"/api/runs/{run_id}/artifacts").json()
    assert arts[0]["name"] == "notes.txt" and c.get(f"/api/runs/{run_id}/artifacts/{arts[0]['id']}").content == b"hello"
    man = c.get(f"/api/runs/{run_id}/manifest").json()
    assert man["code"]["notebook_id"] == nb["id"] and man["artifacts"][0]["sha256"] and man["reproduce"]
    # a second run, then compare
    _run(c, k["id"], "with hub.run(ws, name='tuned', params={'lr': 0.01}) as r2:\n    r2.log(metrics={'auc': 0.86, 'loss': 0.2}, step=0)")
    runs = c.get("/api/workspaces/w/console/experiments", params={"experiment": "nb-exp"}).json()["runs"]
    cmp = c.get("/api/workspaces/w/console/experiments/compare", params={"ids": ",".join(r["id"] for r in runs)}).json()
    lr = next(p for p in cmp["params"] if p["key"] == "lr")
    auc = next(m for m in cmp["metrics"] if m["key"] == "auc")
    assert lr["differs"] and auc["best"] == next(r["id"] for r in runs if r["name"] == "tuned")
    # save, export, interrupt, restart, shutdown (the kernel's token is revoked)
    content = got["content"]
    content["cells"].append({"cell_type": "markdown", "metadata": {}, "source": "done"})
    assert c.put(f"/api/notebooks/{nb['id']}", json={"content": content}).status_code == 200
    assert c.get(f"/api/notebooks/{nb['id']}/ipynb").json()["cells"][-1]["source"] == "done"
    slow = c.post(f"/api/kernels/{k['id']}/execute", json={"code": "import time\nfor _ in range(60): time.sleep(0.5)"}).json()
    time.sleep(1.5)
    c.post(f"/api/kernels/{k['id']}/interrupt")
    t0 = time.time()
    while slow["status"] in ("queued", "running") and time.time() - t0 < 30:
        time.sleep(0.2)
        slow = c.get(f"/api/kernels/{k['id']}/executions/{slow['id']}").json()
    assert slow["status"] == "error" and slow["outputs"][-1]["ename"] == "KeyboardInterrupt"
    assert c.post(f"/api/kernels/{k['id']}/restart").json()["state"] == "idle"
    assert _run(c, k["id"], "'df' in dir()")["outputs"][0]["data"]["text/plain"] == "False"
    tok_check = _run(c, k["id"], "import os\nos.environ['AC_HUB_TOKEN']")["outputs"][0]["data"]["text/plain"].strip("'")
    assert c.post(f"/api/kernels/{k['id']}/shutdown").json()["state"] == "dead"
    assert httpx.get(str(c.base_url) + "/api/me", headers={"Authorization": f"Bearer {tok_check}"}).status_code == 401


def test_notebook_import_and_kernels_off(live, monkeypatch):
    c, _, _ = live
    ipynb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {},
             "cells": [{"cell_type": "code", "source": ["x = 1\n", "x"], "metadata": {}, "outputs": [], "execution_count": None},
                       {"cell_type": "bogus", "source": "skip me"}]}
    nb = c.post("/api/workspaces/w/notebooks", json={"name": "imported", "content": ipynb}).json()
    assert [x["source"] for x in nb["content"]["cells"]] == ["x = 1\nx"]
    assert c.post("/api/workspaces/w/notebooks", json={"name": "imported"}).status_code == 409
    assert c.post("/api/workspaces/w/notebooks", json={"name": "bad", "content": {"cells": "no"}}).status_code == 422
    monkeypatch.delenv("AC_HUB_NOTEBOOKS")
    r = c.post("/api/workspaces/w/kernels", json={"key": nb["id"]})
    assert r.status_code == 403 and "AC_HUB_NOTEBOOKS=1" in r.json()["detail"]
    assert c.get(f"/api/notebooks/{nb['id']}").json()["kernels_enabled"] is False
    assert c.delete(f"/api/notebooks/{nb['id']}").status_code == 204


def test_kernel_env_never_carries_hub_or_cloud_secrets():
    """Notebook and console kernels run user code: they get the user's own short-lived token, never the Hub's
    database URL, signing key, cloud credentials or API keys (found in an end-to-end test: OPENAI_API_KEY leaked)."""
    from mlpilot.hub.kernels import kernel_env
    base = {"PATH": "p", "SYSTEMROOT": "C:/Windows", "TEMP": "t", "HOME": "h", "PYTHONPATH": "x", "KEYBOARD": "k",
            "OPENAI_API_KEY": "s", "AC_HUB_DATABASE_URL": "postgresql://u:pw@db/hub", "AC_HUB_SECRET_KEY": "s",
            "AC_HUB_ADMIN_TOKEN": "s", "AWS_SECRET_ACCESS_KEY": "s", "AWS_ACCESS_KEY_ID": "s", "GITHUB_TOKEN": "s",
            "DB_PASSWORD": "s", "AZURE_STORAGE_CONNECTION_STRING": "s", "GOOGLE_APPLICATION_CREDENTIALS": "/k.json",
            "AC_HUB_KERNEL_ENV_ALLOW": "HF_TOKEN", "HF_TOKEN": "allowed"}
    out = kernel_env(base, {"AC_HUB_TOKEN": "users-own", "AC_HUB_URL": "http://hub", "AC_HUB_WORKSPACE": "ws"})
    assert out["AC_HUB_TOKEN"] == "users-own" and out["AC_HUB_WORKSPACE"] == "ws"
    assert {"PATH", "SYSTEMROOT", "TEMP", "HOME", "PYTHONPATH", "KEYBOARD"} <= set(out)
    assert out["HF_TOKEN"] == "allowed"                       # an operator can let a named variable through
    assert not {"OPENAI_API_KEY", "AC_HUB_DATABASE_URL", "AC_HUB_SECRET_KEY", "AC_HUB_ADMIN_TOKEN", "AWS_SECRET_ACCESS_KEY",
                "AWS_ACCESS_KEY_ID", "GITHUB_TOKEN", "DB_PASSWORD", "AZURE_STORAGE_CONNECTION_STRING",
                "GOOGLE_APPLICATION_CREDENTIALS"} & set(out)
