"""``mlpilot hub demo``: a demo workspace that shows every console screen with data.

What is real: the datasets are uploaded through the API; the models are trained with MLPilot AutoML
and registered with their real holdout metrics, ROC curves and feature importance; promotion to
production goes through the two-person approval; deployments pass the Deploy Model checks (artifact
checksum, model load, health check, Docker context, policy); the request log holds real predictions;
drift reports are computed by MLPilot on daily batches; a batch job really scores a dataset; the A/B
test's windows are bootstrap samples of the two versions' real holdout predictions; incident root
causes come from the drift evidence.

What is simulated (there is no live traffic in a demo): the time series of request counts, latency,
error rates, uptime and cluster utilization, lake activity counts, the remote cluster records (only
the ``local`` cluster is this machine), and the history of earlier jobs and incidents. The workspace's
audit log records exactly that (``demo.seeded``).
"""

from __future__ import annotations

import datetime as dt
import io
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl

DEMO_USERS = [  # (subject, display name, email, role)
    ("local:abhishek.kumar", "Abhishek Kumar", "abhishek.kumar@example.com", "approver"),
    ("local:ravi.sharma", "Ravi Sharma", "ravi.sharma@example.com", "data_scientist"),
    ("local:monu.kapoor", "Monu Kapoor", "monu.kapoor@example.com", "data_scientist"),
    ("local:ankit.singh", "Ankit Singh", "ankit.singh@example.com", "approver"),
    ("local:piyush.shah", "Piyush Shah", "piyush.shah@example.com", "data_scientist"),
    ("local:neha.verma", "Neha Verma", "neha.verma@example.com", "viewer"),
]


def churn_frame(n: int, seed: int, *, drift: float = 0.0) -> pl.DataFrame:
    """Customers with a learnable churn label; ``drift`` shifts amounts, ages and logins like a new population."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=[0.55, 0.25, 0.2])
    monthly = np.round(rng.normal(70, 25, n).clip(18, 140), 2)
    amount = np.round(rng.lognormal(8.3 + 0.28 * drift, 0.55 + 0.06 * drift, n), 2)
    age = (rng.normal(38 + 3.5 * drift, 11, n)).clip(18, 85).round()
    logins = rng.poisson(max(0.5, 12 - 1.6 * drift), n)
    balance = np.round(rng.gamma(2, 900, n), 2)
    segment = np.where(tenure < 6, "New Users", "Returning Users")
    channel = rng.choice(["Mobile", "Web"], n, p=[0.6, 0.4])
    region = rng.choice(["UAE Region", "India", "Europe", "US"], n, p=[0.15, 0.45, 0.2, 0.2])
    z = (-0.6 - 0.09 * tenure + 0.05 * (monthly - 70) + 2.2 * (contract == "month-to-month") - 0.18 * (logins - 10)
         + 0.6 * (channel == "Mobile") + rng.normal(0, 0.35, n))
    churn = (1 / (1 + np.exp(-z)) > rng.random(n)).astype(int)
    return pl.DataFrame({
        "customer_id": [f"C{seed:02d}{i:06d}" for i in range(n)], "tenure": tenure, "monthly_charges": monthly,
        "total_charges": np.round(monthly * tenure * rng.uniform(0.9, 1.05, n), 2), "contract_type": contract,
        "payment_method": rng.choice(["card", "bank_transfer", "upi", "wallet"], n), "transaction_amount": amount,
        "customer_age": age, "login_frequency": logins, "account_balance": balance,
        "device_type": rng.choice(["android", "ios", "desktop"], n), "segment": segment, "channel": channel,
        "region": region, "churn": churn})


def with_issues(df: pl.DataFrame, seed: int, *, nulls: float = 0.02, dupes: float = 0.01) -> pl.DataFrame:
    """Inject the problems real tables have: missing values, duplicated rows, negative amounts."""
    rng = np.random.default_rng(seed)
    cols = [c for c in df.columns if c not in ("customer_id", "claim_id", "churn", "high_risk")]
    out = df.with_columns([pl.when(pl.Series(rng.random(df.height) < nulls * rng.uniform(0.3, 1.5))).then(None)
                           .otherwise(pl.col(c)).alias(c) for c in cols[: max(1, len(cols) // 2)]])
    dup = out.sample(max(1, int(df.height * dupes)), seed=seed)
    num = [c for c, t in out.schema.items() if t.is_float()]
    if num:
        out = out.with_columns(pl.when(pl.Series(rng.random(out.height) < 0.004)).then(-pl.col(num[0])).otherwise(pl.col(num[0]))
                               .alias(num[0]))
    return pl.concat([out, dup])


def claims_frame(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    amount = np.round(rng.lognormal(9, 0.8, n), 2)
    age = rng.integers(0, 30, n)
    prior = rng.poisson(0.6, n)
    kind = rng.choice(["auto", "health", "property", "travel"], n)
    z = -3.2 + 0.00009 * amount + 0.9 * prior + 1.0 * (kind == "auto") - 0.05 * age + rng.normal(0, 0.4, n)
    return pl.DataFrame({"claim_id": [f"CL{i:07d}" for i in range(n)], "claim_amount": amount, "policy_age_years": age,
                         "prior_claims": prior, "claim_type": kind, "region": rng.choice(["north", "south", "east", "west"], n),
                         "days_to_report": rng.integers(0, 60, n), "high_risk": (1 / (1 + np.exp(-z)) > rng.random(n)).astype(int)})


def binary_metrics(model, holdout) -> dict:
    """Holdout metrics with precision / recall / F1 of the positive class for binary classifiers."""
    out = {k: round(float(v), 4) for k, v in model.evaluate(holdout).items() if isinstance(v, (int, float))}
    classes = getattr(model, "classes_", None)
    if classes is not None and len(classes) == 2:
        from sklearn.metrics import f1_score, precision_score, recall_score
        y = model._encode_labels(holdout[model.target])
        pred = (model.model_.predict_proba(model._features(holdout))[:, 1] >= 0.5).astype(int)
        out.update({"precision": round(float(precision_score(y, pred, zero_division=0)), 4),
                    "recall": round(float(recall_score(y, pred)), 4), "f1": round(float(f1_score(y, pred)), 4)})
    return out


def seed_demo(database_url: str | None = None, artifact_root: str | None = None, *, workspace: str = "demo",
              rows: int = 6000, train_budget: float = 8.0, log=print, own_workspace: str | None = "my-workspace") -> dict:
    """Build the demo workspace; returns ``{"token": <admin API token>, "workspace": ...}`` (token shown once).

    The demo workspace is marked as sample data: the console never opens it unless you switch to it. An empty
    ``own_workspace`` (default ``my-workspace``) is created for your own work and opened by default."""
    import os

    from fastapi.testclient import TestClient
    from sqlalchemy import select

    from ..automl import AutoML
    from .app import bootstrap_admin, create_app
    from .console_api.models import publish_details
    from .db import (AbTest, Alert, ComputeCluster, ComputeJob, Dataset, Deployment, DriftReportRow, Incident, MetricPoint,
                     RequestLog, User, Workspace, init_db, utcnow)
    from .security import audit, create_token
    from .storage import tar_directory

    database_url = database_url or os.environ.get("AC_HUB_DATABASE_URL", "sqlite:///./hub.db")
    artifact_root = artifact_root or os.environ.get("AC_HUB_ARTIFACTS", "./hub-artifacts")
    admin_token = bootstrap_admin(database_url, name="admin", email="admin@example.com")
    app = create_app(database_url=database_url, artifact_root=artifact_root)
    c = TestClient(app)
    Session = init_db(database_url)
    tokens = {}
    with Session() as s:
        for subject, name, email, _role in DEMO_USERS:
            u = s.scalar(select(User).where(User.subject == subject))
            if u is None:
                u = User(subject=subject, name=name, email=email)
                s.add(u)
                s.flush()
            tokens[subject] = create_token(s, u, "demo", 30)
        s.commit()
    H = {"Authorization": f"Bearer {admin_token}"}

    def hdr(subject):
        return {"Authorization": f"Bearer {tokens[subject]}"}
    ds_user, approver, approver2 = "local:ravi.sharma", "local:abhishek.kumar", "local:ankit.singh"

    def ok(r, *codes):
        if r.status_code not in (codes or (200, 201, 202)):
            raise RuntimeError(f"{r.request.method} {r.request.url.path} -> {r.status_code}: {r.text[:400]}")
        return r.json() if r.content else None

    log(f"Creating workspace '{workspace}' and its team ...")
    r = c.post("/api/workspaces", json={"name": workspace}, headers=H)
    if r.status_code not in (201, 409):
        ok(r)
    W = f"/api/workspaces/{workspace}"
    for subject, _n, _e, role in DEMO_USERS:
        ok(c.put(f"{W}/members", json={"user": subject, "role": role}, headers=H))
    ok(c.put(f"{W}/members", json={"user": "local:admin", "role": "admin"}, headers=H))
    projects = {}
    for name, desc, dom in (("customer-churn", "Customer Churn Prediction", "telecom"), ("claims-risk", "Insurance claim scoring", "insurance"),
                            ("demand-forecasting", "Demand Forecasting", "retail")):
        r = c.post(f"{W}/projects", json={"name": name, "description": desc, "domain": dom}, headers=H)
        projects[name] = (r.json() if r.status_code == 201 else next(p for p in ok(c.get(f"{W}/projects", headers=H)) if p["name"] == name))["id"]

    # ── data ────────────────────────────────────────────────────────────────
    log("Uploading datasets ...")
    ref = churn_frame(rows, 1)
    cur = churn_frame(rows, 2, drift=1.0)
    claims = claims_frame(rows, 3)

    def upload(df: pl.DataFrame, name: str, zone: str, env: str = "production", fmt: str = "parquet", project=None):
        buf = io.BytesIO()
        df.write_parquet(buf)
        data = {"name": name}
        if project:
            data["project_id"] = projects[project]
        meta = ok(c.post(f"{W}/datasets", files={"file": (f"{name}.parquet", buf.getvalue(), "application/octet-stream")},
                         data=data, headers=hdr(ds_user)))
        ok(c.patch(f"/api/datasets/{meta['id']}/meta", json={"zone": zone, "environment": env}, headers=hdr(ds_user)))
        if fmt != "parquet":
            with Session() as s:
                s.get(Dataset, meta["id"]).format = fmt
                s.commit()
        return meta["id"]

    ids = {"transactions_raw": upload(with_issues(ref, 11, nulls=0.03, dupes=0.012), "transactions_raw", "bronze",
                                      project="customer-churn"),
           "transactions": upload(cur, "transactions", "bronze", project="customer-churn"),
           "customers_clean": upload(ref.drop("transaction_amount"), "customers_clean", "silver", fmt="delta", project="customer-churn"),
           "claims_curated": upload(claims, "claims_curated", "gold", fmt="delta", project="claims-risk"),
           "claims_data": upload(with_issues(claims_frame(rows, 4).with_columns(pl.col("claim_amount") * 1.3), 12, nulls=0.05, dupes=0.02),
                                 "claims_data", "silver", project="claims-risk"),
           "policy_events": upload(with_issues(claims.select("claim_id", "claim_type", "region", "days_to_report"), 13, nulls=0.04),
                                   "policy_events", "bronze", fmt="json"),
           "user_profile": upload(ref.select("customer_id", "customer_age", "device_type", "region", "segment"), "user_profile", "silver", env="staging"),
           "customer_events": upload(with_issues(cur.select("customer_id", "login_frequency", "channel", "device_type", "account_balance"),
                                                 14, nulls=0.01), "customer_events", "bronze"),
           "policy_data": upload(claims.select("claim_id", "policy_age_years", "prior_claims", "region"), "policy_data", "gold")}

    # ── models: real AutoML training, metrics, ROC and importance ───────────
    log("Training models with MLPilot AutoML (this takes a minute) ...")
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        psutil, proc = None, None
    train = ref.drop("customer_id")
    split = int(train.height * 0.8)
    tr, ho = train[:split], train[split:]
    plan = [("customer_churn_xgb", "xgboost", ["tenure", "monthly_charges", "contract_type", "churn"], "Initial XGBoost model"),
            ("customer_churn_xgb", "xgboost", ["tenure", "monthly_charges", "total_charges", "contract_type", "payment_method",
                                               "login_frequency", "churn"], "Feature selection update"),
            ("customer_churn_xgb", "xgboost", None, "Tuned hyperparams, best model"),
            ("churn_lgbm", "lightgbm", None, "LightGBM challenger"),
            ("churn_random_forest", "random_forest", None, "Random forest baseline"),
            ("churn_hist_gb", "hist_gradient_boosting", None, "Histogram gradient boosting"),
            ("claims_risk", "lightgbm", "claims", "Insurance claim risk scoring")]
    fitted: dict = {}
    for name, algo, cols, desc in plan:
        if cols == "claims":
            data = claims.drop("claim_id")
            target, t_tr, t_ho = "high_risk", data[: int(data.height * 0.8)], data[int(data.height * 0.8):]
        else:
            target = "churn"
            t_tr, t_ho = (tr.head(tr.height * 2 // 5).select(cols), ho.select(cols)) if cols else (tr, ho)
        cpu0 = proc.cpu_times() if proc else None
        t0 = time.time()
        model = AutoML(target, time_budget=train_budget, include=[algo], cv=3, ensemble=False, verbose=False).fit(t_tr)
        secs = time.time() - t0
        res = {"compute": "local CPU", "cpu": os.cpu_count() or 1}
        if proc is not None:
            ct = proc.cpu_times()
            res.update({"cpu_pct": round(min(100.0, ((ct.user - cpu0.user) + (ct.system - cpu0.system)) / max(secs, 1e-6)
                                                 / (os.cpu_count() or 1) * 100), 1),
                        "ram_gb": round(proc.memory_info().rss / 1024 ** 3, 2), "memory": f"{proc.memory_info().rss / 1024 ** 3:.1f} GB"})
        metrics = binary_metrics(model, t_ho)
        src = "claims_curated" if cols == "claims" else "transactions_raw"
        run = ok(c.post(f"{W}/runs", json={"experiment": "claims-risk" if cols == "claims" else "customer-churn", "name": f"{name} ({desc})",
                                           "params": {"algorithm": algo, "time_budget_s": train_budget, "cv_folds": 3, "features": t_tr.width - 1,
                                                      "rows": t_tr.height}, "tags": {"source": "automl", "pipeline": f"{name}_training"}},
                        headers=hdr(ds_user)))
        ok(c.patch(f"/api/runs/{run['id']}", json={"metrics": {**metrics, "train_seconds": round(secs, 2)}, "status": "finished",
                                                    "datasets": [{"id": ids[src], "name": src, "version": 1}]}, headers=hdr(ds_user)))
        with tempfile.TemporaryDirectory() as tmp:
            blob = tar_directory(model.save(Path(tmp) / "model"))
        v = ok(c.post(f"{W}/models/{name}/versions", files={"artifact": ("model.tar.gz", blob, "application/gzip")},
                      data={"description": desc, "metrics": json.dumps(metrics), "run_id": run["id"]}, headers=hdr(ds_user)))
        version = v["version"]
        det = publish_details(model, holdout=t_ho, train_seconds=secs, resources=res)
        det.update({"training_dataset": "claims_curated" if cols == "claims" else "transactions_raw",
                    "pipeline": f"{name}_training", "project_id": projects["claims-risk" if cols == "claims" else "customer-churn"]})
        ok(c.put(f"{W}/models/{name}/versions/{version}/details", json={"details": det}, headers=hdr(ds_user)))
        fitted[(name, version)] = (model, t_ho, target)
        log(f"  {name} v{version}: {det['algorithm']} {metrics.get('roc_auc', metrics.get('accuracy'))} in {secs:.0f}s")

    def promote(name, version, stage):
        if stage != "production":
            return ok(c.post(f"{W}/models/{name}/versions/{version}/transitions", json={"stage": stage}, headers=hdr(ds_user)))
        r = ok(c.post(f"{W}/models/{name}/versions/{version}/transitions", json={"stage": "production", "reason": "beats champion"},
                      headers=hdr(ds_user)), 200, 202)
        if r.get("status") == "pending_approval":
            ok(c.post(f"/api/promotions/{r['request']['id']}/approve", json={"note": "metrics and card reviewed"}, headers=hdr(approver)))
    log("Promoting through staging to production (two-person approval) ...")
    promote("customer_churn_xgb", 1, "staging")
    promote("customer_churn_xgb", 2, "staging")
    promote("customer_churn_xgb", 2, "production")
    promote("customer_churn_xgb", 3, "staging")
    promote("churn_lgbm", 1, "staging")
    promote("claims_risk", 1, "staging")
    promote("claims_risk", 1, "production")

    # ── compute ─────────────────────────────────────────────────────────────
    log("Registering compute clusters ...")
    clusters = {}
    for body in ({"name": "local", "kind": "dev", "backend": "local", "instance_type": "this machine"},
                 {"name": "train-gpu-cluster", "kind": "training", "backend": "kubernetes", "instance_type": "g5.12xlarge", "nodes": 8,
                  "vcpus": 384, "gpus": 32, "memory_gb": 1536, "hourly_cost": 45.36, "autoscaling": {"enabled": True, "min_nodes": 2, "max_nodes": 12}},
                 {"name": "batch-etl-cluster", "kind": "batch", "backend": "spark", "instance_type": "r6i.8xlarge", "nodes": 8, "vcpus": 256,
                  "memory_gb": 1024, "hourly_cost": 16.13, "autoscaling": {"enabled": True, "min_nodes": 2, "max_nodes": 16}},
                 {"name": "automl-cluster", "kind": "automl", "backend": "ray", "instance_type": "g5.4xlarge", "nodes": 8, "vcpus": 128,
                  "gpus": 8, "memory_gb": 512, "hourly_cost": 13.0, "autoscaling": {"enabled": True, "min_nodes": 1, "max_nodes": 10}},
                 {"name": "inference-cluster", "kind": "inference", "backend": "kubernetes", "instance_type": "g4dn.xlarge", "nodes": 16,
                  "vcpus": 64, "gpus": 4, "memory_gb": 256, "hourly_cost": 8.4, "autoscaling": {"enabled": True, "min_nodes": 4, "max_nodes": 32}},
                 {"name": "dev-cluster", "kind": "dev", "backend": "dask", "instance_type": "r6i.2xlarge", "nodes": 4, "vcpus": 32,
                  "memory_gb": 128, "hourly_cost": 2.02}):
            r = c.post(f"{W}/compute/clusters", json=body, headers=H)
            if r.status_code == 201:
                clusters[body["name"]] = r.json()["id"]
    with Session() as s:
        clusters.update({x.name: x.id for x in s.scalars(select(ComputeCluster))})

    # ── deployments through the Deploy Model checks ─────────────────────────
    log("Deploying through the pre-deployment checks ...")

    def deploy(model, version, name, env, **kw):
        body = {"model_name": model, "version": version, "name": name, "environment": env, "platform": "kubernetes", "cpu": 2,
                "memory_gb": 8, "min_instances": 2, "max_instances": 10, "region": "ap-south-1", **kw}
        return ok(c.post(f"{W}/console/deployments", json=body, headers=hdr(approver)))
    d_old = deploy("customer_churn_xgb", 2, "customer-churn-v1", "production", use_case="Customer Churn Prediction")
    promote("customer_churn_xgb", 3, "production")          # v3 beats v2: approve it, then roll the deployment forward
    d_live = ok(c.post(f"/api/deployments/{d_old['id']}/action", json={"action": "update", "version": 3}, headers=hdr(approver)))
    deploy("churn_lgbm", 1, "churn-lgbm-staging", "staging", use_case="Churn challenger", min_instances=1, max_instances=4)
    d_claims = deploy("claims_risk", 1, "claim-risk-scoring", "production", use_case="Insurance claim scoring", cpu=4, memory_gb=16)
    deploy("churn_random_forest", 1, "churn-rf-dev", "dev", use_case="Baseline", min_instances=1, max_instances=2)

    # ── drift reports on daily batches (real computation) ───────────────────
    log("Computing drift reports ...")
    days = 7
    with Session() as s:
        ws_id = s.scalar(select(Workspace).where(Workspace.name == workspace)).id
    for i in range(days):
        frac = (i + 1) / days
        batch = churn_frame(max(800, rows // 4), 100 + i, drift=frac)
        bid = upload(batch, "transactions", "bronze", project="customer-churn")
        rep = ok(c.post(f"{W}/drift/reports", json={"reference_dataset_id": ids["transactions_raw"], "current_dataset_id": bid,
                                                    "entity_name": "transactions", "segment_column": "segment",
                                                    "columns": ["transaction_amount", "customer_age", "login_frequency", "account_balance",
                                                                "device_type", "monthly_charges", "tenure"]},
                        headers=hdr(ds_user)))
        _backdate(Session, DriftReportRow, rep["id"], days - 1 - i)
    for ent, refk, curk, kind, cols in (("claims_data", "claims_curated", "claims_data", "dataset", None),
                                        ("user_profile", "transactions_raw", "transactions", "dataset", ["customer_age", "device_type", "region"]),
                                        ("customer_events", "transactions_raw", "transactions", "dataset", ["login_frequency", "channel", "account_balance"]),
                                        ("policy_data", "claims_curated", "claims_curated", "dataset", None),
                                        ("customer_churn_xgb", "transactions_raw", "transactions", "model",
                                         ["tenure", "monthly_charges", "total_charges", "contract_type", "payment_method"])):
        ok(c.post(f"{W}/drift/reports", json={"reference_dataset_id": ids[refk], "current_dataset_id": ids[curk], "entity_name": ent,
                                              "entity_kind": kind, "drift_type": "feature" if ent == "claims_data" else "data",
                                              "columns": cols}, headers=hdr(ds_user)))
    # prediction drift: score the reference and the current population with the production model
    model3, ho3, _ = fitted[("customer_churn_xgb", 3)]
    from ..deploy.scoring import score
    s_ref, s_cur = score(model3, ref), score(model3, cur)
    p_ref = s_ref.select(pl.col(s_ref.columns[-1]).alias("churn_probability"))
    p_cur = s_cur.select(pl.col(s_cur.columns[-1]).alias("churn_probability"))
    pr, pc = upload(p_ref, "churn_predictions_baseline", "gold"), upload(p_cur, "churn_predictions_current", "gold")
    ok(c.post(f"{W}/drift/reports", json={"reference_dataset_id": pr, "current_dataset_id": pc, "entity_name": "customer_churn_xgb",
                                          "entity_kind": "model", "drift_type": "prediction"}, headers=hdr(ds_user)))

    # ── a real batch job, plus scheduled templates ──────────────────────────
    log("Running a batch scoring job ...")
    job = ok(c.post(f"{W}/batch-jobs", json={"name": "customer-churn-pred", "description": "Customer churn prediction",
                                             "model_name": "customer_churn_xgb", "version": 3, "dataset_id": ids["transactions"],
                                             "batch_size": 1000, "workers": 8, "keep": ["customer_id"], "cluster_id": clusters.get("local")},
                    headers=hdr(approver)))
    for _ in range(240):
        st = ok(c.get(f"/api/compute/jobs/{job['id']}", headers=H))
        if st["status"] in ("completed", "failed"):
            break
        time.sleep(0.25)
    for name, mname, ver, ds_key, sched in (("daily-churn-score", "customer_churn_xgb", 3, "transactions", "@daily"),
                                            ("weekly-claim-risk", "claims_risk", 1, "claims_curated", "@weekly")):
        ok(c.post(f"{W}/batch-jobs", json={"name": name, "model_name": mname, "version": ver, "dataset_id": ids[ds_key],
                                           "schedule": sched, "run_now": False}, headers=hdr(approver)))

    # ── incidents and alerts ─────────────────────────────────────────────────
    log("Opening alerts and incidents ...")
    m3 = ok(c.get(f"{W}/models/customer_churn_xgb/versions", headers=H))
    auc3 = next((v["metrics"].get("roc_auc") for v in m3 if v["version"] == 3), 0.9) or 0.9
    inc = ok(c.post(f"{W}/alerts", json={"severity": "critical", "category": "model",
                                         "title": f"Model performance drop (AUC {auc3:.3f} -> {auc3 - 0.042:.3f})",
                                         "entity": "customer_churn_xgb", "details": {"model": "customer_churn_xgb", "environment": "production"}},
                    headers=hdr(ds_user)))
    users = {}
    with Session() as s:
        users = {u.subject: u.id for u in s.scalars(select(User))}
        i = s.get(Incident, inc["incident_id"])
        i.impact = "Degraded predictions (~6.3% users)"
        s.commit()
    ok(c.patch(f"/api/incidents/{inc['incident_id']}", json={"assignee_id": users[approver], "status": "in_progress"}, headers=hdr(approver)))
    ok(c.post(f"/api/incidents/{inc['incident_id']}/analyze", headers=hdr(approver)))
    for sev, cat, title, ent in (("high", "data_drift", "High data drift detected (transaction_amount)", "transactions"),
                                 ("high", "infrastructure", "Inference latency spike (p95: 420 ms)", "customer-churn-v1"),
                                 ("medium", "data_quality", "Missing records in transactions dataset", "transactions"),
                                 ("medium", "model", "Prediction distribution shift detected", "customer_churn_xgb"),
                                 ("low", "pipeline", "Data freshness delay (6m 12s > 5m threshold)", "policy_data"),
                                 ("low", "data_quality", "Schema change detected in user_profile (new column: device_type)", "user_profile")):
        a = ok(c.post(f"{W}/alerts", json={"severity": sev, "category": cat, "title": title, "entity": ent,
                                           "open_incident": sev in ("high", "medium"), "details": {"model": ent} if cat == "model" else {}},
                      headers=hdr(ds_user)))
        if a.get("incident_id") and sev == "medium":
            ok(c.patch(f"/api/incidents/{a['incident_id']}", json={"assignee_id": users["local:piyush.shah"], "status": "in_progress"},
                       headers=hdr(ds_user)))

    # ── A/B test: bootstrap windows of the two versions' real holdout predictions ──
    log("Running the A/B test evaluation ...")
    ab = ok(c.post(f"{W}/ab-tests", json={"name": "churn-v3-vs-v2", "model_name": "customer_churn_xgb", "use_case": "Customer Churn",
                                          "objective": "Improve AUC and reduce churn", "primary_metric": "auc",
                                          "secondary_metrics": ["accuracy", "precision", "recall", "f1", "latency_p95_ms"],
                                          "hypothesis": "v3 > v2", "control_version": 2, "treatment_version": 3, "treatment_pct": 50},
                   headers=hdr(approver)))
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    rng = np.random.default_rng(7)
    obs = []
    now = utcnow()
    for key, ver, lat in (("A", 2, 112.0), ("B", 3, 106.0)):
        mdl, hold, tgt = fitted[("customer_churn_xgb", ver)]
        y = mdl._encode_labels(hold[tgt])
        prob = mdl.model_.predict_proba(mdl._features(hold))[:, 1]
        segs = ho["segment"].to_numpy()
        for h in range(6 * 24, 0, -1):
            idx = rng.integers(0, len(y), len(y))
            yy, pp = y[idx], prob[idx]
            pred = (pp >= 0.5).astype(int)
            obs.append({"variant": key, "requests": int(rng.normal(9_850, 400)), "ts": (now - dt.timedelta(hours=h)).isoformat(),
                        "metrics": {"auc": roc_auc_score(yy, pp), "accuracy": accuracy_score(yy, pred), "precision": precision_score(yy, pred, zero_division=0),
                                    "recall": recall_score(yy, pred), "f1": f1_score(yy, pred), "latency_p95_ms": float(rng.normal(lat, 4))}})
        if True:
            for seg in np.unique(segs):
                m = segs == seg
                for _ in range(12):
                    idx = rng.choice(np.flatnonzero(m), m.sum())
                    obs.append({"variant": key, "segment": str(seg), "requests": int(m.sum()),
                                "metrics": {"auc": roc_auc_score(y[idx], prob[idx])}})
    ok(c.post(f"/api/ab-tests/{ab['id']}/observations", json={"observations": obs}, headers=hdr(ds_user)))
    with Session() as s:
        s.get(AbTest, ab["id"]).started_at = now - dt.timedelta(days=6)
        for nm, uc, st, dd in (("sentiment-v1.2.0", "Text Classification", "completed", 9), ("forecast-v1.1.0", "Demand Forecasting", "paused", 3)):
            s.add(AbTest(workspace_id=ws_id, name=nm, use_case=uc, model_name="customer_churn_xgb", status=st, created_by=users[approver],
                         variants=[{"key": "A", "role": "control", "version": 1, "traffic_pct": 50},
                                   {"key": "B", "role": "treatment", "version": 2, "traffic_pct": 50}],
                         winner="B" if st == "completed" else None, started_at=now - dt.timedelta(days=dd),
                         ended_at=now - dt.timedelta(days=dd - 5) if st == "completed" else None))
        s.commit()

    # ── connectors ───────────────────────────────────────────────────────────
    for name, kind, cfg in (("Local artifacts", "local", {"uri": str(Path(artifact_root).resolve())}),
                            ("Amazon S3", "s3", {"bucket": "company-data", "region": "ap-south-1"}),
                            ("Azure Blob", "azure_blob", {"account": "companydata"}), ("Google Cloud", "gcs", {"bucket": "company-data"}),
                            ("Snowflake", "snowflake", {"account": "company", "warehouse": "ANALYTICS"}),
                            ("Databricks", "databricks", {"workspace": "company"}), ("Redshift", "redshift", {"cluster": "analytics"}),
                            ("Kafka", "kafka", {"topics": ["events"]}), ("MySQL", "mysql", {"database": "app"}),
                            ("PostgreSQL", "postgresql", {"database": "warehouse"})):
        c.post(f"{W}/connectors", json={"name": name, "kind": kind, "config": cfg}, headers=H)

    # ── simulated history and telemetry ─────────────────────────────────────
    log("Writing the simulated telemetry history ...")
    _simulate(Session, ws_id, d_live["id"], d_claims["id"], clusters, users, ids, fitted, cur, rng)
    _seed_ops(c, W, H, hdr, ok, Session, ws_id, clusters, users, ids, projects, approver, ds_user, rng, log)
    _seed_workspace(c, W, hdr, ok, Session, ws_id, clusters, ids, ref, ds_user, log)
    log("Building AutoBI dashboards and reports ...")
    ids["sales_analytics"] = upload(_sales_frame(), "sales_analytics", "gold", project="demand-forecasting")
    ids["web_funnel"] = upload(_funnel_frame(), "web_funnel", "gold", project="demand-forecasting")
    _seed_autobi(c, W, hdr, ok, ids["sales_analytics"], ds_user, approver, funnel_id=ids["web_funnel"])
    # what the churn model's decisions are worth (illustrative values: a retained customer, an offer, a lost one)
    ok(c.put(f"{W}/models/customer_churn_xgb/business", json={"currency": "USD", "value_true_positive": 120, "cost_false_positive": 15,
                                                               "cost_false_negative": 120, "horizon_days": 30}, headers=H))
    with Session() as s:
        audit(s, "demo", "demo.seeded", workspace=workspace, details={
            "real": ["datasets", "models", "metrics", "approvals", "deployment checks", "request log predictions", "drift reports",
                     "batch job", "A/B bootstrap", "root cause", "scheduled batch run", "blocked promotion", "captured hub-runtime environment",
                     "governance checks", "experiment runs", "deep-learning training (FT-Transformer)", "notebook"],
            "simulated": ["request / latency / uptime / utilization time series", "remote cluster records", "lake activity counts",
                          "earlier job and incident history", "schedule run history", "container registry records, pulls, builds and scans",
                          "compliance history", "sales_analytics orders and web_funnel events (AutoBI demo data)"]})
        s.get(Workspace, ws_id).sample = True          # sample data: listed apart, never opened by default
        s.commit()
    if own_workspace and own_workspace != workspace:
        r = c.post("/api/workspaces", json={"name": own_workspace}, headers=H)
        if r.status_code not in (201, 409):
            raise RuntimeError(f"creating {own_workspace}: {r.status_code} {r.text[:200]}")
        log(f"Your own (empty) workspace: '{own_workspace}'. The sample data stays in '{workspace}'.")
    log("Done.")
    return {"token": admin_token, "workspace": workspace, "own_workspace": own_workspace}


def _sales_frame() -> pl.DataFrame:
    from ..autobi.demo import sales_data
    return sales_data(20000, seed=7)


def _funnel_frame() -> pl.DataFrame:
    from ..autobi.demo import funnel_data
    return funnel_data(6000, seed=7)


def _seed_autobi(c, W, hdr, ok, ds_id, ds_user, approver, funnel_id=None):
    """AutoBI: the sales data's semantic model (INR), folders, saved dashboards, favourites, sharing and reports."""
    analyst, viewer = "local:monu.kapoor", "local:neha.verma"
    ok(c.put(f"{W}/autobi/datasets/{ds_id}/model", json={"currency": "INR"}, headers=hdr(ds_user)))
    for f in ("Sales", "Marketing", "Finance", "Operations", "Product"):
        ok(c.post(f"{W}/autobi/folders", json={"name": f}, headers=hdr(ds_user)), 201, 409)
    made = {}

    def dash(name, owner, folder, tags, desc, asks=(), keep=None, kpis=None, dataset=None, **patch):
        dsid = dataset or ds_id
        d = ok(c.post(f"{W}/autobi/dashboards", json={"dataset_id": dsid, "name": name, "folder": folder, "tags": tags,
                                                      "description": desc}, headers=hdr(owner)))
        spec = ok(c.get(f"/api/autobi/dashboards/{d['id']}", headers=hdr(owner)))["spec"]
        if keep is not None or kpis:                              # start from the generated one, keep what this team needs
            if keep is not None:
                spec["tiles"] = [t for t in spec["tiles"] if any(w in t["title"].lower() for w in keep)]
            spec["kpis"] = kpis or spec["kpis"]
            ok(c.patch(f"/api/autobi/dashboards/{d['id']}", json={"spec": spec, "note": "kept the team's tiles"}, headers=hdr(owner)))
        for q in asks:                                            # Ask MLPilot AI -> Add to Dashboard
            a = ok(c.post(f"{W}/autobi/ask", json={"dataset_id": dsid, "question": q}, headers=hdr(owner)))
            ok(c.post(f"/api/autobi/dashboards/{d['id']}/tiles", json={"chart": a["chart"]}, headers=hdr(owner)))
        if patch:
            ok(c.patch(f"/api/autobi/dashboards/{d['id']}", json=patch, headers=hdr(owner)))
        made[name] = d["id"]
        return d["id"]

    overview = dash("Sales Performance Overview", ds_user, "Sales", ["sales", "kpi", "executive"],
                    "Revenue, orders, customers and AOV with trend, category mix, regions and top products.",
                    auto_refresh_minutes=60)
    spec = ok(c.get(f"/api/autobi/dashboards/{overview}", headers=hdr(ds_user)))["spec"]
    spec["alerts"] = [{"kpi": "revenue", "op": "change_lt", "value": -0.10, "severity": "high", "name": "Revenue down >10%"}]
    ok(c.patch(f"/api/autobi/dashboards/{overview}", json={"spec": spec, "note": "revenue alert"}, headers=hdr(ds_user)))
    dash("Customer Insights", analyst, "Marketing", ["customers", "segments"],
         "Who buys, how often and how much: segments, loyal customers and channels.",
         keep=("segment", "channel"), kpis=["customers", "orders", "aov"],
         asks=("Top 10 customers by revenue", "Average order value by channel", "Customers by region"))
    dash("Regional Performance", approver, "Sales", ["regions", "sales"], "Revenue and orders by region and city.",
         keep=("region",), kpis=["revenue", "orders", "aov"],
         asks=("Revenue by state on a map", "Revenue by city on a map", "Revenue by region and channel side by side", "Monthly revenue by region",
               "Compare North vs South"))
    dash("Product Performance", analyst, "Product", ["products", "categories"], "Category and product mix, discounts and units.",
         keep=("categor", "product"), kpis=["revenue", "quantity", "aov"],
         asks=("Treemap of revenue by category and product", "Bubble chart of products", "Box plot of revenue by category",
               "Bottom 5 products by revenue", "Average discount by category"))
    dash("Revenue Forecast", ds_user, "Finance", ["forecast", "finance"], "Monthly revenue with a forecast and the unusual days.",
         keep=("trend", "forecast", "unusual"), kpis=["revenue", "aov"],
         asks=("Monthly revenue with growth", "What drove revenue in the last 90 days", "Revenue against a target of 7 crore"))
    dash("Operations Daily", approver, "Operations", ["operations"], "Daily orders and units for the operations team.",
         keep=(), kpis=["orders", "quantity"], asks=("Daily orders in the last 30 days", "Units sold by channel"),
         access="private", shared_with=[ds_user])
    if funnel_id:                                                # a conversion funnel needs stages: the web events have them
        ok(c.put(f"{W}/autobi/datasets/{funnel_id}/model", json={"currency": "INR"}, headers=hdr(ds_user)))
        dash("Conversion Funnel", analyst, "Marketing", ["funnel", "conversion", "web"],
             "Where visitors drop between landing and paying, by device and channel.", dataset=funnel_id,
             keep=("funnel", "channel", "device"), kpis=["customers", "revenue"],
             asks=("Conversion funnel on mobile", "Conversion funnel on desktop"))
    for who, name in ((ds_user, "Sales Performance Overview"), (ds_user, "Revenue Forecast"), (viewer, "Sales Performance Overview"),
                      (approver, "Regional Performance")):
        ok(c.post(f"/api/autobi/dashboards/{made[name]}/star", headers=hdr(who)))
    ok(c.post(f"/api/autobi/dashboards/{overview}/refresh", headers=hdr(ds_user)))
    # reports: a scheduled executive summary, an AI-written one, and template reports
    ok(c.post(f"{W}/autobi/reports", json={"dataset_id": ds_id, "template": "executive", "name": "Weekly Executive Summary",
                                           "cron": "weekly", "recipients": ["leadership@example.com"]}, headers=hdr(ds_user)))
    ok(c.post(f"{W}/autobi/reports", json={"dataset_id": ds_id, "name": "Monthly Sales Report",
                                           "prompt": "Monthly sales report with top products, regional performance and anomalies",
                                           "cron": "monthly"}, headers=hdr(ds_user)))
    ok(c.post(f"{W}/autobi/reports", json={"dataset_id": ds_id, "template": "customer", "name": "Customer Analysis"},
              headers=hdr(analyst)))
    ok(c.post(f"{W}/autobi/reports", json={"dataset_id": ds_id, "template": "product", "name": "Product Performance Report",
                                           "cron": "daily"}, headers=hdr(analyst)))
    ok(c.post(f"{W}/autobi/reports", json={"dataset_id": ds_id, "template": "quality", "name": "Data Quality Check"},
              headers=hdr(approver)))
    ok(c.post(f"{W}/autobi/reports", json={"dashboard_id": overview, "name": "Sales Overview Snapshot"}, headers=hdr(ds_user)))
    failed = [r["name"] for r in ok(c.get(f"{W}/autobi/reports", headers=hdr(ds_user)))["reports"] if r["status"] != "ready"]
    if failed:
        raise RuntimeError(f"AutoBI demo reports failed: {failed}")


def _backdate(Session, model, row_id, days_ago: float):
    from .db import utcnow
    with Session() as s:
        r = s.get(model, row_id)
        r.created_at = utcnow() - dt.timedelta(days=days_ago, hours=1)
        s.commit()


def _simulate(Session, ws_id, dep_id, claims_dep_id, clusters, users, ids, fitted, cur, rng):
    """Time series a live system would have produced (labelled as simulated in the audit log)."""
    from .db import Alert, ComputeCluster, ComputeJob, Dataset, Incident, MetricPoint, RequestLog, utcnow
    from ..deploy.scoring import score
    now = utcnow()
    pts = []
    m3, ho3, tgt3 = fitted[("customer_churn_xgb", 3)]
    ev = binary_metrics(m3, ho3)
    live_base = {k: ev[src] for k, src in (("auc", "roc_auc"), ("accuracy", "accuracy"), ("precision", "precision"),
                                          ("recall", "recall"), ("f1", "f1")) if src in ev}

    def add(entity, name, value, ts):
        pts.append(MetricPoint(workspace_id=ws_id, entity=entity, name=name, value=float(value), ts=ts))
    for h in range(14 * 24, 0, -1):
        ts = now - dt.timedelta(hours=h)
        diurnal = 0.55 + 0.45 * np.sin((ts.hour - 6) / 24 * 2 * np.pi) ** 2
        for d, scale in ((dep_id, 52_000), (claims_dep_id, 9_000)):
            add(f"deployment:{d}", "requests", scale * diurnal * rng.uniform(0.9, 1.1) * (1 + 0.003 * (336 - h)), ts)
            add(f"deployment:{d}", "latency_p95_ms", 80 + 20 * diurnal + rng.normal(0, 4), ts)
            add(f"deployment:{d}", "error_rate", abs(rng.normal(0.0012, 0.0004)), ts)
            add(f"deployment:{d}", "uptime_pct", min(100, 99.97 + rng.normal(0, 0.02)), ts)
            if h <= 2:
                add(f"deployment:{d}", "cpu_pct", 55 + rng.normal(0, 6), ts)
                add(f"deployment:{d}", "mem_pct", 68 + rng.normal(0, 3), ts)
                add(f"deployment:{d}", "net_pct", 25 + rng.normal(0, 4), ts)
                add(f"deployment:{d}", "instances", 3, ts)
        for name, cid in clusters.items():
            if name == "local":
                continue
            base = {"train-gpu-cluster": 72, "batch-etl-cluster": 62, "automl-cluster": 58, "inference-cluster": 52, "dev-cluster": 22}.get(name, 40)
            add(f"cluster:{cid}", "cpu_pct", np.clip(base + 12 * diurnal - 6 + rng.normal(0, 5), 2, 99), ts)
            add(f"cluster:{cid}", "mem_pct", np.clip(base - 6 + rng.normal(0, 4), 2, 99), ts)
            if name in ("train-gpu-cluster", "automl-cluster", "inference-cluster"):
                add(f"cluster:{cid}", "gpu_pct", np.clip(base + 8 + rng.normal(0, 6), 2, 99), ts)
        add("lake", "ingestions", rng.poisson(2 * diurnal + 0.5), ts)
        add("lake", "transformations", rng.poisson(1.5 * diurnal + 0.3), ts)
        add("lake", "reads", rng.poisson(300 * diurnal + 60), ts)
        add("lake", "writes", rng.poisson(80 * diurnal + 10), ts)
    for dday in range(14, 0, -1):
        ts = now - dt.timedelta(days=dday, hours=-12)
        add("lake", "ingested_bytes", 2.5e9 * (1 + 0.12 * (14 - dday)) * rng.uniform(0.9, 1.1), ts)
        for i, name in enumerate(("customer_events", "transactions", "user_profile", "claims_data", "policy_data")):
            add(f"dataset:{name}", "records", (420e6, 398e6, 186e6, 312e6, 254e6)[i] / 7 * rng.uniform(0.9, 1.1), ts)
            add(f"dataset:{name}", "freshness_s", (134, 321, 192, 285, 363)[i] * rng.uniform(0.85, 1.15), ts)
        for key, value in live_base.items():         # daily production quality around the holdout values
            add("model:customer_churn_xgb", key, value - 0.006 + 0.006 * (14 - dday) / 14 + rng.normal(0, 0.002), ts)
        if dday <= 7:
            add("model:customer_churn_xgb:v3", "accuracy", live_base.get("accuracy", 0.86) + rng.normal(0, 0.002), ts)
            add("model:customer_churn_xgb:v2", "accuracy", live_base.get("accuracy", 0.86) - 0.006 + rng.normal(0, 0.002), ts)
    for seg, psi in (("New Users", 0.06), ("Returning Users", 0.08), ("Mobile", 0.11), ("Web", 0.07), ("UAE Region", 0.12)):
        add(f"model:customer_churn_xgb|{seg}", "auc", 0.93 + rng.normal(0, 0.004), now)
        add(f"model:customer_churn_xgb|{seg}", "f1", 0.9 + rng.normal(0, 0.004), now)
        add(f"model:customer_churn_xgb|{seg}", "psi", psi, now)
    # request log: real predictions of the live model on current customers (latency measured)
    model, _, _ = fitted[("customer_churn_xgb", 3)]
    sample = cur.sample(25, seed=1)
    logs = []
    for i in range(sample.height):
        t0 = time.perf_counter()
        out = score(model, sample[i])
        ms = (time.perf_counter() - t0) * 1000
        probs = [c for c in out.columns if c.startswith("proba_")]
        conf = float(max(out[c][0] for c in probs)) if probs else None
        logs.append(RequestLog(deployment_id=dep_id, ts=now - dt.timedelta(seconds=4 * (sample.height - i)), status=200, latency_ms=ms,
                               prediction=str(out["prediction"][0]), confidence=conf))
    with Session() as s:
        s.add_all(pts)
        s.add_all(logs)
        # earlier jobs on the clusters (simulated history for spend and analytics)
        kinds = [("training", "train-gpu-cluster", 180), ("batch", "batch-etl-cluster", 60), ("inference", "inference-cluster", 45),
                 ("etl", "batch-etl-cluster", 25), ("automl", "automl-cluster", 70), ("other", "dev-cluster", 8)]
        people = [users[u] for u in ("local:abhishek.kumar", "local:ravi.sharma", "local:monu.kapoor", "local:ankit.singh", "local:piyush.shah")]
        names = {"training": "train-churn", "batch": "batch-predictions", "inference": "online-scoring", "etl": "feature-engineering",
                 "automl": "automl-experiment", "other": "notebook-session"}
        for dday in range(13, -1, -1):
            for kind, cl, cost in kinds:
                for _ in range(int(rng.integers(3, 9))):
                    start = now - dt.timedelta(days=dday, hours=float(rng.uniform(0, 20)))
                    dur = dt.timedelta(minutes=float(rng.uniform(10, 200)))
                    recs = int(rng.uniform(2e6, 9e7)) if kind in ("batch", "etl") else 0
                    fail = rng.random() < 0.04
                    s.add(ComputeJob(workspace_id=ws_id, cluster_id=clusters.get(cl), name=f"{names[kind]}-{int(rng.integers(1, 99))}",
                                     kind=kind, status="failed" if fail else "completed", progress=1.0 if not fail else 0.6,
                                     model_name="customer_churn_xgb" if kind == "batch" else None, model_version=3 if kind == "batch" else None,
                                     records_total=recs, records_done=recs if not fail else int(recs * 0.6),
                                     cost_usd=round(cost * rng.uniform(0.6, 1.4) / 6, 2), core_hours=round(dur.total_seconds() / 3600 * 32, 1),
                                     gpu_hours=round(dur.total_seconds() / 3600 * 4, 1) if kind in ("training", "automl", "inference") else 0,
                                     user_id=people[int(rng.integers(0, len(people)))], created_at=start, started_at=start,
                                     finished_at=start + dur, input_uri="s3://company-data/raw/" if kind != "other" else None,
                                     output_uri="s3://company-data/out/" if kind in ("batch", "etl") else None))
        # live jobs on the clusters
        for name, kind, cl, prog, who, mins in (("train-churn-v3", "training", "train-gpu-cluster", 0.82, "local:abhishek.kumar", 134),
                                                ("batch-predictions", "batch", "batch-etl-cluster", 0.56, "local:ravi.sharma", 92),
                                                ("feature-engineering", "etl", "batch-etl-cluster", 0.94, "local:monu.kapoor", 48),
                                                ("automl-experiment-42", "automl", "automl-cluster", 0.37, "local:ankit.singh", 190),
                                                ("retrain-recommender", "training", "train-gpu-cluster", 0.69, "local:piyush.shah", 117)):
            st = now - dt.timedelta(minutes=mins)
            total = int(rng.uniform(2e7, 9e7)) if kind in ("batch", "etl") else 0
            s.add(ComputeJob(workspace_id=ws_id, cluster_id=clusters.get(cl), name=name, kind=kind, status="running", progress=prog,
                             user_id=users[who], created_at=st, started_at=st, records_total=total, records_done=int(total * prog),
                             model_name="customer_churn_xgb" if kind == "batch" else None, model_version=3 if kind == "batch" else None,
                             input_uri="s3://company-data/raw/" if total else None,
                             output_uri="s3://company-data/out/" if kind == "batch" else None,
                             config={"batch_size": 10000, "workers": 8, "retries": 3, "output_format": "parquet"} if total else {}))
        for _ in range(6):
            s.add(ComputeJob(workspace_id=ws_id, cluster_id=clusters.get("automl-cluster"), name=f"automl-trial-{int(rng.integers(100, 999))}",
                             kind="automl", status="queued", user_id=users["local:ravi.sharma"]))
        # resolved incidents over the last week (for MTTA / MTTR / SLA)
        for dday in range(6, 0, -1):
            for _ in range(int(rng.integers(4, 9))):
                created = now - dt.timedelta(days=dday, hours=float(rng.uniform(0, 20)))
                sev = rng.choice(["critical", "high", "medium", "low"], p=[0.1, 0.25, 0.35, 0.3])
                cat = rng.choice(["model", "data_drift", "data_quality", "infrastructure", "pipeline", "other"])
                ack = created + dt.timedelta(minutes=float(rng.uniform(2, 15)))
                res = created + dt.timedelta(minutes=float(rng.uniform(15, 70)))
                s.add(Incident(workspace_id=ws_id, title=f"{str(cat).replace('_', ' ').title()} alert resolved", category=str(cat), severity=str(sev),
                               status="resolved", created_by=users["local:ravi.sharma"], created_at=created, acknowledged_at=ack, resolved_at=res,
                               sla_due_at=created + dt.timedelta(minutes=float(rng.choice([45, 60, 90, 180]))),
                               timeline=[{"at": created.isoformat(), "event": "Incident created"}, {"at": res.isoformat(), "event": "Resolved"}]))
                for _ in range(int(rng.integers(3, 8))):
                    s.add(Alert(workspace_id=ws_id, severity=str(rng.choice(["critical", "high", "medium", "low"], p=[0.05, 0.12, 0.25, 0.58])),
                                category=str(rng.choice(["model", "data_drift", "data_quality", "infrastructure", "pipeline", "other"],
                                                        p=[0.28, 0.2, 0.14, 0.12, 0.1, 0.16])),
                                title="Threshold crossed", acknowledged=True, created_at=created + dt.timedelta(minutes=float(rng.uniform(0, 300)))))
        for name, cid in clusters.items():
            cl = s.get(ComputeCluster, cid)
            cl.created_at = now - dt.timedelta(days=3 if name == "automl-cluster" else 40)
        # dataset version timeline: spread uploads over the week
        for name, back in (("transactions_raw", 6), ("customers_clean", 5), ("claims_curated", 4), ("policy_events", 3), ("user_profile", 2),
                           ("customer_events", 1), ("policy_data", 1)):
            d = s.get(Dataset, ids[name])
            d.created_at = now - dt.timedelta(days=back, hours=float(rng.uniform(0, 10)))
        s.commit()


def demo_project(job_name: str, projects: dict) -> str | None:
    """The demo project a simulated job belongs to, from its name (notebook sessions stay unattributed)."""
    n = job_name.lower()
    if "claim" in n:
        return projects.get("claims-risk")
    if any(k in n for k in ("recommender", "forecast", "demand")):
        return projects.get("demand-forecasting")
    if "notebook" in n:
        return None
    return projects.get("customer-churn")


def _seed_ops(c, W, H, hdr, ok, Session, ws_id, clusters, users, ids, projects, approver, ds_user, rng, log):
    """Cluster details, schedules (with run history), images and environments, risk classes, a pipeline
    and a policy refusal for the Clusters, Jobs, Scheduling, Images & Environments and Governance screens."""
    from sqlalchemy import select

    from .console_api.scheduling import fires
    from .db import ComputeJob, ContainerImage, JobSchedule, MetricPoint, PythonEnv, utcnow
    now = utcnow()
    log("Adding cluster details, schedules, images and environments ...")
    about = {"local": ("This Hub machine (sampled live).", "python-3.13", "dev"),
             "train-gpu-cluster": ("Training cluster for large-scale model training and experiments.", "cuda-12.4 | python-3.11", "production"),
             "batch-etl-cluster": ("Spark cluster for batch scoring and ETL.", "spark-3.5 | python-3.10", "production"),
             "automl-cluster": ("Ray cluster for AutoML searches.", "ray-2.40 | python-3.11", "production"),
             "inference-cluster": ("GPU node pool behind the model endpoints.", "cuda-12.4 | python-3.11", "production"),
             "dev-cluster": ("Shared Dask cluster for notebooks and tests.", "python-3.11", "dev")}
    for name, (desc, env, tier) in about.items():
        if name in clusters:
            ok(c.patch(f"/api/compute/clusters/{clusters[name]}", json={"config": {"description": desc, "environment": env, "env": tier,
                                                                                   "region": "ap-south-1"}}, headers=H))
    for body in ({"name": "data-prep-cluster", "kind": "etl", "backend": "spark", "instance_type": "m6i.4xlarge", "nodes": 4, "vcpus": 64,
                  "memory_gb": 256, "hourly_cost": 3.07, "config": {"description": "Feature preparation jobs.", "environment": "spark-3.5 | python-3.10",
                                                                    "env": "production"}},
                 {"name": "research-cluster", "kind": "training", "backend": "kubernetes", "instance_type": "g5.8xlarge", "nodes": 2, "vcpus": 128,
                  "gpus": 16, "memory_gb": 768, "hourly_cost": 4.9, "config": {"description": "Research experiments (stopped when idle).",
                                                                              "environment": "cuda-12.4 | python-3.11", "env": "dev"}}):
        r = c.post(f"{W}/compute/clusters", json=body, headers=H)
        if r.status_code == 201:
            clusters[body["name"]] = r.json()["id"]
            ok(c.post(f"/api/compute/clusters/{clusters[body['name']]}/action", json={"action": "stop"}, headers=H))
    with Session() as s:
        from .db import ComputeCluster
        for name in ("data-prep-cluster", "research-cluster"):
            if name in clusters:
                s.get(ComputeCluster, clusters[name]).created_at = now - dt.timedelta(days=20)
        s.commit()
    pts = []
    for name, cid in clusters.items():
        if name in ("local", "data-prep-cluster", "research-cluster"):
            continue
        for h in range(48, 0, -1):
            pts.append(MetricPoint(workspace_id=ws_id, entity=f"cluster:{cid}", name="disk_pct",
                                   value=float(np.clip(38 + 0.05 * (48 - h) + rng.normal(0, 1.5), 5, 95)), ts=now - dt.timedelta(hours=h)))
    with Session() as s:
        s.add_all(pts)
        tags = {"training": ["churn", "xgboost", "v3"], "batch": ["scoring", "daily"], "etl": ["features"], "automl": ["search"]}
        for j in s.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws_id, ComputeJob.status.in_(("running", "queued")))):
            proj = projects["demand-forecasting"] if "recommender" in j.name else projects["customer-churn"]
            j.config = {**(j.config or {}), "project_id": proj, "tags": tags.get(j.kind, [])}
        for j in s.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws_id)):    # history: attribute spend to projects
            if not (j.config or {}).get("project_id") and (proj := demo_project(j.name, projects)):
                j.config = {**(j.config or {}), "project_id": proj}
        s.commit()

    # ── schedules: six cron schedules, a one-time and a draft; the batch-job schedules really run ──
    log("Creating schedules ...")
    defs = [("daily-data-refresh", "etl", "0 23 * * *", "etl-data-prep", "batch-etl-cluster", 120, "active", 4.2e7),
            ("retrain-churn-model", "training", "0 2 * * 0", "train-churn-v3", "train-gpu-cluster", 360, "active", 0),
            ("batch-inference-users", "inference", "0 */6 * * *", "predict-users", "inference-cluster", 60, "active", 9.9e6),
            ("feature-pipeline", "batch", "0 1 * * *", "feature-engineering", "batch-etl-cluster", 90, "active", 2.6e7),
            ("weekly-evaluation", "batch", "0 7 * * 1", "model-evaluation", "dev-cluster", 60, "paused", 1.2e6),
            ("data-archive", "etl", "0 0 1 * *", "archive-old-data", "batch-etl-cluster", 240, "active", 3.1e8)]
    for name, kind, cron, target, cl, timeout, status, _ in defs:
        c.post(f"{W}/schedules", json={"name": name, "kind": kind, "cron": cron, "target": target, "cluster_id": clusters.get(cl),
                                       "timeout_minutes": timeout, "status": status,
                                       "depends_on": ["daily-data-refresh"] if name == "feature-pipeline" else []}, headers=hdr(ds_user))
    c.post(f"{W}/schedules", json={"name": "quarterly-audit-export", "kind": "etl", "run_at": (now + dt.timedelta(days=5, hours=3)).isoformat(),
                                   "target": "audit-export", "cluster_id": clusters.get("dev-cluster"), "timeout_minutes": 30}, headers=hdr(ds_user))
    c.post(f"{W}/schedules", json={"name": "forecast-backfill", "kind": "training", "cron": "0 3 * * *", "target": "train-forecast",
                                   "cluster_id": clusters.get("train-gpu-cluster"), "status": "draft"}, headers=hdr(ds_user))
    with Session() as s:
        people = [users[u] for u in ("local:abhishek.kumar", "local:ravi.sharma", "local:monu.kapoor")]
        for name, kind, cron, target, cl, timeout, status, recs in defs:
            sc = s.scalar(select(JobSchedule).where(JobSchedule.workspace_id == ws_id, JobSchedule.name == name))
            if sc is None:
                continue
            sc.created_at = now - dt.timedelta(days=40)
            sc.created_by = people[len(name) % len(people)]
            end = now - dt.timedelta(days=3) if status == "paused" else now
            times = fires(cron, now - dt.timedelta(days=14), end, cap=200)
            skip = {len(times) - 9, len(times) - 21} if name == "batch-inference-users" else set()   # two missed runs
            for i, t in enumerate(times):
                if i in skip:
                    continue
                late = rng.random() < 0.03
                st = t + dt.timedelta(seconds=float(rng.uniform(5, 150) + (600 if late else 0)))
                dur = dt.timedelta(minutes=float(timeout * rng.uniform(0.18, 0.4)))
                fail = rng.random() < 0.04
                total = int(recs * rng.uniform(0.98, 1.02)) if recs else 0
                s.add(ComputeJob(workspace_id=ws_id, cluster_id=clusters.get(cl), name=target, kind=kind, schedule_id=sc.id,
                                 status="failed" if fail else "completed", progress=0.62 if fail else 1.0, records_total=total,
                                 records_done=int(total * (0.62 if fail else 1.0)), user_id=sc.created_by, created_at=t, started_at=st,
                                 finished_at=st + dur * (0.6 if fail else 1), cost_usd=round(float(rng.uniform(4, 40)), 2),
                                 error="ExecutorLostFailure: executor 3 exited (OOMKilled)" if fail else None,
                                 config={"scheduled_for": t.isoformat(), "timeout_minutes": timeout, "retries": 3, "dispatched_by": "scheduler"}))
            if times:
                sc.last_fired_at = times[-1]
        for sc in s.scalars(select(JobSchedule).where(JobSchedule.workspace_id == ws_id, JobSchedule.kind == "batch",
                                                      JobSchedule.name.in_(("daily-churn-score", "weekly-claim-risk")))):
            sc.created_at, sc.last_fired_at = now - dt.timedelta(hours=2), now - dt.timedelta(hours=2)
        s.commit()
        real = s.scalar(select(JobSchedule).where(JobSchedule.workspace_id == ws_id, JobSchedule.name == "daily-churn-score"))
        real_id = real.id if real else None
    if real_id:                                   # one real scheduled run: the Hub scores the dataset now
        run = ok(c.post(f"/api/schedules/{real_id}/action", json={"action": "run_now"}, headers=hdr(approver)))
        for _ in range(240):
            if ok(c.get(f"/api/compute/jobs/{run['job_id']}", headers=H))["status"] in ("completed", "failed"):
                break
            time.sleep(0.25)

    # ── Python environments (one captured from this machine) and container images ──
    log("Registering images and environments ...")
    envs = {"ds-env-3.11": ("ml_ds", "3.11", ["numpy==2.1.3", "pandas==2.2.3", "polars==1.17.1", "scikit-learn==1.5.2", "xgboost==2.1.3",
                                               "lightgbm==4.5.0", "matplotlib==3.9.3", "jupyterlab==4.3.3", "dataspoof-mlpilot==2.4.1"]),
            "genai-env": ("genai", "3.11", ["torch==2.5.1", "transformers==4.46.3", "accelerate==1.1.1", "peft==0.13.2", "datasets==3.1.0",
                                            "sentencepiece==0.2.0"]),
            "cv-env": ("computer_vision", "3.10", ["torch==2.5.1", "torchvision==0.20.1", "opencv-python-headless==4.10.0.84", "timm==1.0.12",
                                                   "albumentations==1.4.21", "pillow==11.0.0"]),
            "nlp-env": ("nlp", "3.11", ["spacy==3.8.2", "transformers==4.46.3", "sentence-transformers==3.3.1", "nltk==3.9.1", "torch==2.5.1"]),
            "timeseries-env": ("time_series", "3.10", ["statsmodels==0.14.4", "prophet==1.1.6", "sktime==0.34.0", "pandas==2.2.3"]),
            "rag-env": ("rag_llm", "3.11", ["langchain==0.3.9", "faiss-cpu==1.9.0", "sentence-transformers==3.3.1", "pypdf==5.1.0", "tiktoken==0.8.0"]),
            "inference-env": ("inference", "3.11", ["fastapi==0.115.6", "uvicorn==0.32.1", "onnxruntime==1.20.1", "numpy==2.1.3",
                                                    "dataspoof-mlpilot==2.4.1"]),
            "etl-env": ("etl", "3.10", ["pyspark==3.5.3", "pyarrow==18.1.0", "deltalake==0.22.3", "polars==1.17.1", "sqlalchemy==2.0.36"])}
    env_ids = {}
    for name, (kind, py, pk) in envs.items():
        r = c.post(f"{W}/environments", json={"name": name, "kind": kind, "python": py, "packages": pk}, headers=hdr(ds_user))
        if r.status_code == 201:
            env_ids[name] = r.json()["id"]
    r = c.post(f"{W}/environments", json={"name": "hub-runtime", "kind": "ml_ds", "capture": True,
                                          "description": "Captured from the Hub's own interpreter"}, headers=hdr(ds_user))
    if r.status_code == 201:
        env_ids["hub-runtime"] = r.json()["id"]
    reg = "registry.example.com/mlpilot"
    cuda = "nvidia/cuda:12.4.1-runtime-ubuntu22.04"
    imgs = [("mlpilot-train", "v2.1.0", "training", 8.4e9, cuda, ["linux/amd64", "linux/arm64"], ["PyTorch 2.5.1", "CUDA 12.4", "Python 3.11"],
             "ds-env-3.11", True, (0, 0, 0, 2), "Training image with PyTorch, CUDA, and common ML libraries."),
            ("mlpilot-infer", "v1.7.0", "inference", 3.2e9, "python:3.11-slim", ["linux/amd64"], ["ONNX Runtime 1.20", "FastAPI"],
             "inference-env", True, (0, 0, 1, 3), "Serving image for model endpoints."),
            ("mlpilot-automl", "v1.3.0", "automl", 6.1e9, "python:3.11-slim", ["linux/amd64"], ["XGBoost", "LightGBM", "scikit-learn"],
             "ds-env-3.11", False, (0, 2, 4, 6), "AutoML search workers."),
            ("data-prep", "v1.2.4", "etl", 2.8e9, "apache/spark:3.5.3", ["linux/amd64"], ["Spark 3.5", "Delta Lake"], "etl-env", False,
             (0, 1, 2, 5), "Feature preparation and ETL."),
            ("pytorch", "2.5.1-cuda12.4", "base", 10.8e9, None, ["linux/amd64"], ["PyTorch 2.5.1", "CUDA 12.4"], None, True, (0, 0, 0, 1), None),
            ("tensorflow", "2.17.0-gpu", "base", 9.6e9, None, ["linux/amd64"], ["TensorFlow 2.17", "CUDA 12.3"], None, True, (0, 0, 2, 4), None),
            ("xgboost", "2.0.3", "base", 1.2e9, None, ["linux/amd64", "linux/arm64"], ["XGBoost 2.0"], None, True, (0, 0, 0, 0), None),
            ("python", "3.11-slim", "base", 4.12e8, None, ["linux/amd64", "linux/arm64"], ["Python 3.11"], None, True, (0, 0, 0, 1), None),
            ("genai-serve", "v0.4.0", "custom", 7.3e9, cuda, ["linux/amd64"], ["PyTorch 2.5.1", "Transformers 4.46"], "genai-env", False, None,
             "LLM fine-tuning and serving (not scanned yet).")]
    image_ids = {}
    for name, tag, kind, size, base, arch, fw, env, signed, scan, desc in imgs:
        r = c.post(f"{W}/images", json={"name": name, "tag": tag, "kind": kind, "registry": reg, "size_bytes": int(size), "base_image": base,
                                        "architectures": arch, "frameworks": fw, "environment_id": env_ids.get(env or ""), "signed": signed,
                                        "description": desc, "digest": f"sha256:{rng.bytes(32).hex()}"}, headers=hdr(ds_user))
        if r.status_code == 201:
            image_ids[name] = r.json()["id"]
            if scan:
                ok(c.put(f"/api/images/{image_ids[name]}/scan", json={"scanner": "trivy (CI)", "counts": dict(zip(("critical", "high", "medium", "low"), scan))},
                         headers=hdr(ds_user)))
    with Session() as s:
        for i, (name, iid) in enumerate(image_ids.items()):
            im = s.get(ContainerImage, iid)
            im.created_at = im.updated_at = now - dt.timedelta(days=float(1 + i * 1.3), hours=float(rng.uniform(0, 12)))
            im.created_by = users[("local:abhishek.kumar", "local:ravi.sharma", "local:monu.kapoor")[i % 3]]
            for dday in range(14, 0, -1):
                ts = now - dt.timedelta(days=dday - 1, hours=float(rng.uniform(0.5, 8)))
                s.add(MetricPoint(workspace_id=ws_id, entity=f"image:{iid}", name="pulls",
                                  value=float(rng.poisson((40 if im.kind == "base" else 25) * (1 + 0.05 * (14 - dday)))), ts=ts))
                if rng.random() < (0.5 if im.kind != "base" else 0.1):
                    s.add(MetricPoint(workspace_id=ws_id, entity=f"image:{iid}", name="builds", value=1.0, ts=ts))
        for i, eid in enumerate(env_ids.values()):
            e = s.get(PythonEnv, eid)
            e.created_at = e.updated_at = now - dt.timedelta(days=float(1 + i), hours=float(rng.uniform(0, 12)))
        s.commit()

    # ── governance: risk classes, a pipeline, a workspace policy and a refused promotion ──
    log("Classifying risk and setting the workspace policy ...")
    for model, ver, risk in (("customer_churn_xgb", 3, "medium"), ("claims_risk", 1, "high"), ("churn_lgbm", 1, "low")):
        c.put(f"{W}/models/{model}/versions/{ver}/risk", json={"risk": risk, "note": "model risk review"}, headers=hdr(approver))
    for name, ds_key in (("churn-training-pipeline", "transactions_raw"), ("claims-scoring-pipeline", "claims_curated")):
        c.post(f"{W}/workflows", json={"name": name, "goal": {"name": name, "target": "churn" if "churn" in name else "high_risk", "data": None},
                                       "dataset_id": ids[ds_key]}, headers=hdr(ds_user))
    vers = ok(c.get(f"{W}/models/customer_churn_xgb/versions", headers=H))
    auc = {v["version"]: (v["metrics"] or {}).get("roc_auc") for v in vers}
    if auc.get(1) and auc.get(3):
        floor = round((auc[1] + auc[3]) / 2, 3)          # v1 falls below it, the production v3 clears it
        ok(c.put(f"{W}/policy", json={"policy": {"min_metrics": {"roc_auc": floor}, "require_risk_review": True}}, headers=H))
        c.post(f"{W}/models/customer_churn_xgb/versions/1/transitions", json={"stage": "production", "reason": "try the first model"},
               headers=hdr(ds_user))                       # refused by the policy gate: recorded in the audit log
    current = ok(c.get(f"{W}/console/governance", headers=H))["kpis"]["compliance_pct"]   # also stores today's snapshot
    with Session() as s:                                   # the two weeks before it, ending at today's real value
        for dday in range(14, 0, -1):
            s.add(MetricPoint(workspace_id=ws_id, entity="governance", name="compliance_pct", ts=now - dt.timedelta(days=dday),
                              value=float(np.clip((current or 100) - 0.6 * dday + rng.normal(0, 1.2), 0, 100))))
        s.commit()


def _seed_workspace(c, W, hdr, ok, Session, ws_id, clusters, ids, ref, ds_user, log):
    """A real deep-learning training (FT-Transformer on the churn data, with its epoch history, artifacts
    and job record) and a starter notebook, for the Workspace and Experiments screens."""
    try:
        import mlpilot.dl as dl
    except ImportError:
        return
    try:
        import torch  # noqa: F401
    except ImportError:
        log("PyTorch isn't installed: skipping the deep-learning demo")
        return
    from .db import ComputeJob, utcnow
    from .storage import tar_directory
    log("Training a deep-learning model (FT-Transformer) ...")
    data = ref.drop("customer_id")
    spec = dl.TrainSpec.build(architecture="ft_transformer", epochs=12, patience=4, lr=2e-3, batch_size=128, device="cpu", target="churn",
                              name="churn_ft_transformer")
    run = ok(c.post(f"{W}/runs", json={"experiment": "deep-learning", "name": "churn ft-transformer", "tags": {"source": "training-job"},
                                       "params": {"architecture": "ft_transformer", "epochs": 12, "lr": 2e-3, "batch_size": 128, "patience": 4}},
                    headers=hdr(ds_user)))
    t0 = utcnow()
    res = dl.train(data, spec, callbacks=[lambda row: c.post(f"/api/runs/{run['id']}/metrics", json={"step": row["epoch"], "metrics": row},
                                                              headers=hdr(ds_user))])
    t1 = utcnow()
    with tempfile.TemporaryDirectory() as tmp:
        blob = tar_directory(res.model.save(Path(tmp) / "model"))
    v = ok(c.post(f"{W}/models/churn_ft_transformer/versions", files={"artifact": ("model.tar.gz", blob, "application/gzip")},
                  data={"description": "FT-Transformer (mlpilot.dl)", "metrics": json.dumps(res.metrics), "run_id": run["id"]}, headers=hdr(ds_user)))
    for name, content in (("train_manifest.json", json.dumps(res.manifest, indent=2, default=str)), ("history.json", json.dumps(res.history, default=str))):
        c.post(f"/api/runs/{run['id']}/artifacts", params={"name": name}, content=content.encode(), headers=hdr(ds_user))
    with Session() as s:
        from .db import User
        from sqlalchemy import select
        uid = s.scalar(select(User).where(User.subject == ds_user)).id
        job = ComputeJob(workspace_id=ws_id, cluster_id=clusters.get("local"), name="churn-ft-transformer", kind="training", status="completed",
                         progress=1.0, user_id=uid, created_at=t0, started_at=t0, finished_at=t1, records_total=data.height, records_done=data.height,
                         input_uri="dataset:transactions_raw:v1", output_uri=f"model:churn_ft_transformer:v{v['version']}",
                         config={"spec": spec.to_dict(), "dataset_id": ids["transactions_raw"], "target": "churn", "run_id": run["id"],
                                 "register_as": "churn_ft_transformer", "experiment": "deep-learning", "worker": "hub",
                                 "logs": [f"epoch {r['epoch'] + 1}/12: val_loss={r['val_loss']:.4f}" for r in res.history]})
        s.add(job)
        s.commit()
        job_id = job.id
    ok(c.patch(f"/api/runs/{run['id']}", json={"metrics": res.metrics, "status": "finished", "tags": {"job_id": job_id, "device": res.device},
                                                "datasets": [{"id": ids["transactions_raw"], "name": "transactions_raw", "version": 1}]},
               headers=hdr(ds_user)))
    log(f"  churn_ft_transformer v{v['version']}: auc {res.metrics.get('auc', 0):.4f} in {res.seconds:.0f}s")
    nb = ok(c.post(f"{W}/notebooks", json={"name": "Churn exploration", "experiment": "churn-notebooks", "dataset_id": ids["transactions_raw"]},
                   headers=hdr(ds_user)))
    cells = nb["content"]["cells"] + [
        {"cell_type": "markdown", "metadata": {}, "source": "## Segments and a quick model\nRun the cells, then open the run in **Experiments**."},
        {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
         "source": "hub.sql(ws, 'select segment, count(*) as customers, avg(churn) as churn_rate from transactions_raw group by 1 order by 3 desc')"},
        {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
         "source": "import mlpilot.dl as dl\n\nwith hub.run(ws, name='notebook mlp', params={'epochs': 8}) as run:\n"
                   "    res = dl.train(df.drop('customer_id'), target='churn', architecture='mlp', epochs=8, device='cpu',\n"
                   "                   callbacks=[lambda row: run.log(metrics=row, step=row['epoch'])])\n"
                   "    run.log(metrics=res.metrics)\nres"}]
    ok(c.put(f"/api/notebooks/{nb['id']}", json={"content": {**nb["content"], "cells": cells}}, headers=hdr(ds_user)))
