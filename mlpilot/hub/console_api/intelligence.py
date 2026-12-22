"""Compute and business intelligence in the Hub: goal-driven execution, estimates before a job runs,
where the money goes (and where it's wasted), and what a model is worth.

* **Goals** (``POST /api/workspaces/{ws}/goals``): a dataset, a target, a metric threshold, a budget and a
  time limit. :func:`mlpilot.mci.plan_goal` pilots candidate plans in the Hub and predicts quality, time,
  cost and memory for each; ``POST /api/compute/jobs/{id}/approve`` runs the chosen plan as a real job and
  the Goals screen shows the prediction next to the result.
* **Allocations** (``POST /api/workspaces/{ws}/allocations``): a dataset, a target, a budget and what a
  point of the metric is worth. :func:`mlpilot.mci.allocate` spends the budget one computation at a time
  where it is expected to pay most, and stops when nothing is worth its cost. Its ledger is the
  workspace's past allocations, so predictions improve with use. Approving ``best`` registers the model the
  allocation chose (saved in AutoML's format, with its tuned settings and kept steps); ``automl`` retrains
  the winning model families with AutoML instead.
* **Estimates** (``POST /api/workspaces/{ws}/training-jobs/estimate``): time per epoch, peak memory,
  out-of-memory risk, the largest batch that fits, and cost, measured with a few real steps on a sample.
* **Costs** (``GET /api/workspaces/{ws}/console/costs``): spend by project, user, experiment, cluster or
  job type; idle clusters (running, under 10% CPU and no jobs for a day) with the money they waste;
  over-sized clusters with a node count that would do; and the month's projected spend.
* **Business value** (``PUT /api/workspaces/{ws}/models/{name}/business``, ``GET .../value``): the value
  of a correct positive and the cost of each error turn the model's confusion matrix (holdout, then live
  precision / recall when monitoring reports them) into money per day; a drop becomes money lost per day,
  and retraining is advised when it pays back within the horizon you set.
"""

from __future__ import annotations

import datetime as dt
import io
import math
import threading
from collections import Counter, defaultdict

from fastapi import Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import (
    BusinessCase,
    ComputeCluster,
    ComputeJob,
    Dataset,
    Deployment,
    ModelVersion,
    Project,
    Run,
    User,
    Workspace,
    utcnow,
)
from ..security import AuthError, audit
from .common import aware, iso, person, points, window


class GoalIn(BaseModel):
    name: str = Field(default="goal", min_length=1, max_length=100,
                      pattern=r"^[^\x00-\x1f<>]+$")      # a label: no control characters or markup
    dataset_id: str
    target: str = Field(min_length=1, max_length=200)
    metric: str = Field(default="auto", pattern="^(auto|auc|accuracy|f1|r2|rmse|mae)$")
    threshold: float | None = None
    budget_usd: float | None = Field(default=None, ge=0)
    time_limit_s: float | None = Field(default=None, gt=0)
    pilot_seconds: float = Field(default=60.0, ge=5, le=1800)


_FAMILIES = ("linear", "hist_gradient_boosting", "random_forest", "extra_trees", "lightgbm", "xgboost")


class AllocateIn(BaseModel):
    name: str = Field(default="allocation", min_length=1, max_length=100, pattern=r"^[^\x00-\x1f<>]+$")
    dataset_id: str
    target: str = Field(min_length=1, max_length=200)
    metric: str = Field(default="auto", pattern="^(auto|auc|accuracy|f1|r2|rmse|mae)$")
    budget_usd: float | None = Field(default=None, gt=0, le=10_000)
    time_limit_s: float | None = Field(default=None, gt=0, le=7 * 86400)
    usd_per_point: float | None = Field(default=None, ge=0)     # what +1.0 of the metric is worth
    usd_per_hour: float | None = Field(default=None, ge=0)      # default: the Hub machine's list price
    families: list[str] | None = Field(default=None, max_length=len(_FAMILIES))


class ApproveIn(BaseModel):
    plan: str
    register_as: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")


class EstimateIn(BaseModel):
    dataset_id: str
    target: str
    spec: dict = Field(default_factory=dict)
    cluster_id: str | None = None
    sample_rows: int = Field(default=5000, ge=200, le=100_000)


class BusinessIn(BaseModel):
    currency: str = Field(default="USD", max_length=8)
    value_true_positive: float = 0.0          # e.g. a churner kept by a retention offer
    cost_false_positive: float = 0.0          # e.g. an offer given to someone who'd have stayed
    cost_false_negative: float = 0.0          # e.g. a churner missed
    value_true_negative: float = 0.0
    predictions_per_day: float | None = Field(default=None, ge=0)   # default: the deployment's request rate
    horizon_days: int = Field(default=30, ge=1, le=365)             # retraining must pay back within this


_METRIC_KEYS = {"auc": ("auc", "roc_auc", "test_roc_auc"), "accuracy": ("accuracy",), "f1": ("f1", "f1_macro"), "r2": ("r2",),
                "rmse": ("rmse",), "mae": ("mae",)}


def _actual(metrics: dict, metric: str):
    for k in _METRIC_KEYS.get(metric, (metric,)):
        if isinstance((metrics or {}).get(k), (int, float)):
            return float(metrics[k])
    return None


def value_per_prediction(cm, case: dict) -> dict:
    """Expected value of one prediction from a 2x2 confusion matrix [[tn, fp], [fn, tp]]."""
    (tn, fp), (fn, tp) = cm
    n = max(1, tn + fp + fn + tp)
    v = (tp * case.get("value_true_positive", 0) + tn * case.get("value_true_negative", 0)
         - fp * case.get("cost_false_positive", 0) - fn * case.get("cost_false_negative", 0)) / n
    return {"value": v, "tp_rate": tp / n, "fp_rate": fp / n, "fn_rate": fn / n, "tn_rate": tn / n, "positive_rate": (tp + fn) / n}


def cm_from_rates(precision: float, recall: float, positive_rate: float) -> list:
    """A per-prediction confusion matrix (fractions) from precision, recall and the base rate."""
    tp = recall * positive_rate
    fn = positive_rate - tp
    fp = tp * (1 - precision) / precision if precision > 0 else 0.0
    tn = max(0.0, 1 - tp - fn - fp)
    return [[tn, fp], [fn, tp]]


def add_intelligence_routes(app, d):
    db, current_user, workspace, authorize, store, Session = d.db, d.current_user, d.workspace, d.authorize, d.store, d.Session

    def frame(ds: Dataset, limit: int | None = None):
        import polars as pl
        if ds.external:
            from ...bigdata import open_dataset
            return open_dataset(ds.artifact_uri).sample(limit or 200_000)
        df = pl.read_parquet(io.BytesIO(store.get(ds.artifact_uri)))
        return df.head(limit) if limit else df

    def ds_row(session, ws, dataset_id: str) -> Dataset:
        ds = session.get(Dataset, dataset_id)
        if ds is None or ds.workspace_id != ws.id:
            raise AuthError(404, "Dataset not found")
        return ds

    # ── goals ───────────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/goals", status_code=202)
    def create_goal(ws_name: str, body: GoalIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        ds = ds_row(session, ws, body.dataset_id)
        if body.target not in (ds.schema or {}):
            raise AuthError(422, f"{ds.name} has no column {body.target!r}")
        goal = body.model_dump()
        job = ComputeJob(workspace_id=ws.id, name=f"plan: {body.name}"[:150], kind="plan", status="running", user_id=user.id, started_at=utcnow(),
                         input_uri=f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows,
                         description=f"Plans for {body.metric} {'>=' if body.metric not in ('rmse', 'mae') else '<='} {body.threshold} on {body.target}",
                         config={"goal": goal, "worker": "hub", "logs": [], "lease_until": _lease()})
        session.add(job)
        session.flush()
        audit(session, user.email or user.subject, "goal.planned", workspace=ws.name, target=body.name, details={k: goal[k] for k in
              ("target", "metric", "threshold", "budget_usd", "time_limit_s")})
        session.commit()
        jid = job.id

        def work():
            from ...mci import Goal, plan_goal
            lines: list[str] = []

            def log(msg):
                lines.append(f"{iso(utcnow())} {msg}")
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    j.config = {**(j.config or {}), "logs": lines[-200:], "lease_until": _lease()}
                    s.commit()
            try:
                with Session() as s:
                    df = frame(s.get(Dataset, body.dataset_id))
                g = Goal(target=body.target, metric=body.metric, threshold=body.threshold, budget_usd=body.budget_usd,
                         time_limit_s=body.time_limit_s, pilot_seconds=body.pilot_seconds)
                ps = plan_goal(df, g, log=log)
                out = ps.to_dict()
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    j.status, j.finished_at, j.progress = "completed", utcnow(), 1.0
                    j.config = {**(j.config or {}), "plans": _clean(out), "summary": ps.summary()}
                    s.commit()
            except Exception as exc:  # noqa: BLE001
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    j.status, j.finished_at, j.error = "failed", utcnow(), f"{type(exc).__name__}: {exc}"[:2000]
                    s.commit()
        threading.Thread(target=work, daemon=True, name=f"plan-{jid[:8]}").start()
        return {"id": jid, "status": "running"}

    @app.post("/api/compute/jobs/{job_id}/approve", status_code=202)
    def approve_plan(job_id: str, body: ApproveIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ...dl.spec import TrainSpec
        j = session.get(ComputeJob, job_id)
        if j is None or j.kind not in ("plan", "allocate"):
            raise AuthError(404, "Plan not found")
        ws = session.get(Workspace, j.workspace_id)
        authorize(session, user, ws, "data_scientist")
        cfg = j.config or {}
        if j.kind == "allocate":
            rec = cfg.get("recommend")
            if body.plan not in ("best", "automl") or not rec:
                raise AuthError(404, "Approve plan 'best' (register the chosen model) or 'automl' (retrain it with AutoML)" if rec else
                                "No model to register" + (" (the allocation hasn't finished)" if j.status == "running" else ": nothing beat the baseline"))
            if body.plan == "best":
                return register_allocated(session, ws, user, j, rec, body.register_as)
            goal = {"dataset_id": cfg["request"]["dataset_id"], "target": cfg["request"]["target"], "threshold": None}
            p = {"name": "automl", "engine": "automl", "config": {"include": rec["include"], "time_budget": rec["time_budget"]},
                 "expected_metric": rec["expected"]["range"], "expected_seconds": rec["time_budget"], "expected_cost_usd": None}
            metric = rec["expected"]["metric"]
        else:
            plans = (cfg.get("plans") or {}).get("plans") or []
            p = next((x for x in plans if x["name"] == body.plan), None)
            if p is None:
                raise AuthError(404, f"No plan {body.plan!r}" + ("" if plans else " (planning hasn't finished)"))
            goal = cfg["goal"]
            metric = cfg["plans"]["metric"]
        ds = ds_row(session, ws, goal["dataset_id"])
        expected = {"metric": metric, "range": p["expected_metric"], "seconds": p["expected_seconds"], "cost_usd": p["expected_cost_usd"],
                    "plan": p["name"], "goal_job": j.id, "threshold": goal.get("threshold")}
        model_name = body.register_as or (f"{goal['target']}-{p['name'] if j.kind == 'plan' else 'allocated'}").replace("_", "-")[:100]
        base = d.base_of(request)
        if p["engine"] == "dl":
            c = dict(p["config"])
            spec = TrainSpec.build({"architecture": c.pop("architecture")}, target=goal["target"], device=c.pop("device"), **c)
            out = d.start_training(session, ws, user, ds, spec, None, name=f"goal-{p['name']}", experiment="goals", register_as=model_name,
                                   description=f"Plan {p['name']} of {j.name}", base_url=base, target=goal["target"],
                                   extra={"expected": expected})
            jid = out["id"]
        else:
            run = Run(workspace_id=ws.id, experiment="goals", name=f"goal-{p['name']}", created_by=user.id,
                      params={"plan": p["name"], "include": p["config"].get("include"), "time_budget": p["config"].get("time_budget")}, metrics={},
                      tags={"source": "goal", "goal_job": j.id, "dataset": f"{ds.name}:v{ds.version}"},
                      datasets=[{"id": ds.id, "name": ds.name, "version": ds.version, "fingerprint": ds.fingerprint}])
            session.add(run)
            session.flush()
            job = ComputeJob(workspace_id=ws.id, name=f"goal-{p['name']}", kind="automl", status="queued", model_name=model_name, user_id=user.id,
                             input_uri=f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows, description=f"Plan {p['name']} of {j.name}",
                             config={"dataset_id": ds.id, "target": goal["target"], "model_name": model_name, "run_id": run.id,
                                     "include": p["config"].get("include"), "time_budget": p["config"].get("time_budget", 60),
                                     "expected": expected, "logs": []})
            session.add(job)
            session.flush()
            run.tags = {**run.tags, "job_id": job.id}
            d.launch(session, user, job, None, base)
            jid = job.id
        sj = session.get(ComputeJob, j.id)
        sj.config = {**(sj.config or {}), "executions": [*(sj.config or {}).get("executions", []), {"plan": p["name"], "job_id": jid}]}
        audit(session, user.email or user.subject, "goal.approved", workspace=ws.name, target=j.name, details={"plan": p["name"], "job": jid})
        return {"id": jid, "plan": p["name"], "model": model_name}

    @app.get("/api/workspaces/{ws_name}/console/goals")
    def goals_view(ws_name: str, selected: str | None = None, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.kind == "plan")
                                    .order_by(ComputeJob.created_at.desc()).limit(50)))
        sel = next((x for x in jobs if x.id == selected), jobs[0] if jobs else None)
        detail = None
        if sel is not None:
            cfg = sel.config or {}
            execs = executions_of(session, cfg)
            detail = {"id": sel.id, "name": sel.name, "status": sel.status, "error": sel.error, "goal": cfg.get("goal"), "plans": cfg.get("plans"),
                      "logs": cfg.get("logs", [])[-30:], "executions": execs, "created_at": iso(sel.created_at), "user": person(session, sel.user_id)}
        return {"goals": [{"id": x.id, "name": x.name, "status": x.status, "created_at": iso(x.created_at),
                           "recommended": ((x.config or {}).get("plans") or {}).get("recommended")} for x in jobs], "selected": detail}

    def executions_of(session, cfg: dict) -> list:
        """Every approved plan's job, with what was predicted next to what happened."""
        execs = []
        for e in cfg.get("executions", []):
            ej = session.get(ComputeJob, e["job_id"])
            if ej is None:
                continue
            ecfg = ej.config or {}
            run = session.get(Run, ecfg.get("run_id")) if ecfg.get("run_id") else None
            exp = ecfg.get("expected") or {}
            act = _actual(run.metrics if run else {}, exp.get("metric", "auc")) if run else None
            secs = (aware(ej.finished_at) - aware(ej.started_at)).total_seconds() if ej.finished_at and ej.started_at else None
            lo, hi = (exp.get("range") or [None, None])[:2]
            execs.append({"plan": e["plan"], "job_id": ej.id, "status": ej.status, "error": (ej.error or "")[:400] or None,
                          "expected": exp, "actual_metric": act, "actual_seconds": secs, "actual_cost_usd": ej.cost_usd,
                          "within_range": (lo <= act <= hi) if act is not None and lo is not None else None,
                          "off_by": (round(lo - act if act < lo else act - hi if act > hi else 0.0, 4)
                                     if act is not None and lo is not None else None),
                          "met_goal": (act >= exp["threshold"] if exp.get("metric") not in ("rmse", "mae") else act <= exp["threshold"])
                          if act is not None and exp.get("threshold") is not None else None, "output": ej.output_uri,
                          "run_id": run.id if run else None, "model": ej.model_name})
        return execs

    # ── allocations: value of computation ───────────────────────────────────
    def register_allocated(session, ws, user, j, rec: dict, register_as: str | None) -> dict:
        """Register the model an allocation chose, from the artifact it saved: no retraining."""
        import json as _json
        import tarfile

        from sqlalchemy import func

        from ..db import ModelVersion
        from ..storage import sha256
        art = rec.get("artifact")
        if not art:
            raise AuthError(409, f"This allocation's model can't be registered as is ({rec.get('artifact_problem') or 'not saved'}); "
                                 "approve 'automl' to retrain it with AutoML")
        cfg = dict(j.config or {})
        target = cfg["request"]["target"]
        name = register_as or f"{target}-allocated".replace("_", "-")[:100]
        blob = store.get(art["uri"])
        if sha256(blob) != art["sha256"]:
            raise AuthError(409, "The saved model doesn't match its checksum; re-run the allocation")
        d.check_quota(session, ws.org_id, "max_model_versions")
        d.check_quota(session, ws.org_id, "max_storage_bytes", len(blob))
        metric = rec["expected"]["metric"]
        long = {"auc": "roc_auc", "f1": "f1_macro"}.get(metric, metric)
        run = Run(workspace_id=ws.id, experiment="allocations", name=f"allocation-{j.id[:8]}", status="finished", created_by=user.id,
                  params={"best": rec.get("best"), "kept_steps": rec.get("kept_steps"), "budget_usd": cfg["request"].get("budget_usd")},
                  metrics={f"test_{long}": rec.get("test"), f"validation_{long}": rec.get("validation"), "cost_usd": j.cost_usd},
                  tags={"source": "allocation", "allocation_job": j.id}, ended_at=utcnow())
        session.add(run)
        session.flush()
        latest = session.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.workspace_id == ws.id,
                                                                            ModelVersion.model_name == name)) or 0
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:            # read the manifest only: never unpickle on the server
            manifest = _json.loads(tar.extractfile("manifest.json").read())
        mv = ModelVersion(workspace_id=ws.id, model_name=name, version=latest + 1, stage="dev", task=manifest["task"]["task"],
                          target=target, metrics={f"test_{long}": rec.get("test")}, run_id=run.id,
                          description=f"Chosen by allocation {j.name.replace('allocate: ', '')!r}: {rec.get('best')}",
                          artifact_uri=store.put(blob, ws.id, name, f"v{latest + 1}.tar.gz"), artifact_sha256=art["sha256"],
                          model_sha256=manifest.get("model_sha256"), signed=False, created_by=user.id, artifact_bytes=len(blob))
        session.add(mv)
        session.flush()
        d.meter(session, ws.org_id, "model_versions")
        d.meter(session, ws.org_id, "storage_bytes", len(blob))
        audit(session, user.email or user.subject, "model.registered", workspace=ws.name, target=f"{name}:v{mv.version}",
              details={"sha256": art["sha256"], "allocation_job": j.id, "run_id": run.id})
        j.config = {**cfg, "registered": [*cfg.get("registered", []), {"model": name, "version": mv.version, "test": rec.get("test"),
                                                                       "metric": metric, "at": iso(utcnow()), "run_id": run.id}]}
        return {"id": None, "plan": "best", "model": name, "version": mv.version}

    def workspace_ledger(session, ws_id: str, limit: int = 3000) -> list:
        """The workspace's past allocation decisions, newest jobs first: the ledger a new allocation learns from."""
        out: list = []
        for pj in session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws_id, ComputeJob.kind == "allocate",
                                                           ComputeJob.status == "completed").order_by(ComputeJob.created_at.desc()).limit(200)):
            out.extend((pj.config or {}).get("ledger") or [])
            if len(out) >= limit:
                break
        return out[:limit]

    @app.post("/api/workspaces/{ws_name}/allocations", status_code=202)
    def create_allocation(ws_name: str, body: AllocateIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        ds = ds_row(session, ws, body.dataset_id)
        if body.target not in (ds.schema or {}):
            raise AuthError(422, f"{ds.name} has no column {body.target!r}")
        if body.budget_usd is None and body.time_limit_s is None:
            raise AuthError(422, "Give a budget (USD) or a time limit: the allocator spends against a limit")
        bad = [f for f in body.families or [] if f not in _FAMILIES]
        if bad:
            raise AuthError(422, f"Unknown model families {bad}; choose from {list(_FAMILIES)}")
        req = body.model_dump()
        limit = (f"${body.budget_usd:g}" if body.budget_usd is not None else "") + \
            (" / " if body.budget_usd is not None and body.time_limit_s is not None else "") + \
            (f"{body.time_limit_s / 60:g} min" if body.time_limit_s is not None else "")
        job = ComputeJob(workspace_id=ws.id, name=f"allocate: {body.name}"[:150], kind="allocate", status="running", user_id=user.id,
                         started_at=utcnow(), input_uri=f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows,
                         description=f"Up to {limit} of compute on {body.target}, where it pays",
                         config={"request": req, "worker": "hub", "logs": [], "decisions": [], "lease_until": _lease()})
        session.add(job)
        session.flush()
        audit(session, user.email or user.subject, "allocation.started", workspace=ws.name, target=body.name,
              details={k: req[k] for k in ("target", "metric", "budget_usd", "time_limit_s", "usd_per_point")})
        session.commit()
        jid, ws_id = job.id, ws.id

        def work():
            from ...mci import ComputeLedger, Utility, allocate
            lines: list[str] = []
            decided: list = []

            def save(**kw):
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    for k in ("progress", "cost_usd"):
                        if k in kw:
                            setattr(j, k, kw.pop(k))
                    j.config = {**(j.config or {}), **kw, "lease_until": _lease()}
                    s.commit()

            def log(msg):
                lines.append(f"{iso(utcnow())} {msg}")
                save(logs=lines[-200:])

            def on_decision(dec, spent):
                decided.append(_clean(dec.to_dict()))
                frac = spent / body.budget_usd if body.budget_usd else 0.0
                save(decisions=decided, progress=min(0.99, frac), cost_usd=round(spent, 6))
            try:
                with Session() as s:
                    df = frame(s.get(Dataset, body.dataset_id))
                    past = workspace_ledger(s, ws_id)
                led = ComputeLedger.from_records(past)
                n0 = len(led)
                res = allocate(df, body.target, metric=body.metric, budget_usd=body.budget_usd, time_limit_s=body.time_limit_s,
                               utility=Utility(usd_per_point=body.usd_per_point, usd_per_hour=body.usd_per_hour),
                               families=body.families, ledger=led, log=log, on_decision=on_decision)
                out = _clean(res.to_dict())
                recommend = None
                if res.validation is not None:
                    lin = "logistic_regression" if res.task in ("binary", "multiclass") else "ridge"
                    lo, hi = sorted((res.validation, res.test))
                    pad = max(0.005, 0.01 * abs(res.test))
                    recommend = {"include": [lin if f == "linear" else f for f in res.families],
                                 "time_budget": round(min(1800.0, max(30.0, 3 * res.spent_seconds)), 1),
                                 "expected": {"metric": res.metric, "range": [round(lo - pad, 4), round(hi + pad, 4)]},
                                 "kept_steps": res.kept_steps, "best": res.best, "validation": res.validation, "test": res.test}
                    if res.exportable is None:              # keep the chosen model itself, to register without retraining
                        import tempfile

                        from ..storage import sha256, tar_directory
                        with tempfile.TemporaryDirectory() as tmp:
                            res.save(f"{tmp}/model")
                            blob = tar_directory(f"{tmp}/model")
                        recommend["artifact"] = {"uri": store.put(blob, ws_id, "_allocations", f"{jid}.tar.gz"),
                                                 "sha256": sha256(blob), "bytes": len(blob)}
                    else:
                        recommend["artifact_problem"] = res.exportable
                save(result=out, summary=res.summary(), decisions=out["decisions"], ledger=led.records()[n0:], recommend=recommend,
                     progress=1.0, cost_usd=round(res.spent_usd, 6))
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    j.status, j.finished_at = "completed", utcnow()
                    s.commit()
            except Exception as exc:  # noqa: BLE001
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    j.status, j.finished_at, j.error = "failed", utcnow(), f"{type(exc).__name__}: {exc}"[:2000]
                    s.commit()
        threading.Thread(target=work, daemon=True, name=f"allocate-{jid[:8]}").start()
        return {"id": jid, "status": "running"}

    @app.get("/api/workspaces/{ws_name}/console/allocations")
    def allocations_view(ws_name: str, selected: str | None = None, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ...mci import ComputeLedger
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.kind == "allocate")
                                    .order_by(ComputeJob.created_at.desc()).limit(50)))
        sel = next((x for x in jobs if x.id == selected), jobs[0] if jobs else None)
        detail = None
        if sel is not None:
            cfg = sel.config or {}
            detail = {"id": sel.id, "name": sel.name, "status": sel.status, "error": sel.error, "request": cfg.get("request"),
                      "decisions": cfg.get("decisions", []), "result": cfg.get("result"), "recommend": cfg.get("recommend"),
                      "logs": cfg.get("logs", [])[-30:], "executions": executions_of(session, cfg), "progress": sel.progress,
                      "registered": cfg.get("registered", []),
                      "cost_usd": sel.cost_usd, "created_at": iso(sel.created_at), "user": person(session, sel.user_id)}
        led = ComputeLedger.from_records(workspace_ledger(session, ws.id))
        return {"allocations": [{"id": x.id, "name": x.name, "status": x.status, "created_at": iso(x.created_at),
                                 "best": ((x.config or {}).get("result") or {}).get("best"),
                                 "test": ((x.config or {}).get("result") or {}).get("test"),
                                 "metric": ((x.config or {}).get("result") or {}).get("metric"), "cost_usd": x.cost_usd} for x in jobs],
                "selected": detail, "ledger": {**led.calibration(), "records": len(led)}}

    # ── estimates ───────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/training-jobs/estimate")
    def estimate_training(ws_name: str, body: EstimateIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ...dl.spec import TrainSpec
        from ...mci import estimate_training as est
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        ds = ds_row(session, ws, body.dataset_id)
        if body.target not in (ds.schema or {}):
            raise AuthError(422, f"{ds.name} has no column {body.target!r}")
        cl = session.get(ComputeCluster, body.cluster_id) if body.cluster_id else None
        try:
            spec = TrainSpec.build(body.spec, target=body.target)
        except TypeError as exc:
            raise AuthError(422, str(exc)) from None
        sample = frame(ds, body.sample_rows)
        price = None
        if cl is not None and cl.hourly_cost:
            gpus = int(spec.resources.gpus or 0)
            price = cl.hourly_cost * (min(1.0, gpus / cl.gpus) if gpus and cl.gpus else 1 / max(1, cl.nodes))
        local_device = "cpu" if (cl is not None and cl.backend != "local") else None    # measured here; a cluster's GPU differs
        try:
            e = est(sample, spec, device=local_device, hourly_price=price)
        except Exception as exc:  # noqa: BLE001 - a spec that can't run is the answer
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:1000]}
        scale = max(1.0, (ds.rows or sample.height) / max(1, sample.height))
        lo, hi = (x * scale for x in e.seconds_range)
        clo, chi = (x * scale for x in e.cost_range_usd)
        notes = list(e.assumptions) + ([f"measured on a {sample.height:,}-row sample and scaled to {ds.rows:,} rows"] if scale > 1 else [])
        if cl is not None and cl.backend != "local":
            notes.append(f"measured on the Hub's CPU; on {cl.name} ({cl.instance_type or cl.backend}) the time will differ")
        return {"ok": True, "parameters": e.parameters, "peak_gb": round(e.peak_bytes / 1024 ** 3, 3), "static_gb": round(e.static_bytes / 1024 ** 3, 3),
                "oom_risk": e.oom_risk, "max_batch_size": e.max_batch_size, "device": e.device, "seconds_per_epoch": round(e.seconds_per_epoch * scale, 2),
                "seconds_range": [round(lo, 1), round(hi, 1)], "cost_range_usd": [round(clo, 4), round(chi, 4)],
                "data_wait_share": e.data_wait_share, "assumptions": notes}

    # ── costs ───────────────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/costs")
    def costs(ws_name: str, days: int = 30, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 365))
        now, start, _ = window(days)
        jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.created_at >= start)))
        clusters = {c.id: c for c in session.scalars(select(ComputeCluster).where(ComputeCluster.workspace_id == ws.id))}
        projects = {p.id: p.name for p in session.scalars(select(Project).where(Project.workspace_id == ws.id))}
        runs_by_job: dict = {}
        for r in session.scalars(select(Run).where(Run.workspace_id == ws.id, Run.started_at >= start)):
            if (r.tags or {}).get("job_id"):
                runs_by_job[r.tags["job_id"]] = r
        groups: dict = {g: defaultdict(lambda: {"cost": 0.0, "jobs": 0, "gpu_hours": 0.0, "core_hours": 0.0})
                        for g in ("project", "user", "experiment", "cluster", "kind")}
        users: dict = {}
        for j in jobs:
            cfg = j.config or {}
            run = runs_by_job.get(j.id)
            keys = {"project": projects.get(cfg.get("project_id") or "", "(no project)"),
                    "user": (users.setdefault(j.user_id, (person(session, j.user_id) or {}).get("name", "?"))),
                    "experiment": (run.experiment if run else cfg.get("experiment")) or "(no experiment)",
                    "cluster": clusters[j.cluster_id].name if j.cluster_id in clusters else "Hub (local)", "kind": j.kind}
            for g, k in keys.items():
                row = groups[g][k]
                row["cost"] += j.cost_usd or 0
                row["jobs"] += 1
                row["gpu_hours"] += j.gpu_hours or 0
                row["core_hours"] += j.core_hours or 0
        total = sum(j.cost_usd or 0 for j in jobs)
        out_groups = {g: sorted(({"key": k, **{kk: round(vv, 2) if isinstance(vv, float) else vv for kk, vv in v.items()},
                                  "share": round(v["cost"] / total * 100, 1) if total else 0.0} for k, v in rows.items()), key=lambda r: -r["cost"])
                      for g, rows in groups.items()}
        # idle and over-sized clusters
        day_ago = now - dt.timedelta(days=1)
        week = points(session, ws.id, "cluster:*", ("cpu_pct",), now - dt.timedelta(days=7))
        by_cl: dict = defaultdict(list)
        for p in week:
            by_cl[p.entity.split(":", 1)[1]].append(p)
        recent_jobs = Counter(j.cluster_id for j in jobs if aware(j.created_at) >= day_ago or j.status in ("running", "queued", "paused"))
        idle, oversized = [], []
        for cid, c in clusters.items():
            if c.status != "running" or c.backend == "local":
                continue
            pts = by_cl.get(cid, [])
            last_day = [p.value for p in pts if aware(p.ts) >= day_ago]
            avg_day = sum(last_day) / len(last_day) if last_day else None
            if avg_day is not None and avg_day < 10 and not recent_jobs.get(cid):
                idle.append({"cluster": c.name, "id": cid, "cpu_avg_24h": round(avg_day, 1), "waste_per_day_usd": round(c.hourly_cost * 24, 2),
                             "advice": "stop it, or set autoscaling's minimum to 0 nodes"})
            vals = sorted(p.value for p in pts)
            if len(vals) >= 24 and c.nodes > 1:
                p95 = vals[int(0.95 * (len(vals) - 1))]
                if p95 < 40:
                    need = max(1, math.ceil(c.nodes * p95 / 65))      # keep p95 near 65% busy
                    if need < c.nodes:
                        oversized.append({"cluster": c.name, "id": cid, "nodes": c.nodes, "cpu_p95_7d": round(p95, 1), "suggested_nodes": need,
                                          "saving_per_day_usd": round(c.hourly_cost * (1 - need / c.nodes) * 24, 2)})
        daily = total / days
        return {"days": days, "total_usd": round(total, 2), "per_day_usd": round(daily, 2), "projected_month_usd": round(daily * 30, 2),
                "groups": out_groups, "idle": idle, "oversized": oversized,
                "waste_per_day_usd": round(sum(i["waste_per_day_usd"] for i in idle) + sum(o["saving_per_day_usd"] for o in oversized), 2),
                "jobs": len(jobs), "unattributed_share": next((r["share"] for r in out_groups["project"] if r["key"] == "(no project)"), 0.0)}

    # ── business value ──────────────────────────────────────────────────────
    def retrain_cost_of(session, ws, model_name: str, mv: ModelVersion) -> tuple[float | None, str | None]:
        """What retraining is likely to cost: the model's own last training job, else the job that produced
        the registered version, else the median of the workspace's recent training jobs."""
        train = (ComputeJob.workspace_id == ws.id, ComputeJob.kind.in_(("training", "automl")), ComputeJob.status == "completed",
                 ComputeJob.cost_usd > 0)
        own = session.scalar(select(ComputeJob).where(*train).where((ComputeJob.model_name == model_name) | (ComputeJob.name.like(f"%{model_name}%")))
                             .order_by(ComputeJob.finished_at.desc()).limit(1))
        if own is not None:
            return float(own.cost_usd), "from its last training job"
        run = session.get(Run, mv.run_id) if mv.run_id else None
        src = session.get(ComputeJob, (run.tags or {}).get("job_id")) if run is not None and (run.tags or {}).get("job_id") else None
        if src is not None and (src.cost_usd or 0) > 0:
            return float(src.cost_usd), "from the job that trained this version"
        recent = sorted(float(j.cost_usd) for j in session.scalars(select(ComputeJob).where(*train).order_by(ComputeJob.finished_at.desc()).limit(50)))
        if recent:
            return recent[len(recent) // 2], f"the median of the workspace's last {len(recent)} training jobs"
        return None, None

    @app.put("/api/workspaces/{ws_name}/models/{model_name}/business")
    def set_business(ws_name: str, model_name: str, body: BusinessIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        bc = session.scalar(select(BusinessCase).where(BusinessCase.workspace_id == ws.id, BusinessCase.model_name == model_name))
        if bc is None:
            bc = BusinessCase(workspace_id=ws.id, model_name=model_name)
            session.add(bc)
        bc.config, bc.updated_by, bc.updated_at = body.model_dump(), user.id, utcnow()
        audit(session, user.email or user.subject, "model.business_case_set", workspace=ws.name, target=model_name, details=body.model_dump())
        return {"model": model_name, **body.model_dump()}

    @app.get("/api/workspaces/{ws_name}/models/{model_name}/value")
    def model_value(ws_name: str, model_name: str, days: int = 14, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        bc = session.scalar(select(BusinessCase).where(BusinessCase.workspace_id == ws.id, BusinessCase.model_name == model_name))
        versions = list(session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name == model_name)
                                        .order_by(ModelVersion.version.desc())))
        if not versions:
            raise AuthError(404, "Model not found")
        mv = next((v for v in versions if v.stage == "production"), versions[0])
        if bc is None:
            return {"model": model_name, "version": mv.version, "configured": False,
                    "message": "Set what a correct positive is worth and what each error costs (PUT .../business) to see the model's value."}
        case = bc.config or {}
        cm = (mv.details or {}).get("confusion_matrix")
        if not (isinstance(cm, list) and len(cm) == 2 and all(len(r) == 2 for r in cm)):
            return {"model": model_name, "version": mv.version, "configured": True, "case": case,
                    "message": "Business value needs a binary classifier's confusion matrix (recorded with the model's details)."}
        base = value_per_prediction(cm, case)
        # volume: the business case, else the production deployment's requests per day
        now, start, _ = window(days)
        volume = case.get("predictions_per_day")
        vol_src = "business case"
        if not volume:
            dep = session.scalar(select(Deployment).where(Deployment.workspace_id == ws.id, Deployment.model_name == model_name,
                                                          Deployment.status.in_(("active", "canary"))).order_by(Deployment.created_at.desc()).limit(1))
            if dep is not None:
                req = points(session, ws.id, f"deployment:{dep.id}", "requests", now - dt.timedelta(days=7))
                if req:
                    volume = sum(p.value for p in req) / 7
                    vol_src = f"deployment {dep.name or dep.model_name} (last 7 days)"
        volume = float(volume or 0)
        # live quality from monitoring: precision / recall per day
        live = points(session, ws.id, f"model:{model_name}", ("precision", "recall"), start)
        by_day: dict = defaultdict(dict)
        for p in live:
            by_day[aware(p.ts).strftime("%Y-%m-%d")][p.name] = p.value
        series = []
        for day, m in sorted(by_day.items()):
            if "precision" in m and "recall" in m:
                v = value_per_prediction(cm_from_rates(m["precision"], m["recall"], base["positive_rate"]), case)["value"]
                series.append({"day": day, "value_per_prediction": round(v, 4), "value_per_day": round(v * volume, 2)})
        current = series[-1]["value_per_prediction"] if series else base["value"]
        loss_per_pred = max(0.0, base["value"] - current)
        loss_per_day = loss_per_pred * volume
        retrain_cost, cost_src = retrain_cost_of(session, ws, model_name, mv)
        horizon = int(case.get("horizon_days", 30))
        if loss_per_day <= 0:
            advice = "No measurable loss against the validated model: keep monitoring."
            action = "monitor"
        elif retrain_cost is None:
            advice = f"Losing ~{loss_per_day:,.2f} {case.get('currency', 'USD')}/day; no past training cost to compare with: retraining is likely worth it."
            action = "retrain"
        else:
            breakeven = retrain_cost / loss_per_day
            action = "retrain" if breakeven <= horizon else "monitor"
            advice = (f"Retraining (~{retrain_cost:,.2f} {case.get('currency', 'USD')}, {cost_src}) pays back in {_payback(breakeven)}"
                      + (f", within your {horizon}-day horizon: retrain." if action == "retrain" else f", beyond your {horizon}-day horizon: keep monitoring."))
        return {"model": model_name, "version": mv.version, "configured": True, "case": case, "currency": case.get("currency", "USD"),
                "baseline": {k: round(v, 5) for k, v in base.items()}, "volume_per_day": round(volume, 1), "volume_source": vol_src,
                "value_per_day": round(base["value"] * volume, 2), "current_value_per_day": round(current * volume, 2),
                "loss_per_day": round(loss_per_day, 2), "series": series, "retrain_cost_usd": retrain_cost, "retrain_cost_source": cost_src, "action": action, "advice": advice}

    @app.post("/api/workspaces/{ws_name}/models/{model_name}/retrain", status_code=202)
    def retrain_model(ws_name: str, model_name: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Retrain a registered model on the newest version of its training data (its training spec, or AutoML
        with the same algorithm) and register the result as a new version."""
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        out = d.retrain_model(session, ws, user, model_name, d.base_of(request), "retraining requested from the console")
        if out is None:
            raise AuthError(409, f"{model_name} can't be retrained here: it has no training job or recorded training dataset and target")
        return out


def _payback(days: float) -> str:
    hours = days * 24
    return f"{hours * 60:.0f} minutes" if hours < 1 else f"{hours:.1f} hours" if days < 1 else f"{days:.1f} days"


def _lease() -> str:
    """A Hub restart mid-plan leaves no thread behind: the lease lets recovery mark the plan failed."""
    from .workers import lease_seconds
    return iso(utcnow() + dt.timedelta(seconds=lease_seconds() * 3)) or ""


def _clean(o):
    """JSON-safe: NaN / inf become None (plans that couldn't run have no expected metric)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o

