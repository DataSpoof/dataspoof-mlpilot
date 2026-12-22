"""ZeroGPU in the Hub: plan and train on data larger than the machine's RAM, under a memory budget.

* ``POST /api/workspaces/{ws}/zerogpu/plans`` - a dataset, a target and a budget (``max_memory``, ``max_disk``,
  ``workers``, ``objective``, optionally an ``algorithm``). The Adaptive Compute Engine profiles the data, runs
  pilots and returns the 8 answers and every execution plan compared (peak RAM, SSD, time, quality, cost).
* ``POST /api/compute/jobs/{id}/zerogpu-fit`` - run one plan (default: the recommended one). When the requested
  algorithm does not fit, the plan carries a substitution proposal and the fit is refused until a user approves an
  alternative (``approve_substitution``): substitution is never silent, and the approver is recorded.
* ``GET /api/workspaces/{ws}/console/zerogpu`` - plans, fits, and predicted vs actual for each fit.

Datasets registered by URI (external) are streamed from their files; datasets stored in the Hub are read from the
artifact store (a file store is streamed too). Jobs run in the Hub process with a lease, like goal plans.
"""

from __future__ import annotations

import datetime as dt
import io
import threading

from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import ComputeJob, Dataset, Run, User, Workspace, utcnow
from ..security import AuthError, audit
from .common import iso, person

_PLANSETS: dict = {}            # job id -> PlanSet (this process): fits reuse the pilots instead of planning again
_SIZE = r"^\d+(\.\d+)?\s*(B|KB|MB|GB|TB)$"


class ZeroGPUPlanIn(BaseModel):
    dataset_id: str
    target: str | None = Field(default=None, max_length=200)
    algorithm: str = Field(default="auto", pattern=r"^[a-z_]{2,40}$")
    max_memory: str | None = Field(default=None, pattern=_SIZE)
    max_disk: str | None = Field(default=None, pattern=_SIZE)
    workers: int | None = Field(default=None, ge=1, le=256)
    objective: str = Field(default="balanced", pattern="^(balanced|accuracy|cost|speed)$")
    execution: str = Field(default="adaptive", pattern="^(adaptive|zerogpu|hybrid|distributed|in_memory|streaming|out_of_core)$")


class ZeroGPUFitIn(BaseModel):
    plan: str | None = Field(default=None, max_length=120)
    approve_substitution: str | None = Field(default=None, pattern=r"^[a-z_]{2,40}$")


def _remember(job_id: str, planset) -> None:
    """Keep the most recent plan sets only (each holds a profile, a featurizer and pilot results)."""
    _PLANSETS[job_id] = planset
    while len(_PLANSETS) > 16:
        _PLANSETS.pop(next(iter(_PLANSETS)))


def _lease() -> str:
    from .workers import lease_seconds
    return iso(utcnow() + dt.timedelta(seconds=lease_seconds() * 3)) or ""


def _clean(o):
    from .intelligence import _clean as c
    return c(o)


def add_zerogpu_routes(app, d):
    db, current_user, workspace, authorize, store, Session = d.db, d.current_user, d.workspace, d.authorize, d.store, d.Session

    def source(ds: Dataset):
        """A path the engine can stream (external URIs, local file stores) or an in-memory frame."""
        if ds.external:
            return ds.artifact_uri
        if ds.artifact_uri.startswith("file:"):
            from urllib.parse import urlparse
            from urllib.request import url2pathname
            return url2pathname(urlparse(ds.artifact_uri).path)
        import polars as pl
        return pl.read_parquet(io.BytesIO(store.get(ds.artifact_uri)))

    def engine(cfg: dict):
        from ...zerogpu import Engine
        return Engine(cfg.get("execution", "adaptive"), max_memory=cfg.get("max_memory"), max_disk=cfg.get("max_disk"),
                      workers=cfg.get("workers") or "auto", objective=cfg.get("objective", "balanced"), measure_disk=False)

    def background(jid: str, fn, name: str):
        """Run ``fn(log)`` in a thread; keep the job's lease fresh while it runs; record failure."""
        lines: list = []
        stop = threading.Event()

        def log(msg):
            lines.append(f"{iso(utcnow())} {msg}")
            with Session() as s:
                j = s.get(ComputeJob, jid)
                j.config = {**(j.config or {}), "logs": lines[-200:], "lease_until": _lease()}
                s.commit()

        def heartbeat():
            while not stop.wait(30):
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    if j is None or j.status != "running":
                        return
                    j.config = {**(j.config or {}), "lease_until": _lease()}
                    s.commit()

        def work():
            threading.Thread(target=heartbeat, daemon=True, name=f"{name}-lease").start()
            try:
                fn(log)
            except Exception as exc:  # noqa: BLE001 - every failure is reported on the job
                from ...zerogpu import SubstitutionRequired
                with Session() as s:
                    j = s.get(ComputeJob, jid)
                    j.status, j.finished_at = "failed", utcnow()
                    j.error = (str(exc) if isinstance(exc, SubstitutionRequired) else f"{type(exc).__name__}: {exc}")[:2000]
                    s.commit()
            finally:
                stop.set()
        threading.Thread(target=work, daemon=True, name=name).start()

    def ds_row(session, ws, dataset_id: str) -> Dataset:
        ds = session.get(Dataset, dataset_id)
        if ds is None or ds.workspace_id != ws.id:
            raise AuthError(404, "Dataset not found")
        return ds

    @app.post("/api/workspaces/{ws_name}/zerogpu/plans", status_code=202)
    def zerogpu_plan(ws_name: str, body: ZeroGPUPlanIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        ds = ds_row(session, ws, body.dataset_id)
        if body.target and body.target not in (ds.schema or {}):
            raise AuthError(422, f"{ds.name} has no column {body.target!r}")
        cfg = body.model_dump()
        job = ComputeJob(workspace_id=ws.id, name=f"zerogpu plan: {ds.name}"[:150], kind="zerogpu-plan", status="running",
                         user_id=user.id, started_at=utcnow(), input_uri=f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows,
                         description=f"ZeroGPU plans for {body.target or 'anomaly detection'} within {body.max_memory or 'free'} RAM",
                         config={"request": cfg, "worker": "hub", "logs": [], "lease_until": _lease()})
        session.add(job)
        session.flush()
        audit(session, user.email or user.subject, "zerogpu.planned", workspace=ws.name, target=ds.name,
              details={k: cfg[k] for k in ("target", "algorithm", "max_memory", "max_disk", "workers", "objective")})
        session.commit()
        jid = job.id

        def run(log):
            with Session() as s:
                src = source(s.get(Dataset, body.dataset_id))
            log("profiling the data and running pilots")
            ps = engine(cfg).plan(src, body.target, algorithm=body.algorithm)
            _remember(jid, ps)
            log(f"{len(ps.plans)} plans, recommended: {ps.recommended}")
            with Session() as s:
                j = s.get(ComputeJob, jid)
                j.status, j.finished_at, j.progress = "completed", utcnow(), 1.0
                j.config = {**(j.config or {}), "planset": _clean(ps.to_dict()), "summary": ps.summary()}
                s.commit()
        background(jid, run, f"zerogpu-plan-{jid[:8]}")
        return {"id": jid, "status": "running"}

    @app.post("/api/compute/jobs/{job_id}/zerogpu-fit", status_code=202)
    def zerogpu_fit(job_id: str, body: ZeroGPUFitIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        pj = session.get(ComputeJob, job_id)
        if pj is None or pj.kind != "zerogpu-plan":
            raise AuthError(404, "ZeroGPU plan not found")
        ws = session.get(Workspace, pj.workspace_id)
        authorize(session, user, ws, "data_scientist")
        cfg = pj.config or {}
        planset = cfg.get("planset")
        if not planset:
            raise AuthError(409, "Planning hasn't finished")
        names = [p["name"] for p in planset.get("plans", [])]
        sub = planset.get("substitution")
        if sub and not body.approve_substitution:
            raise AuthError(409, f"The requested algorithm does not fit: approve one of "
                                 f"{[a['algorithm'] for a in sub.get('alternatives', [])]} (approve_substitution)")
        if body.plan and body.plan not in names:
            raise AuthError(404, f"No plan {body.plan!r}")
        req = cfg["request"]
        ds = ds_row(session, ws, req["dataset_id"])
        run = Run(workspace_id=ws.id, experiment="zerogpu", name=f"zerogpu-{body.plan or planset.get('recommended') or 'fit'}"[:200],
                  created_by=user.id, params={"plan": body.plan or planset.get("recommended"), **{k: req[k] for k in (
                      "algorithm", "max_memory", "max_disk", "workers", "objective", "execution")}},
                  metrics={}, tags={"source": "zerogpu", "plan_job": pj.id, "dataset": f"{ds.name}:v{ds.version}"},
                  datasets=[{"id": ds.id, "name": ds.name, "version": ds.version, "fingerprint": ds.fingerprint}])
        session.add(run)
        session.flush()
        job = ComputeJob(workspace_id=ws.id, name=run.name[:150], kind="zerogpu-fit", status="running", user_id=user.id,
                         started_at=utcnow(), input_uri=f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows,
                         description=f"ZeroGPU fit of {pj.name}"[:300],
                         config={"plan_job": pj.id, "plan": body.plan, "approve_substitution": body.approve_substitution,
                                 "run_id": run.id, "worker": "hub", "logs": [], "lease_until": _lease()})
        session.add(job)
        session.flush()
        audit(session, user.email or user.subject, "zerogpu.fit", workspace=ws.name, target=pj.name,
              details={"plan": body.plan, "approved_substitution": body.approve_substitution, "job": job.id})
        session.commit()
        jid, rid, pid = job.id, run.id, pj.id
        approver = user.email or user.subject

        def fit(log):
            with Session() as s:
                src = source(s.get(Dataset, req["dataset_id"]))
            eng = engine(req)
            ps = _PLANSETS.get(pid)
            if ps is None:
                log("planning again (the Hub restarted since the plan was made)")
                ps = eng.plan(src, req.get("target"), algorithm=req.get("algorithm", "auto"))
                _remember(pid, ps)
            if body.plan:
                ps.recommended = body.plan
            if ps.substitution is not None and body.approve_substitution and not ps.substitution.approved:
                ps.substitution.approve(body.approve_substitution, by=approver)
            log(f"training {body.plan or ps.recommended}")
            r = eng.fit(src, req.get("target"), plan=ps)
            import tempfile
            from pathlib import Path
            with tempfile.TemporaryDirectory() as tmp:
                r.model.save(Path(tmp) / "model")
                import shutil
                blob = Path(shutil.make_archive(str(Path(tmp) / "bundle"), "zip", Path(tmp) / "model")).read_bytes()
            uri = store.put(blob, "zerogpu", jid, "model.zip")
            res = _clean(r.to_dict())
            with Session() as s:
                j = s.get(ComputeJob, jid)
                j.status, j.finished_at, j.progress, j.output_uri = "completed", utcnow(), 1.0, uri
                j.records_done, j.cost_usd = int(r.rows_read), float(r.cost_usd or 0)
                j.core_hours = round(r.cpu_seconds / 3600, 6)
                j.config = {**(j.config or {}), "result": res, "summary": r.summary()}
                rn = s.get(Run, rid)
                rn.status, rn.ended_at = "completed", utcnow()
                rn.metrics = {k: v for k, v in (res.get("metrics") or {}).items() if isinstance(v, (int, float))}
                rn.tags = {**rn.tags, "model_uri": uri, "job_id": jid}
                s.commit()
            log("done")
        background(jid, fit, f"zerogpu-fit-{jid[:8]}")
        return {"id": jid, "run_id": rid, "status": "running"}

    @app.get("/api/workspaces/{ws_name}/console/zerogpu")
    def zerogpu_view(ws_name: str, selected: str | None = None, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        plans = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.kind == "zerogpu-plan")
                                     .order_by(ComputeJob.created_at.desc()).limit(50)))
        sel = next((x for x in plans if x.id == selected), plans[0] if plans else None)
        detail = None
        if sel is not None:
            cfg = sel.config or {}
            fits = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.kind == "zerogpu-fit")
                                        .order_by(ComputeJob.created_at.desc()).limit(200)))
            fits = [f for f in fits if (f.config or {}).get("plan_job") == sel.id]
            detail = {"id": sel.id, "name": sel.name, "status": sel.status, "error": sel.error, "request": cfg.get("request"),
                      "planset": cfg.get("planset"), "logs": (cfg.get("logs") or [])[-30:], "created_at": iso(sel.created_at),
                      "user": person(session, sel.user_id),
                      "fits": [{"id": f.id, "status": f.status, "error": f.error, "plan": (f.config or {}).get("plan"),
                                "approved_substitution": (f.config or {}).get("approve_substitution"),
                                "result": (f.config or {}).get("result"), "logs": ((f.config or {}).get("logs") or [])[-10:],
                                "run_id": (f.config or {}).get("run_id"), "model_uri": f.output_uri,
                                "created_at": iso(f.created_at)} for f in fits]}
        return {"plans": [{"id": x.id, "name": x.name, "status": x.status, "created_at": iso(x.created_at),
                           "recommended": ((x.config or {}).get("planset") or {}).get("recommended")} for x in plans],
                "selected": detail}
