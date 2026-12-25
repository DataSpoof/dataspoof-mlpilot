"""Batch inference jobs: really score a registered model over a dataset, with live progress.

A submitted job runs in a background thread of the Hub process: the model version's artifact is
unpacked and loaded, the input dataset (an uploaded version, or a lake dataset of any size through
``mlpilot.bigdata``) is streamed in ``batch_size`` rows, scored with :func:`mlpilot.deploy.scoring.score`,
and the predictions are saved as a new dataset version (gold zone). Progress, throughput, core hours
and cost are written back after every batch; pause / cancel are honoured between batches. For
heavy workloads point ``cluster_id`` at a cluster and run the same job through ``mlpilot.bigdata.Job``.
"""

from __future__ import annotations

import io
import tempfile
import threading
import time
import traceback
from collections import Counter

import polars as pl
from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from ..db import ComputeCluster, ComputeJob, Dataset, ModelVersion, User, Workspace, utcnow
from ..security import AuthError, audit
from .common import aware, change_pct, day_keys, duration_s, iso, next_run, person, window


class BatchJobIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    description: str | None = Field(default=None, max_length=300)
    model_name: str
    version: int = Field(ge=1)
    dataset_id: str
    output_name: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    batch_size: int = Field(default=10_000, ge=10, le=1_000_000)
    workers: int = Field(default=1, ge=1, le=512)
    retries: int = Field(default=3, ge=0, le=10)
    keep: list = Field(default_factory=list)          # input columns copied to the output (ids)
    cluster_id: str | None = None
    schedule: str | None = Field(default=None, max_length=100)
    run_now: bool = True


def short_id(job_id: str) -> str:
    """A readable job id for tables (J-1A2B3C); the full id is in the API."""
    return f"J-{job_id[:6].upper()}"


def job_json(session, j: ComputeJob, detail: bool = False) -> dict:
    el = duration_s(j.started_at, j.finished_at)
    speed = (j.records_done / el * 60) if el and j.records_done else None
    eta = ((j.records_total - j.records_done) / (speed / 60)) if speed and j.status == "running" and j.records_total else None
    out = {"id": j.id, "name": j.name, "description": j.description, "kind": j.kind, "status": j.status,
           "progress": round(j.progress or 0, 4), "model": f"{j.model_name}-v{j.model_version}" if j.model_name else None,
           "model_name": j.model_name, "model_version": j.model_version, "input": j.input_uri, "output": j.output_uri,
           "records_total": j.records_total, "records_done": j.records_done, "started_at": iso(j.started_at),
           "finished_at": iso(j.finished_at), "duration_s": el, "user": person(session, j.user_id), "schedule": j.schedule,
           "created_at": iso(j.created_at), "short_id": short_id(j.id), "cluster_id": j.cluster_id,
           "schedule_id": j.schedule_id, "cost_usd": j.cost_usd}
    if detail:
        cl = session.get(ComputeCluster, j.cluster_id) if j.cluster_id else None
        out.update({"speed_per_min": round(speed) if speed else None, "eta_s": round(eta) if eta else None,
                    "config": {**(j.config or {}), "compute": (cl.backend if cl else "local"),
                               "instance_type": cl.instance_type if cl else None, "cluster": cl.name if cl else None},
                    "error": j.error, "cost_usd": j.cost_usd, "core_hours": j.core_hours, "gpu_hours": j.gpu_hours})
    return out


class JobAction(BaseModel):
    action: str = Field(pattern="^(pause|resume|cancel|retry|rerun|run_now)$")


def add_job_routes(app, d):
    db, current_user, workspace, authorize, store, Session = d.db, d.current_user, d.workspace, d.authorize, d.store, d.Session

    def job_row(session, user, job_id: str, minimum: str) -> tuple[ComputeJob, Workspace]:
        j = session.get(ComputeJob, job_id)
        if j is None:
            raise AuthError(404, "Job not found")
        ws = session.get(Workspace, j.workspace_id)
        authorize(session, user, ws, minimum)
        return j, ws

    # ── the worker ──────────────────────────────────────────────────────────
    def run_batch(job_id: str):
        from ...deploy.scoring import score
        from ..storage import untar_to
        from ..platform import _summaries
        with Session() as s:
            job = s.get(ComputeJob, job_id)
            job.status, job.started_at, job.error = "running", utcnow(), None
            job.progress, job.records_done = 0.0, 0
            s.commit()
            cfg = dict(job.config or {})
            ws_id = job.workspace_id
            mv = s.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws_id, ModelVersion.model_name == job.model_name,
                                                     ModelVersion.version == job.model_version))
            ds = s.get(Dataset, cfg.get("dataset_id"))
            cluster = s.get(ComputeCluster, job.cluster_id) if job.cluster_id else None
            rate = (cluster.hourly_cost or 0.0) if cluster else 0.0
            gpus = cluster.gpus if cluster else 0
            art_uri, ds_info = (mv.artifact_uri if mv else None), (ds.artifact_uri, bool(ds.external), ds.name, ds.id) if ds else None
            user_id, out_name = job.user_id, cfg.get("output_name") or f"{job.name}-predictions"
        t0 = time.time()
        try:
            if art_uri is None or ds_info is None:
                raise RuntimeError("model version or dataset no longer exists")
            from ...automl import load_model
            with tempfile.TemporaryDirectory() as tmp:
                path = untar_to(store.get(art_uri), tmp)
                model = load_model(path)
                uri, external, _, _ = ds_info
                if external:
                    from ...bigdata import open_dataset
                    bds = open_dataset(uri)
                    total = bds.count_rows()
                    chunks = bds.batches(batch_rows=cfg.get("batch_size", 10_000))
                else:
                    df = pl.read_parquet(io.BytesIO(store.get(uri)))
                    total = df.height
                    bs = cfg.get("batch_size", 10_000)
                    chunks = (df.slice(i, bs) for i in range(0, df.height, bs))
                with Session() as s:
                    s.get(ComputeJob, job_id).records_total = int(total or 0)
                    s.commit()
                parts, done = [], 0
                keep = [c for c in cfg.get("keep") or []]
                for chunk in chunks:
                    with Session() as s:                              # honour pause / cancel between batches
                        st = s.get(ComputeJob, job_id).status
                    while st == "paused":
                        time.sleep(1.0)
                        with Session() as s:
                            st = s.get(ComputeJob, job_id).status
                    if st == "cancelled":
                        return
                    attempt = 0
                    while True:
                        try:
                            parts.append(score(model, chunk, keep=[c for c in keep if c in chunk.columns] or None))
                            break
                        except Exception:
                            attempt += 1
                            if attempt > cfg.get("retries", 3):
                                raise
                    done += chunk.height
                    hours = (time.time() - t0) / 3600
                    with Session() as s:
                        j = s.get(ComputeJob, job_id)
                        j.records_done, j.progress = done, round(done / total, 4) if total else 1.0
                        j.core_hours = round(hours * cfg.get("workers", 1), 4)
                        j.gpu_hours, j.cost_usd = round(hours * gpus, 4), round(hours * rate, 4)
                        s.commit()
                out = pl.concat(parts, how="diagonal_relaxed") if parts else pl.DataFrame()
            buf = io.BytesIO()
            out.write_parquet(buf)
            blob = buf.getvalue()
            with Session() as s:
                last = s.scalar(select(func.max(Dataset.version)).where(Dataset.workspace_id == ws_id, Dataset.name == out_name)) or 0
                out_uri = store.put(blob, ws_id, "datasets", out_name, f"v{last + 1}.parquet")
                info = _summaries(out) if out.height else {"schema": {}, "profile": {}, "quality": {}, "quality_score": None,
                                                           "domain": {}, "fingerprint": "empty"}
                nd = Dataset(workspace_id=ws_id, name=out_name, version=last + 1, source=f"batch job {job_id}", parent_id=ds_info[3],
                             rows=out.height, columns=out.width, schema=info["schema"], profile=info["profile"], quality=info["quality"],
                             quality_score=info["quality_score"], domain=info["domain"], fingerprint=info["fingerprint"],
                             artifact_uri=out_uri, size_bytes=len(blob), zone="gold", format="parquet", status="active",
                             created_by=user_id, personal_data=info.get("personal_data") or {})
                s.add(nd)
                j = s.get(ComputeJob, job_id)
                j.status, j.progress, j.finished_at = "completed", 1.0, utcnow()
                j.output_uri = f"dataset:{out_name}:v{last + 1}"
                ws = s.get(Workspace, ws_id)
                audit(s, "batch-runner", "job.completed", workspace=ws.name, target=j.name,
                      details={"records": j.records_done, "seconds": round(time.time() - t0, 1), "output": j.output_uri})
                s.commit()
        except Exception as exc:  # noqa: BLE001
            with Session() as s:
                j = s.get(ComputeJob, job_id)
                j.status, j.finished_at = "failed", utcnow()
                j.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"[:4000]
                ws = s.get(Workspace, ws_id)
                audit(s, "batch-runner", "job.failed", workspace=ws.name, target=j.name, details={"error": str(exc)[:300]})
                s.commit()

    def start(job_id: str):
        threading.Thread(target=run_batch, args=(job_id,), daemon=True, name=f"batch-{job_id[:8]}").start()

    # ── API ─────────────────────────────────────────────────────────────────
    def create_batch_job(session, ws: Workspace, user: User, body: BatchJobIn, schedule_id: str | None = None) -> ComputeJob:
        """Validate and record a batch job (the caller commits, then calls ``start``)."""
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name == body.model_name,
                                                       ModelVersion.version == body.version))
        ds = session.get(Dataset, body.dataset_id)
        if mv is None:
            raise AuthError(404, f"{body.model_name} v{body.version} not found")
        if ds is None or ds.workspace_id != ws.id:
            raise AuthError(404, "Dataset not found")
        if body.cluster_id and session.get(ComputeCluster, body.cluster_id) is None:
            raise AuthError(404, "Cluster not found")
        job = ComputeJob(workspace_id=ws.id, cluster_id=body.cluster_id, name=body.name, description=body.description, kind="batch",
                         status="queued", model_name=mv.model_name, model_version=mv.version,
                         input_uri=ds.source or f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows, schedule=body.schedule,
                         config={"dataset_id": ds.id, "batch_size": body.batch_size, "workers": body.workers, "retries": body.retries,
                                 "output_format": "parquet", "output_name": body.output_name, "keep": body.keep},
                         user_id=user.id, schedule_id=schedule_id)
        session.add(job)
        session.flush()
        audit(session, user.email or user.subject, "job.batch_submitted", workspace=ws.name, target=job.name,
              details={"model": f"{mv.model_name}:v{mv.version}", "dataset": f"{ds.name}:v{ds.version}", "schedule": body.schedule})
        return job

    d.create_batch_job, d.start_batch = create_batch_job, start
    d.BatchJobIn = BatchJobIn

    @app.post("/api/workspaces/{ws_name}/batch-jobs", status_code=202)
    def submit_batch_job(ws_name: str, body: BatchJobIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        job = create_batch_job(session, ws, user, body)
        sched_id = None
        if body.schedule:                              # a recurring job: the Scheduling screen runs it
            from ..db import JobSchedule
            if session.scalar(select(JobSchedule).where(JobSchedule.workspace_id == ws.id, JobSchedule.name == body.name)) is None:
                sc = JobSchedule(workspace_id=ws.id, name=body.name, kind="batch", cron=body.schedule, target=body.name,
                                 cluster_id=body.cluster_id, created_by=user.id,
                                 config={"batch": body.model_dump(exclude={"schedule", "run_now"})})
                session.add(sc)
                session.flush()
                sched_id = sc.id
        session.commit()
        if body.run_now:
            start(job.id)
        return {"id": job.id, "status": job.status, "schedule_id": sched_id}

    @app.post("/api/compute/jobs/{job_id}/action")
    def job_action(job_id: str, body: JobAction, user: User = Depends(current_user), session=Depends(db, scope="function")):
        j, ws = job_row(session, user, job_id, "data_scientist")
        a = body.action
        if a == "pause" and j.status == "running":
            j.status = "paused"
        elif a == "resume" and j.status == "paused":
            j.status = "running"
        elif a == "cancel" and j.status in ("running", "queued", "paused"):
            j.status, j.finished_at = "cancelled", utcnow()
        elif a in ("retry", "rerun", "run_now"):
            if j.kind != "batch":
                raise AuthError(422, "Only batch jobs can be re-run from the console")
            if a == "retry" and j.status not in ("failed", "cancelled"):
                raise AuthError(409, "Only failed or cancelled jobs can be retried")
            if a == "retry":
                j.status = "queued"
                session.commit()
                start(j.id)
            else:                                       # a fresh run of the same configuration
                n = ComputeJob(workspace_id=j.workspace_id, cluster_id=j.cluster_id, name=j.name, description=j.description,
                               kind="batch", status="queued", model_name=j.model_name, model_version=j.model_version,
                               input_uri=j.input_uri, records_total=j.records_total, config=dict(j.config or {}), user_id=user.id,
                               schedule_id=j.schedule_id)
                session.add(n)
                session.flush()
                session.commit()
                start(n.id)
                audit(session, user.email or user.subject, "job.rerun", workspace=ws.name, target=j.name, details={"new_job": n.id})
                return {"id": n.id, "status": "queued"}
        else:
            raise AuthError(409, f"Can't {a} a {j.status} job")
        audit(session, user.email or user.subject, f"job.{a}", workspace=ws.name, target=j.name)
        return {"id": j.id, "status": j.status}

    @app.get("/api/compute/jobs/{job_id}")
    def get_job(job_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        j, _ = job_row(session, user, job_id, "viewer")
        return job_json(session, j, detail=True)

    @app.get("/api/workspaces/{ws_name}/console/batch-jobs")
    def batch_overview(ws_name: str, days: int = 7, tab: str = "all", selected: str | None = None, q: str | None = None,
                       user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.kind == "batch")
                                    .order_by(ComputeJob.created_at.desc())))
        cur = [j for j in jobs if aware(j.created_at) >= start]
        old = [j for j in jobs if prev <= aware(j.created_at) < start]
        live = [j for j in jobs if j.status in ("running", "queued", "paused")]
        sched = [j for j in jobs if j.schedule]
        speeds = [j.records_done / (duration_s(j.started_at, j.finished_at) or 1) * 60 for j in cur
                  if j.status == "completed" and j.started_at and j.finished_at]
        cost, cost_old = sum(j.cost_usd or 0 for j in cur), sum(j.cost_usd or 0 for j in old)
        lst = {"all": jobs, "mine": [j for j in jobs if j.user_id == user.id], "scheduled": sched,
               "failed": [j for j in jobs if j.status == "failed"]}.get(tab, jobs)
        if q:
            lst = [j for j in lst if q.lower() in j.name.lower() or q.lower() in (j.model_name or "").lower()]
        sel = session.get(ComputeJob, selected) if selected else next(
            (j for j in jobs if j.status == "running" and j.records_total), next((j for j in jobs if j.records_total), jobs[0] if jobs else None))
        if sel is not None and sel.workspace_id != ws.id:
            sel = None
        keys = day_keys(days, now)
        recs, counts = [0] * days, [0] * days
        for j in cur:
            k = aware(j.created_at).strftime("%Y-%m-%d")
            if k in keys:
                recs[keys.index(k)] += j.records_done or 0
                counts[keys.index(k)] += 1
        by_status = Counter(j.status for j in jobs)
        return {
            "period_days": days,
            "kpis": {"total": len(cur), "total_change": change_pct(len(cur), len(old)),
                     "running": by_status.get("running", 0), "queued": by_status.get("queued", 0),
                     "completed": sum(1 for j in cur if j.status == "completed"),
                     "completed_change": change_pct(sum(1 for j in cur if j.status == "completed"), sum(1 for j in old if j.status == "completed")),
                     "failed": sum(1 for j in cur if j.status == "failed"),
                     "records": sum(j.records_done or 0 for j in cur),
                     "speed_per_min": round(sum(speeds) / len(speeds)) if speeds else None,
                     "cost": round(cost, 2), "cost_change": change_pct(cost, cost_old)},
            "counts": {"all": len(jobs), "mine": sum(1 for j in jobs if j.user_id == user.id), "scheduled": len(sched),
                       "failed": by_status.get("failed", 0)},
            "jobs": [job_json(session, j) for j in lst[:100]],
            "selected": job_json(session, sel, detail=True) if sel else None,
            "analytics": {"days": keys, "records": recs, "jobs": counts},
            "resources": {"core_hours": round(sum(j.core_hours or 0 for j in cur), 1),
                          "gpu_hours": round(sum(j.gpu_hours or 0 for j in cur), 1), "cost": round(cost, 2),
                          "cost_change": change_pct(cost, cost_old)},
            "by_status": dict(by_status),
            "scheduled": [{"id": j.id, "name": j.name, "model": f"{j.model_name}-v{j.model_version}" if j.model_name else None,
                           "schedule": j.schedule, "next_run": next_run(j.schedule), "input": j.input_uri,
                           "records": j.records_total} for j in sched],
        }
