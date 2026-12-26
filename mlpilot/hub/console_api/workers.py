"""Job execution: deep-learning training jobs, and the protocol workers use to run queued jobs.

* ``POST /api/workspaces/{ws}/training-jobs`` records a training job (dataset, target and a
  :class:`mlpilot.dl.TrainSpec`) and the experiment run it reports to. On the Hub's own ``local``
  cluster (or with no cluster) it runs in the Hub right away; on any other cluster it waits for
  that cluster's worker.
* A worker (``mlpilot hub worker``) claims the oldest queued job of its cluster, reports progress,
  metrics and logs while it runs (the reply tells it when the job was paused or cancelled), and
  finishes it. Heartbeats show which workers are online and what hardware they have.
* Cost: the cluster's hourly rate times the run time, scaled to the share of the cluster the job
  asked for (GPUs when it asked for GPUs, otherwise one node).
"""

from __future__ import annotations

import os
import threading
import time

from fastapi import Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import ApiToken, ComputeCluster, ComputeJob, Dataset, Run, RunMetric, User, Workspace, utcnow
from ..security import AuthError, audit, create_token, hash_token
from .common import aware, iso

MAX_LOG_LINES = 500


def lease_seconds() -> float:
    """How long a running job may go without reporting before it counts as lost (AC_HUB_JOB_LEASE)."""
    return float(os.environ.get("AC_HUB_JOB_LEASE", "180"))


def _lease(cfg: dict) -> dict:
    import datetime as _dt
    return {**cfg, "lease_until": iso(utcnow() + _dt.timedelta(seconds=lease_seconds()))}


class TrainingJobIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    dataset_id: str
    target: str = Field(min_length=1, max_length=200)
    spec: dict = Field(default_factory=dict)          # a TrainSpec as a dict (architecture, params, config, resources)
    cluster_id: str | None = None
    experiment: str = Field(default="training", pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    register_as: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    description: str | None = Field(default=None, max_length=300)


class ClaimIn(BaseModel):
    worker: str = Field(min_length=1, max_length=100)
    kinds: list[str] = Field(default_factory=lambda: ["training", "batch", "etl", "inference", "automl"])


class ProgressIn(BaseModel):
    progress: float | None = Field(default=None, ge=0, le=1)
    records_done: int | None = Field(default=None, ge=0)
    records_total: int | None = Field(default=None, ge=0)
    step: int | None = Field(default=None, ge=0)
    metrics: dict | None = None
    log: list[str] = Field(default_factory=list, max_length=200)


class FinishIn(BaseModel):
    status: str = Field(pattern="^(completed|failed)$")
    error: str | None = Field(default=None, max_length=20_000)
    output_uri: str | None = Field(default=None, max_length=500)
    metrics: dict | None = None
    manifest: dict | None = None


class HeartbeatIn(BaseModel):
    worker: str = Field(min_length=1, max_length=100)
    devices: list = Field(default_factory=list)
    version: str | None = None
    backend: str = "process"


def _share(job: ComputeJob, cluster: ComputeCluster | None) -> float:
    if cluster is None or not cluster.hourly_cost:
        return 0.0
    gpus = int(((job.config or {}).get("spec") or {}).get("resources", {}).get("gpus", 0) or 0)
    if gpus and cluster.gpus:
        return cluster.hourly_cost * min(1.0, gpus / cluster.gpus)
    return cluster.hourly_cost / max(1, cluster.nodes)


def add_worker_routes(app, d):
    db, current_user, workspace, authorize, Session = d.db, d.current_user, d.workspace, d.authorize, d.Session

    def job_row(session, user, job_id: str, minimum: str = "data_scientist") -> tuple[ComputeJob, Workspace]:
        j = session.get(ComputeJob, job_id)
        if j is None:
            raise AuthError(404, "Job not found")
        ws = session.get(Workspace, j.workspace_id)
        authorize(session, user, ws, minimum)
        return j, ws

    def claimed(j: ComputeJob, ws: Workspace) -> dict:
        cl = j.cluster_id
        return {"id": j.id, "name": j.name, "kind": j.kind, "workspace": ws.name, "cluster_id": cl, "config": j.config or {},
                "model_name": j.model_name, "model_version": j.model_version, "input": j.input_uri, "records_total": j.records_total,
                "status": j.status}

    def account(session, j: ComputeJob):
        """Core hours, GPU hours and cost from the time it has been running."""
        if not j.started_at:
            return
        hours = ((aware(j.finished_at) or utcnow()) - aware(j.started_at)).total_seconds() / 3600
        cl = session.get(ComputeCluster, j.cluster_id) if j.cluster_id else None
        spec = (j.config or {}).get("spec") or {}
        gpus = int((spec.get("resources") or {}).get("gpus", 0) or 0) if (cl and cl.gpus) else 0
        vcpus = (cl.vcpus / max(1, cl.nodes)) if cl else (os.cpu_count() or 1)
        j.core_hours, j.gpu_hours = round(hours * vcpus, 4), round(hours * gpus, 4)
        j.cost_usd = round(hours * _share(j, cl), 4)

    # ── training jobs ───────────────────────────────────────────────────────
    def launch(session, user: User, job: ComputeJob, cl, base_url: str) -> bool:
        """On the Hub's own compute (no cluster, or a local one) run the job now, in a thread that calls
        back as the user with a short-lived token; anywhere else it stays queued for the cluster's worker.
        Commits the session."""
        in_hub = cl is None or cl.backend == "local"
        token = None
        if in_hub:
            job_ws = session.get(Workspace, job.workspace_id) if job.workspace_id else None
            token = create_token(session, user, f"job:{job.name}"[:100], days=1,
                                 workspace=job_ws.name if job_ws else None)       # reaches only the job's workspace
            job.status, job.started_at = "running", utcnow()
            job.config = _lease({**(job.config or {}), "worker": "hub", "attempts": int((job.config or {}).get("attempts", 0)) + 1})
        session.commit()
        if in_hub and token:
            th = hash_token(token)

            def work(job_id=job.id):
                from ..client import HubClient
                from ..worker import run_job
                try:
                    client = HubClient(base_url, token, timeout=600)
                    with Session() as s:
                        j = s.get(ComputeJob, job_id)
                        info = claimed(j, s.get(Workspace, j.workspace_id))
                    run_job(client, info)
                finally:
                    with Session() as s:
                        t = s.scalar(select(ApiToken).where(ApiToken.token_hash == th))
                        if t is not None:
                            t.revoked = True
                            s.commit()
            threading.Thread(target=work, daemon=True, name=f"job-{job.id[:8]}").start()
        return in_hub

    def start_training(session, ws: Workspace, user: User, ds: Dataset, spec, cl, *, name: str, experiment: str,
                       register_as: str | None, description: str | None, base_url: str, target: str, extra: dict | None = None) -> dict:
        """Record the run and the job; on the Hub (no cluster, or a local one) start it now."""
        flat = {"architecture": spec.architecture, **{f"params.{k}": v for k, v in spec.params.items()},
                **{k: v for k, v in spec.config.__dict__.items()}, "device": spec.resources.device, "backend": spec.backend}
        run = Run(workspace_id=ws.id, experiment=experiment, name=name, params=flat, metrics={}, created_by=user.id,
                  tags={"source": "training-job", "dataset": f"{ds.name}:v{ds.version}"},
                  datasets=[{"id": ds.id, "name": ds.name, "version": ds.version, "fingerprint": ds.fingerprint}])
        session.add(run)
        session.flush()
        job = ComputeJob(workspace_id=ws.id, cluster_id=cl.id if cl else None, name=name, description=description, kind="training",
                         status="queued", input_uri=f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows, user_id=user.id,
                         config={"spec": spec.to_dict(), "dataset_id": ds.id, "target": target, "run_id": run.id,
                                 "register_as": register_as, "experiment": experiment, "logs": [], **(extra or {})})
        session.add(job)
        session.flush()
        run.tags = {**run.tags, "job_id": job.id}
        audit(session, user.email or user.subject, "job.training_submitted", workspace=ws.name, target=job.name,
              details={"dataset": f"{ds.name}:v{ds.version}", "architecture": spec.architecture, "cluster": cl.name if cl else "hub",
                       "register_as": register_as})
        in_hub = launch(session, user, job, cl, base_url)
        return {"id": job.id, "run_id": run.id, "status": job.status, "runs_in": "hub" if in_hub else (cl.name if cl else None)}

    def base_of(request: Request) -> str:
        return os.environ.get("AC_HUB_INTERNAL_URL") or str(request.base_url).rstrip("/")

    @app.post("/api/workspaces/{ws_name}/training-jobs", status_code=202)
    def submit_training(ws_name: str, body: TrainingJobIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ...dl.spec import TrainSpec
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        ds = session.get(Dataset, body.dataset_id)
        if ds is None or ds.workspace_id != ws.id:
            raise AuthError(404, "Dataset not found")
        if body.target not in (ds.schema or {}):
            raise AuthError(422, f"{ds.name} has no column {body.target!r}")
        try:
            spec = TrainSpec.build(body.spec, target=body.target, name=body.register_as or body.name)
        except TypeError as exc:
            raise AuthError(422, str(exc)) from None
        cl = session.get(ComputeCluster, body.cluster_id) if body.cluster_id else None
        if body.cluster_id and (cl is None or cl.workspace_id != ws.id):
            raise AuthError(404, "Cluster not found")
        if cl is not None and cl.gpus and str(spec.resources.device).lower() != "cpu":
            from ..gpus import check_gpu_quota
            check_gpu_quota(session, ws, min(cl.gpus, max(0, spec.resources.gpus) * max(1, spec.resources.nodes)))
        return start_training(session, ws, user, ds, spec, cl, name=body.name, experiment=body.experiment, register_as=body.register_as,
                              description=body.description, base_url=base_of(request), target=body.target)

    def newest_version(session, ds: Dataset) -> Dataset:
        return session.scalar(select(Dataset).where(Dataset.workspace_id == ds.workspace_id, Dataset.name == ds.name)
                              .order_by(Dataset.version.desc()).limit(1)) or ds

    def retrain_model(session, ws: Workspace, user: User, model_name: str, base_url: str, reason: str) -> dict | None:
        """Retrain a registered model on the newest version of its training data: the same training spec
        when it came from a training job, otherwise AutoML with the same algorithm. None if it can't be."""
        from ...dl.spec import TrainSpec
        from ..db import ModelVersion
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name == model_name)
                            .order_by(ModelVersion.version.desc()).limit(1))
        if mv is None:
            return None
        run = session.get(Run, mv.run_id) if mv.run_id else None
        src = session.get(ComputeJob, (run.tags or {}).get("job_id")) if run is not None and (run.tags or {}).get("job_id") else None
        if src is not None and src.kind == "training" and (src.config or {}).get("spec"):
            cfg = src.config or {}
            ds = session.get(Dataset, cfg.get("dataset_id"))
            if ds is None:
                return None
            cl = session.get(ComputeCluster, src.cluster_id) if src.cluster_id else None
            out = start_training(session, ws, user, newest_version(session, ds), TrainSpec.from_dict(cfg["spec"]), cl, name=f"retrain-{model_name}",
                                 experiment=cfg.get("experiment", "training"), register_as=model_name, description=reason, base_url=base_url,
                                 target=cfg["target"])
            return {**out, "how": "training spec"}
        det = mv.details or {}
        if not (mv.target and det.get("training_dataset")):
            return None
        ds = session.scalar(select(Dataset).where(Dataset.workspace_id == ws.id, Dataset.name == det["training_dataset"])
                            .order_by(Dataset.version.desc()).limit(1))
        if ds is None or mv.target not in (ds.schema or {}):
            return None
        new_run = Run(workspace_id=ws.id, experiment=f"{model_name}-retraining", name=f"retrain-{model_name}", created_by=user.id,
                      params={"algorithm": det.get("algorithm"), "time_budget": 60}, metrics={},
                      tags={"source": "retraining", "reason": reason, "dataset": f"{ds.name}:v{ds.version}", "previous_version": str(mv.version)},
                      datasets=[{"id": ds.id, "name": ds.name, "version": ds.version, "fingerprint": ds.fingerprint}])
        session.add(new_run)
        session.flush()
        job = ComputeJob(workspace_id=ws.id, name=f"retrain-{model_name}", description=reason, kind="automl", status="queued",
                         model_name=model_name, user_id=user.id, input_uri=f"dataset:{ds.name}:v{ds.version}", records_total=ds.rows,
                         config={"dataset_id": ds.id, "target": mv.target, "model_name": model_name, "run_id": new_run.id, "time_budget": 60,
                                 "include": [det["algorithm"]] if det.get("algorithm") else None, "description": reason, "logs": []})
        session.add(job)
        session.flush()
        new_run.tags = {**new_run.tags, "job_id": job.id}
        audit(session, user.email or user.subject, "job.retraining_submitted", workspace=ws.name, target=job.name,
              details={"model": model_name, "dataset": f"{ds.name}:v{ds.version}", "reason": reason})
        in_hub = launch(session, user, job, None, base_url)
        return {"id": job.id, "run_id": new_run.id, "status": job.status, "runs_in": "hub" if in_hub else None, "how": "AutoML"}

    d.retrain_model = retrain_model
    d.start_training = start_training
    d.launch = launch
    d.base_of = lambda request: base_of(request)

    @app.post("/api/compute/jobs/{job_id}/retrain", status_code=202)
    def retrain(job_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Run a training job again with the same spec, data and cluster (a new run in the same experiment)."""
        from ...dl.spec import TrainSpec
        j, ws = job_row(session, user, job_id)
        cfg = j.config or {}
        if j.kind != "training" or not cfg.get("spec"):
            raise AuthError(422, "Only training jobs with a spec can be re-run this way")
        ds = session.get(Dataset, cfg.get("dataset_id"))
        if ds is None:
            raise AuthError(404, "The training dataset no longer exists")
        cl = session.get(ComputeCluster, j.cluster_id) if j.cluster_id else None
        out = start_training(session, ws, user, ds, TrainSpec.from_dict(cfg["spec"]), cl, name=j.name, experiment=cfg.get("experiment", "training"),
                             register_as=cfg.get("register_as"), description=j.description, base_url=base_of(request), target=cfg["target"])
        return {**out, "rerun_of": j.id}

    # ── recovery ────────────────────────────────────────────────────────────
    def recover_lost(session, ws_id: str | None = None) -> list[str]:
        """Jobs whose worker stopped reporting (lease expired): back to the queue for another worker,
        up to ``max_attempts`` (default 3); jobs that ran in the Hub process fail with a note (re-run them)."""
        import datetime as _dt
        now = utcnow()
        q = select(ComputeJob).where(ComputeJob.status == "running")
        if ws_id:
            q = q.where(ComputeJob.workspace_id == ws_id)
        changed = []
        for j in session.scalars(q):
            cfg = dict(j.config or {})
            lu = cfg.get("lease_until")
            if not lu or _dt.datetime.fromisoformat(lu) > now:
                continue
            attempts, max_attempts = int(cfg.get("attempts", 1)), int(cfg.get("max_attempts", 3))
            worker = cfg.get("worker", "?")
            cl = session.get(ComputeCluster, j.cluster_id) if j.cluster_id else None
            stamp = iso(now)
            if cl is not None and cl.backend != "local" and attempts < max_attempts:
                j.status = "queued"
                cfg["logs"] = [*(cfg.get("logs") or []), f"{stamp} worker {worker} stopped reporting; re-queued (attempt {attempts + 1} of {max_attempts})"][-MAX_LOG_LINES:]
                cfg.pop("lease_until", None)
                cfg["recovered"] = int(cfg.get("recovered", 0)) + 1
            else:
                j.status, j.finished_at = "failed", now
                j.error = (f"The worker ({worker}) stopped reporting and the job used its {attempts} attempt(s)." if cl is not None and cl.backend != "local"
                           else "The Hub process that ran this job stopped (restart or crash). Re-run it.")
                cfg["logs"] = [*(cfg.get("logs") or []), f"{stamp} {j.error}"][-MAX_LOG_LINES:]
                run = session.get(Run, cfg.get("run_id")) if cfg.get("run_id") else None
                if run is not None and run.status == "running":
                    run.status, run.ended_at = "failed", now
            j.config = cfg
            changed.append(j.id)
            ws = session.get(Workspace, j.workspace_id)
            audit(session, "scheduler", "job.recovered" if j.status == "queued" else "job.lost", workspace=ws.name if ws else None,
                  target=j.name, details={"worker": worker, "attempts": attempts})
        return changed

    d.recover_lost = recover_lost

    @app.post("/api/workspaces/{ws_name}/compute/recover")
    def recover(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        return {"recovered": recover_lost(session, ws.id)}

    # ── the worker protocol ─────────────────────────────────────────────────
    @app.post("/api/compute/clusters/{cluster_id}/claim")
    def claim(cluster_id: str, body: ClaimIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        cl = session.get(ComputeCluster, cluster_id)
        if cl is None:
            raise AuthError(404, "Cluster not found")
        ws = session.get(Workspace, cl.workspace_id)
        authorize(session, user, ws, "data_scientist")
        if cl.status != "running":
            return Response(status_code=204)
        recover_lost(session, ws.id)
        q = (select(ComputeJob).where(ComputeJob.cluster_id == cl.id, ComputeJob.status == "queued", ComputeJob.kind.in_(body.kinds))
             .order_by(ComputeJob.created_at).limit(1))
        j = session.scalar(q.with_for_update(skip_locked=True)) if session.bind.dialect.name == "postgresql" else session.scalar(q)
        if j is None:
            return Response(status_code=204)
        # compare-and-set, so two workers can't take the same job (SQLite has no row locks)
        from sqlalchemy import update
        cfg = j.config or {}
        res = session.execute(update(ComputeJob).where(ComputeJob.id == j.id, ComputeJob.status == "queued")
                              .values(status="running", started_at=j.started_at or utcnow(),
                                      config=_lease({**cfg, "worker": body.worker, "attempts": int(cfg.get("attempts", 0)) + 1})))
        if res.rowcount != 1:
            return Response(status_code=204)
        session.refresh(j)
        audit(session, user.email or user.subject, "job.claimed", workspace=ws.name, target=j.name, details={"worker": body.worker})
        return claimed(j, ws)

    @app.post("/api/compute/jobs/{job_id}/progress")
    def progress(job_id: str, body: ProgressIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        j, _ = job_row(session, user, job_id)
        if j.status in ("completed", "failed"):
            raise AuthError(409, f"The job has already {j.status}")
        if body.progress is not None:
            j.progress = body.progress
        if body.records_done is not None:
            j.records_done = body.records_done
        if body.records_total is not None:
            j.records_total = body.records_total
        cfg = dict(j.config or {})
        if body.log:
            stamp = iso(utcnow())
            cfg["logs"] = (cfg.get("logs") or [])[-MAX_LOG_LINES:] + [f"{stamp} {line[:1000]}" for line in body.log]
            cfg["logs"] = cfg["logs"][-MAX_LOG_LINES:]
        if body.metrics:
            nums = {k: float(v) for k, v in body.metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}
            cfg["last_metrics"] = nums
            run = session.get(Run, cfg.get("run_id")) if cfg.get("run_id") else None
            if run is not None and body.step is not None:
                for k, v in nums.items():
                    session.add(RunMetric(run_id=run.id, key=k[:100], step=body.step, value=v))
        j.config = _lease(cfg) if j.status in ("running", "paused") else cfg
        account(session, j)
        return {"status": j.status}

    @app.post("/api/compute/jobs/{job_id}/finish")
    def finish(job_id: str, body: FinishIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        j, ws = job_row(session, user, job_id)
        if j.status == "cancelled":
            return {"status": "cancelled"}
        j.status, j.finished_at = body.status, utcnow()
        if body.status == "completed":
            j.progress = 1.0
        j.error = body.error
        if body.output_uri:
            j.output_uri = body.output_uri
        account(session, j)
        cfg = dict(j.config or {})
        run = session.get(Run, cfg.get("run_id")) if cfg.get("run_id") else None
        if run is not None:
            if body.metrics:
                run.metrics = {**(run.metrics or {}), **{k: v for k, v in body.metrics.items() if isinstance(v, (int, float))},
                               "cost_usd": j.cost_usd}
            man = body.manifest or {}
            run.tags = {**(run.tags or {}), **{k: str(man[k]) for k in ("device", "torch", "python", "data_fingerprint", "best_epoch") if k in man}}
            run.status, run.ended_at = ("finished" if body.status == "completed" else "failed"), utcnow()
        if body.manifest:
            cfg["manifest"] = body.manifest
        j.config = cfg
        audit(session, "worker", f"job.{body.status}", workspace=ws.name, target=j.name,
              details={"output": body.output_uri, "error": (body.error or "")[:300], "cost_usd": j.cost_usd})
        return {"status": j.status, "cost_usd": j.cost_usd}

    @app.post("/api/compute/clusters/{cluster_id}/heartbeat")
    def heartbeat(cluster_id: str, body: HeartbeatIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        cl = session.get(ComputeCluster, cluster_id)
        if cl is None:
            raise AuthError(404, "Cluster not found")
        authorize(session, user, session.get(Workspace, cl.workspace_id), "data_scientist")
        cfg = dict(cl.config or {})
        workers = dict(cfg.get("workers") or {})
        workers[body.worker] = {"last_seen": iso(utcnow()), "devices": body.devices[:16], "version": body.version, "backend": body.backend}
        cfg["workers"] = workers
        cl.config = cfg
        return {"cluster": cl.name, "status": cl.status, "queued": session.query(ComputeJob).filter(
            ComputeJob.cluster_id == cl.id, ComputeJob.status == "queued").count()}

    @app.get("/api/compute/jobs/{job_id}/claimed")
    def claimed_job(job_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """A running job's full description, for the process that executes it (e.g. a Kubernetes pod)."""
        j, ws = job_row(session, user, job_id)
        if j.status not in ("running", "paused"):
            raise AuthError(409, f"Job is {j.status}, not claimed")
        return claimed(j, ws)

    @app.get("/api/compute/jobs/{job_id}/logs")
    def job_logs(job_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        j, _ = job_row(session, user, job_id, "viewer")
        return {"lines": (j.config or {}).get("logs", []), "status": j.status, "progress": j.progress,
                "metrics": (j.config or {}).get("last_metrics")}

    def workers_online(cl: ComputeCluster, within_s: int = 120) -> list:
        out = []
        for name, w in ((cl.config or {}).get("workers") or {}).items():
            seen = w.get("last_seen")
            age = time.time() - __import__("datetime").datetime.fromisoformat(seen).timestamp() if seen else None
            out.append({"name": name, **w, "online": age is not None and age < within_s, "age_s": round(age) if age is not None else None})
        return out

    d.workers_online = workers_online
