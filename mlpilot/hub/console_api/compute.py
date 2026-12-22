"""Compute: clusters, jobs on them, utilization, spend and health.

Utilization comes from metric points (``cluster:<id>`` / ``cpu_pct`` ``gpu_pct`` ``mem_pct``) that
cluster agents push to ``POST /api/compute/clusters/{id}/metrics``. Clusters with ``backend="local"``
are the Hub's own machine: they are sampled with psutil whenever the console reads them, so their
history builds up on its own. Spend is the recorded cost of jobs (``ComputeJob.cost_usd``).
"""

from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict

from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import ComputeCluster, ComputeJob, MetricPoint, User, utcnow
from ..security import AuthError, audit
from .common import (aware, bucket, change_pct, day_keys, duration_s, iso, latest, next_run, person, points,
                     window)

SPEND_GROUP = {"training": "training", "automl": "training", "batch": "batch", "etl": "batch", "inference": "inference"}


class ClusterIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    kind: str = Field(pattern="^(training|batch|etl|automl|inference|dev)$")
    backend: str = Field(default="local", pattern="^(local|dask|ray|spark|kubernetes)$")
    instance_type: str | None = Field(default=None, max_length=50)
    nodes: int = Field(default=1, ge=1, le=10_000)
    vcpus: int = Field(default=0, ge=0)
    gpus: int = Field(default=0, ge=0)
    memory_gb: float = Field(default=0, ge=0)
    hourly_cost: float = Field(default=0, ge=0)
    autoscaling: dict = {}
    address: str | None = Field(default=None, max_length=300)
    config: dict = {}                          # description, environment, region, env


class ClusterAction(BaseModel):
    action: str = Field(pattern="^(start|stop|restart|scale)$")
    nodes: int | None = Field(default=None, ge=1, le=10_000)


class MetricsIn(BaseModel):
    points: list = Field(max_length=10_000)       # [{"name": "cpu_pct", "value": 42.0, "ts": "...optional"}]


def sample_local(session, cluster: ComputeCluster):
    """Record the Hub machine's CPU / memory / GPU use (at most once a minute)."""
    last = session.scalar(select(MetricPoint).where(MetricPoint.entity == f"cluster:{cluster.id}",
                                                    MetricPoint.name == "cpu_pct").order_by(MetricPoint.ts.desc()).limit(1))
    if last is not None and (utcnow() - aware(last.ts)).total_seconds() < 60:
        return
    try:
        import psutil
    except ImportError:
        return
    vals = {"cpu_pct": psutil.cpu_percent(interval=0.1), "mem_pct": psutil.virtual_memory().percent}
    try:
        import os
        vals["disk_pct"] = psutil.disk_usage(os.path.abspath(os.sep)).percent
    except Exception:  # noqa: BLE001
        pass
    try:
        from ...bigdata.memory import _gpus
        g = _gpus()
        if g:
            vals["gpu_pct"] = round(100 * (1 - sum(x["free"] for x in g) / max(1, sum(x["total"] for x in g))), 1)
    except Exception:  # noqa: BLE001
        pass
    for name, v in vals.items():
        session.add(MetricPoint(workspace_id=cluster.workspace_id, entity=f"cluster:{cluster.id}", name=name, value=float(v)))


def local_capacity() -> dict:
    try:
        import psutil
        return {"vcpus": psutil.cpu_count() or 1, "memory_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1)}
    except ImportError:
        import os
        return {"vcpus": os.cpu_count() or 1, "memory_gb": 0.0}


def add_compute_routes(app, d):
    db, current_user, workspace, authorize, ip = d.db, d.current_user, d.workspace, d.authorize, d.ip

    def cluster_row(session, user, cluster_id: str, minimum: str) -> ComputeCluster:
        c = session.get(ComputeCluster, cluster_id)
        if c is None:
            raise AuthError(404, "Cluster not found")
        from ..db import Workspace
        authorize(session, user, session.get(Workspace, c.workspace_id), minimum)
        return c

    @app.get("/api/workspaces/{ws_name}/console/compute")
    def compute_overview(ws_name: str, days: int = 7, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        clusters = list(session.scalars(select(ComputeCluster).where(ComputeCluster.workspace_id == ws.id)
                                        .order_by(ComputeCluster.created_at)))
        for c in clusters:
            if c.backend == "local" and c.status == "running":
                sample_local(session, c)
        session.flush()
        jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.created_at >= prev)))
        live_jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id,
                                                                  ComputeJob.status.in_(("running", "queued", "paused")))))
        scheduled = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id,
                                                                  ComputeJob.schedule.is_not(None))))
        pts = points(session, ws.id, "cluster:*", ("cpu_pct", "gpu_pct", "mem_pct"), start)
        by_cluster: dict = defaultdict(list)
        for p in pts:
            by_cluster[p.entity.split(":", 1)[1]].append(p)
        keys = day_keys(days, now)
        running = [c for c in clusters if c.status == "running"]

        def in_period(t, a, b=None):
            t = aware(t)
            return t is not None and t >= a and (b is None or t < b)

        cur_jobs = [j for j in jobs if in_period(j.created_at, start)]
        prev_jobs = [j for j in jobs if in_period(j.created_at, prev, start)]
        completed = sum(1 for j in cur_jobs if j.status == "completed")
        completed_prev = sum(1 for j in prev_jobs if j.status == "completed")
        cost = round(sum(j.cost_usd or 0 for j in cur_jobs), 2)
        cost_prev = round(sum(j.cost_usd or 0 for j in prev_jobs), 2)
        tot = {"vcpus": sum(c.vcpus for c in clusters), "gpus": sum(c.gpus for c in clusters),
               "memory_gb": round(sum(c.memory_gb for c in clusters), 1)}
        before = [c for c in clusters if aware(c.created_at) < start]
        tot_before = {"vcpus": sum(c.vcpus for c in before), "gpus": sum(c.gpus for c in before),
                      "memory_gb": sum(c.memory_gb for c in before)}

        used = {"vcpus": 0.0, "gpus": 0.0, "memory_gb": 0.0}
        cap = {"vcpus": 0, "gpus": 0, "memory_gb": 0.0}
        rows = []
        for c in clusters:
            cp = by_cluster.get(c.id, [])
            cpu, gpu, mem = latest(cp, "cpu_pct"), latest(cp, "gpu_pct"), latest(cp, "mem_pct")
            if c.status == "running":
                cap["vcpus"] += c.vcpus
                cap["gpus"] += c.gpus
                cap["memory_gb"] += c.memory_gb
                used["vcpus"] += c.vcpus * (cpu or 0) / 100
                used["gpus"] += c.gpus * (gpu or 0) / 100
                used["memory_gb"] += c.memory_gb * (mem or 0) / 100
            rows.append({"id": c.id, "name": c.name, "kind": c.kind, "backend": c.backend, "instance_type": c.instance_type,
                         "nodes": c.nodes, "vcpus": c.vcpus, "gpus": c.gpus, "memory_gb": c.memory_gb,
                         "utilization": round(cpu, 1) if cpu is not None else None, "status": c.status,
                         "hourly_cost": c.hourly_cost, "autoscaling": c.autoscaling or {}, "address": c.address,
                         "config": c.config or {},
                         "created_at": iso(c.created_at)})

        spend: dict = {k: [0.0] * days for k in ("training", "batch", "inference", "other")}
        idx = {k: i for i, k in enumerate(keys)}
        for j in cur_jobs:
            i = idx.get(aware(j.created_at).strftime("%Y-%m-%d"))
            if i is not None:
                spend[SPEND_GROUP.get(j.kind, "other")][i] += j.cost_usd or 0
        spend_tot = {k: round(sum(v), 2) for k, v in spend.items()}

        inst: Counter = Counter()
        for c in clusters:
            inst[c.instance_type or c.backend] += c.vcpus
        total_v = sum(inst.values()) or 1
        top = inst.most_common(5)
        instance_usage = [{"instance": k, "vcpus": v, "pct": round(v / total_v * 100)} for k, v in top]
        if len(inst) > 5:
            rest = total_v - sum(v for _, v in top)
            instance_usage.append({"instance": "Others", "vcpus": rest, "pct": round(rest / total_v * 100)})

        nxt = sorted(((next_run(j.schedule), j) for j in scheduled if next_run(j.schedule)), key=lambda x: x[0] or "")
        errors = [c.name for c in clusters if c.status == "error"]
        at_max = [c.name for c in clusters if (c.autoscaling or {}).get("enabled") and c.nodes >= (c.autoscaling or {}).get("max_nodes", 10 ** 9)]
        org_q = None
        if ws.org_id:
            from ..db import Organization
            org = session.get(Organization, ws.org_id)
            org_q = (org.quotas or {}).get("max_vcpus") if org else None
        quota_ok = org_q is None or tot["vcpus"] <= org_q
        return {
            "period_days": days,
            "kpis": {
                "clusters": len(clusters), "clusters_new": len(clusters) - len(before),
                "vcpus": tot["vcpus"], "vcpus_change": change_pct(tot["vcpus"], tot_before["vcpus"]),
                "gpus": tot["gpus"], "gpus_change": change_pct(tot["gpus"], tot_before["gpus"]),
                "memory_gb": tot["memory_gb"], "memory_change": change_pct(tot["memory_gb"], tot_before["memory_gb"]),
                "running_jobs": sum(1 for j in live_jobs if j.status == "running"),
                "completed_jobs": completed, "completed_change": change_pct(completed, completed_prev),
                "cost": cost, "cost_change": change_pct(cost, cost_prev)},
            "utilization": {"days": keys, "cpu": bucket(pts, keys, name="cpu_pct"), "gpu": bucket(pts, keys, name="gpu_pct"),
                            "memory": bucket(pts, keys, name="mem_pct")},
            "usage": {"vcpus": {"used": round(used["vcpus"]), "total": cap["vcpus"]},
                      "gpus": {"used": round(used["gpus"]), "total": cap["gpus"]},
                      "memory_gb": {"used": round(used["memory_gb"], 1), "total": round(cap["memory_gb"], 1)}},
            "spend": {"days": keys, "series": {k: [round(x, 2) for x in v] for k, v in spend.items()},
                      "totals": spend_tot, "total": cost, "change": change_pct(cost, cost_prev)},
            "clusters": rows,
            "running_jobs": [{"id": j.id, "name": j.name, "kind": j.kind, "progress": round(j.progress or 0, 3),
                              "status": j.status, "duration_s": duration_s(j.started_at) if j.started_at else None,
                              "user": person(session, j.user_id), "cluster_id": j.cluster_id}
                             for j in sorted(live_jobs, key=lambda j: aware(j.created_at), reverse=True)
                             if j.status == "running"],
            "cluster_types": [{"kind": k, "count": n} for k, n in Counter(c.kind for c in clusters).most_common()],
            "instance_usage": instance_usage,
            "queue": {"running": sum(1 for j in live_jobs if j.status == "running"),
                      "queued": sum(1 for j in live_jobs if j.status == "queued"), "scheduled": len(scheduled),
                      "next": {"name": nxt[0][1].name, "at": nxt[0][0]} if nxt else None},
            "health": {"status": "healthy" if not errors else "degraded",
                       "message": "All compute clusters are operational. No critical issues detected." if not errors
                       else f"Clusters in error: {', '.join(errors)}",
                       "checks": {"cluster_health": not errors, "autoscaling": not at_max, "quota": quota_ok}},
            "running_clusters": len(running),
        }

    @app.post("/api/workspaces/{ws_name}/compute/clusters", status_code=201)
    def create_cluster(ws_name: str, body: ClusterIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "admin")
        if session.scalar(select(ComputeCluster).where(ComputeCluster.workspace_id == ws.id, ComputeCluster.name == body.name)):
            raise AuthError(409, f"A cluster named {body.name!r} already exists")
        data = body.model_dump()
        if body.backend == "local" and not body.vcpus:
            data.update(local_capacity())
        c = ComputeCluster(workspace_id=ws.id, created_by=user.id, **data)
        session.add(c)
        session.flush()
        audit(session, user.email or user.subject, "compute.cluster_created", workspace=ws.name, target=c.name,
              details={"kind": c.kind, "backend": c.backend, "vcpus": c.vcpus, "gpus": c.gpus})
        return {"id": c.id, "name": c.name}

    @app.post("/api/compute/clusters/{cluster_id}/action")
    def cluster_action(cluster_id: str, body: ClusterAction, user: User = Depends(current_user), session=Depends(db, scope="function")):
        c = cluster_row(session, user, cluster_id, "admin")
        before = {"status": c.status, "nodes": c.nodes}
        if body.action in ("start", "restart"):        # restart: the agent re-creates the nodes on its next sync
            c.status = "running"
        elif body.action == "stop":
            c.status = "stopped"
        else:
            if not body.nodes:
                raise AuthError(422, "scale needs 'nodes'")
            per = {k: getattr(c, k) / max(1, c.nodes) for k in ("vcpus", "gpus", "memory_gb", "hourly_cost")}
            c.nodes = body.nodes
            c.vcpus, c.gpus = int(per["vcpus"] * c.nodes), int(per["gpus"] * c.nodes)
            c.memory_gb, c.hourly_cost = per["memory_gb"] * c.nodes, per["hourly_cost"] * c.nodes
        c.updated_at = utcnow()
        from ..db import Workspace
        audit(session, user.email or user.subject, f"compute.cluster_{body.action}", workspace=session.get(Workspace, c.workspace_id).name,
              target=c.name, details={"before": before, "nodes": c.nodes, "status": c.status})
        return {"id": c.id, "status": c.status, "nodes": c.nodes}

    @app.post("/api/compute/clusters/{cluster_id}/metrics", status_code=202)
    def push_cluster_metrics(cluster_id: str, body: MetricsIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        c = cluster_row(session, user, cluster_id, "data_scientist")
        n = 0
        for p in body.points:
            if not isinstance(p, dict) or "name" not in p or "value" not in p:
                continue
            ts = dt.datetime.fromisoformat(p["ts"]) if p.get("ts") else utcnow()
            session.add(MetricPoint(workspace_id=c.workspace_id, entity=f"cluster:{c.id}", name=str(p["name"])[:60],
                                    value=float(p["value"]), ts=ts))
            n += 1
        return {"accepted": n}

    @app.get("/api/compute/clusters/{cluster_id}")
    def get_cluster(cluster_id: str, days: int = 7, user: User = Depends(current_user), session=Depends(db, scope="function")):
        c = cluster_row(session, user, cluster_id, "viewer")
        now, start, _ = window(days)
        pts = points(session, c.workspace_id, f"cluster:{c.id}", ("cpu_pct", "gpu_pct", "mem_pct"), start)
        keys = day_keys(days, now)
        jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.cluster_id == c.id).order_by(ComputeJob.created_at.desc()).limit(50)))
        return {"id": c.id, "name": c.name, "kind": c.kind, "backend": c.backend, "status": c.status, "nodes": c.nodes,
                "vcpus": c.vcpus, "gpus": c.gpus, "memory_gb": c.memory_gb, "hourly_cost": c.hourly_cost,
                "instance_type": c.instance_type, "autoscaling": c.autoscaling,
                "utilization": {"days": keys, "cpu": bucket(pts, keys, name="cpu_pct"), "gpu": bucket(pts, keys, name="gpu_pct"),
                                "memory": bucket(pts, keys, name="mem_pct")},
                "jobs": [{"id": j.id, "name": j.name, "kind": j.kind, "status": j.status, "progress": j.progress,
                          "created_at": iso(j.created_at)} for j in jobs]}
