"""Clusters and Jobs screens: every cluster with its cost, live utilization and events, and every job
with filters, trends and a detail panel.

Utilization is the metric points cluster agents push (``cluster:<id>`` ``cpu_pct`` / ``gpu_pct`` /
``mem_pct`` / ``disk_pct``); the Hub's own ``local`` cluster is sampled automatically. Costs are the
recorded cost of jobs; events are the audit log entries about the cluster or job.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter

from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import AuditEntry, ComputeCluster, ComputeJob, Project, User, Workspace, utcnow
from ..security import AuthError, audit
from .common import (aware, bucket, change_pct, day_keys, duration_s, hour_keys, iso, latest, mean, person, points,
                     window)
from .compute import sample_local
from .jobs import job_json, short_id

LIVE = ("running", "queued", "paused")


class ClusterPatch(BaseModel):
    autoscaling: dict | None = None            # {"enabled", "min_nodes", "max_nodes", "scale_up_cpu", "scale_down_cpu"}
    config: dict | None = None                 # {"description", "environment", "region", "env"}
    instance_type: str | None = Field(default=None, max_length=50)
    hourly_cost: float | None = Field(default=None, ge=0)


def _util_series(session, ws_id: str, cluster_ids: list[str], hours: int = 24) -> dict:
    """Hourly CPU / GPU / memory for the last ``hours`` hours, the current value and the change in
    percentage points against the hours before."""
    now = utcnow()
    since = now - dt.timedelta(hours=hours * 2)
    pts = points(session, ws_id, [f"cluster:{c}" for c in cluster_ids], ("cpu_pct", "gpu_pct", "mem_pct", "disk_pct"), since) \
        if cluster_ids else []
    keys = hour_keys(hours, now)
    cut = now - dt.timedelta(hours=hours)
    out: dict = {"hours": keys}
    for name, key in (("cpu_pct", "cpu"), ("gpu_pct", "gpu"), ("mem_pct", "memory"), ("disk_pct", "disk")):
        cur = [p for p in pts if p.name == name and aware(p.ts) >= cut]
        old = [p for p in pts if p.name == name and aware(p.ts) < cut]
        series = bucket(cur, keys, by="hour")
        now_v = latest(cur, name)
        prev_avg, cur_avg = mean(p.value for p in old), mean(p.value for p in cur)
        out[key] = {"series": series, "current": round(now_v, 1) if now_v is not None else None,
                    "change_pp": round(cur_avg - prev_avg, 1) if cur_avg is not None and prev_avg is not None else None}
    return out


def add_fleet_routes(app, d):
    db, current_user, workspace, authorize = d.db, d.current_user, d.workspace, d.authorize

    def cluster_row(session, user, cluster_id: str, minimum: str) -> tuple[ComputeCluster, Workspace]:
        c = session.get(ComputeCluster, cluster_id)
        if c is None:
            raise AuthError(404, "Cluster not found")
        ws = session.get(Workspace, c.workspace_id)
        authorize(session, user, ws, minimum)
        return c, ws

    @app.patch("/api/compute/clusters/{cluster_id}")
    def patch_cluster(cluster_id: str, body: ClusterPatch, user: User = Depends(current_user), session=Depends(db, scope="function")):
        c, ws = cluster_row(session, user, cluster_id, "admin")
        changed = body.model_dump(exclude_none=True)
        if "autoscaling" in changed:
            a = {**(c.autoscaling or {}), **changed["autoscaling"]}
            lo, hi = a.get("min_nodes"), a.get("max_nodes")
            if lo is not None and hi is not None and int(lo) > int(hi):
                raise AuthError(422, "min_nodes can't be larger than max_nodes")
            c.autoscaling = a
        if "config" in changed:
            c.config = {**(c.config or {}), **changed["config"]}
        if "instance_type" in changed:
            c.instance_type = changed["instance_type"]
        if "hourly_cost" in changed:
            c.hourly_cost = changed["hourly_cost"]
        c.updated_at = utcnow()
        audit(session, user.email or user.subject, "compute.cluster_updated", workspace=ws.name, target=c.name, details=changed)
        return {"id": c.id, "autoscaling": c.autoscaling, "config": c.config}

    # ── Clusters screen ────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/clusters")
    def clusters_view(ws_name: str, days: int = 7, selected: str | None = None, user: User = Depends(current_user),
                      session=Depends(db, scope="function")):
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
        jobs = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.created_at >= start)))
        cost: Counter = Counter()
        for j in jobs:
            if j.cluster_id:
                cost[j.cluster_id] += j.cost_usd or 0
        pts = points(session, ws.id, "cluster:*", ("cpu_pct",), now - dt.timedelta(hours=6))
        before = [c for c in clusters if aware(c.created_at) < start]
        tot = {k: sum(getattr(c, k) for c in clusters) for k in ("vcpus", "gpus", "memory_gb")}
        tot_b = {k: sum(getattr(c, k) for c in before) for k in ("vcpus", "gpus", "memory_gb")}
        rows = []
        for c in clusters:
            cpu = latest([p for p in pts if p.entity == f"cluster:{c.id}"], "cpu_pct")
            rows.append({"id": c.id, "name": c.name, "kind": c.kind, "backend": c.backend, "instance_type": c.instance_type,
                         "nodes": c.nodes, "vcpus": c.vcpus, "gpus": c.gpus, "memory_gb": c.memory_gb, "status": c.status,
                         "utilization": round(cpu, 1) if cpu is not None and c.status == "running" else None,
                         "cost_period": round(cost.get(c.id, 0.0), 2), "hourly_cost": c.hourly_cost,
                         "env": (c.config or {}).get("env")})
        sel = next((c for c in clusters if c.id == selected), None) or next(
            (c for c in clusters if c.status == "running" and c.gpus), next((c for c in clusters if c.status == "running"),
                                                                          clusters[0] if clusters else None))
        detail = None
        if sel is not None:
            sj = list(session.scalars(select(ComputeJob).where(ComputeJob.cluster_id == sel.id)
                                      .order_by(ComputeJob.created_at.desc()).limit(25)))
            events = list(session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name, AuditEntry.target == sel.name,
                                                                   AuditEntry.action.startswith("compute."))
                                          .order_by(AuditEntry.id.desc()).limit(25)))
            cfg = sel.config or {}
            detail = {"id": sel.id, "name": sel.name, "kind": sel.kind, "backend": sel.backend, "status": sel.status,
                      "instance_type": sel.instance_type, "nodes": sel.nodes, "vcpus": sel.vcpus, "gpus": sel.gpus,
                      "memory_gb": sel.memory_gb, "hourly_cost": sel.hourly_cost, "address": sel.address,
                      "autoscaling": sel.autoscaling or {}, "description": cfg.get("description"),
                      "environment": cfg.get("environment"), "region": cfg.get("region"),
                      "created_by": person(session, sel.created_by), "created_at": iso(sel.created_at),
                      "cost_period": round(cost.get(sel.id, 0.0), 2),
                      "utilization": _util_series(session, ws.id, [sel.id]),
                      "jobs": [job_json(session, j) for j in sj],
                      "jobs_running": sum(1 for j in sj if j.status in LIVE),
                      "events": [{"at": iso(e.ts), "action": e.action, "actor": e.actor, "details": e.details} for e in events],
                      "workers": {w["name"]: w for w in (d.workers_online(sel) if hasattr(d, "workers_online") else [])}}
        st = Counter(c.status for c in clusters)
        return {
            "period_days": days,
            "kpis": {"clusters": len(clusters), "clusters_new": len(clusters) - len(before), "running": st.get("running", 0),
                     "pending": st.get("provisioning", 0), "stopped": st.get("stopped", 0) + st.get("error", 0),
                     "vcpus": tot["vcpus"], "vcpus_change": change_pct(tot["vcpus"], tot_b["vcpus"]),
                     "gpus": tot["gpus"], "gpus_change": change_pct(tot["gpus"], tot_b["gpus"]),
                     "memory_gb": round(tot["memory_gb"], 1), "memory_change": change_pct(tot["memory_gb"], tot_b["memory_gb"])},
            "clusters": rows, "selected": detail,
        }

    # ── Jobs screen ────────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/jobs")
    def jobs_view(ws_name: str, days: int = 7, kind: str | None = None, status: str | None = None, cluster: str | None = None,
                  project: str | None = None, q: str | None = None, page: int = 1, per_page: int = 8,
                  selected: str | None = None, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        per_page = max(1, min(per_page, 100))
        if hasattr(d, "recover_lost"):
            d.recover_lost(session, ws.id)
        now, start, prev = window(days)
        recent = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.created_at >= prev)
                                      .order_by(ComputeJob.created_at.desc())))
        live = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.status.in_(LIVE))))
        cur = [j for j in recent if aware(j.created_at) >= start]
        old = [j for j in recent if aware(j.created_at) < start]

        def runtime(js):
            v = [duration_s(j.started_at, j.finished_at) for j in js if j.status == "completed" and j.started_at and j.finished_at]
            return round(sum(v) / len(v)) if v else None
        n_done, n_done_old = sum(j.status == "completed" for j in cur), sum(j.status == "completed" for j in old)
        n_fail, n_fail_old = sum(j.status == "failed" for j in cur), sum(j.status == "failed" for j in old)
        cost, cost_old = sum(j.cost_usd or 0 for j in cur), sum(j.cost_usd or 0 for j in old)
        rt, rt_old = runtime(cur), runtime(old)

        # trend: per day, jobs finished (completed / failed) and jobs running at the end of the day
        keys = day_keys(days, now)
        trend = {"completed": [0] * days, "failed": [0] * days, "running": [0] * days}
        span = cur + [j for j in live if j not in cur]
        for i, k in enumerate(keys):
            end = dt.datetime.fromisoformat(k).replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
            end = min(end, now)
            for j in span:
                f = aware(j.finished_at)
                if f is not None and f.strftime("%Y-%m-%d") == k:
                    if j.status == "completed":
                        trend["completed"][i] += 1
                    elif j.status == "failed":
                        trend["failed"][i] += 1
                s0 = aware(j.started_at)
                if s0 is not None and s0 <= end and (f is None or f > end) and j.status in ("running", "paused", "completed", "failed"):
                    trend["running"][i] += 1

        # the job list: everything in the period plus whatever is live now, filtered
        listed = cur + [j for j in live if j not in cur]
        listed.sort(key=lambda j: aware(j.created_at), reverse=True)
        clusters = {c.id: c for c in session.scalars(select(ComputeCluster).where(ComputeCluster.workspace_id == ws.id))}
        projects = {p.id: p.name for p in session.scalars(select(Project).where(Project.workspace_id == ws.id))}
        if kind:
            listed = [j for j in listed if j.kind == kind]
        if status:
            listed = [j for j in listed if j.status == status]
        if cluster:
            listed = [j for j in listed if j.cluster_id == cluster]
        if project:
            listed = [j for j in listed if (j.config or {}).get("project_id") == project]
        if q:
            ql = q.lower()
            listed = [j for j in listed if ql in j.name.lower() or ql in short_id(j.id).lower()
                      or any(ql in str(t).lower() for t in (j.config or {}).get("tags", []))]
        total = len(listed)
        page = max(1, min(page, max(1, -(-total // per_page))))
        page_rows = listed[(page - 1) * per_page: page * per_page]

        def row(j):
            r = job_json(session, j)
            c = clusters.get(j.cluster_id or "")
            r["cluster"] = c.name if c else None
            return r
        sel = session.get(ComputeJob, selected) if selected else None
        if sel is None or sel.workspace_id != ws.id:
            sel = next((j for j in listed if j.status == "running"), listed[0] if listed else None)
        detail = None
        if sel is not None:
            detail = job_json(session, sel, detail=True)
            c = clusters.get(sel.cluster_id or "")
            cfg = sel.config or {}
            detail["cluster"] = ({"id": c.id, "name": c.name, "instance_type": c.instance_type, "nodes": c.nodes, "vcpus": c.vcpus,
                                  "gpus": c.gpus, "memory_gb": c.memory_gb, "backend": c.backend} if c else None)
            detail["project"] = projects.get(cfg.get("project_id") or "")
            detail["tags"] = cfg.get("tags") or []
            events = list(session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name, AuditEntry.target == sel.name,
                                                                   AuditEntry.action.startswith("job."))
                                          .order_by(AuditEntry.id.desc()).limit(30)))
            log: list[dict] = [{"at": iso(sel.created_at), "event": "Job created"}]
            if sel.started_at:
                log.append({"at": iso(sel.started_at), "event": "Started" + (f" on {c.name}" if c else "")})
            log += [{"at": iso(e.ts), "event": e.action.split(".", 1)[1].replace("_", " ").capitalize(), "by": e.actor,
                     "details": e.details} for e in reversed(events)]
            if sel.finished_at:
                log.append({"at": iso(sel.finished_at), "event": sel.status.capitalize()})
            if sel.error:
                log.append({"at": iso(sel.finished_at), "event": "Error", "details": {"error": sel.error}})
            detail["log"] = log
            detail["artifacts"] = [a for a in ({"kind": "input", "uri": sel.input_uri}, {"kind": "output", "uri": sel.output_uri}) if a["uri"]]
            detail["utilization"] = _util_series(session, ws.id, [c.id]) if c else None
            detail["can_restart"] = sel.kind == "batch" or (sel.kind == "training" and bool(cfg.get("spec")))
            detail["logs"] = (cfg.get("logs") or [])[-200:]
            detail["last_metrics"] = cfg.get("last_metrics")
            detail["run_id"] = cfg.get("run_id")
            detail["worker"] = cfg.get("worker")
            detail["attempts"] = cfg.get("attempts")
            detail["recovered"] = cfg.get("recovered")

        by_status = Counter(j.status for j in cur + [j for j in live if j not in cur])
        return {
            "period_days": days,
            "kpis": {"total": len(cur), "total_change": change_pct(len(cur), len(old)),
                     "running": sum(j.status == "running" for j in live), "queued": sum(j.status == "queued" for j in live),
                     "completed": n_done, "completed_change": change_pct(n_done, n_done_old),
                     "failed": n_fail, "failed_change": change_pct(n_fail, n_fail_old),
                     "avg_runtime_s": rt, "avg_runtime_change": change_pct(rt, rt_old),
                     "cost": round(cost, 2), "cost_change": change_pct(cost, cost_old)},
            "by_type": [{"kind": k, "count": n, "cost": round(sum(j.cost_usd or 0 for j in cur if j.kind == k), 2)}
                        for k, n in Counter(j.kind for j in cur).most_common()],
            "by_status": [{"status": k, "count": n} for k, n in by_status.most_common()],
            "trend": {"days": keys, **trend},
            "jobs": [row(j) for j in page_rows], "total": total, "page": page, "per_page": per_page,
            "selected": detail,
            "filters": {"clusters": [{"id": c.id, "name": c.name} for c in clusters.values()],
                        "projects": [{"id": k, "name": v} for k, v in projects.items()],
                        "kinds": sorted({j.kind for j in recent} | {j.kind for j in live})},
        }
