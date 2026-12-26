"""Scheduling: recurring (cron) and one-time jobs, their runs, a calendar and SLA health.

A schedule whose ``config.batch`` holds a batch job (model, version, dataset ...) really runs in the
Hub: when it fires, a batch job is created and started like one submitted from Batch Jobs. Any other
schedule dispatches a queued ComputeJob on its cluster for that cluster's worker to pick up.

Schedules fire when something calls the tick: ``POST /api/workspaces/{ws}/schedules/tick`` (an
external cron or Kubernetes CronJob), or the Hub's own ticker thread when it runs with
``AC_HUB_SCHEDULER=1``. Missed fire times are not back-filled: the latest due time runs once and the
earlier ones count as missed runs on the health panel.
"""

from __future__ import annotations

import datetime as dt
import os
import threading
import time
from collections import Counter

from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import ComputeCluster, ComputeJob, JobSchedule, User, Workspace, utcnow
from ..security import AuthError, audit
from .common import aware, change_pct, day_keys, duration_s, iso, person, window

KINDS = ("etl", "training", "inference", "batch")
_DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]


def fires(cron: str, start: dt.datetime, end: dt.datetime, cap: int = 500) -> list[dt.datetime]:
    """Fire times of ``cron`` in ``(start, end]`` (UTC)."""
    out: list[dt.datetime] = []
    try:
        from croniter import croniter   # type: ignore[import-not-found]
        it = croniter(cron, start)
        while len(out) < cap:
            t = aware(it.get_next(dt.datetime))
            if t > end:
                break
            out.append(t)
        return out
    except ImportError:
        from ...bigdata.workflow import Workflow
        try:
            nxt = Workflow("x").next_runs(cron, n=cap, start=start)
        except Exception:  # noqa: BLE001 - needs croniter
            return []
        return [aware(t) for t in nxt if aware(t) <= end]
    except Exception:  # noqa: BLE001 - an invalid expression
        return []


def next_fire(sc: JobSchedule, now: dt.datetime | None = None) -> dt.datetime | None:
    now = now or utcnow()
    if sc.status != "active":
        return None
    if sc.cron:
        f = fires(sc.cron, now, now + dt.timedelta(days=400), cap=1)
        return f[0] if f else None
    if sc.run_at and sc.last_fired_at is None and aware(sc.run_at) > now:
        return aware(sc.run_at)
    return None


def _hm(h: str, m: str) -> str:
    hh, mm = int(h), int(m)
    return f"{hh % 12 or 12}:{mm:02d} {'AM' if hh < 12 else 'PM'}"


def describe_cron(cron: str | None) -> str:
    """A readable form of common cron expressions (times are UTC)."""
    if not cron:
        return "One-time"
    named = {"@hourly": "Hourly", "@daily": "Daily 12:00 AM", "@midnight": "Daily 12:00 AM", "@weekly": "Weekly (Sun 12:00 AM)",
             "@monthly": "Monthly (day 1, 12:00 AM)", "@yearly": "Yearly (Jan 1)", "@annually": "Yearly (Jan 1)"}
    if cron in named:
        return named[cron]
    p = cron.split()
    if len(p) != 5:
        return cron
    mi, h, dom, mon, dow = p
    try:
        if mi.startswith("*/") and h == "*" and dom == mon == dow == "*":
            return f"Every {int(mi[2:])} minutes"
        if mi.isdigit() and h.startswith("*/") and dom == mon == dow == "*":
            return f"Every {int(h[2:])} hours"
        if mi.isdigit() and h == "*" and dom == mon == dow == "*":
            return f"Hourly at :{int(mi):02d}"
        if mi.isdigit() and h.isdigit() and dom == mon == "*" and dow == "*":
            return f"Daily {_hm(h, mi)}"
        if mi.isdigit() and h.isdigit() and dom == mon == "*" and dow.isdigit():
            return f"{_DAYS[int(dow) % 7]} {_hm(h, mi)}"
        if mi.isdigit() and h.isdigit() and dom == mon == "*" and dow in ("1-5", "MON-FRI"):
            return f"Weekdays {_hm(h, mi)}"
        if mi.isdigit() and h.isdigit() and dom.isdigit() and mon == dow == "*":
            return f"Monthly (day {int(dom)}) {_hm(h, mi)}"
    except (ValueError, IndexError):
        pass
    return cron


def run_label(job_id: str) -> str:
    return f"R-{job_id[:6].upper()}"


class ScheduleIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    kind: str = Field(pattern="^(etl|training|inference|batch)$")
    cron: str | None = Field(default=None, max_length=100)
    run_at: dt.datetime | None = None
    target: str = Field(min_length=1, max_length=150)
    cluster_id: str | None = None
    timeout_minutes: int = Field(default=120, ge=1, le=7 * 24 * 60)
    retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_minutes: int = Field(default=10, ge=0, le=24 * 60)
    depends_on: list[str] = Field(default_factory=list)
    status: str = Field(default="active", pattern="^(active|draft|paused)$")
    batch: dict | None = None          # a batch job the Hub runs: model_name, version, dataset_id, batch_size ...
    command: list[str] | str | None = None   # what the cluster's worker runs (workers started with --allow-commands)


class SchedulePatch(BaseModel):
    cron: str | None = Field(default=None, max_length=100)
    target: str | None = Field(default=None, max_length=150)
    cluster_id: str | None = None
    timeout_minutes: int | None = Field(default=None, ge=1, le=7 * 24 * 60)
    retries: int | None = Field(default=None, ge=0, le=10)
    retry_backoff_minutes: int | None = Field(default=None, ge=0, le=24 * 60)
    depends_on: list[str] | None = None


class ScheduleAction(BaseModel):
    action: str = Field(pattern="^(pause|resume|disable|enable|run_now)$")


def _check_cron(cron: str) -> None:
    now = utcnow()
    if not fires(cron, now, now + dt.timedelta(days=400), cap=1):
        try:
            import croniter  # type: ignore[import-not-found]  # noqa: F401
            hint = "5 fields: minute hour day month weekday, e.g. '0 23 * * *'"
        except ImportError:
            hint = "@hourly, @daily, @weekly and */N work as they are; full cron needs: pip install croniter"
        raise AuthError(422, f"{cron!r} isn't a valid cron expression ({hint})")


def add_schedule_routes(app, d):
    db, current_user, workspace, authorize, Session = d.db, d.current_user, d.workspace, d.authorize, d.Session

    def sched_row(session, user, sid: str, minimum: str) -> tuple[JobSchedule, Workspace]:
        sc = session.get(JobSchedule, sid)
        if sc is None:
            raise AuthError(404, "Schedule not found")
        ws = session.get(Workspace, sc.workspace_id)
        authorize(session, user, ws, minimum)
        return sc, ws

    def fire(session, sc: JobSchedule, scheduled_for: dt.datetime | None, actor: str, user_id: str | None = None) -> tuple[ComputeJob, bool]:
        """Create the run for one fire time; returns (job, needs a batch thread)."""
        ws = session.get(Workspace, sc.workspace_id)
        cfg = sc.config or {}
        meta = {"scheduled_for": iso(scheduled_for), "timeout_minutes": sc.timeout_minutes, "retries": sc.retries,
                "retry_backoff_minutes": sc.retry_backoff_minutes, "dispatched_by": "scheduler"}
        if cfg.get("command"):
            meta["command"] = cfg["command"]
        if cfg.get("batch"):
            body = d.BatchJobIn(**{**cfg["batch"], "name": cfg["batch"].get("name") or sc.name, "run_now": False, "schedule": None})
            user = session.get(User, user_id or sc.created_by)
            job = d.create_batch_job(session, ws, user, body, schedule_id=sc.id)
            job.config = {**(job.config or {}), **meta}
            threaded = True
        else:
            job = ComputeJob(workspace_id=sc.workspace_id, cluster_id=sc.cluster_id, name=sc.target,
                             kind=sc.kind, status="queued", schedule_id=sc.id, user_id=user_id or sc.created_by, config=meta,
                             description=f"Run of schedule {sc.name}")
            session.add(job)
            session.flush()
            threaded = False
        sc.last_fired_at = scheduled_for or utcnow()
        if not sc.cron:
            sc.status = "done"
        audit(session, actor, "schedule.fired", workspace=ws.name, target=sc.name,
              details={"job": job.id, "scheduled_for": iso(scheduled_for), "runs_in_hub": threaded})
        return job, threaded

    def deps_ok(session, sc: JobSchedule) -> bool:
        for name in sc.depends_on or []:
            dep = session.scalar(select(JobSchedule).where(JobSchedule.workspace_id == sc.workspace_id, JobSchedule.name == name))
            if dep is None:
                continue
            last = session.scalar(select(ComputeJob).where(ComputeJob.schedule_id == dep.id).order_by(ComputeJob.created_at.desc()).limit(1))
            if last is None or last.status != "completed":
                return False
        return True

    def run_due(ws_id: str | None = None) -> list[str]:
        """Fire every schedule that is due (one run each); returns the created job ids."""
        now = utcnow()
        started, created = [], []
        with Session() as s:
            q = select(JobSchedule).where(JobSchedule.status == "active")
            if ws_id:
                q = q.where(JobSchedule.workspace_id == ws_id)
            for sc in s.scalars(q):
                due: dt.datetime | None = None
                if sc.cron:
                    f = fires(sc.cron, aware(sc.last_fired_at or sc.created_at), now, cap=2000)
                    due = f[-1] if f else None
                elif sc.run_at and sc.last_fired_at is None and aware(sc.run_at) <= now:
                    due = aware(sc.run_at)
                if due is None or not deps_ok(s, sc):
                    continue
                try:
                    job, threaded = fire(s, sc, due, "scheduler")
                except AuthError as exc:          # e.g. the model or dataset is gone: record it, keep going
                    ws = s.get(Workspace, sc.workspace_id)
                    sc.last_fired_at = due
                    audit(s, "scheduler", "schedule.failed_to_fire", workspace=ws.name, target=sc.name, details={"error": exc.message})
                    continue
                created.append(job.id)
                if threaded:
                    started.append(job.id)
            s.commit()
        for jid in started:
            d.start_batch(jid)
        return created

    d.run_due_schedules = run_due
    if os.environ.get("AC_HUB_SCHEDULER") == "1":            # the Hub's own ticker
        from ..cluster import acquire_lease, prune

        def loop():
            while True:
                # with several Hub servers, only the one holding the "scheduler" lease runs due work
                if acquire_lease(Session, "scheduler"):
                    for tick in [run_due] + list(getattr(d, "tick_hooks", [])):     # other modules' due work (AutoBI reports ...)
                        try:
                            tick()
                        except Exception:  # noqa: BLE001 - keep ticking
                            pass
                    try:
                        prune(Session)
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(float(os.environ.get("AC_HUB_SCHEDULER_INTERVAL", "30")))
        threading.Thread(target=loop, daemon=True, name="mlpilot-scheduler").start()

    # ── API ─────────────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/schedules", status_code=201)
    def create_schedule(ws_name: str, body: ScheduleIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        if not body.cron and not body.run_at:
            raise AuthError(422, "A schedule needs a cron expression or a one-time run_at")
        if body.cron:
            _check_cron(body.cron)
        if session.scalar(select(JobSchedule).where(JobSchedule.workspace_id == ws.id, JobSchedule.name == body.name)):
            raise AuthError(409, f"A schedule named {body.name!r} already exists")
        if body.cluster_id and session.get(ComputeCluster, body.cluster_id) is None:
            raise AuthError(404, "Cluster not found")
        cfg: dict = {}
        if body.command:
            cfg["command"] = body.command
        if body.batch:
            b = d.BatchJobIn(**{**body.batch, "name": body.batch.get("name") or body.name})    # validates it now
            cfg["batch"] = b.model_dump(exclude={"schedule", "run_now"})
        sc = JobSchedule(workspace_id=ws.id, name=body.name, kind=body.kind, cron=body.cron,
                         run_at=body.run_at if body.run_at is None or body.run_at.tzinfo else body.run_at.replace(tzinfo=dt.timezone.utc),
                         target=body.target, cluster_id=body.cluster_id, status=body.status, timeout_minutes=body.timeout_minutes,
                         retries=body.retries, retry_backoff_minutes=body.retry_backoff_minutes, depends_on=body.depends_on,
                         config=cfg, created_by=user.id)
        session.add(sc)
        session.flush()
        audit(session, user.email or user.subject, "schedule.created", workspace=ws.name, target=sc.name,
              details={"cron": sc.cron, "run_at": iso(sc.run_at), "kind": sc.kind, "runs_in_hub": bool(cfg)})
        return {"id": sc.id, "name": sc.name, "next_run": iso(next_fire(sc))}

    @app.patch("/api/schedules/{schedule_id}")
    def patch_schedule(schedule_id: str, body: SchedulePatch, user: User = Depends(current_user), session=Depends(db, scope="function")):
        sc, ws = sched_row(session, user, schedule_id, "data_scientist")
        changed = body.model_dump(exclude_none=True)
        if "cron" in changed:
            _check_cron(changed["cron"])
        for k, v in changed.items():
            setattr(sc, k, v)
        audit(session, user.email or user.subject, "schedule.updated", workspace=ws.name, target=sc.name, details=changed)
        return {"id": sc.id, "next_run": iso(next_fire(sc))}

    @app.post("/api/schedules/{schedule_id}/action")
    def schedule_action(schedule_id: str, body: ScheduleAction, user: User = Depends(current_user), session=Depends(db, scope="function")):
        sc, ws = sched_row(session, user, schedule_id, "data_scientist")
        a = body.action
        if a == "run_now":
            job, threaded = fire(session, sc, None, user.email or user.subject, user.id)
            if not sc.cron:
                sc.status = "done"
            session.commit()
            if threaded:
                d.start_batch(job.id)
            return {"id": sc.id, "job_id": job.id, "status": job.status, "runs_in_hub": threaded}
        new = {"pause": "paused", "resume": "active", "disable": "disabled", "enable": "active"}[a]
        if a == "pause" and sc.status != "active":
            raise AuthError(409, f"Can't pause a {sc.status} schedule")
        if a == "resume" and sc.status != "paused":
            raise AuthError(409, f"Can't resume a {sc.status} schedule")
        if a in ("resume", "enable"):
            sc.last_fired_at = utcnow()               # don't fire the times that passed while it was off
        sc.status = new
        audit(session, user.email or user.subject, f"schedule.{a}", workspace=ws.name, target=sc.name)
        return {"id": sc.id, "status": sc.status, "next_run": iso(next_fire(sc))}

    @app.post("/api/workspaces/{ws_name}/schedules/tick")
    def tick(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "admin")
        ws_id = ws.id
        session.commit()
        return {"fired": run_due(ws_id)}

    # ── Scheduling screen ───────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/scheduling")
    def scheduling_view(ws_name: str, days: int = 7, month: str | None = None, selected: str | None = None,
                        user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        scheds = list(session.scalars(select(JobSchedule).where(JobSchedule.workspace_id == ws.id).order_by(JobSchedule.created_at)))
        ids = [s.id for s in scheds]
        runs = list(session.scalars(select(ComputeJob).where(ComputeJob.schedule_id.in_(ids)).order_by(ComputeJob.created_at.desc()))) if ids else []
        clusters = {c.id: c.name for c in session.scalars(select(ComputeCluster).where(ComputeCluster.workspace_id == ws.id))}
        by_sched: dict = {}
        for r in runs:
            by_sched.setdefault(r.schedule_id, []).append(r)
        cur = [r for r in runs if aware(r.created_at) >= start]
        old = [r for r in runs if prev <= aware(r.created_at) < start]

        def avg_dur(rs):
            v = [duration_s(r.started_at, r.finished_at) for r in rs if r.status == "completed" and r.started_at and r.finished_at]
            return round(sum(v) / len(v)) if v else None

        rows = []
        upcoming = []
        for sc in scheds:
            nf = next_fire(sc, now)
            last = (by_sched.get(sc.id) or [None])[0]
            if sc.status == "active":
                if sc.cron:
                    upcoming += [(t, sc) for t in fires(sc.cron, now, now + dt.timedelta(days=2), cap=50)]
                elif nf:
                    upcoming.append((nf, sc))
            rows.append({"id": sc.id, "name": sc.name, "kind": sc.kind, "cron": sc.cron, "cron_text": describe_cron(sc.cron),
                         "run_at": iso(sc.run_at), "target": sc.target, "cluster": clusters.get(sc.cluster_id or ""),
                         "cluster_id": sc.cluster_id, "status": sc.status, "next_run": iso(nf), "runs_in_hub": bool((sc.config or {}).get("batch")),
                         "last_run": {"status": last.status, "at": iso(last.started_at or last.created_at),
                                      "duration_s": duration_s(last.started_at, last.finished_at) if last.started_at else None} if last else None})
        upcoming.sort(key=lambda x: x[0])
        in_24h = sum(1 for t, _ in upcoming if t <= now + dt.timedelta(hours=24))

        keys = day_keys(days, now)
        trend = {"successful": [0] * days, "failed": [0] * days, "running": [0] * days}
        for r in cur:
            k = aware(r.created_at).strftime("%Y-%m-%d")
            if k in keys:
                i = keys.index(k)
                trend["successful" if r.status == "completed" else "failed" if r.status == "failed" else "running"][i] += 1

        # health: SLA (finished within the timeout), on time (started within 5 min of the fire time), missed fires
        finished = [r for r in cur if r.status in ("completed", "failed")]
        sla_ok = [r for r in finished if r.status == "completed" and r.started_at and r.finished_at
                  and (duration_s(r.started_at, r.finished_at) or 0) <= 60 * int((r.config or {}).get("timeout_minutes") or 10 ** 6)]
        timed = [r for r in cur if (r.config or {}).get("scheduled_for") and r.started_at]
        on_time = [r for r in timed if abs((aware(r.started_at) - dt.datetime.fromisoformat(r.config["scheduled_for"])).total_seconds()) <= 300]
        missed = 0
        for sc in scheds:
            if sc.status == "active" and sc.cron:
                expected = fires(sc.cron, max(start, aware(sc.created_at)), now, cap=5000)
                got = sum(1 for r in by_sched.get(sc.id, []) if aware(r.created_at) >= start)
                missed += max(0, len(expected) - got)
        n_fail = sum(r.status == "failed" for r in cur)
        sla = round(len(sla_ok) / len(finished) * 100, 1) if finished else None
        healthy = n_fail == 0 and missed == 0 and (sla is None or sla >= 95)

        # calendar: past days show runs, today and later show the fires still to come
        try:
            m0 = dt.datetime.strptime(month, "%Y-%m").replace(tzinfo=dt.timezone.utc) if month else now.replace(day=1)
        except ValueError:
            raise AuthError(422, "month must look like 2026-12") from None
        m0 = m0.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        m1 = (m0 + dt.timedelta(days=32)).replace(day=1)
        cal: dict = {}
        for r in runs:
            t = aware(r.created_at)
            if m0 <= t < m1:
                c = cal.setdefault(t.strftime("%Y-%m-%d"), Counter())
                c["success" if r.status == "completed" else "failed" if r.status == "failed" else "running"] += 1
        if m1 > now:
            for sc in scheds:
                if sc.status != "active":
                    continue
                ts = fires(sc.cron, max(now, m0), m1 - dt.timedelta(seconds=1), cap=500) if sc.cron else (
                    [aware(sc.run_at)] if sc.run_at and sc.last_fired_at is None and max(now, m0) <= aware(sc.run_at) < m1 else [])
                for t in ts:
                    cal.setdefault(t.strftime("%Y-%m-%d"), Counter())["scheduled"] += 1

        sel = next((s for s in scheds if s.id == selected), None) or next((s for s in scheds if s.status == "active"),
                                                                           scheds[0] if scheds else None)
        detail = None
        if sel is not None:
            sruns = by_sched.get(sel.id, [])
            last = sruns[0] if sruns else None
            detail = {"id": sel.id, "name": sel.name, "kind": sel.kind, "status": sel.status, "cron": sel.cron,
                      "cron_text": describe_cron(sel.cron), "run_at": iso(sel.run_at), "target": sel.target,
                      "cluster": clusters.get(sel.cluster_id or ""), "timeout_minutes": sel.timeout_minutes,
                      "retries": sel.retries, "retry_backoff_minutes": sel.retry_backoff_minutes, "depends_on": sel.depends_on or [],
                      "runs_in_hub": bool((sel.config or {}).get("batch")), "batch": (sel.config or {}).get("batch"),
                      "created_by": person(session, sel.created_by), "created_at": iso(sel.created_at), "next_run": iso(next_fire(sel, now)),
                      "last_run": {"status": last.status, "at": iso(last.started_at or last.created_at),
                                   "duration_s": duration_s(last.started_at, last.finished_at) if last.started_at else None} if last else None,
                      "runs": [{"id": r.id, "label": run_label(r.id), "status": r.status, "started_at": iso(r.started_at or r.created_at),
                                "duration_s": duration_s(r.started_at, r.finished_at) if r.started_at else None,
                                "records": r.records_done, "error": (r.error or "")[:300] or None} for r in sruns[:10]]}
        st = Counter(s.status for s in scheds)
        before = [s for s in scheds if aware(s.created_at) < start]
        nxt = upcoming[0] if upcoming else None
        rt, rt_old = avg_dur(cur), avg_dur(old)
        return {
            "period_days": days,
            "kpis": {"total": len(scheds), "total_change": change_pct(len(scheds), len(before)), "active": st.get("active", 0),
                     "paused": st.get("paused", 0), "upcoming_24h": in_24h,
                     "completed": sum(r.status == "completed" for r in cur),
                     "completed_change": change_pct(sum(r.status == "completed" for r in cur), sum(r.status == "completed" for r in old)),
                     "failed": n_fail, "next_run": {"at": iso(nxt[0]), "name": nxt[1].name} if nxt else None,
                     "avg_duration_s": rt, "avg_duration_change": change_pct(rt, rt_old)},
            "overview": [{"key": "active", "count": st.get("active", 0)}, {"key": "paused", "count": st.get("paused", 0)},
                         {"key": "one_time", "count": sum(1 for s in scheds if not s.cron and s.status in ("active", "paused"))},
                         {"key": "disabled", "count": st.get("disabled", 0)}, {"key": "draft", "count": st.get("draft", 0)},
                         {"key": "done", "count": st.get("done", 0)}],
            "next_runs": [{"id": s.id, "name": s.name, "kind": s.kind, "at": iso(t)} for t, s in upcoming[:5]],
            "trend": {"days": keys, **trend},
            "schedules": rows, "selected": detail,
            "calendar": {"month": m0.strftime("%Y-%m"), "days": {k: dict(v) for k, v in cal.items()}},
            "health": {"status": "healthy" if healthy else "attention", "sla_pct": sla,
                       "on_time_pct": round(len(on_time) / len(timed) * 100, 1) if timed else None,
                       "missed": missed, "failed": n_fail,
                       "ticker": os.environ.get("AC_HUB_SCHEDULER") == "1"},
            "clusters": [{"id": k, "name": v} for k, v in clusters.items()],
        }
