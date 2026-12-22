"""Alerts and incidents: intake, triage, SLAs, root-cause analysis, remediation and metrics.

Root cause analysis is evidence based, not generative: it reads the drift reports and monitoring
results stored for the incident's model / datasets and ranks the likely causes (data drift, data
quality, infrastructure, a recent release), with a confidence derived from how strong that evidence
is. Remediation records an action and, for model incidents, queues a retraining job.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter

from fastapi import Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import Alert, ComputeJob, Dataset, Deployment, DriftReportRow, Incident, MonitorResult, User, Workspace, utcnow
from ..security import AuthError, audit
from .common import aware, change_pct, day_keys, iso, mean, person, window

SEVERITIES = ("critical", "high", "medium", "low")
_SEV_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}
CATEGORIES = ("model", "data_drift", "data_quality", "infrastructure", "pipeline", "other")
SLA_MINUTES = {"critical": 60 * 3, "high": 60 * 6, "medium": 60 * 24, "low": 60 * 72}


class AlertIn(BaseModel):
    severity: str = Field(pattern="^(critical|high|medium|low)$")
    category: str = Field(pattern="^(model|data_drift|data_quality|infrastructure|pipeline|other)$")
    title: str = Field(min_length=3, max_length=300)
    entity: str | None = Field(default=None, max_length=150)
    details: dict = {}
    open_incident: bool | None = None          # default: yes for critical / high


class IncidentIn(BaseModel):
    title: str = Field(min_length=3, max_length=300)
    category: str = Field(pattern="^(model|data_drift|data_quality|infrastructure|pipeline|other)$")
    severity: str = Field(pattern="^(critical|high|medium|low)$")
    model_name: str | None = Field(default=None, max_length=100)
    environment: str | None = Field(default=None, pattern="^(dev|staging|production)$")
    impact: str | None = Field(default=None, max_length=300)
    assignee_id: str | None = None
    sla_minutes: int | None = Field(default=None, ge=5, le=60 * 24 * 30)


class IncidentUpdate(BaseModel):
    status: str | None = Field(default=None, pattern="^(open|in_progress|resolved)$")
    assignee_id: str | None = None
    severity: str | None = Field(default=None, pattern="^(critical|high|medium|low)$")
    comment: str | None = Field(default=None, max_length=4000)


def open_incident(session, ws_id: str, *, title, category, severity, by: str, model_name=None, environment=None, impact=None,
                  assignee_id=None, sla_minutes=None) -> Incident:
    now = utcnow()
    inc = Incident(workspace_id=ws_id, title=title, category=category, severity=severity, model_name=model_name,
                   environment=environment, impact=impact, assignee_id=assignee_id, created_by=by,
                   sla_due_at=now + dt.timedelta(minutes=sla_minutes or SLA_MINUTES[severity]),
                   timeline=[{"at": iso(now), "event": "Incident created", "by": by}])
    if assignee_id:
        inc.timeline.append({"at": iso(now), "event": "Assigned", "by": by, "assignee": assignee_id})
    session.add(inc)
    session.flush()
    return inc


def analyze(session, inc: Incident) -> dict:
    """Rank likely causes from stored evidence; confidence grows with the strength of the signal."""
    causes = []
    if inc.model_name:
        reps = list(session.scalars(select(DriftReportRow).where(DriftReportRow.workspace_id == inc.workspace_id)
                                    .order_by(DriftReportRow.created_at.desc()).limit(200)))
        from ..db import ModelVersion
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == inc.workspace_id,
                                                       ModelVersion.model_name == inc.model_name)
                            .order_by(ModelVersion.version.desc()).limit(1))
        related = {(mv.details or {}).get("training_dataset")} if mv else set()
        if mv and (mv.details or {}).get("project_id"):
            related |= {dd.name for dd in session.scalars(select(Dataset).where(Dataset.project_id == mv.details["project_id"]))}
        latest_by: dict = {}
        for r in reps:
            latest_by.setdefault((r.entity_name, r.drift_type), r)
        ordered = sorted(latest_by.values(), key=lambda r: (0 if r.entity_name == inc.model_name and r.drift_type != "prediction"
                                                            else 1 if r.entity_name in related else 2, -r.psi))
        for r in ordered:
            if r.entity_name != inc.model_name and r.entity_name not in related:
                continue
            if r.level == "none":
                continue
            top = [f for f in r.features if f.get("level") in ("high", "moderate")][:2]
            if not top:
                continue
            strength = min(0.95, 0.45 + r.psi)          # PSI 0.25 -> 0.70, 0.5 -> 0.95
            feats = " and ".join(f"{f['feature']} (PSI: {f['psi']:.2f})" for f in top)
            causes.append({"cause": "data_drift", "confidence": round(strength, 2), "entity": r.entity_name,
                           "summary": f"Performance drop is likely due to data drift in {feats} in the latest "
                                      f"{'production ' if (inc.environment or '') == 'production' else ''}data ({r.entity_name}).",
                           "evidence": {"report_id": r.id, "features": top}})
            break
        mons = list(session.scalars(select(MonitorResult).where(MonitorResult.workspace_id == inc.workspace_id,
                                                                MonitorResult.model_name == inc.model_name)
                                    .order_by(MonitorResult.checked_at.desc()).limit(5)))
        if mons and (mons[0].drift_share or 0) > 0.2:
            causes.append({"cause": "covariate_shift", "confidence": round(min(0.9, 0.4 + mons[0].drift_share), 2),
                           "summary": f"{mons[0].drift_share:.0%} of input features drifted in the latest monitoring check.",
                           "evidence": {"checked_at": iso(mons[0].checked_at)}})
        deps = list(session.scalars(select(Deployment).where(Deployment.workspace_id == inc.workspace_id,
                                                             Deployment.model_name == inc.model_name)
                                    .order_by(Deployment.created_at.desc()).limit(1)))
        if deps and (aware(inc.created_at) - aware(deps[0].created_at)) < dt.timedelta(hours=24):
            causes.append({"cause": "bad_release", "confidence": 0.6,
                           "summary": f"v{deps[0].version} was released less than 24 hours before the incident.",
                           "evidence": {"deployment_id": deps[0].id}})
    if inc.category == "infrastructure":
        causes.append({"cause": "infrastructure", "confidence": 0.55, "summary": "Infrastructure alert: check node health, "
                       "autoscaling limits and upstream dependencies.", "evidence": {}})
    if inc.category == "data_quality":
        causes.append({"cause": "upstream_data", "confidence": 0.6, "summary": "An upstream data quality problem: validate the "
                       "source and the latest ingestion.", "evidence": {}})
    causes.sort(key=lambda c: -c["confidence"])
    if not causes:
        return {"summary": "No supporting evidence found yet in drift reports, monitoring or releases.", "confidence": 0.0,
                "causes": []}
    return {"summary": causes[0]["summary"], "confidence": causes[0]["confidence"], "cause": causes[0]["cause"], "causes": causes}


def add_incident_routes(app, d):
    db, current_user, workspace, authorize = d.db, d.current_user, d.workspace, d.authorize

    def incident_row(session, user, inc_id: int, minimum: str) -> tuple[Incident, Workspace]:
        inc = session.get(Incident, inc_id)
        if inc is None:
            raise AuthError(404, "Incident not found")
        ws = session.get(Workspace, inc.workspace_id)
        authorize(session, user, ws, minimum)
        return inc, ws

    def inc_json(session, i: Incident, now) -> dict:
        sla = (aware(i.sla_due_at) - now).total_seconds() / 60 if i.sla_due_at and i.status != "resolved" else None
        return {"id": i.id, "key": f"INC-{i.id}", "title": i.title, "category": i.category, "severity": i.severity,
                "status": i.status, "model_name": i.model_name, "environment": i.environment, "impact": i.impact,
                "assignee": person(session, i.assignee_id), "created_at": iso(i.created_at), "sla_minutes_left": round(sla) if sla is not None else None,
                "sla_due_at": iso(i.sla_due_at), "root_cause": i.root_cause or {}, "timeline": i.timeline or [],
                "resolved_at": iso(i.resolved_at)}

    @app.get("/api/workspaces/{ws_name}/console/incidents")
    def incidents_overview(ws_name: str, days: int = 7, selected: int | None = None, severity: str | None = None,
                           status: str | None = None, category: str | None = None, q: str | None = None,
                           user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        alerts = list(session.scalars(select(Alert).where(Alert.workspace_id == ws.id, Alert.created_at >= prev)))
        cur_a = [a for a in alerts if aware(a.created_at) >= start]
        prev_a = [a for a in alerts if aware(a.created_at) < start]
        incs = list(session.scalars(select(Incident).where(Incident.workspace_id == ws.id).order_by(Incident.created_at.desc())))
        open_i = [i for i in incs if i.status != "resolved"]

        def resolved_in(a, b=None):
            return [i for i in incs if i.resolved_at and aware(i.resolved_at) >= a and (b is None or aware(i.resolved_at) < b)]

        res_cur, res_prev = resolved_in(start), resolved_in(prev, start)
        ttr = lambda xs: mean((aware(i.resolved_at) - aware(i.created_at)).total_seconds() / 60 for i in xs)  # noqa: E731
        tta = lambda xs: mean((aware(i.acknowledged_at) - aware(i.created_at)).total_seconds() / 60  # noqa: E731
                              for i in xs if i.acknowledged_at)
        created_cur = [i for i in incs if aware(i.created_at) >= start]
        created_prev = [i for i in incs if prev <= aware(i.created_at) < start]

        def sla_ok(xs):
            done = [i for i in xs if i.sla_due_at]
            return round(sum(1 for i in done if aware(i.resolved_at) <= aware(i.sla_due_at)) / len(done) * 100, 1) if done else None

        def rate(created, resolved):
            return round(len(resolved) / len(created) * 100, 1) if created else None

        keys = day_keys(days, now)
        trend = {s: [0] * days for s in SEVERITIES}
        for a in cur_a:
            k = aware(a.created_at).strftime("%Y-%m-%d")
            if k in keys:
                trend[a.severity][keys.index(k)] += 1
        table = [i for i in open_i if (not severity or i.severity == severity) and (not status or i.status == status)
                 and (not category or i.category == category) and (not q or q.lower() in i.title.lower() or q.lower() in f"inc-{i.id}")]
        rank = {s: n for n, s in enumerate(SEVERITIES)}
        table.sort(key=lambda i: (rank.get(i.severity, 9), -aware(i.created_at).timestamp()))
        sel = session.get(Incident, selected) if selected else (table[0] if table else None)
        if sel is not None and sel.workspace_id != ws.id:
            sel = None
        m = {"mtta": tta(created_cur), "mtta_prev": tta(created_prev), "mttr": ttr(res_cur), "mttr_prev": ttr(res_prev)}
        return {
            "period_days": days,
            "kpis": {"alerts": len(cur_a), "alerts_change": change_pct(len(cur_a), len(prev_a)),
                     **{s: sum(1 for a in cur_a if a.severity == s) for s in SEVERITIES},
                     "open_incidents": len(open_i), "resolved": len(res_cur), "resolved_change": change_pct(len(res_cur), len(res_prev)),
                     "mttr_min": round(m["mttr"]) if m["mttr"] is not None else None, "mttr_change": change_pct(m["mttr"], m["mttr_prev"])},
            "trend": {"days": keys, **trend},
            "by_category": dict(Counter(a.category for a in cur_a)),
            "status": {"open": sum(1 for i in open_i if i.status == "open"), "in_progress": sum(1 for i in open_i if i.status == "in_progress"),
                       "resolved": len(res_cur), "total_open": len(open_i)},
            "incidents": [inc_json(session, i, now) for i in table[:50]],
            "selected": inc_json(session, sel, now) if sel else None,
            "recent_alerts": [{"id": a.id, "severity": a.severity, "category": a.category, "title": a.title, "entity": a.entity,
                               "at": iso(a.created_at), "incident_id": a.incident_id}
                              for a in sorted((a for a in cur_a if aware(a.created_at) >= now - dt.timedelta(hours=24)),
                                              key=lambda a: aware(a.created_at), reverse=True)[:8]],
            "metrics": {"mtta_min": round(m["mtta"]) if m["mtta"] is not None else None, "mtta_change": change_pct(m["mtta"], m["mtta_prev"]),
                        "mttr_min": round(m["mttr"]) if m["mttr"] is not None else None, "mttr_change": change_pct(m["mttr"], m["mttr_prev"]),
                        "resolution_rate": rate(created_cur, [i for i in created_cur if i.status == "resolved"]),
                        "resolution_rate_prev": rate(created_prev, [i for i in created_prev if i.status == "resolved"]),
                        "sla_compliance": sla_ok(res_cur), "sla_compliance_prev": sla_ok(res_prev)},
        }

    @app.post("/api/workspaces/{ws_name}/alerts", status_code=201)
    def create_alert(ws_name: str, body: AlertIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        # alert fatigue: a repeat of an open, unacknowledged alert counts on that alert instead of raising another
        import os as _os
        window = dt.timedelta(minutes=float(_os.environ.get("AC_HUB_ALERT_GROUP_MINUTES", "360")))
        same = session.scalar(select(Alert).where(Alert.workspace_id == ws.id, Alert.category == body.category, Alert.entity == body.entity,
                                                  Alert.title == body.title, Alert.acknowledged.is_(False),
                                                  Alert.created_at >= utcnow() - window).order_by(Alert.id.desc()).limit(1))
        if same is not None:
            det = dict(same.details or {})
            det["count"] = int(det.get("count", 1)) + 1
            det["last_seen"] = iso(utcnow())
            if _SEV_RANK.get(body.severity, 0) > _SEV_RANK.get(same.severity, 0):
                same.severity = body.severity                      # escalate, never downgrade
            same.details = det
            if same.incident_id:
                inc0 = session.get(Incident, same.incident_id)
                if inc0 is not None and inc0.status != "resolved":
                    inc0.timeline = [*(inc0.timeline or []), {"at": iso(utcnow()), "event": f"Alert repeated ({det['count']} times): {body.title}"}]
            return {"id": same.id, "incident_id": same.incident_id, "grouped": True, "count": det["count"]}
        a = Alert(workspace_id=ws.id, severity=body.severity, category=body.category, title=body.title, entity=body.entity,
                  details=body.details)
        session.add(a)
        session.flush()
        opened = body.open_incident if body.open_incident is not None else body.severity in ("critical", "high")
        inc = None
        if opened:
            inc = open_incident(session, ws.id, title=body.title, category=body.category, severity=body.severity, by=user.id,
                                model_name=body.details.get("model") if body.category == "model" else None,
                                environment=body.details.get("environment"))
            a.incident_id = inc.id
        audit(session, user.email or user.subject, "alert.created", workspace=ws.name, target=body.title[:200],
              details={"severity": body.severity, "incident": inc.id if inc else None})
        return {"id": a.id, "incident_id": inc.id if inc else None}

    @app.post("/api/workspaces/{ws_name}/incidents", status_code=201)
    def create_incident(ws_name: str, body: IncidentIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        inc = open_incident(session, ws.id, by=user.id, **body.model_dump())
        audit(session, user.email or user.subject, "incident.created", workspace=ws.name, target=f"INC-{inc.id}",
              details={"severity": inc.severity, "title": inc.title})
        return {"id": inc.id, "key": f"INC-{inc.id}"}

    @app.patch("/api/incidents/{inc_id}")
    def update_incident(inc_id: int, body: IncidentUpdate, user: User = Depends(current_user), session=Depends(db, scope="function")):
        inc, ws = incident_row(session, user, inc_id, "data_scientist")
        now = utcnow()
        tl = list(inc.timeline or [])
        actor = user.name or user.email or user.subject
        if body.assignee_id is not None and body.assignee_id != inc.assignee_id:
            inc.assignee_id = body.assignee_id or None
            who = person(session, inc.assignee_id)
            tl.append({"at": iso(now), "event": f"Assigned to {who['name'] if who else 'nobody'}", "by": actor})
            inc.acknowledged_at = inc.acknowledged_at or now
        if body.severity and body.severity != inc.severity:
            tl.append({"at": iso(now), "event": f"Severity {inc.severity} -> {body.severity}", "by": actor})
            inc.severity = body.severity
        if body.status and body.status != inc.status:
            label = {"in_progress": "Investigation in progress", "resolved": "Resolved", "open": "Reopened"}[body.status]
            tl.append({"at": iso(now), "event": label, "by": actor})
            inc.status = body.status
            inc.acknowledged_at = inc.acknowledged_at or now
            inc.resolved_at = now if body.status == "resolved" else None
        if body.comment:
            tl.append({"at": iso(now), "event": "Comment", "by": actor, "comment": body.comment})
        inc.timeline = tl
        audit(session, user.email or user.subject, "incident.updated", workspace=ws.name, target=f"INC-{inc.id}",
              details=body.model_dump(exclude_none=True))
        return inc_json(session, inc, now)

    @app.post("/api/incidents/{inc_id}/analyze")
    def analyze_incident(inc_id: int, user: User = Depends(current_user), session=Depends(db, scope="function")):
        inc, ws = incident_row(session, user, inc_id, "data_scientist")
        inc.root_cause = analyze(session, inc)
        inc.timeline = [*(inc.timeline or []), {"at": iso(utcnow()), "event": "Root cause identified" if inc.root_cause.get("causes")
                                                else "Root cause analysis: no evidence yet", "by": "analysis"}]
        audit(session, user.email or user.subject, "incident.analyzed", workspace=ws.name, target=f"INC-{inc.id}",
              details={"cause": inc.root_cause.get("cause"), "confidence": inc.root_cause.get("confidence")})
        return inc.root_cause

    @app.post("/api/incidents/{inc_id}/remediate")
    def remediate_incident(inc_id: int, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Run the playbook step for the identified cause: drift on a model -> queue a retraining job."""
        inc, ws = incident_row(session, user, inc_id, "data_scientist")
        cause = (inc.root_cause or {}).get("cause")
        action = "No automatic remediation for this cause: assign and investigate."
        job_id = None
        job_id = None
        if inc.model_name and cause in ("data_drift", "covariate_shift", None):
            started = d.retrain_model(session, ws, user, inc.model_name, d.base_of(request), f"Retraining for INC-{inc.id}") \
                if hasattr(d, "retrain_model") else None
            if started:
                job_id = started["id"]
                action = (f"Retraining {inc.model_name} on its newest data ({started['how']}): "
                          f"{'running on the Hub' if started['runs_in'] == 'hub' else 'queued for its cluster'}; the new version goes through promotion approval")
            else:
                job = ComputeJob(workspace_id=ws.id, name=f"retrain-{inc.model_name}", description=f"Retraining for INC-{inc.id}",
                                 kind="training", status="queued", model_name=inc.model_name, user_id=user.id,
                                 config={"reason": f"INC-{inc.id}", "cause": cause})
                session.add(job)
                session.flush()
                job_id = job.id
                action = (f"Retraining job queued for {inc.model_name} (its training data or spec isn't recorded, so a worker "
                          "with a command for it has to run it)")
            inc = session.get(type(inc), inc_id)
        inc.status = "in_progress" if inc.status == "open" else inc.status
        inc.acknowledged_at = inc.acknowledged_at or utcnow()
        inc.timeline = [*(inc.timeline or []), {"at": iso(utcnow()), "event": f"Remediation: {action}", "by": user.name or user.email}]
        audit(session, user.email or user.subject, "incident.remediated", workspace=ws.name, target=f"INC-{inc.id}",
              details={"action": action, "job_id": job_id})
        return {"action": action, "job_id": job_id}
