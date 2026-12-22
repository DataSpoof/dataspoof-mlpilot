"""Governance overview: compliance of every asset, policies, risks, violations, lineage and audit activity.

Asset status rules (also shown on the screen):

- datasets: quality score >= 90 compliant, >= 75 minor issues, >= 60 major issues, below non-compliant;
- models in staging / production: by the number of failed promotion gates and policy rules
  (0 compliant, 1 minor, 2 major, 3+ non-compliant);
- deployments: the status of the model version they serve (a dev-stage version in production is
  non-compliant);
- pipelines: compliant unless their latest AutoPilot run failed (major).

The regulatory panel is a self-assessment: which MLPilot controls are in place, mapped to each
framework's themes. It is not a certification and says so.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter

from fastapi import Depends
from sqlalchemy import select

from ..db import (AuditEntry, AutopilotRun, Dataset, Deployment, DriftReportRow, Incident, Membership, MetricPoint, ModelVersion,
                  PromotionRequest, User, Workflow, utcnow)
from ..security import verify_audit_chain
from .common import aware, bucket, change_pct, day_keys, iso, mean, person, points, window

STATUSES = ("compliant", "minor", "major", "non_compliant")
_SEV_BY_FAILURES = {0: "compliant", 1: "minor", 2: "major"}

FRAMEWORKS = [
    ("ISO/IEC 27001", "Information security", ("audit_chain", "rbac", "four_eyes", "incidents")),
    ("SOC 2", "Security, availability", ("audit_chain", "rbac", "monitoring", "incidents")),
    ("GDPR", "Data protection", ("rbac", "audit_chain", "lineage", "quality")),
    ("DPDP Act (India)", "Digital personal data protection", ("rbac", "audit_chain", "lineage", "quality")),
    ("EU AI Act", "AI systems", ("risk", "documentation", "four_eyes", "monitoring", "lineage")),
]
CONTROL_TEXT = {
    "audit_chain": "Tamper-evident audit log (hash chain verifies)",
    "rbac": "Role-based access control in use",
    "four_eyes": "Two-person approval for production",
    "signing": "Signed model artifacts required",
    "risk": "Every staging / production model is risk-classified",
    "monitoring": "Drift monitoring in the last 30 days",
    "incidents": "Incidents assigned or resolved in the last 30 days",
    "documentation": "Production models documented (algorithm, data, metrics)",
    "lineage": "Training-data lineage recorded for production models",
    "quality": "Quality checks on every dataset",
}
AUDIT_GROUPS = (("policy", "Policy Changes", ("policy.", "model.risk_classified")),
                ("access", "Access Changes", ("member.", "token.", "service_account.", "org.user_added")),
                ("approvals", "Model Approvals", ("promotion.",)),
                ("deployments", "Deployment Changes", ("deployment.",)),
                ("data", "Data Access Events", ("dataset.", "lake.", "model.downloaded", "connector.")))


def _n_features(v) -> int | None:
    if isinstance(v, int):
        return v or None
    return len(v) or None if isinstance(v, (list, dict)) else None


def dataset_status(score: float | None) -> str:
    if score is None:
        return "minor"
    return "compliant" if score >= 90 else "minor" if score >= 75 else "major" if score >= 60 else "non_compliant"


def latest_datasets(session, ws_id: str, until: dt.datetime | None = None) -> list[Dataset]:
    q = select(Dataset).where(Dataset.workspace_id == ws_id)
    best: dict = {}
    for ds in session.scalars(q):
        if until is not None and aware(ds.created_at) >= until:
            continue
        if ds.name not in best or ds.version > best[ds.name].version:
            best[ds.name] = ds
    return list(best.values())


def add_governance_routes(app, d):
    db, current_user, workspace, authorize = d.db, d.current_user, d.workspace, d.authorize

    @app.get("/api/workspaces/{ws_name}/console/governance")
    def governance_view(ws_name: str, days: int = 7, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        pol = ws.policy or {}
        versions = list(session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id)))
        gov = [mv for mv in versions if mv.stage in ("staging", "production")]
        failures = {mv.id: d.check_gates(ws, mv, session=session, to_stage="production") + d.policy_failures(ws, mv) for mv in gov}
        mv_status = {k: _SEV_BY_FAILURES.get(len(v), "non_compliant") for k, v in failures.items()}
        datasets = latest_datasets(session, ws.id)
        deps = list(session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id,
                                                            Deployment.status.in_(("active", "canary", "shadow")))))
        by_key = {(mv.model_name, mv.version): mv for mv in versions}
        wfs: dict = {}
        for w in session.scalars(select(Workflow).where(Workflow.workspace_id == ws.id)):
            if w.name not in wfs or w.version > wfs[w.name].version:
                wfs[w.name] = w

        def dep_status(dp: Deployment) -> str:
            mv = by_key.get((dp.model_name, dp.version))
            if mv is None:
                return "major"
            if dp.environment == "production" and mv.stage not in ("production", "staging"):
                return "non_compliant"
            return mv_status.get(mv.id, "compliant")

        def wf_status(w: Workflow) -> str:
            last = session.scalar(select(AutopilotRun).where(AutopilotRun.workflow_id == w.id).order_by(AutopilotRun.created_at.desc()).limit(1))
            return "major" if last is not None and last.status == "failed" else "compliant"

        classes = {"datasets": [dataset_status(ds.quality_score) for ds in datasets], "models": list(mv_status.values()),
                   "deployments": [dep_status(dp) for dp in deps], "pipelines": [wf_status(w) for w in wfs.values()]}
        allst = [s for v in classes.values() for s in v]
        health = Counter(allst)
        health_pct = round(health["compliant"] / len(allst) * 100, 1) if allst else None
        compliance = round(sum(1 for v in failures.values() if not v) / len(gov) * 100, 1) if gov else None

        # compliance history: one snapshot an hour of the policy compliance rate
        last = session.scalar(select(MetricPoint).where(MetricPoint.workspace_id == ws.id, MetricPoint.entity == "governance",
                                                        MetricPoint.name == "compliance_pct").order_by(MetricPoint.ts.desc()).limit(1))
        if compliance is not None and (last is None or (utcnow() - aware(last.ts)).total_seconds() > 3600):
            session.add(MetricPoint(workspace_id=ws.id, entity="governance", name="compliance_pct", value=compliance))
            session.flush()
        hist = points(session, ws.id, "governance", "compliance_pct", prev)
        keys = day_keys(days, now)
        trend = bucket([p for p in hist if aware(p.ts) >= start], keys)
        if compliance is not None:
            trend[-1] = compliance
        prev_avg = mean(p.value for p in hist if aware(p.ts) < start)

        risk = Counter(mv.risk or "unclassified" for mv in gov)
        pending = list(session.scalars(select(PromotionRequest).join(ModelVersion).where(
            ModelVersion.workspace_id == ws.id, PromotionRequest.status == "pending")))
        pending_ids = {p.model_version_id for p in pending}

        # policy violations: refusals in the audit log, plus what is non-compliant right now
        viol = []
        for e in session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name, AuditEntry.ts >= start,
                                                          AuditEntry.action.in_(("model.promotion_blocked", "access.denied_by_policy")))
                                 .order_by(AuditEntry.id.desc()).limit(50)):
            blocked = e.action == "model.promotion_blocked"
            viol.append({"at": iso(e.ts), "asset": e.target, "asset_kind": "model" if blocked else "access",
                         "policy": "Promotion gates" if blocked else "Access policy", "severity": "high" if blocked else "medium",
                         "status": "blocked", "detail": "; ".join((e.details or {}).get("failures") or (e.details or {}).get("reasons") or [])})
        for mv in gov:
            if failures[mv.id]:
                viol.append({"at": iso(mv.created_at), "asset": f"{mv.model_name}:v{mv.version}", "asset_kind": "model",
                             "policy": "Model policy", "severity": "high" if mv.stage == "production" else "medium",
                             "status": "in_progress" if mv.id in pending_ids else "open", "detail": "; ".join(failures[mv.id])})
        for ds in datasets:
            if ds.quality_score is not None and ds.quality_score < 75:
                viol.append({"at": iso(ds.created_at), "asset": ds.name, "asset_kind": "dataset", "policy": "Data quality",
                             "severity": "high" if ds.quality_score < 60 else "medium", "status": "open",
                             "detail": f"quality score {ds.quality_score:.1f} (needs >= 75)"})
        viol.sort(key=lambda v: v["at"] or "", reverse=True)

        # regulatory self-assessment
        cut30 = now - dt.timedelta(days=30)
        prod = [mv for mv in versions if mv.stage == "production"]
        members = list(session.scalars(select(Membership).where(Membership.workspace_id == ws.id)))
        roles = Counter(m.role for m in members)
        controls = {
            "audit_chain": bool(verify_audit_chain(session).get("valid")),
            "rbac": len(roles) >= 2,
            "four_eyes": bool(ws.require_approval),
            "signing": bool(pol.get("require_signed")),
            "risk": bool(gov) and all(mv.risk for mv in gov),
            "monitoring": session.scalar(select(DriftReportRow.id).where(DriftReportRow.workspace_id == ws.id,
                                                                         DriftReportRow.created_at >= cut30).limit(1)) is not None,
            "incidents": session.scalar(select(Incident.id).where(Incident.workspace_id == ws.id, Incident.created_at >= cut30,
                                                                  (Incident.assignee_id.is_not(None)) | (Incident.status == "resolved")).limit(1)) is not None,
            "documentation": bool(prod) and all((mv.details or {}).get("algorithm") and mv.metrics for mv in prod),
            "lineage": bool(prod) and all((mv.details or {}).get("training_dataset") for mv in prod),
            "quality": bool(datasets) and all(ds.quality_score is not None for ds in datasets),
        }
        frameworks = []
        for name, theme, keys_ in FRAMEWORKS:
            have = [k for k in keys_ if controls[k]]
            frameworks.append({"name": name, "theme": theme, "in_place": len(have), "total": len(keys_),
                               "gaps": [CONTROL_TEXT[k] for k in keys_ if not controls[k]],
                               "controls": [{"key": k, "text": CONTROL_TEXT[k], "ok": controls[k]} for k in keys_]})

        # lineage of each production / staging model: data -> pipeline -> features -> model -> deployments
        ds_by_name = {ds.name: ds for ds in datasets}
        lineage = []
        for mv in sorted(gov, key=lambda m: (m.stage != "production", -aware(m.created_at).timestamp())):
            det = mv.details or {}
            src = ds_by_name.get(det.get("training_dataset") or "")
            lineage.append({
                "model": mv.model_name, "version": mv.version, "stage": mv.stage,
                "dataset": {"name": src.name, "zone": src.zone, "format": src.format, "source": src.source} if src
                else ({"name": det["training_dataset"]} if det.get("training_dataset") else None),
                "pipeline": det.get("pipeline"), "features": _n_features(det.get("input_features")),
                "algorithm": det.get("algorithm"),
                "deployments": [{"name": dp.name or dp.model_name, "environment": dp.environment} for dp in deps
                                if dp.model_name == mv.model_name and dp.version == mv.version]})

        audit_cur = list(session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name, AuditEntry.ts >= prev)))
        a_now = [a for a in audit_cur if aware(a.ts) >= start]
        a_old = [a for a in audit_cur if aware(a.ts) < start]
        groups = [{"key": k, "label": label, "count": sum(1 for a in a_now if a.action.startswith(pfx))} for k, label, pfx in AUDIT_GROUPS]
        ds_before = [ds for ds in session.scalars(select(Dataset).where(Dataset.workspace_id == ws.id)) if aware(ds.created_at) < start]
        ds_all = session.scalars(select(Dataset.id).where(Dataset.workspace_id == ws.id)).all()
        names, names_b = {mv.model_name for mv in versions}, {mv.model_name for mv in versions if aware(mv.created_at) < start}
        rules = []
        for m, v in (pol.get("min_metrics") or {}).items():
            rules.append({"name": f"Minimum {m}", "rule": f"{m} >= {v}", "applies_to": "production promotions"})
        for m, v in (pol.get("max_metrics") or {}).items():
            rules.append({"name": f"Maximum {m}", "rule": f"{m} <= {v}", "applies_to": "production promotions"})
        if pol.get("require_signed"):
            rules.append({"name": "Signed artifacts", "rule": "model artifact must be signed", "applies_to": "production promotions"})
        if pol.get("require_risk_review"):
            rules.append({"name": "Risk review", "rule": "model must have a risk classification", "applies_to": "staging & production"})
        if pol.get("max_risk"):
            rules.append({"name": "Risk ceiling", "rule": f"risk <= {pol['max_risk']}", "applies_to": "staging & production"})
        if ws.require_approval:
            rules.append({"name": "Two-person approval", "rule": "a second person approves production", "applies_to": "production promotions"})
        rules.append({"name": "Audit trail", "rule": "every change is recorded in the hash-chained audit log", "applies_to": "everything"})
        rules.append({"name": "Role-based access", "rule": "viewer < data scientist < approver < admin", "applies_to": "everything"})

        return {
            "period_days": days,
            "kpis": {"compliance_pct": compliance, "compliance_change_pp": round(compliance - prev_avg, 1)
                     if compliance is not None and prev_avg is not None else None,
                     "policies": len(rules), "users": len(members), "roles": len(roles),
                     "data_assets": len(ds_all), "data_assets_change": change_pct(len(ds_all), len(ds_before)),
                     "models": len(names), "models_change": change_pct(len(names), len(names_b)),
                     "deployments": len(deps), "open_risks": risk.get("high", 0) + risk.get("medium", 0),
                     "audit_events": len(a_now), "audit_change": change_pct(len(a_now), len(a_old))},
            "health": {"score": health_pct, **{s: health.get(s, 0) for s in STATUSES}, "total": len(allst)},
            "trend": {"days": keys, "compliance": trend},
            "risk": {k: risk.get(k, 0) for k in ("high", "medium", "low", "unclassified")},
            "assets": [{"key": k, "label": k.title(), "total": len(v),
                        "compliant_pct": round(sum(1 for s in v if s == "compliant") / len(v) * 100, 1) if v else None,
                        "counts": {s: v.count(s) for s in STATUSES}} for k, v in classes.items()],
            "violations": viol[:10], "violations_total": len(viol),
            "lifecycle": [{"key": "draft", "label": "Draft", "count": sum(1 for mv in versions if mv.stage in ("dev", "qa"))},
                          {"key": "review", "label": "In Review", "count": len(pending)},
                          {"key": "approved", "label": "Approved", "count": sum(1 for mv in versions if mv.stage == "staging")},
                          {"key": "deployed", "label": "Deployed", "count": sum(1 for mv in versions if mv.stage == "production")},
                          {"key": "archived", "label": "Archived", "count": sum(1 for mv in versions if mv.stage == "archived")}],
            "frameworks": frameworks, "controls": [{"key": k, "text": CONTROL_TEXT[k], "ok": v} for k, v in controls.items()],
            "access": [{"role": r, "count": n} for r, n in roles.most_common()],
            "members": [{**(person(session, m.user_id) or {}), "role": m.role} for m in members],
            "lineage": lineage, "audit_groups": groups, "policies": rules,
            "models": [{"model": mv.model_name, "version": mv.version, "stage": mv.stage, "risk": mv.risk, "signed": mv.signed,
                        "status": mv_status[mv.id], "failures": failures[mv.id]} for mv in gov],
        }
