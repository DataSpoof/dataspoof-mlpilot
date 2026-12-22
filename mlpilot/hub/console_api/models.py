"""Models: registry views, comparison, production model monitoring, search and notifications.

Rich model facts (algorithm, ROC curve, confusion matrix, feature importance, training time, resource
use) live in ``ModelVersion.details``; MLPilot fills them when it registers an AutoML model
(``publish_details``) and anyone can add them with ``PUT .../versions/{v}/details``. Live model quality
comes from metric points on ``model:<name>`` (``auc``, ``accuracy``, ... per day) and per-segment
points on ``model:<name>|<segment>``, which the monitoring job pushes.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter

from fastapi import Depends
from pydantic import BaseModel
from sqlalchemy import or_, select

from ..db import (Alert, ComputeJob, Dataset, Deployment, DriftReportRow, Incident, ModelVersion, Project, PromotionRequest,
                  RequestLog, Run, User, Workspace)
from ..security import AuthError, audit
from .common import (aware, bucket, change_pct, day_keys, hourly_price, iso, latest, mean, norm_metrics, points,
                     window)

PRIMARY = ("auc", "map", "f1", "accuracy", "r2")


class DetailsIn(BaseModel):
    details: dict


def publish_details(model, *, holdout=None, train_seconds: float | None = None, resources: dict | None = None,
                    importance_rows: int = 2000) -> dict:
    """Facts about a fitted MLPilot AutoML model for the registry (``PUT .../versions/{v}/details``):
    algorithm, input feature count, permutation feature importance and - for binary classifiers with a
    labelled ``holdout`` - the ROC curve and confusion matrix."""
    det: dict = {"modality": "tabular"}
    best = getattr(model, "best_", None) or {}
    det["algorithm"] = str(best.get("model") or type(model).__name__)
    try:
        from ...deploy.scoring import expected_columns
        det["input_features"] = len(expected_columns(model))
    except Exception:  # noqa: BLE001
        pass
    if train_seconds is not None:
        det["train_seconds"] = round(train_seconds, 1)
    if resources:
        det["resources"] = resources
    if holdout is not None:
        import numpy as np
        try:
            imp = model.feature_importance(holdout.head(importance_rows), n_repeats=3)
            col = "importance" if "importance" in imp.columns else imp.columns[1]
            det["feature_importance"] = [{"feature": r[imp.columns[0]], "importance": round(float(r[col]), 4)}
                                         for r in imp.sort(col, descending=True).head(20).to_dicts()]
        except Exception:  # noqa: BLE001
            pass
        classes = getattr(model, "classes_", None)
        if classes is not None and len(classes) == 2:
            from sklearn.metrics import confusion_matrix, roc_curve
            y = model._encode_labels(holdout[model.target])
            proba = model.model_.predict_proba(model._features(holdout))[:, 1]
            fpr, tpr, _ = roc_curve(y, proba)
            idx = np.unique(np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int))
            det["roc_curve"] = {"fpr": [round(float(x), 4) for x in fpr[idx]], "tpr": [round(float(x), 4) for x in tpr[idx]]}
            det["confusion_matrix"] = confusion_matrix(y, (proba >= 0.5).astype(int)).tolist()
    return det


def _dataset_name(session, ref) -> str | None:
    """The dataset a run trained on, from its first dataset reference: a {"id", "name", ...} record, or (runs logged
    by AutoPilot before 2.5) the bare dataset id."""
    if isinstance(ref, dict):
        if ref.get("name"):
            return ref["name"]
        ref = ref.get("id")
    if isinstance(ref, str) and ref:
        ds = session.get(Dataset, ref)
        return ds.name if ds else None
    return None


def add_model_routes(app, d):
    db, current_user, workspace, authorize = d.db, d.current_user, d.workspace, d.authorize

    def versions_of(session, ws_id) -> list[ModelVersion]:
        return list(session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws_id)
                                    .order_by(ModelVersion.model_name, ModelVersion.version)))

    def live_dep(session, ws_id, name) -> Deployment | None:
        return session.scalar(select(Deployment).where(Deployment.workspace_id == ws_id, Deployment.model_name == name,
                                                       Deployment.status.in_(("active", "canary", "shadow")))
                              .order_by(Deployment.environment.desc(), Deployment.created_at.desc()).limit(1))

    def card(mv: ModelVersion) -> dict:
        det = mv.details or {}
        m = norm_metrics(mv.metrics)
        prim = next(((k, m[k]) for k in PRIMARY if k in m), None)
        return {"name": mv.model_name, "version": mv.version, "stage": mv.stage, "task": mv.task, "algorithm": det.get("algorithm"),
                "modality": det.get("modality") or ("tabular" if mv.task else None), "metrics": m,
                "primary_metric": {"name": prim[0], "value": prim[1]} if prim else None, "size_bytes": mv.artifact_bytes,
                "created_at": iso(mv.created_at), "signed": mv.signed, "risk": mv.risk, "description": mv.description}

    @app.put("/api/workspaces/{ws_name}/models/{model_name}/versions/{version}/details")
    def set_details(ws_name: str, model_name: str, version: int, body: DetailsIn, user: User = Depends(current_user),
                    session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        mv = d.version_row(session, ws, model_name, version)
        mv.details = {**(mv.details or {}), **body.details}
        audit(session, user.email or user.subject, "model.details_updated", workspace=ws.name, target=f"{model_name}:v{version}",
              details={"keys": sorted(body.details)})
        return {"details": mv.details}

    @app.get("/api/workspaces/{ws_name}/console/models")
    def models_overview(ws_name: str, selected: str | None = None, q: str | None = None, page: int = 1, page_size: int = 8,
                        user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        now, start, _ = window(30)
        allv = versions_of(session, ws.id)
        last: dict = {}
        for v in allv:
            last[v.model_name] = v
        stages = Counter(v.stage for v in allv)
        before = sum(1 for v in allv if aware(v.created_at) < start)
        stage_rank = {"production": 0, "staging": 1, "qa": 2, "dev": 3, "archived": 4}
        n_versions = Counter(v.model_name for v in allv)
        cards = sorted((card(v) for v in last.values()), key=lambda c: (stage_rank.get(c["stage"], 5), -n_versions[c["name"]], c["name"]))
        if q:
            cards = [c for c in cards if q.lower() in c["name"].lower() or q.lower() in (c["algorithm"] or "").lower()]
        sel_name = selected if selected in last else (cards[0]["name"] if cards else None)
        return {
            "kpis": {"total": len(allv), "total_change": change_pct(len(allv), before), "production": stages.get("production", 0),
                     "staging": stages.get("staging", 0) + stages.get("qa", 0), "archived": stages.get("archived", 0),
                     "model_types": len({(v.details or {}).get("modality") or v.task or "other" for v in allv}),
                     "total_bytes": sum(v.artifact_bytes or 0 for v in allv)},
            "models": cards[(page - 1) * page_size: page * page_size], "total": len(cards), "page": page, "page_size": page_size,
            "selected": model_detail(session, ws, sel_name, [v for v in allv if v.model_name == sel_name]) if sel_name else None,
        }

    def model_detail(session, ws: Workspace, name: str, versions: list[ModelVersion]) -> dict:
        mv = versions[-1]
        det = mv.details or {}
        dep = live_dep(session, ws.id, name)
        dep_info = None
        if dep is not None:
            now = dt.datetime.now(dt.timezone.utc)
            pts = points(session, ws.id, f"deployment:{dep.id}", ("requests", "latency_p95_ms", "uptime_pct"), now - dt.timedelta(hours=24))
            req = sum(p.value for p in pts if p.name == "requests")
            lat = mean(p.value for p in pts if p.name == "latency_p95_ms")
            up = mean(p.value for p in pts if p.name == "uptime_pct")
            dep_info = {"id": dep.id, "name": dep.name or f"{dep.model_name}-{dep.environment}", "environment": dep.environment,
                        "version": dep.version, "endpoint": dep.endpoint, "latency_p95_ms": round(lat) if lat else None,
                        "throughput_per_min": round(req / (24 * 60)) if req else None, "uptime_pct": round(up, 2) if up else None,
                        "instances": (dep.config or {}).get("min_instances"), "autoscale": (dep.config or {}).get("autoscaling", False)}
        run = session.get(Run, mv.run_id) if mv.run_id else None
        ds_name = det.get("training_dataset") or _dataset_name(session, (run.datasets or [None])[0] if run else None)
        lineage = [{"kind": "dataset", "label": ds_name or "unknown"},
                   {"kind": "pipeline", "label": det.get("pipeline") or (run.name if run else "training")},
                   {"kind": "model", "label": f"v{mv.version}"},
                   {"kind": "deployment", "label": dep_info["name"] if dep_info else "not deployed"}]
        preds = []
        if dep is not None:
            preds = [{"ts": iso(r.ts), "prediction": r.prediction, "confidence": r.confidence} for r in
                     session.scalars(select(RequestLog).where(RequestLog.deployment_id == dep.id).order_by(RequestLog.ts.desc()).limit(5))]
        res = det.get("resources") or {}
        project = session.get(Project, det["project_id"]).name if det.get("project_id") and session.get(Project, det["project_id"]) else det.get("project")
        return {**card(mv), "project": project, "input_features": det.get("input_features"),
                "first_created_at": iso(versions[0].created_at), "updated_at": iso(mv.created_at),
                "roc_curve": det.get("roc_curve"), "confusion_matrix": det.get("confusion_matrix"),
                "feature_importance": (det.get("feature_importance") or [])[:5], "deployment": dep_info, "lineage": lineage,
                "resources": {"compute": res.get("compute"), "memory": res.get("memory"), "storage_bytes": mv.artifact_bytes,
                              "monthly_cost": res.get("monthly_cost") or ((dep.config or {}).get("monthly_cost") if dep else None)},
                "recent_predictions": preds,
                "versions": [{"version": v.version, "stage": v.stage, "metrics": norm_metrics(v.metrics), "created_at": iso(v.created_at),
                              "description": v.description} for v in reversed(versions)][:10]}

    @app.get("/api/workspaces/{ws_name}/console/models/compare")
    def compare_models(ws_name: str, versions: str | None = None, task: str | None = None, user: User = Depends(current_user),
                       session=Depends(db, scope="function")):
        """``versions="churn_xgb:3,churn_lgbm:2"`` (default: the latest version of up to 4 models of one task)."""
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        allv = versions_of(session, ws.id)
        picked: list[ModelVersion] = []
        if versions:
            for part in versions.split(",")[:5]:
                name, _, ver = part.strip().rpartition(":")
                mv = next((v for v in allv if v.model_name == name and str(v.version) == ver), None)
                if mv:
                    picked.append(mv)
        else:
            last: dict = {}
            for v in allv:
                last[v.model_name] = v
            tasks = Counter(v.task for v in last.values() if v.task)
            want = task or (tasks.most_common(1)[0][0] if tasks else None)
            pool = [v for v in last.values() if v.task == want] if want else list(last.values())
            pool.sort(key=lambda v: -max((norm_metrics(v.metrics).get(k) or 0) for k in PRIMARY))
            picked = pool[:4]
        rows = []
        for v in picked:
            det = v.details or {}
            res = det.get("resources") or {}
            cost = det.get("est_monthly_cost") or round(hourly_price(res.get("cpu", 2), max(1.0, (v.artifact_bytes or 0) / 1024 ** 3 * 4), 0) * 730, 2)
            rows.append({**card(v), "train_seconds": det.get("train_seconds"), "roc_curve": det.get("roc_curve"),
                         "feature_importance": (det.get("feature_importance") or [])[:5],
                         "resources": {"gpu_memory_gb": res.get("gpu_memory_gb"), "cpu_pct": res.get("cpu_pct"), "ram_gb": res.get("ram_gb")},
                         "monthly_cost": cost})

        def best(key, lowest=False):
            c = [r for r in rows if key(r) is not None]
            return (min if lowest else max)(c, key=key) if c else None
        prim = next((k for k in PRIMARY if any(k in r["metrics"] for r in rows)), None)
        b = best(lambda r: r["metrics"].get(prim)) if prim else None
        kp = {"best": {"name": b["name"], "version": b["version"], "algorithm": b["algorithm"], "metric": prim,
                       "value": b["metrics"].get(prim)} if b else None}
        for key, fn, low in (("accuracy", lambda r: r["metrics"].get("accuracy"), False), ("f1", lambda r: r["metrics"].get("f1"), False),
                             ("fastest", lambda r: r["train_seconds"], True), ("smallest", lambda r: r["size_bytes"], True),
                             ("cheapest", lambda r: r["monthly_cost"], True)):
            r = best(fn, low)
            kp[key] = {"name": r["name"], "algorithm": r["algorithm"], "value": fn(r)} if r else None
        all_tasks = sorted({v.task for v in allv if v.task})
        return {"kpis": kp, "models": rows, "primary_metric": prim, "tasks": all_tasks,
                "available": [{"name": v.model_name, "version": v.version, "algorithm": (v.details or {}).get("algorithm")} for v in allv]}

    @app.get("/api/workspaces/{ws_name}/console/model-monitoring")
    def model_monitoring(ws_name: str, model: str | None = None, days: int = 7, metric: str = "auc",
                         user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        prod = [v for v in versions_of(session, ws.id) if v.stage == "production"]
        names = sorted({v.model_name for v in prod})
        with_live = [n for n in names if points(session, ws.id, f"model:{n}", ("auc", "accuracy"), start)]
        name = model if model in names else (with_live[0] if with_live else names[0] if names else None)
        if name is None:
            return {"models": [], "selected": None}
        mv = max((v for v in prod if v.model_name == name), key=lambda v: v.version)
        dep = live_dep(session, ws.id, name)
        mets = ("auc", "accuracy", "precision", "recall", "f1")
        mpts = points(session, ws.id, f"model:{name}", mets, prev)
        cur_p = [p for p in mpts if aware(p.ts) >= start]
        old_p = [p for p in mpts if aware(p.ts) < start]
        reg = norm_metrics(mv.metrics)
        kpis = {}
        for m in mets:
            c = latest(cur_p, m)
            o = mean(p.value for p in old_p if p.name == m)
            kpis[m] = {"value": c if c is not None else reg.get(m), "change": change_pct(c, o)}
        dpts = points(session, ws.id, f"deployment:{dep.id}", ("latency_p95_ms", "requests", "error_rate"), prev) if dep else []
        dc = [p for p in dpts if aware(p.ts) >= start]
        do = [p for p in dpts if aware(p.ts) < start]
        lat, lat_o = mean(p.value for p in dc if p.name == "latency_p95_ms"), mean(p.value for p in do if p.name == "latency_p95_ms")
        err, err_o = mean(p.value for p in dc if p.name == "error_rate"), mean(p.value for p in do if p.name == "error_rate")
        req, req_o = sum(p.value for p in dc if p.name == "requests"), sum(p.value for p in do if p.name == "requests")
        keys = day_keys(days, now)
        reps = list(session.scalars(select(DriftReportRow).where(DriftReportRow.workspace_id == ws.id, DriftReportRow.entity_kind == "model",
                                                                 DriftReportRow.entity_name == name).order_by(DriftReportRow.created_at)))
        data_rep = next((r for r in reversed(reps) if r.drift_type in ("data", "feature")), None)
        pred_rep = next((r for r in reversed(reps) if r.drift_type == "prediction"), None)
        pd_ = None
        if pred_rep and pred_rep.features:
            f = pred_rep.features[0]
            pd_ = {k: f.get(k) for k in ("labels", "centres", "reference", "current", "hist")}
        seg_pts = points(session, ws.id, f"model:{name}|*", ("auc", "f1", "psi"), start)
        segs: dict = {}
        for p in seg_pts:
            segs.setdefault(p.entity.split("|", 1)[1], {})[p.name] = round(p.value, 4)
        segments = [{"segment": s, **v, "status": "healthy" if (v.get("psi") or 0) < 0.1 else "low" if (v.get("psi") or 0) < 0.25 else "high"}
                    for s, v in segs.items()]
        alerts = list(session.scalars(select(Alert).where(Alert.workspace_id == ws.id, or_(Alert.entity == name, Alert.entity == (dep.name if dep else name)))
                                      .order_by(Alert.created_at.desc()).limit(6)))
        open_inc = session.scalars(select(Incident).where(Incident.workspace_id == ws.id, Incident.model_name == name,
                                                          Incident.status != "resolved")).all()
        data_psi = mean(f["psi"] for f in data_rep.features) if data_rep else None
        model_psi = pred_rep.psi if pred_rep else None
        healthy = not open_inc and (data_psi or 0) < 0.25 and (model_psi or 0) < 0.25
        det = mv.details or {}
        return {
            "models": names, "selected": name,
            "header": {"version": mv.version, "deployment": (dep.name or f"{dep.model_name}-{dep.environment}") if dep else None,
                       "algorithm": det.get("algorithm"), "environment": dep.environment if dep else "production",
                       "live_since": iso(dep.created_at) if dep else None,
                       "live_days": (now - aware(dep.created_at)).days if dep else None},
            "kpis": {**kpis, "latency_p95_ms": {"value": round(lat) if lat is not None else None, "change": change_pct(lat, lat_o)},
                     "error_rate": {"value": round(err * 100, 3) if err is not None else None, "change": change_pct(err, err_o)},
                     "requests": {"value": int(req), "change": change_pct(req, req_o)}},
            "trend": {"days": keys, "metric": metric, "values": bucket([p for p in cur_p if p.name == metric], keys)},
            "data_drift": {"psi": round(data_psi, 3) if data_psi is not None else None},
            "model_drift": {"psi": round(model_psi, 3) if model_psi is not None else None},
            "prediction_distribution": pd_,
            "latency_throughput": {"days": keys, "latency": bucket([p for p in dc if p.name == "latency_p95_ms"], keys),
                                   "throughput": [round(v / 1440) if v else None for v in bucket([p for p in dc if p.name == "requests"], keys, agg="sum")]},
            "feature_drift": [{k: f.get(k) for k in ("feature", "psi", "level", "reference", "current", "hist")}
                              for f in (data_rep.features[:5] if data_rep else [])],
            "segments": segments,
            "health": {"healthy": healthy, "text": "Performance is stable. No significant drift or anomalies detected." if healthy
                       else f"{len(open_inc)} open incident(s) or significant drift: investigate."},
            "details": {"algorithm": det.get("algorithm"), "use_case": mv.description or det.get("use_case"),
                        "input_features": det.get("input_features"), "size_bytes": mv.artifact_bytes,
                        "artifact": (mv.artifact_uri if mv.artifact_uri.startswith(("s3://", "gs://", "gcs://", "az://", "abfs://")) or user.is_admin
                                     else f"artifact store / sha256:{mv.artifact_sha256[:12]}")},
            "alerts": [{"id": a.id, "severity": a.severity, "title": a.title, "at": iso(a.created_at)} for a in alerts],
        }

    # ── search & notifications ──────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/search")
    def search(ws_name: str, q: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        like = f"%{q[:100]}%"
        out = []
        for ds in session.scalars(select(Dataset).where(Dataset.workspace_id == ws.id, Dataset.name.ilike(like)).limit(20)):
            out.append({"kind": "dataset", "id": ds.id, "label": f"{ds.name} v{ds.version}"})
        for p in session.scalars(select(Project).where(Project.workspace_id == ws.id, Project.name.ilike(like)).limit(5)):
            out.append({"kind": "project", "id": p.id, "label": p.name})
        seen = set()
        for mv in session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name.ilike(like)).limit(20)):
            if mv.model_name not in seen:
                seen.add(mv.model_name)
                out.append({"kind": "model", "id": mv.model_name, "label": mv.model_name})
        for dp in session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id,
                                                           or_(Deployment.name.ilike(like), Deployment.model_name.ilike(like))).limit(10)):
            out.append({"kind": "deployment", "id": dp.id, "label": dp.name or dp.model_name})
        for j in session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.name.ilike(like)).limit(5)):
            out.append({"kind": "job", "id": j.id, "label": j.name})
        dedup, keys = [], set()
        for o in out:
            k = (o["kind"], o["label"])
            if k not in keys:
                keys.add(k)
                dedup.append(o)
        return dedup[:25]

    @app.get("/api/workspaces/{ws_name}/console/notifications")
    def notifications(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        alerts = list(session.scalars(select(Alert).where(Alert.workspace_id == ws.id, Alert.acknowledged.is_(False))
                                      .order_by(Alert.created_at.desc()).limit(10)))
        pending = session.query(PromotionRequest).join(ModelVersion).filter(ModelVersion.workspace_id == ws.id,
                                                                            PromotionRequest.status == "pending").count()
        return {"unread": len(alerts) + pending, "pending_approvals": pending,
                "alerts": [{"id": a.id, "severity": a.severity, "title": a.title, "at": iso(a.created_at)} for a in alerts]}

    @app.post("/api/alerts/{alert_id}/ack")
    def ack_alert(alert_id: int, user: User = Depends(current_user), session=Depends(db, scope="function")):
        a = session.get(Alert, alert_id)
        if a is None:
            raise AuthError(404, "Alert not found")
        ws = session.get(Workspace, a.workspace_id)
        authorize(session, user, ws, "data_scientist")
        a.acknowledged = True
        audit(session, user.email or user.subject, "alert.acknowledged", workspace=ws.name, target=str(a.id))
        return {"id": a.id, "acknowledged": True}
