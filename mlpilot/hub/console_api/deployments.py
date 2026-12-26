"""Deployments: registry, serving telemetry, the Deploy Model wizard, lifecycle actions, releases.

A deployment record is the control plane's view of what serves where (``Deployment``); model servers
report traffic, latency, errors, uptime and resource use to ``POST /api/deployments/{id}/telemetry``
(metric points on ``deployment:<id>``, plus individual requests). The wizard's pre-deployment checks
are real: the artifact is fetched and verified against its checksum, the model is loaded and scores
a synthetic row from its own input schema, the Python version it was trained with is compared with
the server's, a Docker build context is generated, resources are validated and the workspace's
production policy is applied.
"""

from __future__ import annotations

import datetime as dt
import platform as _platform
import tempfile
from collections import defaultdict

from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import AuditEntry, Deployment, ModelVersion, MonitorResult, Project, RequestLog, User, Workspace, utcnow
from ..security import AuthError, audit
from .common import (aware, bucket, change_pct, hour_keys, hourly_price, iso, latest, mean, norm_metrics, person, points,
                     window)

LIVE = ("active", "canary", "shadow")
CLOSED = ("retired", "rolled_back")


class DeployIn(BaseModel):
    model_name: str
    version: int = Field(ge=1)
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    environment: str = Field(pattern="^(dev|staging|production)$")
    serving_type: str = Field(default="realtime", pattern="^(realtime|batch|serverless)$")
    framework: str = Field(default="docker", max_length=40)
    platform: str = Field(default="kubernetes", pattern="^(kubernetes|sagemaker|azureml|docker)$")
    cpu: float = Field(default=2, gt=0, le=256)
    memory_gb: float = Field(default=8, gt=0, le=2048)
    gpu: int = Field(default=0, ge=0, le=16)
    autoscaling: bool = True
    min_instances: int = Field(default=2, ge=0, le=1000)
    max_instances: int = Field(default=10, ge=1, le=1000)
    scaling_metric: str = Field(default="cpu", pattern="^(cpu|memory|requests|latency)$")
    target_threshold: float = Field(default=70, gt=0, le=100)
    strategy: str = Field(default="direct", pattern="^(direct|canary|shadow|blue_green)$")
    traffic_pct: int = Field(default=100, ge=0, le=100)
    region: str = Field(default="ap-south-1", max_length=40)
    endpoint: str | None = Field(default=None, max_length=500)
    use_case: str | None = Field(default=None, max_length=150)
    advanced: dict = {}                    # api_security, monitoring, env (secret refs only), network
    output: OutputPolicy | None = None   # how much each prediction gives away (serving.harden_output)


class OutputPolicy(BaseModel):
    probabilities: str = Field(default="rounded", pattern="^(full|rounded|none)$")
    decimals: int = Field(default=3, ge=0, le=8)


DeployIn.model_rebuild()


class ChecksIn(BaseModel):
    model_name: str
    version: int = Field(ge=1)
    environment: str = Field(default="production", pattern="^(dev|staging|production)$")
    cpu: float = 2
    memory_gb: float = 8
    gpu: int = 0
    min_instances: int = 2
    max_instances: int = 10
    platform: str = "kubernetes"


class DeploymentAction(BaseModel):
    action: str = Field(pattern="^(pause|resume|stop|scale|update)$")
    instances: int | None = Field(default=None, ge=0, le=1000)
    version: int | None = Field(default=None, ge=1)


class TrafficIn(BaseModel):
    strategy: str = Field(pattern="^(direct|canary|blue_green|gradual)$")
    traffic_pct: int = Field(default=100, ge=0, le=100)
    steps: list = Field(default_factory=lambda: [25, 50, 100])


class TelemetryIn(BaseModel):
    points: list = Field(default_factory=list, max_length=10_000)     # [{"name", "value", "ts"?}]
    requests: list = Field(default_factory=list, max_length=10_000)   # [{"ts"?, "status", "latency_ms", "prediction", "confidence"}]


def dep_name(d: Deployment) -> str:
    return d.name or f"{d.model_name}-{d.environment}"


def display_status(d: Deployment) -> str:
    if d.status in LIVE:
        return "running"
    return {"standby": "staging", "rolled_back": "rolled_back", "retired": "archived"}.get(d.status, d.status)


def estimate(cfg: dict) -> dict:
    inst = max(1, int(cfg.get("min_instances") or cfg.get("instances") or 1))
    hourly = hourly_price(float(cfg.get("cpu", 2)), float(cfg.get("memory_gb", 8)), int(cfg.get("gpu", 0)))
    return {"hourly": round(hourly * inst, 4), "monthly": round(hourly * inst * 730, 2), "instances": inst}


def add_deployment_routes(app, d):
    db, current_user, workspace, authorize, store, check_gates = (d.db, d.current_user, d.workspace, d.authorize, d.store,
                                                                   d.check_gates)

    def dep_row(session, user, dep_id: str, minimum: str) -> tuple[Deployment, Workspace]:
        x = session.get(Deployment, dep_id)
        if x is None:
            raise AuthError(404, "Deployment not found")
        ws = session.get(Workspace, x.workspace_id)
        authorize(session, user, ws, minimum)
        return x, ws

    def current_set(session, ws_id: str) -> list[Deployment]:
        """The latest record of every deployment name (what is serving, or last served, under that name)."""
        rows = list(session.scalars(select(Deployment).where(Deployment.workspace_id == ws_id).order_by(Deployment.created_at)))
        by: dict = defaultdict(list)
        for r in rows:
            by[dep_name(r)].append(r)
        out = []
        for recs in by.values():
            live = [r for r in recs if r.status not in CLOSED]
            out.append(live[-1] if live else recs[-1])
        return out

    def mv_of(session, ws_id, name, version) -> ModelVersion | None:
        return session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws_id, ModelVersion.model_name == name,
                                                         ModelVersion.version == version))

    def dep_json(session, x: Deployment, pts) -> dict:
        mv = mv_of(session, x.workspace_id, x.model_name, x.version)
        cfg = x.config or {}
        mine = [p for p in pts if p.entity == f"deployment:{x.id}"]
        day_ago = utcnow() - dt.timedelta(hours=24)
        reqs = sum(p.value for p in mine if p.name == "requests" and aware(p.ts) >= day_ago)
        lat = mean(p.value for p in mine if p.name == "latency_p95_ms" and aware(p.ts) >= day_ago)
        up = mean(p.value for p in mine if p.name == "uptime_pct")
        return {"id": x.id, "name": dep_name(x), "model_name": x.model_name, "version": x.version, "environment": x.environment,
                "status": display_status(x), "raw_status": x.status, "strategy": x.strategy, "traffic_pct": x.traffic_pct,
                "algorithm": ((mv.details or {}).get("algorithm") if mv else None) or (mv.task if mv else None),
                "task": mv.task if mv else None, "modality": (mv.details or {}).get("modality") if mv else None,
                "use_case": cfg.get("use_case") or (mv.description if mv else None),
                "requests_24h": int(reqs), "latency_p95_ms": round(lat) if lat is not None else None,
                "uptime_pct": round(up, 2) if up is not None else None, "endpoint": x.endpoint,
                "updated_at": iso(x.updated_at), "created_at": iso(x.created_at), "config": cfg,
                "monthly_cost": cfg.get("monthly_cost")}

    # ── overview / registry / serving ───────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/deployments")
    def deployments_overview(ws_name: str, selected: str | None = None, environment: str | None = None, status: str | None = None,
                             q: str | None = None, page: int = 1, page_size: int = 10,
                             user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        now = utcnow()
        deps = current_set(session, ws.id)
        pts = points(session, ws.id, "deployment:*", ("requests", "latency_p95_ms", "error_rate", "uptime_pct", "cpu_pct", "mem_pct",
                                                      "gpu_pct", "net_pct", "instances"), now - dt.timedelta(hours=48))
        rows = [dep_json(session, x, pts) for x in deps]
        day_ago = now - dt.timedelta(hours=24)
        req_now = sum(p.value for p in pts if p.name == "requests" and aware(p.ts) >= day_ago)
        req_prev = sum(p.value for p in pts if p.name == "requests" and aware(p.ts) < day_ago)
        lat_now = mean(p.value for p in pts if p.name == "latency_p95_ms" and aware(p.ts) >= day_ago)
        lat_prev = mean(p.value for p in pts if p.name == "latency_p95_ms" and aware(p.ts) < day_ago)
        cost = sum((r["monthly_cost"] or 0) for r in rows if r["status"] in ("running", "staging"))
        all_recs = list(session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id)))
        month_ago = now - dt.timedelta(days=30)
        before = len({dep_name(r) for r in all_recs if aware(r.created_at) < month_ago})
        filt = [r for r in rows if (not environment or r["environment"] == environment) and (not status or r["status"] == status)
                and (not q or q.lower() in r["name"].lower() or q.lower() in r["model_name"].lower())]
        env_rank = {"production": 0, "staging": 1, "dev": 2}
        filt.sort(key=lambda r: (env_rank.get(r["environment"], 3), -(r["requests_24h"] or 0), r["name"]))
        sel = next((r for r in rows if r["id"] == selected), None) if selected else (filt[0] if filt else None)
        detail = deployment_detail(session, ws, sel["id"], pts) if sel else None
        return {
            "kpis": {"total": len(rows), "total_change": change_pct(len(rows), before),
                     "running": sum(1 for r in rows if r["status"] == "running"),
                     "staging": sum(1 for r in rows if r["environment"] == "staging" and r["status"] == "running"),
                     "paused": sum(1 for r in rows if r["status"] == "paused"), "failed": sum(1 for r in rows if r["status"] == "failed"),
                     "requests_24h": int(req_now), "requests_change": change_pct(req_now, req_prev),
                     "latency_ms": round(lat_now) if lat_now is not None else None, "latency_change": change_pct(lat_now, lat_prev),
                     "monthly_cost": round(cost, 2)},
            "deployments": filt[(page - 1) * page_size: page * page_size], "total": len(filt), "page": page, "page_size": page_size,
            "all": [{"id": r["id"], "name": r["name"], "model_name": r["model_name"], "version": r["version"],
                     "algorithm": r["algorithm"], "status": r["status"], "environment": r["environment"], "modality": r["modality"]}
                    for r in sorted(rows, key=lambda r: r["updated_at"] or "", reverse=True)],
            "selected": detail,
        }

    def deployment_detail(session, ws: Workspace, dep_id: str, pts=None) -> dict:
        x = session.get(Deployment, dep_id)
        now = utcnow()
        if pts is None:
            pts = points(session, ws.id, f"deployment:{x.id}", ("requests", "latency_p95_ms", "error_rate", "uptime_pct", "cpu_pct",
                                                                "mem_pct", "gpu_pct", "net_pct", "instances"), now - dt.timedelta(hours=48))
        mine = [p for p in pts if p.entity == f"deployment:{x.id}"]
        base = dep_json(session, x, pts)
        hk = hour_keys(24, now)
        day_ago = now - dt.timedelta(hours=24)
        recent = [p for p in mine if aware(p.ts) >= day_ago]
        req = [v or 0 for v in bucket(recent, hk, by="hour", agg="sum", name="requests")]
        mv = mv_of(session, ws.id, x.model_name, x.version)
        cfg = x.config or {}
        history = list(session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id)
                                       .order_by(Deployment.created_at.desc())))
        history = [h for h in history if dep_name(h) == dep_name(x)]
        versions = []
        for h in history[:10]:
            hm = mv_of(session, ws.id, h.model_name, h.version)
            versions.append({"id": h.id, "version": h.version, "status": display_status(h), "raw_status": h.status,
                             "environment": h.environment, "traffic_pct": h.traffic_pct, "deployed_at": iso(h.created_at),
                             "metrics": norm_metrics(hm.metrics if hm else {}), "notes": h.notes,
                             "stage": hm.stage if hm else None})
        logs = list(session.scalars(select(RequestLog).where(RequestLog.deployment_id == x.id).order_by(RequestLog.ts.desc()).limit(10)))
        errors = mean(p.value for p in recent if p.name == "error_rate")
        thr = (sum(req) / (24 * 60)) if req else None
        mon = session.scalar(select(MonitorResult).where(MonitorResult.workspace_id == ws.id, MonitorResult.model_name == x.model_name)
                             .order_by(MonitorResult.checked_at.desc()).limit(1))
        checks = {"model_serving": x.status in LIVE, "api_endpoint": bool(x.endpoint),
                  "auto_scaling": bool(cfg.get("autoscaling", True)), "health_checks": (base["uptime_pct"] or 0) >= 99.0 or not recent,
                  "monitoring_alerts": mon is not None or bool(recent)}
        return {**base,
                "project": (session.get(Project, mv.details.get("project_id")).name
                            if mv and (mv.details or {}).get("project_id") and session.get(Project, mv.details.get("project_id")) else None),
                "deployed_by": person(session, x.created_by),
                "metrics": norm_metrics(mv.metrics if mv else {}),
                "traffic": {"hours": hk, "requests": req, "latency": bucket(recent, hk, by="hour", name="latency_p95_ms")},
                "throughput_per_min": round(thr) if thr is not None else None, "error_rate": round(errors, 4) if errors is not None else None,
                "success_rate": round(100 - (errors or 0) * 100, 2) if errors is not None else None,
                "resources": {k: latest(mine, f"{k}_pct") for k in ("cpu", "mem", "gpu", "net")},
                "instances_current": latest(mine, "instances") or cfg.get("min_instances"),
                "recent_requests": [{"ts": iso(r.ts), "status": r.status, "latency_ms": round(r.latency_ms), "prediction": r.prediction,
                                     "confidence": r.confidence} for r in logs],
                "versions": versions, "health_checks": checks,
                "uptime_pct": base["uptime_pct"]}

    @app.get("/api/deployments/{dep_id}/detail")
    def get_deployment_detail(dep_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        x, ws = dep_row(session, user, dep_id, "viewer")
        return deployment_detail(session, ws, x.id)

    # ── deploy wizard ───────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/deploy/models")
    def deployable_models(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = list(session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.stage != "archived")
                                    .order_by(ModelVersion.model_name, ModelVersion.version)))
        last: dict = {}
        for r in rows:
            last[r.model_name] = r
        out = []
        for r in last.values():
            det = r.details or {}
            m = norm_metrics(r.metrics)
            primary = next(((k, m[k]) for k in ("auc", "map", "f1", "accuracy", "r2") if k in m), None)
            if primary is None and r.metrics:
                k0 = next(iter(r.metrics))
                primary = (k0, r.metrics[k0])
            out.append({"model_name": r.model_name, "version": r.version, "stage": r.stage, "task": r.task,
                        "algorithm": det.get("algorithm"), "modality": det.get("modality"), "metrics": m,
                        "primary_metric": {"name": primary[0], "value": primary[1]} if primary else None,
                        "input_features": det.get("input_features"), "size_bytes": r.artifact_bytes,
                        "created_at": iso(r.created_at), "signed": r.signed})
        best = max((o for o in out if o["primary_metric"]), key=lambda o: o["primary_metric"]["value"], default=None)
        for o in out:
            o["best"] = o is best
        return sorted(out, key=lambda o: -(o["primary_metric"]["value"] if o["primary_metric"] else 0))

    @app.post("/api/workspaces/{ws_name}/console/deploy/checks")
    def predeploy_checks(ws_name: str, body: ChecksIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        mv = mv_of(session, ws.id, body.model_name, body.version)
        if mv is None:
            raise AuthError(404, f"{body.model_name} v{body.version} not found")
        return run_checks(session, ws, mv, body.model_dump())

    def run_checks(session, ws: Workspace, mv: ModelVersion, cfg: dict) -> dict:
        from ..storage import sha256, untar_to
        import time as _time
        checks = []
        clock = {"t": _time.perf_counter()}

        def add(key, label, ok, detail):
            now_ = _time.perf_counter()
            checks.append({"key": key, "label": label, "ok": bool(ok), "detail": detail, "seconds": round(now_ - clock["t"], 2)})
            clock["t"] = now_
        model = None
        with tempfile.TemporaryDirectory() as tmp:
            try:
                blob = store.get(mv.artifact_uri)
                ok = sha256(blob) == mv.artifact_sha256
                add("compatibility", "Model compatibility", ok, "artifact checksum verified" if ok else "artifact checksum mismatch")
                path = untar_to(blob, tmp)
                from ...automl import load_model
                model = load_model(path)
                import json as _json
                man = path / "manifest.json"
                versions = (_json.loads(man.read_text()).get("versions") or {}) if man.exists() else {}
                py = versions.get("python")
                here = _platform.python_version()
                same = py is None or py.rsplit(".", 1)[0] == here.rsplit(".", 1)[0]
                add("dependencies", f"Dependencies (Python {py or here})", same,
                    "trained and served on the same Python" if same else f"trained on {py}, server runs {here}")
            except Exception as exc:  # noqa: BLE001
                add("compatibility", "Model compatibility", False, f"{type(exc).__name__}: {exc}"[:200])
            if model is not None:
                try:
                    from ...deploy.export import build_docker
                    build_docker(model, f"{tmp}/docker", name=mv.model_name, version=str(mv.version))
                    add("container", "Container build", True, "Docker build context generated")
                except Exception as exc:  # noqa: BLE001
                    add("container", "Container build", False, f"{type(exc).__name__}: {exc}"[:200])
                try:
                    import polars as pl
                    from ...deploy.scoring import expected_columns, score
                    cols = expected_columns(model)
                    schema = getattr(getattr(model, "preprocess_", None), "input_schema_", None) or {}
                    from ...core.pipeline import _parse_dtype
                    row = pl.DataFrame({c: pl.Series(c, [None], dtype=_parse_dtype(schema[c]) or pl.String) if c in schema else [None]
                                        for c in cols})
                    score(model, row)
                    add("health", "Health check", True, "scored a synthetic row from the model's input schema")
                except Exception as exc:  # noqa: BLE001
                    add("health", "Health check", False, f"{type(exc).__name__}: {exc}"[:200])
        size_gb = (mv.artifact_bytes or 0) / 1024 ** 3
        res_ok = cfg.get("cpu", 1) > 0 and cfg.get("memory_gb", 1) >= max(0.5, size_gb * 3) and \
            cfg.get("min_instances", 1) <= cfg.get("max_instances", 1)
        add("resources", "Resource validation", res_ok, "resources fit the model" if res_ok else
            "memory must be at least 3x the model size and min instances <= max instances")
        failures = []
        if cfg.get("environment") == "production":
            need = ("production",)
            if mv.stage not in need:
                failures.append(f"model is in stage '{mv.stage}': promote it to production first")
            failures += check_gates(ws, mv, session=session, to_stage="production") + d.policy_failures(ws, mv)
        add("policy", "Policy gates", not failures, "; ".join(map(str, failures)) or "workspace policy satisfied")
        return {"checks": checks, "ready": all(c["ok"] for c in checks), "estimate": estimate(cfg)}

    @app.post("/api/workspaces/{ws_name}/console/deployments", status_code=201)
    def deploy_model(ws_name: str, body: DeployIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "approver" if body.environment == "production" else "data_scientist")
        from ..permissions import check as check_permission
        check_permission(session, user, ws, "models.deploy_production" if body.environment == "production" else "models.deploy")
        if body.environment == "production":
            from ..sessions import require_mfa
            require_mfa(user, "Deploying to production")
        mv = mv_of(session, ws.id, body.model_name, body.version)
        if mv is None:
            raise AuthError(404, f"{body.model_name} v{body.version} not found")
        if body.min_instances > body.max_instances:
            raise AuthError(422, "min_instances can't exceed max_instances")
        result = run_checks(session, ws, mv, body.model_dump())
        if not result["ready"]:
            raise AuthError(422, "Pre-deployment checks failed: " + "; ".join(f"{c['label']}: {c['detail']}" for c in result["checks"] if not c["ok"]))
        cfg = {k: v for k, v in body.model_dump().items() if k not in ("model_name", "version", "name", "environment", "strategy",
                                                                       "traffic_pct", "endpoint")}
        cfg["monthly_cost"] = result["estimate"]["monthly"]
        secs = {c["key"]: c.get("seconds", 0) for c in result["checks"]}
        cfg["pipeline"] = {"build": round(secs.get("container", 0), 2), "test": round(secs.get("health", 0), 2),
                           "validate": round(secs.get("compatibility", 0) + secs.get("dependencies", 0) + secs.get("resources", 0)
                                             + secs.get("policy", 0), 2)}
        current = next((x for x in current_set(session, ws.id) if dep_name(x) == body.name and x.status in LIVE), None)
        status = {"direct": "active", "canary": "canary", "shadow": "shadow", "blue_green": "standby"}[body.strategy]
        if current is None and status in LIVE:
            from ..licensing import enforce as enforce_license
            enforce_license(session, "models")             # a new live model, beyond the plan? (only when enforced)
        traffic = {"direct": 100, "shadow": 0, "blue_green": 0}.get(body.strategy, body.traffic_pct)
        if status == "active" and current:
            current.status, current.updated_at = "retired", utcnow()
        x = Deployment(workspace_id=ws.id, model_name=mv.model_name, version=mv.version, environment=body.environment,
                       strategy=body.strategy, traffic_pct=traffic, status=status, name=body.name, config=cfg,
                       endpoint=body.endpoint or f"/v1/predict/{body.name}", replaces_id=current.id if current else None,
                       notes=body.advanced.get("notes"), created_by=user.id)
        session.add(x)
        session.flush()
        audit(session, user.email or user.subject, "deployment.created", workspace=ws.name,
              target=f"{mv.model_name}:v{mv.version}@{body.environment}",
              details={"name": body.name, "strategy": body.strategy, "platform": body.platform, "checks": result["checks"],
                       "monthly_cost": cfg["monthly_cost"]})
        return {"id": x.id, "name": body.name, "status": display_status(x), "estimate": result["estimate"]}

    # ── lifecycle ───────────────────────────────────────────────────────────
    @app.post("/api/deployments/{dep_id}/action")
    def deployment_action(dep_id: str, body: DeploymentAction, user: User = Depends(current_user), session=Depends(db, scope="function")):
        x, ws = dep_row(session, user, dep_id, "approver" if session.get(Deployment, dep_id) and
                        session.get(Deployment, dep_id).environment == "production" else "data_scientist")
        a, before = body.action, x.status
        cfg = dict(x.config or {})
        if a == "pause":
            if x.status not in LIVE:
                raise AuthError(409, f"Deployment is {display_status(x)}")
            cfg["paused_from"] = x.status
            x.status = "paused"
        elif a == "resume":
            if x.status != "paused":
                raise AuthError(409, "Deployment is not paused")
            x.status = cfg.pop("paused_from", "active")
        elif a == "stop":
            x.status, x.traffic_pct = "retired", 0
        elif a == "scale":
            if body.instances is None:
                raise AuthError(422, "scale needs 'instances'")
            cfg["min_instances"] = body.instances
            cfg["max_instances"] = max(cfg.get("max_instances", body.instances), body.instances)
            cfg["monthly_cost"] = estimate(cfg)["monthly"]
        elif a == "update":
            if not body.version:
                raise AuthError(422, "update needs 'version'")
            mv = mv_of(session, ws.id, x.model_name, body.version)
            if mv is None:
                raise AuthError(404, f"{x.model_name} v{body.version} not found")
            if x.environment == "production":
                fails = check_gates(ws, mv, session=session, to_stage="production") + d.policy_failures(ws, mv)
                if mv.stage != "production":
                    fails.append(f"v{mv.version} is in stage '{mv.stage}'")
                if fails:
                    raise AuthError(422, "Blocked by workspace policy: " + "; ".join(map(str, fails)))
            new = Deployment(workspace_id=ws.id, model_name=x.model_name, version=mv.version, environment=x.environment,
                             strategy="direct", traffic_pct=100, status="active", name=x.name, config=cfg, endpoint=x.endpoint,
                             replaces_id=x.id, created_by=user.id)
            x.status, x.updated_at = "retired", utcnow()
            session.add(new)
            session.flush()
            audit(session, user.email or user.subject, "deployment.updated", workspace=ws.name, target=dep_name(x),
                  details={"from": x.version, "to": mv.version})
            return {"id": new.id, "status": "running"}
        x.config, x.updated_at = cfg, utcnow()
        audit(session, user.email or user.subject, f"deployment.{a}", workspace=ws.name, target=dep_name(x),
              details={"before": before, "after": x.status, "instances": body.instances})
        return {"id": x.id, "status": display_status(x)}

    @app.post("/api/deployments/{dep_id}/traffic")
    def set_traffic(dep_id: str, body: TrafficIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        x, ws = dep_row(session, user, dep_id, "approver" if session.get(Deployment, dep_id) and
                        session.get(Deployment, dep_id).environment == "production" else "data_scientist")
        cfg = dict(x.config or {})
        cfg["traffic_strategy"] = {"strategy": body.strategy, "traffic_pct": body.traffic_pct, "steps": body.steps}
        if body.strategy == "direct":
            x.traffic_pct = 100
        elif body.strategy == "canary":
            if not 0 < body.traffic_pct < 100:
                raise AuthError(422, "A canary needs a traffic share between 1 and 99 percent")
            x.traffic_pct = body.traffic_pct
        x.config, x.updated_at = cfg, utcnow()
        audit(session, user.email or user.subject, "deployment.traffic_changed", workspace=ws.name, target=dep_name(x),
              details=cfg["traffic_strategy"])
        return {"id": x.id, "traffic": cfg["traffic_strategy"], "traffic_pct": x.traffic_pct}

    @app.post("/api/deployments/{dep_id}/telemetry", status_code=202)
    def push_telemetry(dep_id: str, body: TelemetryIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Model servers report metric points and individual requests."""
        x, _ = dep_row(session, user, dep_id, "data_scientist")
        from ..db import MetricPoint
        n = 0
        for p in body.points:
            if isinstance(p, dict) and "name" in p and "value" in p:
                session.add(MetricPoint(workspace_id=x.workspace_id, entity=f"deployment:{x.id}", name=str(p["name"])[:60],
                                        value=float(p["value"]), ts=dt.datetime.fromisoformat(p["ts"]) if p.get("ts") else utcnow()))
                n += 1
        for r in body.requests:
            if isinstance(r, dict):
                session.add(RequestLog(deployment_id=x.id, ts=dt.datetime.fromisoformat(r["ts"]) if r.get("ts") else utcnow(),
                                       status=int(r.get("status", 200)), latency_ms=float(r.get("latency_ms", 0)),
                                       prediction=str(r.get("prediction"))[:100] if r.get("prediction") is not None else None,
                                       confidence=float(r["confidence"]) if r.get("confidence") is not None else None))
                n += 1
        return {"accepted": n}

    # ── releases ────────────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/releases")
    def releases_overview(ws_name: str, deployment: str | None = None, days: int = 30,
                          user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        now, start, prev = window(days)
        recs = list(session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id).order_by(Deployment.created_at)))
        cur = current_set(session, ws.id)
        names = sorted({dep_name(r) for r in recs})
        def _rank(n):
            rs = [r for r in recs if dep_name(r) == n]
            return (0 if any(r.environment == "production" for r in rs) else 1, -len(rs), n)
        sel_name = deployment if deployment in names else (min(names, key=_rank) if names else None)
        mine = [r for r in recs if dep_name(r) == sel_name]
        active = next((r for r in reversed(mine) if r.status in LIVE), None)
        rollbacks = [r for r in recs if r.status == "rolled_back"]
        pipe_times = [sum((r.config or {}).get("pipeline", {}).values()) for r in recs if (r.config or {}).get("pipeline")]
        from ..db import AbTest
        ab_running = session.scalars(select(AbTest).where(AbTest.workspace_id == ws.id, AbTest.status == "running")).all()
        versions = []
        for r in reversed(mine):
            mv = mv_of(session, ws.id, r.model_name, r.version)
            versions.append({"id": r.id, "version": r.version, "environment": r.environment, "status": display_status(r),
                             "raw_status": r.status, "traffic_pct": r.traffic_pct if r.status in LIVE else None,
                             "metrics": norm_metrics(mv.metrics if mv else {}), "released_at": iso(r.created_at), "notes": r.notes,
                             "stage": mv.stage if mv else None})
        cmp_ = None
        if active:
            older = [v for v in versions if v["version"] != active.version]
            if older:
                a = norm_metrics(mv_of(session, ws.id, active.model_name, active.version).metrics)
                b = older[0]["metrics"]
                cmp_ = {"current": active.version, "previous": older[0]["version"],
                        "rows": [{"metric": k, "current": a.get(k), "previous": b.get(k),
                                  "change": change_pct(a.get(k), b.get(k))} for k in ("accuracy", "precision", "recall", "f1", "auc")
                                 if a.get(k) is not None or b.get(k) is not None]}
        trend = None
        if mine:
            vers = sorted({r.version for r in mine})[-2:]
            mpts = points(session, ws.id, [f"model:{mine[-1].model_name}:v{v}" for v in vers], ("accuracy",), start)
            from .common import day_keys
            keys = day_keys(days, now)
            trend = {"days": keys, "series": {f"v{v}": bucket([p for p in mpts if p.entity.endswith(f':v{v}')], keys) for v in vers}}
        acts = list(session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name, AuditEntry.action.like("deployment.%"))
                                    .order_by(AuditEntry.id.desc()).limit(8)))
        dep_list = []
        for n in names:
            c = next((c for c in cur if dep_name(c) == n), None)
            j = dep_json(session, c, []) if c else {}
            dep_list.append({"name": n, **{k: j.get(k) for k in ("id", "model_name", "version", "algorithm", "status", "environment",
                                                                  "modality")}})
        total = len([r for r in recs if aware(r.created_at) >= start])
        total_prev = len([r for r in recs if prev <= aware(r.created_at) < start])
        ok = [r for r in recs if r.status != "rolled_back" and r.status != "failed"]
        last5 = recs[-5:]
        return {
            "kpis": {"releases": total, "releases_change": change_pct(total, total_prev),
                     "active_version": active.version if active else None, "active_environment": active.environment if active else None,
                     "rollbacks": len(rollbacks), "ab_tests": len(ab_running),
                     "avg_release_s": round(mean(pipe_times) or 0, 1) if pipe_times else None,
                     "success_rate": round(len(ok) / len(recs) * 100, 1) if recs else None},
            "deployments": dep_list,
            "selected": sel_name,
            "current": ({"version": active.version, "released_at": iso(active.created_at), "by": person(session, active.created_by),
                         "environment": active.environment, "notes": active.notes, "id": active.id, "status": display_status(active),
                         "algorithm": (mv_of(session, ws.id, active.model_name, active.version).details or {}).get("algorithm")}
                        if active else None),
            "pipeline": (active.config or {}).get("pipeline") if active else None,
            "traffic": ((active.config or {}).get("traffic_strategy") or {"strategy": active.strategy, "traffic_pct": active.traffic_pct})
            if active else None,
            "versions": versions, "comparison": cmp_, "trend": trend,
            "activities": [{"action": a.action, "target": a.target, "at": iso(a.ts), "details": a.details} for a in acts],
            "insights": {"last5_success": round(sum(1 for r in last5 if r.status not in ("rolled_back", "failed")) / len(last5) * 100) if last5 else None,
                         "avg_release_s": round(mean(pipe_times) or 0, 1) if pipe_times else None, "rollbacks": len(rollbacks),
                         "open_approvals": _open_approvals(session, ws)},
            "rollback_targets": [{"id": v["id"], "version": v["version"], "environment": v["environment"], "stage": v["stage"]}
                                 for v in versions if active and v["version"] != active.version],
        }

    def _open_approvals(session, ws) -> int:
        from ..db import PromotionRequest
        return session.query(PromotionRequest).join(ModelVersion).filter(ModelVersion.workspace_id == ws.id,
                                                                          PromotionRequest.status == "pending").count()

    @app.post("/api/deployments/{dep_id}/rollback-to")
    def rollback_to(dep_id: str, body: dict, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Roll the deployment back to an earlier version of the same deployment (the release history)."""
        x, ws = dep_row(session, user, dep_id, "data_scientist")
        target = session.get(Deployment, body.get("target_id"))
        if target is None or dep_name(target) != dep_name(x):
            raise AuthError(404, "Rollback target not found in this deployment's history")
        x.status, x.traffic_pct, x.updated_at = "rolled_back", 0, utcnow()
        restored = Deployment(workspace_id=ws.id, model_name=target.model_name, version=target.version, environment=x.environment,
                              strategy="direct", traffic_pct=100, status="active", name=x.name, config=dict(x.config or {}),
                              endpoint=x.endpoint, replaces_id=x.id, notes=f"Rollback from v{x.version}", created_by=user.id)
        session.add(restored)
        session.flush()
        audit(session, user.email or user.subject, "deployment.rolled_back", workspace=ws.name, target=dep_name(x),
              details={"from": x.version, "to": target.version, "reason": body.get("reason")})
        return {"id": restored.id, "version": target.version}
