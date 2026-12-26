"""Command Center API (2.4): projects, datasets, Data Studio, workflows, AutoPilot, experiments,
deployments, monitoring summaries, governance and platform settings.

These routes extend the Hub (:mod:`mlpilot.hub.app`) and reuse its authentication, roles,
OPA policy, quotas, usage metering and tamper-evident audit trail. Every write is audited.

AutoPilot runs execute the orchestration engine (:mod:`mlpilot.orchestration`) in a background
thread of the Hub process, in ``AC_HUB_RUNS`` (default ``./hub-runs``); for heavy workloads run
the Hub with several workers or point AutoPilot at a dedicated worker host. Deployments here are
the control-plane record (which version serves where, with which strategy and traffic share);
serving itself runs through ``mlpilot serve`` / ``mlpilot docker`` / SageMaker.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import polars as pl
from fastapi import Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from .db import (AuditEntry, AutopilotRun, Dataset, Deployment, ModelVersion, MonitorResult, Project, PromotionRequest,
                 Run, User, Workflow, Workspace, utcnow)
from .security import AuthError, audit, role_in

_NAME = r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$"
ENVIRONMENTS = ("dev", "staging", "production")
STRATEGIES = ("direct", "canary", "shadow", "blue_green")
_POLICY_KEYS = {"min_metrics", "max_metrics", "require_signed", "require_risk_review", "max_risk", "require_model_card",
                "min_approvals", "max_drift_share"}
_RISK = {"low": 1, "medium": 2, "high": 3}


# ── request bodies ──────────────────────────────────────────────────────────
class ProjectIn(BaseModel):
    name: str = Field(pattern=_NAME)
    description: str | None = Field(default=None, max_length=4000)
    domain: str | None = None
    tags: dict = {}


class ProjectUpdate(BaseModel):
    description: str | None = Field(default=None, max_length=4000)
    domain: str | None = None
    status: str | None = Field(default=None, pattern="^(active|paused|archived)$")
    tags: dict | None = None


class StudioIn(BaseModel):
    steps: list = Field(default_factory=list, max_length=50)    # [{"step": name, "params": {...}}]
    sample: int = Field(default=2000, ge=10, le=200_000)


class StudioSave(BaseModel):
    steps: list = Field(default_factory=list, max_length=50)
    name: str | None = Field(default=None, pattern=_NAME)       # default: same dataset name, next version


class WorkflowIn(BaseModel):
    name: str = Field(pattern=_NAME)
    goal: dict
    project_id: str | None = None
    dataset_id: str | None = None
    schedule: str | None = Field(default=None, max_length=100)


class DatasetProjectIn(BaseModel):
    project_id: str | None = None             # None takes the dataset out of its project


class PlanIn(BaseModel):
    text: str = Field(min_length=3, max_length=4000)
    dataset_id: str | None = None
    overrides: dict = {}
    use_llm: bool = False


class AutopilotIn(BaseModel):
    goal: dict
    dataset_id: str | None = None
    project_id: str | None = None
    workflow_id: str | None = None


class ApproveStepIn(BaseModel):
    step: str = Field(min_length=1, max_length=100)
    note: str = Field(default="", max_length=2000)


class DeploymentIn(BaseModel):
    model_name: str = Field(pattern=_NAME)
    version: int = Field(ge=1)
    environment: str = Field(pattern="^(dev|staging|production)$")
    strategy: str = Field(default="direct", pattern="^(direct|canary|shadow|blue_green)$")
    traffic_pct: int = Field(default=100, ge=0, le=100)
    endpoint: str | None = Field(default=None, max_length=500)
    notes: str | None = Field(default=None, max_length=2000)


class PolicyIn(BaseModel):
    policy: dict


class RiskIn(BaseModel):
    risk: str = Field(pattern="^(low|medium|high)$")
    note: str | None = Field(default=None, max_length=2000)


# ── helpers ─────────────────────────────────────────────────────────────────
def _read_upload(name: str, blob: bytes) -> pl.DataFrame:
    low = name.lower()
    buf = io.BytesIO(blob)
    if low.endswith((".parquet", ".pq")):
        return pl.read_parquet(buf)
    if low.endswith((".json", ".ndjson", ".jsonl")):
        try:
            return pl.read_ndjson(buf)
        except Exception:
            return pl.read_json(io.BytesIO(blob))
    if low.endswith((".xlsx", ".xlsm")):
        try:                                  # Indian exports: title rows, merged headers, totals, lakh/crore, Dr/Cr
            from ..ingestion.india import read_indian_excel
            df = read_indian_excel(blob)
            if df.height and df.width:
                return _numbers_with_gaps(df)
        except Exception:  # noqa: BLE001 - fall back to the plain reader
            pass
        return _numbers_with_gaps(pl.read_excel(io.BytesIO(blob)))
    if low.endswith(".xls"):
        return _numbers_with_gaps(pl.read_excel(buf))
    if low.endswith(".tsv"):
        return _numbers_with_gaps(pl.read_csv(buf, separator="\t", infer_schema_length=10_000, try_parse_dates=True))
    return _numbers_with_gaps(pl.read_csv(buf, infer_schema_length=10_000, try_parse_dates=True))


from ..core.numbers import CURRENCY as _CURRENCY, GAP_MARKERS as _GAP_MARKERS  # noqa: E402
# currency marks around amounts: "₹1,20,000", "Rs. 5,000", "INR 2500", "$1,200.50", "1,200 €"


def _claim(run_dir: str) -> None:
    """Record which process runs this AutoPilot run, with a heartbeat time (see ``_owner_alive``)."""
    import socket
    try:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / "owner.json").write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname(),
                                                              "heartbeat": time.time()}))
    except OSError:
        pass


def _stale_seconds() -> float:
    return float(os.environ.get("AC_HUB_RUN_STALE_SECONDS", "180"))


def _owner_alive(run_dir: str) -> bool:
    """Whether the process that claimed a run may still be running it. Unknown cases count as alive (another host,
    or no claim yet for a run another process just queued): only a run whose owner is certainly gone is recovered."""
    import socket
    f = Path(run_dir or ".") / "owner.json"
    if not run_dir or not f.exists():
        return False if run_dir and Path(run_dir).exists() else True
    try:
        o = json.loads(f.read_text())
    except (OSError, ValueError):
        return True
    if o.get("host") != socket.gethostname():
        # another server: alive while its heartbeat is fresh (runs on shared storage can move between servers)
        hb = o.get("heartbeat")
        return hb is None or time.time() - float(hb) < _stale_seconds()
    pid = int(o.get("pid") or 0)
    if pid == os.getpid():
        return False                                         # this process just started: its threads are new
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        return True


def run_threads() -> int:
    """Threads one training run may use for OpenMP/BLAS work. Runs share the Hub process (and the machine with
    notebooks and other runs); unbounded, every run asks for all cores and their spin-waiting threads starve each
    other: in an end-to-end test on a busy 12-core machine a 2-second model fit took over 10 minutes, and 3 seconds
    with one thread. ``AC_HUB_RUN_THREADS`` sets it; otherwise a quarter of the cores, and one when the machine is
    already busy (CPU above 60%)."""
    env = os.environ.get("AC_HUB_RUN_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    n = max(1, (os.cpu_count() or 2) // 4)
    try:
        import psutil
        if psutil.cpu_percent(interval=0.5) > 60:
            n = 1
    except Exception:  # noqa: BLE001 - psutil is optional; the quarter-of-cores default stands
        pass
    return n


def _thread_cap(n: int):
    """Limit the calling thread's training to ``n`` threads: OpenMP/BLAS pools (threadpoolctl) and the ``n_jobs``
    of models that manage their own threads (random forests, LightGBM, XGBoost)."""
    import contextlib
    from ..automl.models import limit_train_threads
    stack = contextlib.ExitStack()
    stack.enter_context(limit_train_threads(n))
    try:
        from threadpoolctl import threadpool_limits
        stack.enter_context(threadpool_limits(limits=n))
    except Exception:  # noqa: BLE001 - threadpoolctl missing: the n_jobs cap still applies
        pass
    return stack


def _numbers_with_gaps(df: pl.DataFrame) -> pl.DataFrame:
    """A text column whose values are all numbers or empty-value markers ("-", "NA", "N/A", "?", …)
    becomes numeric, the markers missing values. One "-" in a spreadsheet shouldn't make a whole
    column of amounts text. Thousands separators (Indian "1,20,000" too) and currency marks ("₹", "Rs.",
    "INR", "$", "€", "£", a trailing "/-") are read as part of a number. Columns with any other text are
    left as they are."""
    out = []
    for c, t in df.schema.items():
        if t != pl.String:
            continue
        s = df[c].str.strip_chars()
        gap = s.str.to_lowercase().is_in(list(_GAP_MARKERS))
        num = s.str.replace(_CURRENCY, "").str.strip_chars().str.replace_all(",", "").cast(pl.Float64, strict=False)
        real = s.is_not_null() & ~gap
        if real.sum() == 0 or (real & num.is_null()).any():
            continue                                         # nothing numeric, or genuine text: leave it
        vals = pl.when(gap).then(None).otherwise(num)
        whole = bool((num.filter(real) % 1 == 0).all())
        out.append(vals.cast(pl.Int64 if whole else pl.Float64).alias(c))
    return df.with_columns(out) if out else df


class PrivacyIn(BaseModel):
    purpose: str | None = Field(default=None, max_length=300)
    lawful_basis: str | None = Field(default=None, pattern="^(consent|legitimate_use|contract|legal_obligation|"
                                                              "vital_interest|public_task|other)$")
    retention_days: int | None = Field(default=None, ge=1, le=36500)
    personal_columns: dict[str, list[str]] | None = None    # correct the scan: {column: [kinds]} ([] = not personal)


def _summaries(df: pl.DataFrame) -> dict:
    """Schema, profile, quality and domain summaries stored with a dataset version."""
    from ..orchestration.tools import frame_fingerprint
    from ..quality import check_quality, profile
    prof = profile(df)
    cols = []
    profs = prof.column_profiles.values() if isinstance(prof.column_profiles, dict) else prof.column_profiles
    for c in list(profs)[:200]:
        d = c.to_dict()
        cols.append({"name": d.get("name"), "dtype": d.get("dtype"), "semantic_type": d.get("semantic_type"),
                     "null_pct": d.get("null_pct"), "unique": d.get("unique"), "unique_pct": d.get("unique_pct"),
                     "top_values": (d.get("top_values") or [])[:5],
                     "stats": d.get("numeric") or d.get("temporal") or d.get("text")})
    q = check_quality(df)
    qd = q.to_dict()
    quality = {"score": round(float(q.score), 1), "grade": q.grade, "dimensions": qd.get("dimensions"),
               "issues": [{**{k: i.get(k) for k in ("severity", "check", "column", "title", "dimension", "affected")},
                          "message": i.get("detail") or i.get("message")} for i in qd.get("issues", [])[:50]]}
    domain: dict = {}
    try:
        from ..domains import analyze
        rep = analyze(df)
        domain = {"domain": rep.domain, "title": rep.title, "confidence": rep.confidence,
                  "kpis": [r for r in rep.kpis.to_dicts() if r["status"] == "ok"],
                  "violations": rep.violations.to_dicts(), "needs_confirmation": rep.mapping.needs_confirmation,
                  "mapping": rep.mapping.to_frame().to_dicts(),
                  "use_cases": rep.use_cases.filter(pl.col("feasible")).to_dicts() if rep.use_cases.height else []}
    except Exception:                               # no domain fits: fine
        domain = {}
    return {"schema": {c: str(t) for c, t in df.schema.items()},
            "profile": {"rows": prof.rows, "missing_pct": prof.missing_pct, "duplicate_rows": prof.duplicate_rows,
                        "columns": cols, "insights": [str(i) for i in (prof.insights or [])][:20]},
            "quality": quality, "quality_score": quality["score"], "domain": domain,
            "fingerprint": frame_fingerprint(df), "personal_data": _personal(df)}


def _personal(df: pl.DataFrame) -> dict:
    from .privacy import scan
    try:
        return scan(df)
    except Exception:  # noqa: BLE001 - a scan problem never blocks storing the data
        return {}


def _hub_note(note):
    """Engine notes name CLI commands with server paths; in the Hub, approvals happen in the UI / API."""
    if note and "mlpilot approve" in note:
        return note.split(":")[0] + " - approve it in the Command Center (or POST /api/autopilot/runs/<id>/approve)"
    return note


def add_platform_routes(app, deps: SimpleNamespace):
    """Register the Command Center routes on the Hub ``app`` (called by ``create_app``)."""
    db, current_user, workspace, authorize = deps.db, deps.current_user, deps.workspace, deps.authorize
    ip, meter, store, Session, jsonable = deps.ip, deps.meter, deps.store, deps.Session, deps.jsonable
    check_gates, version_row, check_quota = deps.check_gates, deps.version_row, deps.check_quota
    runs_root = Path(os.environ.get("AC_HUB_RUNS", "./hub-runs"))
    max_bytes = deps.max_bytes

    def project_row(session, user, project_id: str, minimum: str) -> Project:
        p = session.get(Project, project_id)
        if p is None:
            raise AuthError(404, "Project not found")
        authorize(session, user, session.get(Workspace, p.workspace_id), minimum)
        return p

    def dataset_row(session, user, dataset_id: str, minimum: str) -> Dataset:
        d = session.get(Dataset, dataset_id)
        if d is None:
            raise AuthError(404, "Dataset not found")
        authorize(session, user, session.get(Workspace, d.workspace_id), minimum)
        return d

    def load_frame(ds: Dataset) -> pl.DataFrame:
        return pl.read_parquet(io.BytesIO(store.get(ds.artifact_uri)))

    def save_dataset(session, ws: Workspace, user: User, df: pl.DataFrame, name: str, *, source: str | None,
                     project_id: str | None, parent: Dataset | None = None, transform: list | None = None) -> Dataset:
        buf = io.BytesIO()
        df.write_parquet(buf)
        blob = buf.getvalue()
        check_quota(session, ws.org_id, "max_storage_bytes", len(blob))
        latest = session.scalar(select(func.max(Dataset.version)).where(Dataset.workspace_id == ws.id,
                                                                         Dataset.name == name)) or 0
        uri = store.put(blob, ws.id, "datasets", name, f"v{latest + 1}.parquet")
        info = _summaries(df)
        ds = Dataset(workspace_id=ws.id, project_id=project_id, name=name, version=latest + 1, source=source,
                     parent_id=parent.id if parent else None, transform=transform or [], rows=df.height,
                     columns=df.width, schema=info["schema"], profile=info["profile"], quality=info["quality"],
                     quality_score=info["quality_score"], domain=info["domain"], fingerprint=info["fingerprint"],
                     artifact_uri=uri, size_bytes=len(blob), created_by=user.id,
                     personal_data=info.get("personal_data") or {})
        prev = session.scalar(select(Dataset).where(Dataset.workspace_id == ws.id, Dataset.name == name)
                              .order_by(Dataset.version.desc()).limit(1))
        if prev is not None:                       # a new version keeps the purpose and retention it was given
            ds.purpose, ds.retention_days, ds.lawful_basis = prev.purpose, prev.retention_days, prev.lawful_basis
        session.add(ds)
        session.flush()
        meter(session, ws.org_id, "storage_bytes", len(blob))
        return ds

    # ── overview ────────────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/overview")
    def overview(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        count = lambda model, *where: session.scalar(select(func.count()).select_from(model).where(*where)) or 0  # noqa: E731
        since = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        mon = list(session.scalars(select(MonitorResult).where(MonitorResult.workspace_id == ws.id)
                                   .order_by(MonitorResult.checked_at.desc()).limit(500)))
        latest_mon: dict = {}
        for m in mon:
            latest_mon.setdefault(m.model_name, m)
        runs = list(session.scalars(select(AutopilotRun).where(AutopilotRun.workspace_id == ws.id)
                                    .order_by(AutopilotRun.created_at.desc()).limit(8)))
        activity = list(session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name)
                                        .order_by(AuditEntry.id.desc()).limit(12)))
        return {
            "counts": {"projects": count(Project, Project.workspace_id == ws.id),
                       "datasets": session.scalar(select(func.count(func.distinct(Dataset.name))).where(
                           Dataset.workspace_id == ws.id)) or 0,
                       "workflows": count(Workflow, Workflow.workspace_id == ws.id),
                       "autopilot_runs": count(AutopilotRun, AutopilotRun.workspace_id == ws.id),
                       "experiment_runs": count(Run, Run.workspace_id == ws.id),
                       "models": session.scalar(select(func.count(func.distinct(ModelVersion.model_name))).where(
                           ModelVersion.workspace_id == ws.id)) or 0,
                       "production_models": count(ModelVersion, ModelVersion.workspace_id == ws.id,
                                                  ModelVersion.stage == "production"),
                       "active_deployments": count(Deployment, Deployment.workspace_id == ws.id,
                                                   Deployment.status.in_(("active", "canary", "shadow"))),
                       "pending_approvals": session.scalar(select(func.count()).select_from(PromotionRequest)
                                                           .join(ModelVersion).where(ModelVersion.workspace_id == ws.id,
                                                                                     PromotionRequest.status == "pending")) or 0,
                       "waiting_runs": count(AutopilotRun, AutopilotRun.workspace_id == ws.id,
                                             AutopilotRun.status == "waiting_approval"),
                       "runs_today": count(AutopilotRun, AutopilotRun.workspace_id == ws.id,
                                           AutopilotRun.created_at >= since)},
            "monitoring": [{"model": k, "checked_at": v.checked_at.isoformat(), "drift_share": v.drift_share,
                            "metric": v.metric, "metric_value": v.metric_value, "alerts": len(v.alerts or []),
                            "retrain_recommended": v.retrain_recommended} for k, v in latest_mon.items()],
            "recent_runs": [{"id": r.id, "goal": (r.goal or {}).get("description") or (r.goal or {}).get("name"),
                             "status": r.status, "metrics": r.metrics, "created_at": r.created_at.isoformat()} for r in runs],
            "activity": jsonable(activity)}

    # ── projects ────────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/projects", status_code=201)
    def create_project(ws_name: str, body: ProjectIn, request: Request, user: User = Depends(current_user),
                       session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        if session.scalar(select(Project).where(Project.workspace_id == ws.id, Project.name == body.name)):
            raise HTTPException(409, "A project with that name exists")
        if body.domain:
            from ..domains import load_domain
            try:
                load_domain(body.domain)
            except KeyError as exc:
                raise HTTPException(422, str(exc)) from None
        p = Project(workspace_id=ws.id, name=body.name, description=body.description, domain=body.domain,
                    tags=body.tags, owner_id=user.id)
        session.add(p)
        session.flush()
        audit(session, request.state.actor, "project.created", workspace=ws.name, target=p.name, ip=ip(request))
        return jsonable(p)

    @app.get("/api/workspaces/{ws_name}/projects")
    def list_projects(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        out = []
        for p in session.scalars(select(Project).where(Project.workspace_id == ws.id).order_by(Project.updated_at.desc())):
            runs = list(session.scalars(select(AutopilotRun).where(AutopilotRun.project_id == p.id)))
            owner = session.get(User, p.owner_id)
            out.append({**jsonable(p), "owner": owner.email or owner.name if owner else None,
                        "datasets": session.scalar(select(func.count(func.distinct(Dataset.name))).where(
                            Dataset.project_id == p.id)) or 0,
                        "runs": len(runs), "models": len({r.model_name for r in runs if r.model_name}),
                        "last_status": runs[-1].status if runs else None})
        return out

    @app.get("/api/projects/{project_id}")
    def get_project(project_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        p = project_row(session, user, project_id, "viewer")
        runs = list(session.scalars(select(AutopilotRun).where(AutopilotRun.project_id == p.id)
                                    .order_by(AutopilotRun.created_at.desc())))
        return {**jsonable(p),
                "datasets": jsonable(list(session.scalars(select(Dataset).where(Dataset.project_id == p.id)
                                                          .order_by(Dataset.created_at.desc())))),
                "workflows": jsonable(list(session.scalars(select(Workflow).where(Workflow.project_id == p.id)))),
                "runs": [_run_view(r) for r in runs],
                "models": sorted({(r.model_name, r.model_version) for r in runs if r.model_name}, key=str)}

    @app.patch("/api/projects/{project_id}")
    def update_project(project_id: str, body: ProjectUpdate, request: Request, user: User = Depends(current_user),
                       session=Depends(db, scope="function")):
        p = project_row(session, user, project_id, "data_scientist")
        changes = body.model_dump(exclude_none=True)
        for k, v in changes.items():
            setattr(p, k, v)
        p.updated_at = utcnow()
        ws = session.get(Workspace, p.workspace_id)
        audit(session, request.state.actor, "project.updated", workspace=ws.name, target=p.name, details=changes,
              ip=ip(request))
        return jsonable(p)

    # ── datasets ────────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/datasets", status_code=201)
    def upload_dataset(ws_name: str, request: Request, file: UploadFile = File(...), name: str | None = Form(None),
                       project_id: str | None = Form(None), user: User = Depends(current_user), session=Depends(db, scope="function")):
        import re
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        from .permissions import check as check_permission
        check_permission(session, user, ws, "data.upload")
        blob = file.file.read(max_bytes + 1)
        if len(blob) > max_bytes:
            raise HTTPException(413, f"File larger than {max_bytes // (1024 * 1024)} MB")
        dname = name or re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(file.filename or "dataset").stem)[:100] or "dataset"
        if not re.match(_NAME, dname):
            raise HTTPException(422, "Invalid dataset name")
        if project_id:
            if session.get(Project, project_id) is None:
                raise HTTPException(422, "Unknown project_id")
        try:
            df = _read_upload(file.filename or "", blob)
        except Exception as exc:
            raise HTTPException(422, f"Couldn't read {file.filename!r}: {type(exc).__name__}: {exc}"[:300]) from None
        if not df.height or not df.width:
            raise HTTPException(422, "The file has no rows or columns")
        ds = save_dataset(session, ws, user, df, dname, source=file.filename, project_id=project_id)
        audit(session, request.state.actor, "dataset.uploaded", workspace=ws.name, target=f"{ds.name}:v{ds.version}",
              details={"rows": ds.rows, "columns": ds.columns, "fingerprint": ds.fingerprint}, ip=ip(request))
        return jsonable(ds)

    @app.get("/api/workspaces/{ws_name}/datasets")
    def list_datasets(ws_name: str, project_id: str | None = None, user: User = Depends(current_user),
                      session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        q = select(Dataset).where(Dataset.workspace_id == ws.id)
        if project_id:
            q = q.where(Dataset.project_id == project_id)
        latest: dict = {}
        for d in session.scalars(q.order_by(Dataset.version)):
            latest[d.name] = {**{k: v for k, v in jsonable(d).items() if k not in ("profile", "schema")},
                              "versions": latest.get(d.name, {}).get("versions", 0) + 1,
                              "domain_title": (d.domain or {}).get("title")}
        return sorted(latest.values(), key=lambda r: r["created_at"], reverse=True)

    @app.get("/api/datasets/{dataset_id}")
    def get_dataset(dataset_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        d = dataset_row(session, user, dataset_id, "viewer")
        versions = list(session.scalars(select(Dataset).where(Dataset.workspace_id == d.workspace_id,
                                                              Dataset.name == d.name).order_by(Dataset.version)))
        return {**jsonable(d), "versions": [{"id": v.id, "version": v.version, "rows": v.rows, "columns": v.columns,
                                             "quality_score": v.quality_score, "created_at": v.created_at.isoformat(),
                                             "transform": v.transform, "parent_id": v.parent_id} for v in versions]}

    @app.get("/api/datasets/{dataset_id}/preview")
    def preview_dataset(dataset_id: str, rows: int = 50, user: User = Depends(current_user), session=Depends(db, scope="function")):
        d = dataset_row(session, user, dataset_id, "viewer")
        df = load_frame(d).head(max(1, min(rows, 1000)))
        from .permissions import has
        from .privacy import for_viewer
        ws_ = session.get(Workspace, d.workspace_id)
        role = role_in(session, user, ws_)
        if role in ("approver", "admin") and not has(session, user, ws_, "data.view_personal"):
            role = "data_scientist"                # a custom role that may not see personal data unmasked
        df = for_viewer(df, d.personal_data, d.workspace_id, role)
        return {"columns": df.columns, "rows": json.loads(df.write_json()),
                "masked": sorted(c for c in (d.personal_data or {}) if c in df.columns) if role not in ("approver", "admin") else []}

    # ── personal data (DPDP) ───────────────────────────────────────────────
    @app.put("/api/datasets/{dataset_id}/privacy")
    def set_privacy(dataset_id: str, body: PrivacyIn, request: Request, user: User = Depends(current_user),
                    session=Depends(db, scope="function")):
        d = dataset_row(session, user, dataset_id, "data_scientist")
        changed = {}
        for f in ("purpose", "lawful_basis", "retention_days"):
            v = getattr(body, f)
            if v is not None:
                changed[f] = v
        # every version of the dataset shares its purpose and retention
        for row in session.scalars(select(Dataset).where(Dataset.workspace_id == d.workspace_id, Dataset.name == d.name)):
            for f, v in changed.items():
                setattr(row, f, v)
        if body.personal_columns is not None:
            pd = dict(d.personal_data or {})
            for col, kinds in body.personal_columns.items():
                if kinds:
                    pd[col] = {"kinds": sorted(set(kinds)), "share": pd.get(col, {}).get("share", 0.0), "by": "user"}
                else:
                    pd.pop(col, None)
            d.personal_data = pd
            changed["personal_columns"] = body.personal_columns
        ws = session.get(Workspace, d.workspace_id)
        audit(session, user.email or user.subject, "dataset.privacy_set", workspace=ws.name, target=f"{d.name}:v{d.version}",
              details=changed, ip=request.client.host if request.client else None)
        return privacy_json(d)

    def privacy_json(d: Dataset) -> dict:
        from .privacy import overdue
        return {"id": d.id, "name": d.name, "version": d.version, "personal_data": d.personal_data or {},
                "purpose": d.purpose, "lawful_basis": d.lawful_basis, "retention_days": d.retention_days,
                "created_at": d.created_at.isoformat() if d.created_at else None,
                "retention_overdue": overdue(d.created_at, d.retention_days)}

    @app.post("/api/datasets/{dataset_id}/mask", status_code=201)
    def mask_dataset(dataset_id: str, request: Request, user: User = Depends(current_user),
                     session=Depends(db, scope="function")):
        """A new version with every personal-data column replaced by a salted hash (joins still work)."""
        from .privacy import mask_frame
        d = dataset_row(session, user, dataset_id, "data_scientist")
        if not d.personal_data:
            raise AuthError(409, "No personal data was found in this dataset")
        ws = session.get(Workspace, d.workspace_id)
        out = mask_frame(load_frame(d), d.personal_data, d.workspace_id)
        nd = save_dataset(session, ws, user, out, d.name, source=f"masked copy of v{d.version}", project_id=d.project_id,
                          parent=d, transform=[{"op": "mask_personal_data", "columns": sorted(d.personal_data)}])
        nd.personal_data = {}
        audit(session, user.email or user.subject, "dataset.masked", workspace=ws.name, target=f"{d.name}:v{nd.version}",
              details={"from": d.version, "columns": sorted(d.personal_data)}, ip=request.client.host if request.client else None)
        return privacy_json(nd)

    @app.get("/api/workspaces/{ws_name}/privacy")
    def privacy_report(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Every dataset holding personal data: what, why (purpose), how long (retention), and what's overdue."""
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = [privacy_json(d) for d in session.scalars(select(Dataset).where(Dataset.workspace_id == ws.id)
                                                          .order_by(Dataset.name, Dataset.version.desc()))
                if d.personal_data]
        return {"datasets": rows, "without_purpose": sorted({r["name"] for r in rows if not r["purpose"]}),
                "without_retention": sorted({r["name"] for r in rows if not r["retention_days"]}),
                "retention_overdue": [f"{r['name']}:v{r['version']}" for r in rows if r["retention_overdue"]]}

    @app.get("/api/datasets/{dataset_id}/compare/{other_id}")
    def compare_datasets(dataset_id: str, other_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ..quality.schema import compare_schemas
        a, b = dataset_row(session, user, dataset_id, "viewer"), dataset_row(session, user, other_id, "viewer")
        diff = compare_schemas(a.schema, b.schema)
        return {"from": f"{a.name}:v{a.version}", "to": f"{b.name}:v{b.version}", "schema": diff.to_dict(),
                "rows": {"from": a.rows, "to": b.rows, "change": b.rows - a.rows},
                "quality": {"from": a.quality_score, "to": b.quality_score}}

    @app.get("/api/datasets/{dataset_id}/impact")
    def dataset_impact(dataset_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """What depends on this dataset (any version): workflows, AutoPilot runs, models, deployments."""
        d = dataset_row(session, user, dataset_id, "viewer")
        ids = [v.id for v in session.scalars(select(Dataset).where(Dataset.workspace_id == d.workspace_id,
                                                                   Dataset.name == d.name))]
        wfs = list(session.scalars(select(Workflow).where(Workflow.dataset_id.in_(ids))))
        runs = list(session.scalars(select(AutopilotRun).where(AutopilotRun.dataset_id.in_(ids))))
        models = sorted({(r.model_name, r.model_version) for r in runs if r.model_name}, key=str)
        deps_ = [dp for dp in session.scalars(select(Deployment).where(Deployment.workspace_id == d.workspace_id))
                 if (dp.model_name, dp.version) in models and dp.status in ("active", "canary", "shadow")]
        derived = list(session.scalars(select(Dataset).where(Dataset.parent_id.in_(ids), Dataset.name != d.name)))
        return {"dataset": d.name, "versions": len(ids),
                "workflows": [{"id": w.id, "name": w.name, "version": w.version} for w in wfs],
                "runs": [{"id": r.id, "status": r.status, "model": r.model_name} for r in runs],
                "models": [{"name": n, "version": v} for n, v in models],
                "live_deployments": jsonable(deps_),
                "derived_datasets": [{"id": x.id, "name": x.name, "version": x.version} for x in derived],
                "revalidate": bool(deps_) or bool(models),
                "message": (f"{len(deps_)} live deployment(s) and {len(models)} model(s) were trained on this data: "
                            "re-validate them before relying on a new version") if (deps_ or models) else
                           "Nothing depends on this dataset yet"}

    @app.put("/api/datasets/{dataset_id}/project")
    def set_dataset_project(dataset_id: str, body: DatasetProjectIn, request: Request, user: User = Depends(current_user),
                            session=Depends(db, scope="function")):
        """Put every version of a dataset in a project (or take it out)."""
        d = dataset_row(session, user, dataset_id, "data_scientist")
        p = None
        if body.project_id:
            p = project_row(session, user, body.project_id, "data_scientist")
            if p.workspace_id != d.workspace_id:
                raise HTTPException(422, "The project is in another workspace")
        versions = list(session.scalars(select(Dataset).where(Dataset.workspace_id == d.workspace_id, Dataset.name == d.name)))
        for v in versions:
            v.project_id = p.id if p else None
        audit(session, request.state.actor, "dataset.project_changed", workspace=session.get(Workspace, d.workspace_id).name,
              target=d.name, details={"project": p.name if p else None, "versions": len(versions)}, ip=ip(request))
        return {"dataset": d.name, "versions": len(versions), "project": {"id": p.id, "name": p.name} if p else None}

    @app.get("/api/datasets/{dataset_id}/journey")
    def dataset_journey(dataset_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Everything that happened to a dataset after it arrived, across its versions: its project, the
        uploads and derived versions, quality, AutoBI, training (AutoPilot, AutoML, training jobs, goal plans,
        allocations), the models it produced, their deployments and monitoring. Stages and one timeline."""
        from .db import BIDashboard, BIModel, BIReport, ComputeJob, Incident
        d = dataset_row(session, user, dataset_id, "viewer")
        versions = list(session.scalars(select(Dataset).where(Dataset.workspace_id == d.workspace_id, Dataset.name == d.name)
                                        .order_by(Dataset.version)))
        vids = {v.id for v in versions}
        vnum = {v.id: v.version for v in versions}
        people: dict = {}

        def who(uid):
            if not uid:
                return None
            if uid not in people:
                u = session.get(User, uid)
                people[uid] = (u.name or u.email or u.subject) if u else None
            return people[uid]

        def at(x):
            return x.isoformat() if x is not None else None
        events: list = []

        def add(stage, when, title, *, status="done", detail=None, by=None, link=None):
            events.append({"stage": stage, "at": at(when), "title": title, "status": status, "detail": detail, "by": by, "link": link})

        # project: the newest version's (a dataset's versions normally share it)
        pid = next((v.project_id for v in reversed(versions) if v.project_id), None)
        proj = session.get(Project, pid) if pid else None
        # data and quality
        for v in versions:
            src = f" from {v.source}" if v.source else ""
            if v.parent_id and v.parent_id in vnum:
                add("data", v.created_at, f"v{v.version} derived from v{vnum[v.parent_id]}", by=who(v.created_by),
                    detail=f"{len(v.transform or [])} Data Studio step(s); {v.rows:,} rows × {v.columns} columns")
            else:
                add("data", v.created_at, f"v{v.version} {'registered' if getattr(v, 'external', False) else 'uploaded'}{src}",
                    by=who(v.created_by), detail=f"{v.rows:,} rows × {v.columns} columns")
            high = [i for i in (v.quality or {}).get("issues", []) if i.get("severity") == "high"]
            q = v.quality_score
            add("quality", v.created_at, f"v{v.version} quality {q:.0f}/100" if q is not None else f"v{v.version} profiled",
                status="warning" if (q is not None and q < 90) or high else "done",
                detail=(f"{len(high)} high-severity issue(s): " + "; ".join((i.get("title") or i.get("check") or "")
                                                                          for i in high[:3])) if high else "no high-severity issues")
        dom = (versions[-1].domain or {})
        if dom.get("domain"):
            uc = (dom.get("use_cases") or [{}])[0]
            add("quality", versions[-1].created_at, f"Industry detected: {dom.get('title') or dom['domain']}",
                detail=f"suggested use case: {uc.get('title')} (target {uc.get('target_column')})" if uc.get("title") else None)
        derived = list(session.scalars(select(Dataset).where(Dataset.parent_id.in_(vids), Dataset.name != d.name)))
        for x in derived:
            add("data", x.created_at, f"Derived dataset {x.name} v{x.version}", by=who(x.created_by),
                link={"page": "dataset", "id": x.id})
        # analysis (AutoBI)
        bm = session.scalar(select(BIModel).where(BIModel.workspace_id == d.workspace_id, BIModel.dataset_name == d.name))
        if bm is not None:
            add("analysis", bm.updated_at, "AutoBI semantic model set up", by=who(bm.updated_by))
        for b in session.scalars(select(BIDashboard).where(BIDashboard.dataset_id.in_(vids))):
            add("analysis", b.created_at, f"Dashboard: {b.name}", by=who(b.owner_id), detail=f"v{vnum[b.dataset_id]} · {b.version} edit(s)",
                link={"page": "dashboard", "id": b.id})
        for r in session.scalars(select(BIReport).where(BIReport.dataset_id.in_(vids))):
            add("analysis", r.last_run_at or r.created_at, f"Report: {r.name}", status={"failed": "failed", "running": "running"}.get(r.status, "done"),
                by=who(r.created_by), detail=r.kind, link={"page": "report", "id": r.id})
        # training
        models: dict = {}                                   # (name, version) -> how it was made
        runs_ap = list(session.scalars(select(AutopilotRun).where(AutopilotRun.dataset_id.in_(vids))))
        for r in runs_ap:
            st = {"succeeded": "done", "failed": "failed", "running": "running", "queued": "running",
                  "waiting_approval": "waiting"}.get(r.status, r.status)
            failed = next((s for s in (r.steps or []) if isinstance(s, dict) and s.get("status") == "failed"), None)
            goal = r.goal or {}
            add("training", r.created_at, f"AutoPilot: predict {goal.get('target')}", status=st, by=who(r.requested_by),
                detail=(f"failed at {failed.get('id')}: {str(failed.get('error') or '')[:300]}" if failed else
                        r.error[:300] if r.error else (f"{', '.join(f'{k} {v:.3f}' for k, v in list((r.metrics or {}).items())[:2] if isinstance(v, (int, float)))}"
                                                        if r.metrics else None)),
                link={"page": "autopilot", "id": r.id})
            if r.model_name and r.model_version:
                models[(r.model_name, r.model_version)] = "AutoPilot"
        jobs = []
        for j in session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == d.workspace_id)
                                 .order_by(ComputeJob.created_at.desc()).limit(2000)):
            cfg = j.config or {}
            ref = cfg.get("dataset_id") or (cfg.get("request") or {}).get("dataset_id") or (cfg.get("goal") or {}).get("dataset_id")
            if ref in vids or (j.input_uri or "").startswith(f"dataset:{d.name}:v"):
                jobs.append(j)
        kind_label = {"automl": "AutoML", "training": "Training", "plan": "Goal plan", "allocate": "Compute allocation",
                      "zerogpu": "ZeroGPU", "batch": "Batch scoring"}
        for j in jobs:
            st = {"completed": "done", "failed": "failed", "cancelled": "failed", "running": "running", "queued": "running"}.get(j.status, j.status)
            cfg = j.config or {}
            res = cfg.get("result") or {}
            detail = (j.error or "")[:300] or None
            if j.kind == "allocate" and res:
                detail = f"best {res.get('best')}, test {res.get('metric', '')} {res.get('test')}; spent ${res.get('spent_usd', 0):.3f}"
            elif j.kind == "plan" and cfg.get("plans"):
                detail = f"recommended {cfg['plans'].get('recommended') or 'none'}"
            add("training", j.created_at, f"{kind_label.get(j.kind, j.kind)}: {j.name.split(': ', 1)[-1]}", status=st, by=who(j.user_id),
                detail=detail, link={"page": "job", "id": j.id, "kind": j.kind})
            for reg in cfg.get("registered", []):
                models[(reg["model"], reg["version"])] = "allocation"
        run_ids = []
        for r in session.scalars(select(Run).where(Run.workspace_id == d.workspace_id).order_by(Run.started_at.desc()).limit(3000)):
            refs = {x.get("id") if isinstance(x, dict) else x for x in (r.datasets or [])}
            if refs & vids:
                run_ids.append(r.id)
        if run_ids:
            for mv in session.scalars(select(ModelVersion).where(ModelVersion.run_id.in_(run_ids))):
                models.setdefault((mv.model_name, mv.version), "experiment run")
        # models, deployments, monitoring
        mvs = []
        for (name, ver), how in models.items():
            mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == d.workspace_id, ModelVersion.model_name == name,
                                                           ModelVersion.version == ver))
            if mv is None:
                continue
            mvs.append(mv)
            m = {k: v for k, v in (mv.metrics or {}).items() if isinstance(v, (int, float))}
            add("models", mv.created_at, f"Model registered: {name} v{ver}", by=who(mv.created_by),
                detail=f"from {how}; stage {mv.stage}" + (f"; {', '.join(f'{k} {v:.3f}' for k, v in list(m.items())[:2])}" if m else ""),
                link={"page": "model", "id": name})
        keys = {(m.model_name, m.version) for m in mvs}
        names = {m.model_name for m in mvs}
        deps = [x for x in session.scalars(select(Deployment).where(Deployment.workspace_id == d.workspace_id)) if (x.model_name, x.version) in keys]
        for x in deps:
            live = x.status in ("active", "canary", "shadow")
            add("deployment", x.created_at, f"Deployed {x.model_name} v{x.version} to {x.environment}",
                status="done" if live else "inactive", by=who(x.created_by), detail=f"{x.strategy}, {x.traffic_pct}% of traffic; {x.status}",
                link={"page": "deployment", "id": x.name or x.id})
        mon = list(session.scalars(select(MonitorResult).where(MonitorResult.workspace_id == d.workspace_id, MonitorResult.model_name.in_(names))
                                   .order_by(MonitorResult.checked_at.desc()).limit(200))) if names else []
        if mon:
            last = mon[0]
            add("monitoring", last.checked_at, f"Monitored {last.model_name}: {len(mon)} check(s)",
                status="warning" if last.alerts or last.retrain_recommended else "done",
                detail=(f"latest drift {last.drift_share:.0%}" if last.drift_share is not None else "latest check")
                + (f"; {len(last.alerts)} alert(s)" if last.alerts else "") + ("; retraining recommended" if last.retrain_recommended else ""))
        incs = list(session.scalars(select(Incident).where(Incident.workspace_id == d.workspace_id, Incident.model_name.in_(names)))) if names else []
        for i in incs:
            add("monitoring", i.created_at, f"Incident INC-{i.id}: {i.title}", status="done" if i.status == "resolved" else "warning",
                detail=f"{i.severity} · {i.status}", link={"page": "incident", "id": i.id})
        # stages, in pipeline order, with a status and what to do next when nothing happened yet
        order = [("data", "Data"), ("quality", "Quality"), ("analysis", "Analysis"), ("training", "Training"),
                 ("models", "Models"), ("deployment", "Deployment"), ("monitoring", "Monitoring")]
        nxt = {"analysis": "Open AutoBI to explore it, or build a dashboard", "training": "Train a model: AutoPilot, AutoML or Allocate compute",
               "models": "Register the best model from a training run", "deployment": "Deploy a registered model",
               "monitoring": "Monitoring starts once a model is deployed"}
        stages = []
        for key, title in order:
            ev = [e for e in events if e["stage"] == key]
            sts = {e["status"] for e in ev}
            if not ev:
                status = "none"
            elif "running" in sts or "waiting" in sts:
                status = "running" if "running" in sts else "waiting"
            elif "warning" in sts:
                status = "warning"                          # done, with something to look at
            elif "done" in sts:
                status = "done"                             # at least one success, even if other attempts failed
            elif "failed" in sts:
                status = "failed"
            else:
                status = "done"
            stages.append({"key": key, "title": title, "status": status, "count": len(ev),
                           "next": nxt.get(key) if not ev else None})
        events.sort(key=lambda e: e["at"] or "")
        return {"dataset": {"id": d.id, "name": d.name, "versions": len(versions), "latest": versions[-1].version,
                            "rows": versions[-1].rows, "columns": versions[-1].columns},
                "project": {"id": proj.id, "name": proj.name, "domain": proj.domain, "status": proj.status,
                            "owner": who(proj.owner_id)} if proj else None,
                "stages": stages, "events": events}

    # ── Data Studio ─────────────────────────────────────────────────────────
    @app.get("/api/studio/steps")
    def studio_steps(user: User = Depends(current_user)):
        import inspect

        from ..core import available_steps
        from ..core.registry import get_step_class, resolve_function
        out = []
        for name in available_steps():
            obj = get_step_class(name) or resolve_function(name)
            doc = (inspect.getdoc(obj) or "").strip().split("\n")[0][:200] if obj else ""
            params = []
            try:
                sig = inspect.signature(obj)       # a class's signature is its __init__'s
                for pn, prm in sig.parameters.items():
                    if pn in ("self", "df", "fit_only") or prm.kind in (prm.VAR_KEYWORD, prm.VAR_POSITIONAL):
                        continue
                    default = None if prm.default is inspect.Parameter.empty else prm.default
                    params.append({"name": pn, "default": default if isinstance(default, (int, float, str, bool, list,
                                                                                          type(None))) else str(default)})
            except (TypeError, ValueError):
                pass
            out.append({"name": name, "kind": "step" if isinstance(obj, type) else "function", "doc": doc,
                        "params": params[:12]})
        return out

    def run_steps(df: pl.DataFrame, steps: list) -> tuple:
        from ..core import Pipeline
        pipe = Pipeline([{"step": s["step"], "params": s.get("params") or {}} for s in steps], verbose=False)
        out = pipe.fit_transform(df)
        return out, [{"step": r.get("step"), "rows_in": r.get("rows_in"), "rows_out": r.get("rows_out"),
                      "nulls_in": r.get("nulls_in"), "nulls_out": r.get("nulls_out"), "added": r.get("added"),
                      "removed": r.get("removed"), "seconds": round(r.get("seconds") or 0, 3)}
                     for r in (pipe.report_.to_dict().get("steps", []) if pipe.report_ else [])]

    def frame_stats(df: pl.DataFrame) -> dict:
        return {"rows": df.height, "columns": df.width, "missing_cells": int(sum(df.null_count().row(0))) if df.width else 0,
                "duplicates": int(df.is_duplicated().sum()) if df.height else 0}

    @app.post("/api/datasets/{dataset_id}/studio/preview")
    def studio_preview(dataset_id: str, body: StudioIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        d = dataset_row(session, user, dataset_id, "viewer")
        df = load_frame(d).head(body.sample)
        try:
            out, report = run_steps(df, body.steps)
        except Exception as exc:
            raise HTTPException(422, f"{type(exc).__name__}: {exc}"[:500]) from None
        return {"before": frame_stats(df), "after": frame_stats(out), "report": report,
                "added": [c for c in out.columns if c not in df.columns],
                "removed": [c for c in df.columns if c not in out.columns],
                "columns": out.columns, "rows": json.loads(out.head(30).write_json())}

    @app.post("/api/datasets/{dataset_id}/studio/save", status_code=201)
    def studio_save(dataset_id: str, body: StudioSave, request: Request, user: User = Depends(current_user),
                    session=Depends(db, scope="function")):
        d = dataset_row(session, user, dataset_id, "data_scientist")
        ws = session.get(Workspace, d.workspace_id)
        try:
            out, _ = run_steps(load_frame(d), body.steps)
        except Exception as exc:
            raise HTTPException(422, f"{type(exc).__name__}: {exc}"[:500]) from None
        ds = save_dataset(session, ws, user, out, body.name or d.name, source=f"studio:{d.name}:v{d.version}",
                          project_id=d.project_id, parent=d, transform=body.steps)
        audit(session, request.state.actor, "dataset.transformed", workspace=ws.name, target=f"{ds.name}:v{ds.version}",
              details={"from": f"{d.name}:v{d.version}", "steps": [s.get("step") for s in body.steps]}, ip=ip(request))
        return jsonable(ds)

    # ── workflows ───────────────────────────────────────────────────────────
    @app.get("/api/tools")
    def list_tools(user: User = Depends(current_user)):
        from ..orchestration import TOOLS
        return [{"name": t.name, "description": t.description, "risk": t.risk, "always_run": t.always_run,
                 "goal_fields": list(t.goal_fields or ())} for t in TOOLS.values()]

    def _goal_and_plan(goal_dict: dict) -> tuple:
        from ..orchestration import Goal, GoalError, plan
        try:
            goal = Goal.from_dict({**goal_dict})
            wf = plan(goal)
        except (GoalError, TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from None
        return goal, wf

    @app.post("/api/workspaces/{ws_name}/workflows", status_code=201)
    def create_workflow(ws_name: str, body: WorkflowIn, request: Request, user: User = Depends(current_user),
                        session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        goal, wf = _goal_and_plan(body.goal)
        latest = session.scalar(select(func.max(Workflow.version)).where(Workflow.workspace_id == ws.id,
                                                                          Workflow.name == body.name)) or 0
        row = Workflow(workspace_id=ws.id, project_id=body.project_id, name=body.name, version=latest + 1,
                       goal=goal.to_dict(), steps=wf.to_dict()["steps"], schedule=body.schedule,
                       dataset_id=body.dataset_id, created_by=user.id)
        session.add(row)
        session.flush()
        audit(session, request.state.actor, "workflow.saved", workspace=ws.name, target=f"{row.name}:v{row.version}",
              details={"steps": [s["id"] for s in row.steps]}, ip=ip(request))
        return {**jsonable(row), "yaml": goal.to_yaml(), "plan": wf.describe()}

    @app.get("/api/workspaces/{ws_name}/workflows")
    def list_workflows(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = list(session.scalars(select(Workflow).where(Workflow.workspace_id == ws.id).order_by(Workflow.version)))
        latest = {r.name: r for r in rows}
        return [{**jsonable(r), "versions": sum(1 for x in rows if x.name == r.name),
                 "runs": session.scalar(select(func.count()).select_from(AutopilotRun).where(
                     AutopilotRun.workflow_id == r.id)) or 0} for r in latest.values()]

    @app.post("/api/workflows/validate")
    def validate_workflow(body: dict, user: User = Depends(current_user)):
        goal, wf = _goal_and_plan(body.get("goal") or {})
        return {"valid": True, "yaml": goal.to_yaml(), "plan": wf.describe(), "steps": wf.to_dict()["steps"]}

    # ── AutoPilot ───────────────────────────────────────────────────────────
    def _run_view(r: AutopilotRun) -> dict:
        return {**jsonable(r), "goal_text": (r.goal or {}).get("description"), "name": (r.goal or {}).get("name")}

    def _sync(run_id: str, res=None, error: str | None = None):
        """Copy the engine's run state into the Hub row; publish the model when the run succeeded."""
        from ..orchestration import status as run_status
        with Session() as s:
            r = s.get(AutopilotRun, run_id)
            if r is None:
                return
            try:
                res = res or run_status(r.run_dir)
                r.status = res.status
                r.steps = [{"id": k, "status": v.get("status"), "seconds": v.get("seconds"),
                            "error": v.get("error"), "note": _hub_note(v.get("note")), "summary": v.get("summary")}
                           for k, v in res.steps.items()]
                r.cost_usd = (res.cost or {}).get("usd")
            except FileNotFoundError:
                pass
            if error:
                r.status, r.error = "failed", error[-4000:]
            mfile = Path(r.run_dir) / "artifacts" / "metrics.json"
            if mfile.exists():
                r.metrics = {k: v for k, v in json.loads(mfile.read_text(encoding="utf-8")).items()
                             if isinstance(v, (int, float))}
            if r.status == "succeeded" and r.model_version is None and (Path(r.run_dir) / "artifacts" / "model").is_dir():
                _publish(s, r)
            r.updated_at = utcnow()
            s.commit()

    def _publish(s, r: AutopilotRun):
        """Register the run's model in the Hub registry and log it as an experiment run."""
        from .storage import sha256, tar_directory
        ws = s.get(Workspace, r.workspace_id)
        goal = r.goal or {}
        name = goal.get("name") or "model"
        model_dir = Path(r.run_dir) / "artifacts" / "model"
        blob = tar_directory(model_dir)
        manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8")) \
            if (model_dir / "manifest.json").exists() else {}
        ds = s.get(Dataset, r.dataset_id) if r.dataset_id else None
        # the same dataset reference every other run writer records, so the registry and lineage can name it
        refs = [{"id": ds.id, "name": ds.name, "version": ds.version, "fingerprint": ds.fingerprint}] if ds else \
            ([{"id": r.dataset_id}] if r.dataset_id else [])
        run = Run(workspace_id=ws.id, experiment=name, name=f"autopilot-{r.id[:8]}", status="finished",
                  params={k: goal.get(k) for k in ("target", "task", "metric", "time_budget", "include", "seed")},
                  metrics={f"test_{k}": v for k, v in (r.metrics or {}).items()}, tags={"autopilot_run": r.id},
                  datasets=refs, created_by=r.requested_by, ended_at=utcnow())
        s.add(run)
        s.flush()
        latest = s.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.workspace_id == ws.id,
                                                                        ModelVersion.model_name == name)) or 0
        uri = store.put(blob, ws.id, name, f"v{latest + 1}.tar.gz")
        task = manifest.get("task", {}).get("task") if isinstance(manifest.get("task"), dict) else manifest.get("kind")
        mv = ModelVersion(workspace_id=ws.id, model_name=name, version=latest + 1, stage="dev", task=task,
                          target=goal.get("target"), metrics={f"test_{k}": v for k, v in (r.metrics or {}).items()},
                          description=goal.get("description"), run_id=run.id, artifact_uri=uri,
                          artifact_sha256=sha256(blob), model_sha256=manifest.get("model_sha256"), signed=False,
                          created_by=r.requested_by, artifact_bytes=len(blob))
        s.add(mv)
        s.flush()
        r.model_name, r.model_version = name, mv.version
        audit(s, "autopilot", "model.registered", workspace=ws.name, target=f"{name}:v{mv.version}",
              details={"autopilot_run": r.id, "sha256": mv.artifact_sha256})
        # mirror the run's promotion (it already passed the run's gates and approvals)
        promoted = next((st for st in (r.steps or []) if st["id"] == "promote" and st["status"] == "done"), None)
        stage = goal.get("deploy")
        if promoted and stage in ("staging", "production"):
            approvals_file = Path(r.run_dir) / "approvals.json"
            approvers = sorted({a.get("by") for a in json.loads(approvals_file.read_text(encoding="utf-8"))
                                if a.get("step") == "promote"}) if approvals_file.exists() else []
            if stage == "production":
                for old in s.scalars(select(ModelVersion).where(
                        ModelVersion.workspace_id == ws.id, ModelVersion.model_name == name,
                        ModelVersion.stage == "production", ModelVersion.id != mv.id)):
                    old.stage = "archived"
                    audit(s, "autopilot", "model.archived", workspace=ws.name, target=f"{name}:v{old.version}",
                          details={"replaced_by": mv.version})
            mv.stage = stage
            audit(s, "autopilot", "model.stage_changed", workspace=ws.name, target=f"{name}:v{mv.version}",
                  details={"from": "dev", "to": stage, "reason": f"AutoPilot run {r.id}", "approved_by": approvers})

    def _execute(run_id: str, *, resume: bool = False):
        from ..orchestration import Goal
        from ..orchestration import resume as orc_resume
        from ..orchestration import run as orc_run
        with Session() as s:
            r = s.get(AutopilotRun, run_id)
            goal = Goal.from_dict(dict(r.goal))
            ds = s.get(Dataset, r.dataset_id) if r.dataset_id else None
            who = s.get(User, r.requested_by)
            requester = (who.email or who.subject) if who else "unknown"
            r.status, r.updated_at = "running", utcnow()
            s.commit()
            data = load_frame(ds) if ds else None
            run_dir = r.run_dir
        _claim(run_dir)
        done = threading.Event()

        def beat():                                   # keep the claim fresh so other servers know this run is alive
            while not done.wait(max(5.0, _stale_seconds() / 6)):
                _claim(run_dir)
        threading.Thread(target=beat, daemon=True, name=f"autopilot-beat-{run_id[:8]}").start()
        try:
            with _thread_cap(run_threads()):
                res = orc_resume(run_dir, data=data, requested_by=requester) if resume else \
                    orc_run(goal, run_dir, data=data, requested_by=requester)
            _sync(run_id, res)
        except Exception as exc:                      # an engine crash must not leave the run "running"
            _sync(run_id, error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-2000:]}")
        finally:
            done.set()

    def _recover_interrupted():
        """A run left "running" or "queued" whose owning process is gone (the Hub stopped, crashed or was redeployed
        mid-run, or another server stopped sending heartbeats) is resumed from its last finished step: the steps
        that completed are reused, so an overnight run loses only the step it was in. After
        ``AC_HUB_AUTOPILOT_MAX_RESUMES`` (2) resumes, or with ``AC_HUB_AUTOPILOT_RESUME=0``, it is marked failed
        with the reason instead. Runs at start-up and with the scheduler's due work."""
        from .cluster import acquire_lease
        resume_on = os.environ.get("AC_HUB_AUTOPILOT_RESUME", "1") != "0"
        max_resumes = int(os.environ.get("AC_HUB_AUTOPILOT_MAX_RESUMES", "2"))
        to_start: list[tuple[str, bool]] = []
        with Session() as s:
            for r in s.scalars(select(AutopilotRun).where(AutopilotRun.status.in_(("running", "queued")))):
                if _owner_alive(r.run_dir):
                    continue
                # several servers may notice at once: only the one that takes the lease acts
                if not acquire_lease(Session, f"autopilot-recover:{r.id}", ttl=max(60.0, _stale_seconds())):
                    continue
                step = None
                started = False
                try:
                    from ..orchestration import status as run_status
                    st = run_status(r.run_dir)
                    started = True
                    step = next((k for k, v in st.steps.items() if v.get("status") == "running"), None)
                except Exception:  # noqa: BLE001 - no state yet: the run never started
                    pass
                marker = Path(r.run_dir) / "resumes.json"
                try:
                    resumes = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else []
                except (OSError, ValueError):
                    resumes = []
                ws = s.get(Workspace, r.workspace_id)
                if resume_on and len(resumes) < max_resumes:
                    resumes.append({"at": utcnow().isoformat(timespec="seconds"), "step": step})
                    try:
                        Path(r.run_dir).mkdir(parents=True, exist_ok=True)
                        marker.write_text(json.dumps(resumes), encoding="utf-8")
                        _claim(r.run_dir)                     # this server owns it now
                    except OSError:
                        pass
                    r.status, r.updated_at = "queued", utcnow()
                    r.error = None
                    audit(s, "hub", "autopilot.resumed", workspace=ws.name if ws else None, target=r.id,
                          details={"step": step, "attempt": len(resumes), "from_step": step if started else None})
                    to_start.append((r.id, started))
                    continue
                r.status, r.updated_at = "failed", utcnow()
                r.error = ("Interrupted: the Hub stopped while this run was in progress"
                           + (f" (at step '{step}')" if step else "") + ". Start it again, or use Reproduce.")
                audit(s, "hub", "autopilot.interrupted", workspace=ws.name if ws else None, target=r.id,
                      details={"step": step, "resumes": len(resumes)})
            s.commit()
        for run_id, started in to_start:
            _start(run_id, resume=started)

    def _start(run_id: str, *, resume: bool = False):
        if os.environ.get("AC_HUB_AUTOPILOT_SYNC") == "1":       # tests / single-shot servers
            _execute(run_id, resume=resume)
            return
        threading.Thread(target=_execute, args=(run_id,), kwargs={"resume": resume}, daemon=True,
                         name=f"autopilot-{run_id[:8]}").start()

    if not hasattr(deps, "tick_hooks"):
        deps.tick_hooks = []
    deps.tick_hooks.append(_recover_interrupted)        # also catch runs whose server died while the others ran on
    deps.recover_autopilot = _recover_interrupted

    try:
        _recover_interrupted()
    except Exception:  # noqa: BLE001 - recovery must never stop the Hub from starting (e.g. tables not created yet)
        __import__("logging").getLogger("mlpilot.hub").warning("couldn't check for interrupted AutoPilot runs", exc_info=True)


    @app.post("/api/workspaces/{ws_name}/autopilot/plan")
    def autopilot_plan(ws_name: str, body: PlanIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ..orchestration import GoalError, goal_from_text, plan
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        overrides = dict(body.overrides)
        if body.dataset_id:
            d = dataset_row(session, user, body.dataset_id, "viewer")
            if "target" not in overrides and not _target_in(body.text):
                cand = (d.domain or {}).get("use_cases") or []
                if cand and cand[0].get("target_column"):
                    overrides["target"] = cand[0]["target_column"]
            if (d.domain or {}).get("domain") and "domain" not in overrides:
                overrides["domain"] = d.domain["domain"]
        try:
            goal = goal_from_text(body.text, use_llm=body.use_llm, **overrides)
            if body.dataset_id:                       # "predict sales" means the dataset's Sales column
                from ..orchestration import Goal
                gd = goal.to_dict()
                _resolve_target(gd, d.schema or {})
                goal = Goal.from_dict(gd)
            wf = plan(goal)
        except (GoalError, ValueError) as exc:
            raise HTTPException(422, str(exc)) from None
        return {"goal": goal.to_dict(), "yaml": goal.to_yaml(), "plan": wf.describe(), "steps": wf.to_dict()["steps"]}

    def _resolve_target(goal_d: dict, schema: dict) -> None:
        """Match the goal's target to the dataset's column, ignoring case, spaces and underscores
        ("sales" -> "Sales", "churn flag" -> "Churn_Flag"); a target that matches nothing is refused here,
        with the columns, rather than failing the run's first step."""
        import re
        t = goal_d.get("target")
        if not t or not schema or t in schema:
            return

        def norm(s) -> str:
            return re.sub(r"[\s_\-]+", "", str(s).lower())
        hits = [c for c in schema if norm(c) == norm(t)]
        if len(hits) == 1:
            goal_d["target"] = hits[0]
            return
        cols = list(schema)
        raise HTTPException(422, f"The dataset has no column {t!r}" + (f" (several match: {hits})" if hits else "")
                            + f". Columns: {', '.join(map(str, cols[:40]))}{' …' if len(cols) > 40 else ''}")

    def _target_in(text: str) -> bool:
        import re
        return bool(re.search(r"\b(predict|forecast|classify|estimate)\s+\w+", text, re.I))

    @app.post("/api/workspaces/{ws_name}/autopilot/runs", status_code=202)
    def autopilot_run(ws_name: str, body: AutopilotIn, request: Request, user: User = Depends(current_user),
                      session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        from .permissions import check as check_permission
        check_permission(session, user, ws, "models.train")
        check_quota(session, ws.org_id, "max_runs_per_day")
        goal_d = dict(body.goal)
        if body.dataset_id:
            ds_row_ = dataset_row(session, user, body.dataset_id, "viewer")
            goal_d["data"] = None                     # the run uses the stored dataset version
            _resolve_target(goal_d, ds_row_.schema or {})
        elif goal_d.get("data"):
            raise HTTPException(422, "Upload the data as a dataset first (AutoPilot doesn't read server paths)")
        goal_d["registry"] = str(runs_root / ws.id / "registry")
        goal, _ = _goal_and_plan(goal_d)
        r = AutopilotRun(workspace_id=ws.id, project_id=body.project_id, workflow_id=body.workflow_id,
                         dataset_id=body.dataset_id, goal=goal.to_dict(), status="queued", run_dir="",
                         requested_by=user.id)
        session.add(r)
        session.flush()
        r.run_dir = str(runs_root / ws.id / r.id)
        meter(session, ws.org_id, "runs")
        audit(session, request.state.actor, "autopilot.started", workspace=ws.name, target=r.id,
              details={"goal": goal.description or goal.name, "dataset": body.dataset_id}, ip=ip(request))
        session.commit()                              # the worker reads it in its own session
        _start(r.id)
        session.refresh(r)
        return _run_view(r)

    @app.get("/api/workspaces/{ws_name}/autopilot/runs")
    def autopilot_runs(ws_name: str, project_id: str | None = None, user: User = Depends(current_user),
                       session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        q = select(AutopilotRun).where(AutopilotRun.workspace_id == ws.id)
        if project_id:
            q = q.where(AutopilotRun.project_id == project_id)
        return [_run_view(r) for r in session.scalars(q.order_by(AutopilotRun.created_at.desc()).limit(200))]

    def autopilot_row(session, user, run_id: str, minimum: str) -> AutopilotRun:
        r = session.get(AutopilotRun, run_id)
        if r is None:
            raise AuthError(404, "AutoPilot run not found")
        authorize(session, user, session.get(Workspace, r.workspace_id), minimum)
        return r

    @app.get("/api/autopilot/runs/{run_id}")
    def autopilot_get(run_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        r = autopilot_row(session, user, run_id, "viewer")
        events, report = [], None
        ev = Path(r.run_dir) / "events.jsonl"
        if ev.exists():
            events = [json.loads(line) for line in ev.read_text(encoding="utf-8").splitlines()[-200:] if line.strip()]
        rp = Path(r.run_dir) / "report.md"
        if rp.exists():
            report = rp.read_text(encoding="utf-8")
        dom = Path(r.run_dir) / "artifacts" / "domain_report.md"
        return {**_run_view(r), "events": events, "report": report,
                "domain_report": dom.read_text(encoding="utf-8") if dom.exists() else None}

    @app.get("/api/autopilot/runs/{run_id}/manifest")
    def autopilot_manifest(run_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        r = autopilot_row(session, user, run_id, "viewer")
        mf = Path(r.run_dir) / "manifest.json"
        if not mf.exists():
            raise HTTPException(404, "The run has no manifest yet")
        return json.loads(mf.read_text(encoding="utf-8"))

    @app.post("/api/autopilot/runs/{run_id}/approve")
    def autopilot_approve(run_id: str, body: ApproveStepIn, request: Request, user: User = Depends(current_user),
                          session=Depends(db, scope="function")):
        from ..orchestration import approve as orc_approve
        r = autopilot_row(session, user, run_id, "approver")
        try:
            entry = orc_approve(r.run_dir, body.step, by=user.email or user.subject, note=body.note)
        except PermissionError as exc:
            raise AuthError(403, str(exc)) from None
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(409, str(exc)) from None
        ws = session.get(Workspace, r.workspace_id)
        audit(session, request.state.actor, "autopilot.approved", workspace=ws.name, target=r.id,
              details={"step": body.step, "note": body.note}, ip=ip(request))
        session.commit()
        _start(r.id, resume=True)
        return {"approved": entry, "status": "resuming"}

    @app.post("/api/autopilot/runs/{run_id}/reproduce", status_code=202)
    def autopilot_reproduce(run_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Re-run the same goal on the same dataset version with the same seed; the new run's manifest
        records the same data fingerprint, so results can be compared."""
        r = autopilot_row(session, user, run_id, "data_scientist")
        ws = session.get(Workspace, r.workspace_id)
        body = AutopilotIn(goal=dict(r.goal), dataset_id=r.dataset_id, project_id=r.project_id, workflow_id=r.workflow_id)
        out = autopilot_run(ws.name, body, request, user, session)
        audit(session, request.state.actor, "autopilot.reproduced", workspace=ws.name, target=out["id"],
              details={"from": r.id}, ip=ip(request))
        return out

    # ── experiments ─────────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/experiments")
    def experiments(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        out: dict = {}
        for run in session.scalars(select(Run).where(Run.workspace_id == ws.id).order_by(Run.started_at)):
            e = out.setdefault(run.experiment, {"experiment": run.experiment, "runs": 0, "finished": 0, "failed": 0,
                                                "running": 0, "last_run": None, "best": {}})
            e["runs"] += 1
            e[run.status] = e.get(run.status, 0) + 1
            e["last_run"] = run.started_at.isoformat()
            for k, v in (run.metrics or {}).items():
                if isinstance(v, (int, float)):
                    lower = any(x in k for x in ("rmse", "mae", "loss", "error", "mape"))
                    best = e["best"].get(k)
                    if best is None or (v < best if lower else v > best):
                        e["best"][k] = v
        return list(out.values())

    @app.get("/api/workspaces/{ws_name}/experiments/{name}/compare")
    def compare_runs(ws_name: str, name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        runs = list(session.scalars(select(Run).where(Run.workspace_id == ws.id, Run.experiment == name)
                                    .order_by(Run.started_at)))
        metrics = sorted({k for r in runs for k, v in (r.metrics or {}).items() if isinstance(v, (int, float))})
        params = sorted({k for r in runs for k in (r.params or {})})
        return {"experiment": name, "metrics": metrics, "params": params,
                "runs": [{"id": r.id, "name": r.name, "status": r.status, "started_at": r.started_at.isoformat(),
                          "metrics": r.metrics, "params": r.params, "tags": r.tags} for r in runs]}

    # ── deployments ─────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/deployments", status_code=201)
    def create_deployment(ws_name: str, body: DeploymentIn, request: Request, user: User = Depends(current_user),
                          session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        mv = version_row(session, ws, body.model_name, body.version)
        authorize(session, user, ws, "approver" if body.environment == "production" else "data_scientist")
        need = {"production": ("production",), "staging": ("staging", "production")}.get(body.environment)
        if need and mv.stage not in need:
            raise HTTPException(422, f"{body.model_name} v{body.version} is in stage {mv.stage!r}: promote it to "
                                     f"{need[0]} before deploying to {body.environment}")
        if body.environment == "production":
            failures = check_gates(ws, mv, session=session, to_stage="production", user=user) + \
                _policy_failures(ws, mv)
            if failures:
                raise HTTPException(422, {"message": "Blocked by workspace policy", "failures": failures})
        current = session.scalar(select(Deployment).where(
            Deployment.workspace_id == ws.id, Deployment.model_name == body.model_name,
            Deployment.environment == body.environment, Deployment.status == "active"))
        status = {"direct": "active", "canary": "canary", "shadow": "shadow", "blue_green": "standby"}[body.strategy]
        traffic = {"direct": 100, "shadow": 0, "blue_green": 0}.get(body.strategy, body.traffic_pct)
        if body.strategy == "canary" and not 0 < traffic < 100:
            raise HTTPException(422, "A canary needs a traffic share between 1 and 99 percent")
        if status == "active" and current:
            current.status, current.updated_at = "retired", utcnow()
        dep = Deployment(workspace_id=ws.id, model_name=body.model_name, version=body.version,
                         environment=body.environment, strategy=body.strategy, traffic_pct=traffic,
                         endpoint=body.endpoint, status=status, replaces_id=current.id if current else None,
                         notes=body.notes, created_by=user.id)
        session.add(dep)
        session.flush()
        audit(session, request.state.actor, "deployment.created", workspace=ws.name,
              target=f"{body.model_name}:v{body.version}@{body.environment}",
              details={"strategy": body.strategy, "traffic_pct": traffic, "replaces": dep.replaces_id}, ip=ip(request))
        return jsonable(dep)

    @app.get("/api/workspaces/{ws_name}/deployments")
    def list_deployments(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        out = []
        for d in session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id)
                                 .order_by(Deployment.created_at.desc())):
            m = session.scalar(select(MonitorResult).where(MonitorResult.workspace_id == ws.id,
                                                           MonitorResult.model_name == d.model_name)
                               .order_by(MonitorResult.checked_at.desc()).limit(1))
            health = "unknown" if m is None else ("critical" if m.retrain_recommended else
                                                  "warning" if (m.alerts or []) else "healthy")
            out.append({**jsonable(d), "health": health, "last_check": m.checked_at.isoformat() if m else None})
        return out

    def deployment_row(session, user, dep_id: str, minimum: str) -> Deployment:
        d = session.get(Deployment, dep_id)
        if d is None:
            raise AuthError(404, "Deployment not found")
        authorize(session, user, session.get(Workspace, d.workspace_id), minimum)
        return d

    @app.post("/api/deployments/{dep_id}/promote")
    def promote_deployment(dep_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Canary / blue-green / shadow -> 100% live; the version it replaces is retired."""
        d = session.get(Deployment, dep_id)
        if d is None:
            raise AuthError(404, "Deployment not found")
        d = deployment_row(session, user, dep_id, "approver" if d.environment == "production" else "data_scientist")
        if d.status not in ("canary", "standby", "shadow"):
            raise HTTPException(409, f"Deployment is {d.status}; only canary, standby or shadow deployments can be promoted")
        live = session.scalar(select(Deployment).where(
            Deployment.workspace_id == d.workspace_id, Deployment.model_name == d.model_name,
            Deployment.environment == d.environment, Deployment.status == "active", Deployment.id != d.id))
        if live:
            live.status, live.updated_at = "retired", utcnow()
            d.replaces_id = live.id
        d.status, d.traffic_pct, d.updated_at = "active", 100, utcnow()
        ws = session.get(Workspace, d.workspace_id)
        audit(session, request.state.actor, "deployment.promoted", workspace=ws.name,
              target=f"{d.model_name}:v{d.version}@{d.environment}", details={"retired": live.id if live else None},
              ip=ip(request))
        return jsonable(d)

    @app.post("/api/deployments/{dep_id}/rollback")
    def rollback_deployment(dep_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Take this deployment out of service and bring back the version it replaced."""
        d = deployment_row(session, user, dep_id, "data_scientist")
        if d.status in ("retired", "rolled_back"):
            raise HTTPException(409, f"Deployment is already {d.status}")
        prev = session.get(Deployment, d.replaces_id) if d.replaces_id else None
        d.status, d.traffic_pct, d.updated_at = "rolled_back", 0, utcnow()
        if prev is not None:
            prev.status, prev.traffic_pct, prev.updated_at = "active", 100, utcnow()
        ws = session.get(Workspace, d.workspace_id)
        audit(session, request.state.actor, "deployment.rolled_back", workspace=ws.name,
              target=f"{d.model_name}:v{d.version}@{d.environment}",
              details={"restored": f"v{prev.version}" if prev else None}, ip=ip(request))
        return {"rolled_back": jsonable(d), "restored": jsonable(prev) if prev else None}

    # ── monitoring summary ──────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/monitoring/summary")
    def monitoring_summary(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = list(session.scalars(select(MonitorResult).where(MonitorResult.workspace_id == ws.id)
                                    .order_by(MonitorResult.checked_at)))
        models: dict = {}
        for m in rows:
            e = models.setdefault(m.model_name, {"model": m.model_name, "checks": 0, "alerts": 0, "history": []})
            e["checks"] += 1
            e["alerts"] += len(m.alerts or [])
            e["history"].append({"t": m.checked_at.isoformat(), "drift_share": m.drift_share,
                                 "metric_value": m.metric_value, "rows": m.rows})
            e["latest"] = {"checked_at": m.checked_at.isoformat(), "drift_share": m.drift_share, "metric": m.metric,
                           "metric_value": m.metric_value, "alerts": m.alerts, "retrain": m.retrain_recommended,
                           "version": m.version}
        for e in models.values():
            e["history"] = e["history"][-60:]
            e["diagnosis"] = _diagnose(e["latest"])
        return list(models.values())

    def _diagnose(latest: dict) -> dict:
        """The most likely cause of the latest alerts (mlpilot.monitoring.incidents rules)."""
        try:
            from ..monitoring.incidents import diagnose
            d = diagnose({"alerts": latest.get("alerts") or []})
            return {"cause": d.cause, "confidence": d.confidence, "summary": d.summary(),
                    "actions": [a.name for a in d.actions]}
        except Exception as exc:                   # pragma: no cover - diagnosis is best-effort
            return {"cause": "unknown", "summary": f"diagnosis unavailable: {type(exc).__name__}"}

    # ── governance ──────────────────────────────────────────────────────────
    def _policy_failures(ws: Workspace, mv: ModelVersion) -> list:
        """Policy-engine rules beyond the Hub's metric gates (risk review, risk ceiling, approvals)."""
        pol = ws.policy or {}
        out = []
        if pol.get("require_risk_review") and not mv.risk:
            out.append("model has no risk classification (policy require_risk_review)")
        if pol.get("max_risk") and mv.risk and _RISK[mv.risk] > _RISK.get(pol["max_risk"], 3):
            out.append(f"model risk {mv.risk} is above the workspace limit {pol['max_risk']}")
        return out

    @app.get("/api/workspaces/{ws_name}/governance")
    def governance(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        versions = list(session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id,
                                                                   ModelVersion.stage.in_(("staging", "production")))))
        models = []
        for mv in versions:
            failures = check_gates(ws, mv, session=session, to_stage="production") + _policy_failures(ws, mv)
            models.append({"model": mv.model_name, "version": mv.version, "stage": mv.stage, "risk": mv.risk,
                           "signed": mv.signed, "metrics": mv.metrics, "compliant": not failures, "failures": failures})
        approvals = list(session.scalars(select(PromotionRequest).join(ModelVersion).where(
            ModelVersion.workspace_id == ws.id).order_by(PromotionRequest.created_at.desc()).limit(50)))
        audit_rows = list(session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name)
                                          .order_by(AuditEntry.id.desc()).limit(50)))
        compliant = sum(1 for m in models if m["compliant"])
        return {"policy": ws.policy or {}, "require_approval": ws.require_approval, "models": models,
                "compliance": {"checked": len(models), "compliant": compliant,
                               "rate": round(compliant / len(models), 3) if models else None},
                "approvals": [{**jsonable(a), "model": a.model_version.model_name, "version": a.model_version.version}
                              for a in approvals],
                "risk_counts": {k: sum(1 for m in models if m["risk"] == k) for k in ("low", "medium", "high")},
                "audit": jsonable(audit_rows)}

    @app.put("/api/workspaces/{ws_name}/policy")
    def set_policy(ws_name: str, body: PolicyIn, request: Request, user: User = Depends(current_user),
                   session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "admin")
        unknown = set(body.policy) - _POLICY_KEYS
        if unknown:
            raise HTTPException(422, f"Unknown policy keys {sorted(unknown)}; allowed: {sorted(_POLICY_KEYS)}")
        for key in ("min_metrics", "max_metrics"):
            if key in body.policy and not (isinstance(body.policy[key], dict) and all(
                    isinstance(v, (int, float)) for v in body.policy[key].values())):
                raise HTTPException(422, f"{key} must map metric names to numbers")
        if body.policy.get("max_risk") not in (None, "low", "medium", "high"):
            raise HTTPException(422, "max_risk must be low, medium or high")
        before = ws.policy or {}
        ws.policy = dict(body.policy)
        audit(session, request.state.actor, "policy.updated", workspace=ws.name,
              details={"from": before, "to": ws.policy}, ip=ip(request))
        return {"policy": ws.policy}

    @app.put("/api/workspaces/{ws_name}/models/{model_name}/versions/{version}/risk")
    def set_risk(ws_name: str, model_name: str, version: int, body: RiskIn, request: Request,
                 user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "approver")
        mv = version_row(session, ws, model_name, version)
        before, mv.risk = mv.risk, body.risk
        audit(session, request.state.actor, "model.risk_classified", workspace=ws.name,
              target=f"{model_name}:v{version}", details={"from": before, "to": body.risk, "note": body.note},
              ip=ip(request))
        return jsonable(mv)

    # ── platform / settings ─────────────────────────────────────────────────
    @app.get("/api/platform")
    def platform_info(user: User = Depends(current_user)):
        from importlib import metadata

        from .. import packages
        from ..domains import list_domains
        from ..engines import list_engines
        try:
            version = metadata.version("dataspoof-mlpilot")
        except metadata.PackageNotFoundError:          # pragma: no cover - running from a source tree
            version = None
        return {"version": version, "engines": list_engines().to_dicts(), "domains": list_domains().to_dicts(),
                "capabilities": packages.capabilities().to_dicts(),
                "runs_root": str(runs_root) if user.is_admin else None,       # server paths: admins only
                "autopilot_mode": "synchronous job" if os.environ.get("AC_HUB_AUTOPILOT_SYNC") == "1"
                else "background job"}

    @app.get("/api/domains/{name}")
    def domain_pack(name: str, user: User = Depends(current_user)):
        from ..domains import load_domain
        try:
            p = load_domain(name)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from None
        return p.to_dict()

    @app.get("/api/glossary")
    def glossary_search(q: str = "", domain: str | None = None, limit: int = 50, user: User = Depends(current_user)):
        from ..domains import glossary, search_terms
        frame = search_terms(q, domain, limit=min(limit, 500)) if q else glossary(domain).head(min(limit, 500))
        return frame.to_dicts()

    deps.policy_failures = _policy_failures      # shared with the console routes (same production policy)
    deps.load_frame = load_frame
    deps.save_dataset = save_dataset
