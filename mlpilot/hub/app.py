"""MLPilot Hub: the multi-user platform server (FastAPI).

Run: ``mlpilot hub serve`` (or ``uvicorn mlpilot.hub.app:app``). Configuration
(environment variables):

* ``AC_HUB_DATABASE_URL``   ``postgresql+psycopg://…`` in production (default: SQLite file ``hub.db``)
* ``AC_HUB_ARTIFACTS``      artifact root: a directory or ``s3://`` / ``gs://`` / ``az://`` URL
* ``AC_OIDC_ISSUER`` / ``AC_OIDC_AUDIENCE`` / ``AC_OIDC_JWKS_URL``   single sign-on (OIDC)
* ``AC_HUB_GROUP_ROLES``    JSON: identity-provider group -> ["workspace", "role"]
* ``AC_HUB_MAX_ARTIFACT_MB`` upload limit (default 500)
* ``AC_MODEL_PUBLIC_KEY``   if set, uploaded models must carry a valid signature
* ``AC_HUB_OPA_URL``        Open Policy Agent for access and promotion decisions (see hub.policy)
* ``AC_HUB_REQUIRE_HTTPS`` / ``AC_HUB_RATE_LIMIT`` / ``AC_HUB_PREDICT_RATE_LIMIT`` / ``AC_HUB_LOCKOUT``   transport
  and abuse protection (see hub.protection)

Any of these may be a secret reference (``vault://secret/hub#database_url``, ``aws-sm://...``,
``file:///run/secrets/...``) instead of the value; see ``mlpilot.secretstore``.

API: ``/api/...`` (OpenAPI docs at ``/docs``); web UI at ``/``.
"""

from __future__ import annotations

import contextvars
import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from .db import (QUOTA_KEYS, ROLES, STAGES, ApiToken, AuditEntry, Membership, ModelVersion, MonitorResult,
                 Organization, PromotionRequest, Run, Usage, User, Workspace, init_db, utcnow)
from . import sessions as web_sessions
from . import cluster, migrations
from .security import (MAX_TOKEN_DAYS, TOKEN_LIMITS, AuthError, OIDCVerifier, audit, create_token,
                       enforce_token_limits, require_role, role_in, token_limits, user_from_api_token, user_from_claims,
                       verify_audit_chain)
from .storage import ArtifactStore, sha256, untar_to

_NAME = r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$"


# ── request bodies ──────────────────────────────────────────────────────────

class WorkspaceIn(BaseModel):
    name: str = Field(pattern=_NAME)
    require_approval: bool = True
    policy: dict = {}
    org: str | None = None         # tenant that owns the workspace


class OrgIn(BaseModel):
    name: str = Field(pattern=_NAME)
    quotas: dict = {}


class QuotaIn(BaseModel):
    quotas: dict


class OrgUserIn(BaseModel):
    user: str                      # email, subject or user id


class MemberIn(BaseModel):
    user: str                      # email, subject or user id
    role: str = Field(pattern=r"^[a-z][a-z0-9_\-]{1,39}$")   # a built-in role or a custom role's name


class SessionIn(BaseModel):
    token: str = Field(min_length=10, max_length=4096)


class CodeIn(BaseModel):
    code: str = Field(min_length=6, max_length=12)


class TokenIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    days: int | None = Field(default=30, ge=1, le=MAX_TOKEN_DAYS)
    for_user: str | None = None    # platform admins can mint tokens for service accounts
    scopes: list[str] | None = None   # subset of read / write / predict; None = everything the owner can do
    workspace: str | None = Field(default=None, max_length=100)   # confine the token to one workspace




class ServiceAccountIn(BaseModel):
    name: str = Field(pattern=_NAME)


class RunIn(BaseModel):
    experiment: str = Field(pattern=_NAME)
    name: str = Field(min_length=1, max_length=200)
    params: dict = {}
    tags: dict = {}


class RunUpdate(BaseModel):
    params: dict | None = None
    metrics: dict | None = None
    tags: dict | None = None
    datasets: list | None = None
    status: str | None = Field(default=None, pattern="^(running|finished|failed)$")


class TransitionIn(BaseModel):
    stage: str = Field(pattern="^(dev|qa|staging|production|archived)$")
    reason: str | None = Field(default=None, max_length=2000)
    evidence: dict = {}


class DecisionIn(BaseModel):
    note: str | None = Field(default=None, max_length=2000)


class MonitorIn(BaseModel):
    version: int | None = None
    rows: int = 0
    drift_share: float | None = None
    metric: str | None = None
    metric_value: float | None = None
    alerts: list = []
    retrain_recommended: bool = False


# ── helpers ─────────────────────────────────────────────────────────────────

def _metrics_field(raw: str | None) -> dict:
    """The ``metrics`` form field of a model upload: a JSON object of numbers (422 otherwise)."""
    if not raw:
        return {}
    try:
        value = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"{c} isn't allowed")))
    except ValueError as exc:
        raise HTTPException(422, f"metrics must be a JSON object, e.g. {{\"auc\": 0.91}}: {exc}") from None
    if not isinstance(value, dict):
        raise HTTPException(422, 'metrics must be a JSON object, e.g. {"auc": 0.91}')
    return value


_NEVER_SHOWN = {"token_hash", "key_hash", "secret_hash", "csrf_hash", "totp_secret", "totp_last_step"}


def _jsonable(obj) -> Any:
    if isinstance(obj, list):
        return [_jsonable(o) for o in obj]
    if hasattr(obj, "__table__"):
        out = {}
        for c in obj.__table__.columns:
            v = getattr(obj, c.name)
            out[c.name] = v.isoformat() if hasattr(v, "isoformat") else v
        return {k: v for k, v in out.items() if k not in _NEVER_SHOWN}
    return obj


_REQUEST: contextvars.ContextVar = contextvars.ContextVar("ac_hub_request", default=("", ""))


def _preload_torch() -> None:
    """Import PyTorch (when installed) before the first request. Several engines import it lazily, and while one
    request thread is half-way through that import, SciPy's array-API checks in any other thread (A/B test
    statistics, drift tests) see a partially initialised ``torch`` module and fail. Off with AC_HUB_PRELOAD=0."""
    if os.environ.get("AC_HUB_PRELOAD", "1") == "0":
        return
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return
    try:
        import torch  # noqa: F401
    except Exception:          # a broken install must not stop the Hub; the engines report it themselves
        pass


#: Controls a production Hub refuses to start without (AC_HUB_PROFILE=production).
PRODUCTION_REQUIRED = ("database", "encryption_at_rest", "https", "second_factor", "audit_copy", "model_loading")


def apply_profile() -> bool:
    """``AC_HUB_PROFILE=production`` turns the protective settings on unless they are set explicitly:
    second factor required, HTTPS from everywhere, notebooks only in an OS sandbox. True in production."""
    if os.environ.get("AC_HUB_PROFILE", "").strip().lower() not in ("production", "prod"):
        return False
    os.environ.setdefault("AC_HUB_REQUIRE_MFA", "1")
    os.environ.setdefault("AC_HUB_REQUIRE_HTTPS", "1")
    os.environ.setdefault("AC_HUB_KERNEL_ISOLATION", "required")
    return True


def create_app(*, database_url: str | None = None, artifact_root: str | None = None, oidc=None,
               group_roles: dict | None = None, max_artifact_mb: int | None = None, opa=None) -> FastAPI:
    """``opa``: an :class:`~mlpilot.hub.policy.OPAPolicy` (default: from ``AC_HUB_OPA_URL``)."""
    from ..secretstore import resolve as resolve_secret   # any setting may be a vault:// / aws-sm:// reference
    production = apply_profile()
    database_url = resolve_secret(database_url or os.environ.get("AC_HUB_DATABASE_URL", "sqlite:///./hub.db"))
    artifact_root = resolve_secret(artifact_root or os.environ.get("AC_HUB_ARTIFACTS", "./hub-artifacts"))
    if group_roles is None and os.environ.get("AC_HUB_GROUP_ROLES"):
        group_roles = {k: tuple(v) for k, v in json.loads(resolve_secret(os.environ["AC_HUB_GROUP_ROLES"])).items()}
    max_bytes = int(max_artifact_mb or os.environ.get("AC_HUB_MAX_ARTIFACT_MB", "500")) * 1024 * 1024
    Session = init_db(database_url)
    store = ArtifactStore(artifact_root)
    _preload_torch()
    verifier = oidc if oidc is not None else OIDCVerifier.from_env()
    from .policy import OPAPolicy, PolicyUnavailable
    opa = opa if opa is not None else OPAPolicy.from_env()

    @asynccontextmanager
    async def lifespan(_app):
        yield

    app = FastAPI(title="MLPilot Hub", version="2.0", lifespan=lifespan,
                  description="Experiment tracking, model registry, approvals, monitoring and audit.")
    app.state.Session, app.state.store = Session, store

    from ..redact import install_logging_filter, redact
    from .audit_sink import install as install_audit_sink
    from .audit_sink import sinks as audit_sinks
    install_logging_filter()
    audit_sinks()                            # a bad AC_HUB_AUDIT_SINK fails at start-up, not on the first entry
    install_audit_sink()

    def security_posture() -> list[dict]:
        """Each production control: on or off, and what to set (shown to admins and logged at start-up)."""
        from . import sandbox, sessions
        from .storage import Encryptor
        try:
            kernel_mode = sandbox.mode()
        except Exception:  # noqa: BLE001
            kernel_mode = "unavailable"
        checks = [
            ("database", not database_url.startswith("sqlite"), "PostgreSQL",
             "SQLite is for trials on one machine: set AC_HUB_DATABASE_URL=postgresql+psycopg://..."),
            ("encryption_at_rest", Encryptor.from_env() is not None, "artifacts and datasets encrypted",
             "set AC_HUB_ENCRYPTION_KEY (mlpilot hub new-key)"),
            ("https", os.environ.get("AC_HUB_REQUIRE_HTTPS", "auto") != "0", "plain HTTP refused from other machines",
             "AC_HUB_REQUIRE_HTTPS=0 accepts plain HTTP from anywhere"),
            ("second_factor", sessions.mfa_required(), "approvals and admin actions need a second factor",
             "set AC_HUB_REQUIRE_MFA=1"),
            ("single_sign_on", verifier is not None, "OIDC sign-in", "set AC_OIDC_ISSUER and AC_OIDC_AUDIENCE"),
            ("audit_copy", bool(audit_sinks()), "audit log copied outside the database", "set AC_HUB_AUDIT_SINK"),
            ("alerts", bool(os.environ.get("AC_HUB_ALERT_WEBHOOK")), "security alerts sent", "set AC_HUB_ALERT_WEBHOOK"),
            ("notebook_isolation", kernel_mode == "bwrap" or not os.environ.get("AC_HUB_NOTEBOOKS"),
             "notebooks isolated by the operating system (or notebooks off)",
             f"notebooks use the '{kernel_mode}' sandbox: run on Linux with bubblewrap, AC_HUB_KERNEL_ISOLATION=required"),
            ("model_loading", os.environ.get("AC_TRUST_PICKLES", "0") not in ("1", "true", "yes"),
             "models load through the allowlist", "AC_TRUST_PICKLES=1 lets any model file run code"),
        ]
        return [{"control": k, "ok": bool(ok), "detail": good if ok else fix} for k, ok, good, fix in checks]

    import logging as _logging
    _posture = security_posture()
    for c in _posture:
        if not c["ok"]:
            _logging.getLogger("mlpilot.hub").warning("Security: %s: %s", c["control"], c["detail"])
    if production:
        missing = [c for c in _posture if c["control"] in PRODUCTION_REQUIRED and not c["ok"]]
        if missing:
            raise RuntimeError("AC_HUB_PROFILE=production: the Hub won't start without these controls:\n"
                               + "\n".join(f"  - {c['control']}: {c['detail']}" for c in missing))

    @app.exception_handler(AuthError)
    async def _auth_error(_req, exc: AuthError):
        return JSONResponse({"detail": redact(exc.message)}, status_code=exc.status)

    @app.exception_handler(HTTPException)
    async def _http_error(_req, exc: HTTPException):
        detail = exc.detail
        if isinstance(detail, str):
            detail = redact(detail)
        elif isinstance(detail, dict):
            detail = {k: redact(v) if isinstance(v, str) else [redact(x) if isinstance(x, str) else x for x in v]
                      if isinstance(v, list) else v for k, v in detail.items()}
        return JSONResponse({"detail": detail}, status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unexpected(req, exc: Exception):
        # never echo internals: log them (redacted) with an id, and give the caller only the id
        import logging
        import uuid as _uuid
        ref = _uuid.uuid4().hex[:12]
        logging.getLogger("mlpilot.hub").exception("Unhandled error %s on %s %s", ref, req.method, req.url.path)
        return JSONResponse({"detail": f"Something went wrong on the Hub (reference {ref}); the operator can find "
                                       "it in the Hub's log."}, status_code=500)

    @app.exception_handler(PolicyUnavailable)
    async def _policy_down(_req, exc: PolicyUnavailable):
        return JSONResponse({"detail": "The policy service is unavailable; the request was refused."}, status_code=503)

    def _on_lockout(host, path):
        with Session() as side:            # recorded even though the request itself was refused
            audit(side, f"ip:{host}", "security.lockout", target=path, ip=host,
                  details={"reason": "too many rejected credentials"})
            side.commit()

    from .protection import install as install_protection
    install_protection(app, on_lockout=_on_lockout, Session=Session)        # HTTPS, rate limits, lockout (wrapped by the headers below)

    @app.middleware("http")
    async def _security_headers(request: Request, call_next):
        token = _REQUEST.set((request.method, request.url.path))      # for policy decisions
        limits = TOKEN_LIMITS.set({})                                   # filled in by sign-in (see security.py)
        try:
            resp = await call_next(request)
        finally:
            _REQUEST.reset(token)
            TOKEN_LIMITS.reset(limits)
        resp.headers.update({"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                             "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
        if "content-security-policy" not in resp.headers:          # a route may set a stricter one (report exports)
            resp.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self'; style-src 'self' "
                                                       "'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'")
        return resp

    def db():
        session = Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def meter(session, org_id, kind: str, amount: float = 1.0):
        """Add to the organisation's usage counter for today (no-op for platform resources)."""
        if not org_id:
            return
        day = utcnow().date().isoformat()
        from sqlalchemy.exc import IntegrityError
        row = session.scalar(select(Usage).where(Usage.org_id == org_id, Usage.day == day, Usage.kind == kind))
        if row is None:
            try:
                with session.begin_nested():            # a concurrent request may create today's row first
                    session.add(Usage(org_id=org_id, day=day, kind=kind, amount=amount))
                return
            except IntegrityError:
                row = session.scalar(select(Usage).where(Usage.org_id == org_id, Usage.day == day, Usage.kind == kind))
        row.amount = (row.amount or 0) + amount

    def current_user(request: Request, session=Depends(db, scope="function")) -> User:
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            web = web_sessions.current(session, request)        # the Console's HttpOnly cookie
            if web is None:
                raise AuthError(401, "Send 'Authorization: Bearer <token>' (an API token or an OIDC token)")
            user = web.user
        else:
            token = header[7:].strip()
            if token.startswith("ach_"):
                user = user_from_api_token(session, token)
            elif verifier is not None:
                claims = verifier.claims(token)
                user = user_from_claims(session, claims, group_roles=group_roles)
                amr = claims.get("amr") or []
                limits = token_limits()
                if isinstance(limits, dict) and web_sessions.MFA_AMR & {str(x).lower() for x in
                                                                       (amr if isinstance(amr, list) else [amr])}:
                    limits["mfa"] = True
            else:
                raise AuthError(401, "Invalid token")
        if user.active is False:
            raise AuthError(401, "This account has been deactivated")
        web_sessions.note_header_code(session, request, user)
        request.state.actor = user.email or user.subject
        enforce_token_limits(request, token_limits())
        meter(session, user.org_id, "api_calls")
        return user

    def ip(request: Request) -> str | None:
        return request.client.host if request.client else None

    def authorize(session, user: User, ws: Workspace, minimum: str) -> str:
        """The Hub's role check, then (if configured) OPA - which can only deny, never grant."""
        role = require_role(session, user, ws, minimum)
        if opa is None:
            return role
        method, path = _REQUEST.get()
        allowed, reasons = opa.authorize({
            "user": {"id": user.id, "email": user.email, "subject": user.subject, "is_admin": user.is_admin,
                     "is_service": user.is_service},
            "workspace": ws.name, "role": role, "required_role": minimum,
            "request": {"method": method, "path": path}})
        if not allowed:
            session.rollback()                 # release this request's locks first (SQLite: one writer)
            with Session() as side:            # refusals stay in the audit trail even though the request fails
                audit(side, user.email or user.subject, "access.denied_by_policy", workspace=ws.name,
                      target=f"{method} {path}", details={"reasons": reasons, "required_role": minimum})
                side.commit()
            raise AuthError(403, "Denied by policy" + (": " + "; ".join(reasons) if reasons else ""))
        return role

    def stage_history(session, ws: Workspace, mv: ModelVersion) -> list:
        """Every stage this version has been in, oldest first (from the audit trail)."""
        target = f"{mv.model_name}:v{mv.version}"
        rows = session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name, AuditEntry.target == target,
                                                        AuditEntry.action == "model.stage_changed")
                               .order_by(AuditEntry.id))
        return ["dev"] + [(r.details or {}).get("to") for r in rows]

    def workspace(session, name: str) -> Workspace:
        ws = session.scalar(select(Workspace).where(Workspace.name == name))
        if ws is None:
            raise AuthError(404, "Workspace not found")
        return ws

    def version_row(session, ws: Workspace, name: str, version: int) -> ModelVersion:
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id,
                                                       ModelVersion.model_name == name, ModelVersion.version == version))
        if mv is None:
            raise AuthError(404, f"{name} v{version} not found")
        return mv

    def check_gates(ws: Workspace, mv: ModelVersion, *, session=None, to_stage: str = "production",
                    user: User | None = None) -> list:
        """Workspace policy gates (production only) plus OPA promotion rules (any stage change)."""
        failures = []
        builtin = to_stage == "production"
        for metric, minimum in ((ws.policy or {}).get("min_metrics", {}) if builtin else {}).items():
            value = (mv.metrics or {}).get(metric)
            if value is None or value < minimum:
                failures.append(f"{metric} = {value} (policy needs >= {minimum})")
        for metric, maximum in ((ws.policy or {}).get("max_metrics", {}) if builtin else {}).items():
            value = (mv.metrics or {}).get(metric)
            if value is None or value > maximum:
                failures.append(f"{metric} = {value} (policy needs <= {maximum})")
        if builtin and (ws.policy or {}).get("require_signed") and not mv.signed:
            failures.append("model is not signed (policy require_signed)")
        if opa is not None and session is not None:
            failures += opa.promotion_denials({
                "workspace": {"name": ws.name, "policy": ws.policy or {}, "require_approval": ws.require_approval},
                "model": {"name": mv.model_name, "version": mv.version, "stage": mv.stage, "metrics": mv.metrics or {},
                          "signed": mv.signed, "task": mv.task, "description": mv.description,
                          "stage_history": stage_history(session, ws, mv)},
                "to_stage": to_stage,
                "user": {"id": user.id, "email": user.email, "is_service": user.is_service} if user else None})
        return failures

    def apply_stage(session, mv: ModelVersion, stage: str, actor: str, reason, request: Request):
        ws_name = session.get(Workspace, mv.workspace_id).name
        if stage == "production":
            for old in session.scalars(select(ModelVersion).where(
                    ModelVersion.workspace_id == mv.workspace_id, ModelVersion.model_name == mv.model_name,
                    ModelVersion.stage == "production", ModelVersion.id != mv.id)):
                old.stage = "archived"
                audit(session, actor, "model.archived", workspace=ws_name, target=f"{old.model_name}:v{old.version}",
                      details={"replaced_by": mv.version}, ip=ip(request))
        before, mv.stage = mv.stage, stage
        audit(session, actor, "model.stage_changed", workspace=ws_name, target=f"{mv.model_name}:v{mv.version}",
              details={"from": before, "to": stage, "reason": reason}, ip=ip(request))

    # ── public ──────────────────────────────────────────────────────────────
    @app.get("/health")
    def health(session=Depends(db, scope="function")):
        session.execute(select(1))
        return {"status": "ok", "database": "ok"}

    @app.get("/livez", include_in_schema=False)
    def livez():
        """The process is up (a load balancer or Kubernetes liveness probe)."""
        return {"status": "ok", "server": cluster.SERVER_ID}

    @app.get("/readyz", include_in_schema=False)
    def readyz():
        """Ready for traffic: database reachable and up to date, artifact store writable. 503 otherwise."""
        checks: dict[str, str] = {}
        try:
            with Session() as s:
                s.execute(select(1))
                pend = migrations.pending(s.get_bind())
            checks["database"] = "ok" if not pend else f"needs upgrade: run mlpilot hub migrate ({len(pend)} pending)"
        except Exception as exc:  # noqa: BLE001
            checks["database"] = f"unreachable: {type(exc).__name__}"
        try:
            probe = Path(store.root) / ".readyz"
            probe.parent.mkdir(parents=True, exist_ok=True)
            probe.write_bytes(b"ok")
            probe.unlink()
            checks["artifacts"] = "ok"
        except Exception as exc:  # noqa: BLE001
            checks["artifacts"] = f"not writable: {type(exc).__name__}"
        ok = all(v == "ok" for v in checks.values())
        return JSONResponse({"status": "ok" if ok else "not ready", "server": cluster.SERVER_ID, "checks": checks},
                            status_code=200 if ok else 503)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def ui_page():
        console = Path(__file__).parent / "web" / "index.html"      # the console when built, else the classic UI
        return (console if console.is_file() else Path(__file__).parent / "ui.html").read_text(encoding="utf-8")

    @app.get("/ui.js", include_in_schema=False)
    def ui_js():
        return Response((Path(__file__).parent / "ui.js").read_text(encoding="utf-8"), media_type="text/javascript")

    # ── identity ────────────────────────────────────────────────────────────
    # ── browser sessions and second factor ──────────────────────────────────
    @app.post("/api/session")
    def sign_in(body: SessionIn, request: Request, session=Depends(db, scope="function")):
        """Exchange a token (API or OIDC) for an HttpOnly session cookie; the browser keeps no token."""
        tok = body.token.strip()
        if tok.startswith("ach_"):
            user = user_from_api_token(session, tok)
        elif verifier is not None:
            claims = verifier.claims(tok)
            user = user_from_claims(session, claims, group_roles=group_roles)
            amr = claims.get("amr") or []
            if web_sessions.MFA_AMR & {str(x).lower() for x in (amr if isinstance(amr, list) else [amr])}:
                token_limits()["mfa"] = True
        else:
            raise AuthError(401, "Invalid token")
        resp = JSONResponse({})
        info = web_sessions.start(session, user, request, resp)
        audit(session, user.email or user.subject, "session.started", target=user.subject,
              details={"session": info["session"]}, ip=ip(request))
        session.commit()
        resp.body = resp.render({**info, "user": user.email or user.subject, "mfa": bool(token_limits().get("mfa")),
                                 "mfa_enrolled": bool(user.totp_enabled)})
        resp.headers["content-length"] = str(len(resp.body))
        return resp

    @app.delete("/api/session")
    def sign_out(request: Request, session=Depends(db, scope="function")):
        resp = JSONResponse({"signed_out": True})
        web_sessions.end(session, request, resp)
        return resp

    @app.post("/api/session/mfa")
    def confirm_session(body: CodeIn, request: Request, user: User = Depends(current_user),
                        session=Depends(db, scope="function")):
        """Confirm this browser session with an authenticator code (needed for approvals when MFA is required)."""
        sid = token_limits().get("web_session")
        if not sid:
            raise AuthError(400, "Only a browser session can be confirmed; API callers send an X-MFA-Code header")
        if not web_sessions.verify_user_code(session, user, body.code):
            audit(session, request.state.actor, "security.mfa_failed", target=user.subject, ip=ip(request))
            session.commit()
            raise AuthError(401, "That code is wrong, expired or already used")
        from .db import WebSession
        row = session.get(WebSession, sid)
        import datetime as _dt
        mins = web_sessions._minutes("AC_HUB_MFA_MINUTES", 60)
        row.mfa_until = utcnow() + _dt.timedelta(minutes=mins)
        audit(session, request.state.actor, "session.mfa_confirmed", target=user.subject, ip=ip(request))
        return {"mfa": True, "minutes": mins}

    @app.post("/api/me/mfa/setup")
    def mfa_setup(request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Start enrolling an authenticator app: returns the secret and an otpauth:// link (shown once)."""
        if user.totp_enabled:
            raise AuthError(409, "An authenticator is already set up; remove it first (DELETE /api/me/mfa)")
        secret = web_sessions.new_totp_secret()
        user.totp_secret, user.totp_enabled, user.totp_last_step = web_sessions.seal_secret(secret), False, None
        return {"secret": secret, "otpauth_uri": web_sessions.otpauth_uri(secret, user.email or user.subject),
                "next": "POST /api/me/mfa/enable with a code from the app"}

    @app.post("/api/me/mfa/enable")
    def mfa_enable(body: CodeIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        if not user.totp_secret:
            raise AuthError(400, "Start with POST /api/me/mfa/setup")
        step = web_sessions.check_totp(web_sessions.open_secret(user.totp_secret), body.code)
        if step is None:
            raise AuthError(401, "That code doesn't match; check the time on your phone and try again")
        user.totp_enabled, user.totp_last_step = True, step
        audit(session, request.state.actor, "mfa.enabled", target=user.subject, ip=ip(request))
        return {"mfa_enrolled": True}

    @app.delete("/api/me/mfa")
    def mfa_remove(request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        if user.totp_enabled and not token_limits().get("mfa"):
            raise AuthError(403, "Removing your authenticator needs a current code (X-MFA-Code header)")
        user.totp_secret, user.totp_enabled, user.totp_last_step = None, False, None
        audit(session, request.state.actor, "mfa.removed", target=user.subject, ip=ip(request))
        return {"mfa_enrolled": False}

    @app.get("/api/me")
    def me(user: User = Depends(current_user), session=Depends(db, scope="function")):
        rows = session.execute(select(Workspace.name, Membership.role).join(
            Membership, Membership.workspace_id == Workspace.id).where(Membership.user_id == user.id)).all()
        workspaces = {n: r for n, r in rows}
        if user.is_admin:
            workspaces = {w.name: "admin" for w in session.scalars(select(Workspace))}
        confined = token_limits().get("workspace")
        if confined:
            workspaces = {k: v for k, v in workspaces.items() if k == confined}
        samples = sorted(n for n in session.scalars(select(Workspace.name).where(Workspace.sample.is_(True))) if n in workspaces)
        limits = token_limits()
        return {**_jsonable(user), "workspaces": workspaces, "sample_workspaces": samples,
                "mfa_enrolled": bool(user.totp_enabled), "mfa": bool(limits.get("mfa")),
                "mfa_required": web_sessions.mfa_required(),
                "token_scopes": limits.get("scopes"), "token_workspace": limits.get("workspace")}

    @app.post("/api/tokens", status_code=201)
    def new_token(body: TokenIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        owner = user
        if body.for_user:
            if not user.is_admin:
                raise AuthError(403, "Only platform admins can create tokens for other accounts")
            web_sessions.require_mfa(user, "Creating a token for another account")
            owner = session.scalar(select(User).where((User.id == body.for_user) | (User.subject == body.for_user)
                                                      | (User.email == body.for_user)))
            if owner is None:
                raise AuthError(404, "User not found")
        if body.workspace:
            ws_row = session.scalar(select(Workspace).where(Workspace.name == body.workspace))
            if ws_row is None or role_in(session, owner, ws_row) is None:
                raise AuthError(404, "Workspace not found")
        token = create_token(session, owner, body.name, body.days, scopes=body.scopes, workspace=body.workspace,
                             mfa=bool(token_limits().get("mfa")))
        audit(session, request.state.actor, "token.created", target=owner.subject,
              details={"name": body.name, "scopes": body.scopes or "all", "workspace": body.workspace, "days": body.days},
              ip=ip(request))
        return {"token": token, "note": "Store it now: it is not shown again."}

    @app.get("/api/tokens")
    def list_tokens(user: User = Depends(current_user), session=Depends(db, scope="function")):
        return _jsonable(list(session.scalars(select(ApiToken).where(ApiToken.user_id == user.id))))

    @app.delete("/api/tokens/{token_id}")
    def revoke_token(token_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        tok = session.get(ApiToken, token_id)
        if tok is None or (tok.user_id != user.id and not user.is_admin):
            raise AuthError(404, "Token not found")
        tok.revoked = True
        audit(session, request.state.actor, "token.revoked", target=tok.prefix, ip=ip(request))
        return {"revoked": token_id}

    @app.post("/api/service-accounts", status_code=201)
    def service_account(body: ServiceAccountIn, request: Request, user: User = Depends(current_user),
                        session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can create service accounts")
        web_sessions.require_mfa(user, "Creating a service account")
        sa = User(subject=f"service:{body.name}", name=body.name, is_service=True)
        session.add(sa)
        session.flush()
        token = create_token(session, sa, f"{body.name}-default", 365)
        audit(session, request.state.actor, "service_account.created", target=sa.subject, ip=ip(request))
        return {"id": sa.id, "subject": sa.subject, "token": token}

    # ── workspaces & members ────────────────────────────────────────────────
    # -- organisations (tenants), quotas and usage --------------------------
    def org_named(session, name: str) -> Organization:
        org = session.scalar(select(Organization).where(Organization.name == name))
        if org is None:
            raise AuthError(404, "Organisation not found")
        return org

    def org_counts(session, org_id: str) -> dict:
        ws_ids = [w.id for w in session.scalars(select(Workspace).where(Workspace.org_id == org_id))]
        today = utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        versions = []
        runs_today = 0
        if ws_ids:
            versions = list(session.scalars(select(ModelVersion).where(ModelVersion.workspace_id.in_(ws_ids))))
            runs_today = session.scalar(select(func.count(Run.id)).where(Run.workspace_id.in_(ws_ids),
                                                                         Run.started_at >= today)) or 0
        return {"max_workspaces": len(ws_ids), "max_model_versions": len(versions),
                "max_storage_bytes": sum(v.artifact_bytes or 0 for v in versions), "max_runs_per_day": runs_today}

    def check_quota(session, org_id, key: str, adding: float = 1):
        if not org_id:
            return
        org = session.get(Organization, org_id)
        limit = (org.quotas or {}).get(key) if org else None
        if limit is None:
            return
        used = org_counts(session, org_id)[key]
        if used + adding > limit:
            raise HTTPException(429, f"Quota exceeded for organisation {org.name!r}: {key} = {limit} "
                                     f"(in use {used}, this request adds {adding:g})")

    def check_quotas_body(quotas: dict):
        bad = sorted(set(quotas) - set(QUOTA_KEYS))
        if bad or not all(isinstance(v, (int, float)) and v >= 0 for v in quotas.values()):
            raise HTTPException(422, f"quotas take non-negative numbers for {list(QUOTA_KEYS)}"
                                     + (f"; unknown {bad}" if bad else ""))

    @app.post("/api/orgs", status_code=201)
    def create_org(body: OrgIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can create organisations")
        check_quotas_body(body.quotas)
        if session.scalar(select(Organization).where(Organization.name == body.name)):
            raise HTTPException(409, "Organisation exists")
        org = Organization(name=body.name, quotas=body.quotas)
        session.add(org)
        session.flush()
        audit(session, request.state.actor, "org.created", target=org.name, details={"quotas": org.quotas},
              ip=ip(request))
        return _jsonable(org)

    @app.get("/api/orgs")
    def list_orgs(user: User = Depends(current_user), session=Depends(db, scope="function")):
        q = select(Organization).order_by(Organization.name)
        if not user.is_admin:
            q = q.where(Organization.id == (user.org_id or ""))
        return _jsonable(list(session.scalars(q)))

    @app.put("/api/orgs/{org_name}/quotas")
    def set_quotas(org_name: str, body: QuotaIn, request: Request, user: User = Depends(current_user),
                   session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can change quotas")
        check_quotas_body(body.quotas)
        org = org_named(session, org_name)
        before, org.quotas = org.quotas, body.quotas
        audit(session, request.state.actor, "org.quotas_set", target=org.name,
              details={"from": before, "to": body.quotas}, ip=ip(request))
        return _jsonable(org)

    @app.post("/api/orgs/{org_name}/users")
    def add_org_user(org_name: str, body: OrgUserIn, request: Request, user: User = Depends(current_user),
                     session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can assign users to organisations")
        web_sessions.require_mfa(user, "Assigning users to organisations")
        org = org_named(session, org_name)
        target = session.scalar(select(User).where((User.id == body.user) | (User.subject == body.user)
                                                   | (User.email == body.user)))
        if target is None:
            target = User(subject=f"pending:{body.user}", email=body.user, name=body.user)
            session.add(target)
            session.flush()
        if target.org_id and target.org_id != org.id:
            raise HTTPException(409, "The user belongs to another organisation")
        foreign = session.scalar(select(func.count(Membership.id))
                                 .join(Workspace, Workspace.id == Membership.workspace_id)
                                 .where(Membership.user_id == target.id, Workspace.org_id != org.id,
                                        Workspace.org_id.is_not(None)))
        if foreign:
            raise HTTPException(409, "The user is a member of another organisation's workspaces")
        target.org_id = org.id
        audit(session, request.state.actor, "org.user_added", target=target.email or target.subject,
              details={"org": org.name}, ip=ip(request))
        return {"user": target.id, "org": org.name}

    @app.get("/api/orgs/{org_name}/usage")
    def org_usage(org_name: str, days: int = 30, user: User = Depends(current_user), session=Depends(db, scope="function")):
        import datetime as _dt
        org = org_named(session, org_name)
        if not user.is_admin and user.org_id != org.id:
            raise AuthError(403, "Not a member of this organisation")
        since = (utcnow().date() - _dt.timedelta(days=max(1, min(days, 366)) - 1)).isoformat()
        rows = list(session.scalars(select(Usage).where(Usage.org_id == org.id, Usage.day >= since)))
        totals: dict = {}
        for r in rows:
            totals[r.kind] = totals.get(r.kind, 0) + r.amount
        daily = [{"day": r.day, "kind": r.kind, "amount": r.amount} for r in sorted(rows, key=lambda r: (r.day, r.kind))]
        return {"org": org.name, "since": since, "totals": totals, "daily": daily,
                "in_use": org_counts(session, org.id), "quotas": org.quotas}

    @app.post("/api/workspaces", status_code=201)
    def create_workspace(body: WorkspaceIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can create workspaces")
        if session.scalar(select(Workspace).where(Workspace.name == body.name)):
            raise HTTPException(409, "Workspace exists")
        org_id = org_named(session, body.org).id if body.org else None
        check_quota(session, org_id, "max_workspaces")
        ws = Workspace(name=body.name, require_approval=body.require_approval, policy=body.policy, org_id=org_id)
        session.add(ws)
        session.flush()
        audit(session, request.state.actor, "workspace.created", workspace=ws.name,
              details={"require_approval": ws.require_approval, "policy": ws.policy}, ip=ip(request))
        return _jsonable(ws)

    @app.get("/api/workspaces")
    def list_workspaces(user: User = Depends(current_user), session=Depends(db, scope="function")):
        rows = session.scalars(select(Workspace).order_by(Workspace.name))
        return [{**_jsonable(w), "role": role_in(session, user, w)} for w in rows if role_in(session, user, w)]

    @app.put("/api/workspaces/{ws_name}/members")
    def set_member(ws_name: str, body: MemberIn, request: Request, user: User = Depends(current_user),
                   session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "admin")
        from .permissions import check as check_permission
        from .permissions import valid_role
        check_permission(session, user, ws, "members.manage")
        if not valid_role(session, body.role):
            raise AuthError(422, f"Unknown role '{body.role}': use viewer, data_scientist, approver, admin or a custom role")
        web_sessions.require_mfa(user, "Changing workspace members")
        target = session.scalar(select(User).where((User.id == body.user) | (User.subject == body.user)
                                                   | (User.email == body.user)))
        if target is None:                      # pre-provision by email; matched on first SSO login
            from .licensing import enforce as enforce_license
            enforce_license(session, "users")
            target = User(subject=f"pending:{body.user}", email=body.user, name=body.user, org_id=ws.org_id)
            session.add(target)
            session.flush()
        if ws.org_id and not target.is_admin and target.org_id != ws.org_id:
            raise AuthError(403, "Cross-tenant membership refused: the user belongs to "
                                 + ("no organisation" if not target.org_id else "another organisation")
                                 + " (assign them with POST /api/orgs/<org>/users)")
        m = session.scalar(select(Membership).where(Membership.user_id == target.id, Membership.workspace_id == ws.id))
        before = m.role if m else None
        if m is None:
            session.add(Membership(user_id=target.id, workspace_id=ws.id, role=body.role))
        else:
            m.role = body.role
        audit(session, request.state.actor, "member.role_set", workspace=ws.name, target=target.email or target.subject,
              details={"from": before, "to": body.role}, ip=ip(request))
        return {"user": target.id, "role": body.role}

    @app.get("/api/workspaces/{ws_name}/members")
    def list_members(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = session.scalars(select(Membership).where(Membership.workspace_id == ws.id))
        return [{"user": m.user.email or m.user.subject, "user_id": m.user_id, "name": m.user.name, "role": m.role} for m in rows]

    @app.delete("/api/workspaces/{ws_name}/members/{user_id}")
    def remove_member(ws_name: str, user_id: str, request: Request, user: User = Depends(current_user),
                      session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "admin")
        m = session.scalar(select(Membership).where(Membership.user_id == user_id, Membership.workspace_id == ws.id))
        if m is None:
            raise AuthError(404, "Member not found")
        session.delete(m)
        audit(session, request.state.actor, "member.removed", workspace=ws.name, target=user_id, ip=ip(request))
        return {"removed": user_id}

    # ── runs ────────────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/runs", status_code=201)
    def create_run(ws_name: str, body: RunIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        check_quota(session, ws.org_id, "max_runs_per_day")
        run = Run(workspace_id=ws.id, experiment=body.experiment, name=body.name, params=body.params, tags=body.tags,
                  metrics={}, datasets=[], created_by=user.id)
        session.add(run)
        session.flush()
        meter(session, ws.org_id, "runs")
        return _jsonable(run)

    def run_row(session, user, run_id: str, minimum: str) -> Run:
        run = session.get(Run, run_id)
        if run is None:
            raise AuthError(404, "Run not found")
        authorize(session, user, session.get(Workspace, run.workspace_id), minimum)
        return run

    @app.patch("/api/runs/{run_id}")
    def update_run(run_id: str, body: RunUpdate, user: User = Depends(current_user), session=Depends(db, scope="function")):
        run = run_row(session, user, run_id, "data_scientist")
        if run.status != "running" and body.status is None:
            raise HTTPException(409, f"Run has ended ({run.status})")
        if body.params:
            run.params = {**run.params, **body.params}
        if body.metrics:
            run.metrics = {**run.metrics, **body.metrics}
        if body.tags:
            run.tags = {**run.tags, **body.tags}
        if body.datasets:
            run.datasets = [*run.datasets, *body.datasets]
        if body.status and body.status != "running":
            run.status, run.ended_at = body.status, utcnow()
        return _jsonable(run)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        return _jsonable(run_row(session, user, run_id, "viewer"))

    @app.get("/api/workspaces/{ws_name}/runs")
    def list_runs(ws_name: str, experiment: str | None = None, limit: int = 200, user: User = Depends(current_user),
                  session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        q = select(Run).where(Run.workspace_id == ws.id)
        if experiment:
            q = q.where(Run.experiment == experiment)
        return _jsonable(list(session.scalars(q.order_by(Run.started_at.desc()).limit(min(limit, 1000)))))

    # ── models ──────────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/models/{model_name}/versions", status_code=201)
    def upload_version(ws_name: str, model_name: str, request: Request, artifact: UploadFile = File(...),
                       description: str | None = Form(None), run_id: str | None = Form(None),
                       metrics: str | None = Form(None), user: User = Depends(current_user), session=Depends(db, scope="function")):
        import re
        if not re.match(_NAME, model_name):
            raise HTTPException(422, "Invalid model name")
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        blob = artifact.file.read(max_bytes + 1)
        if len(blob) > max_bytes:
            raise HTTPException(413, f"Artifact larger than {max_bytes // (1024 * 1024)} MB")
        check_quota(session, ws.org_id, "max_model_versions")
        check_quota(session, ws.org_id, "max_storage_bytes", len(blob))
        with tempfile.TemporaryDirectory() as tmp:            # inspect it; never unpickle on the server
            try:
                root = untar_to(blob, tmp)
            except Exception as exc:
                raise HTTPException(422, f"Not a valid model artifact (.tar.gz): {exc}") from None
            mf = root / "manifest.json"
            if not mf.exists():
                raise HTTPException(422, "Artifact has no manifest.json (save the model with model.save())")
            try:
                manifest = json.loads(mf.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                raise HTTPException(422, f"The artifact's manifest.json isn't valid JSON: {exc}") from None
            if not isinstance(manifest, dict):
                raise HTTPException(422, "The artifact's manifest.json must be a JSON object")
            model_file = root / str(manifest.get("model_file", ""))
            if not model_file.is_file() or sha256(model_file.read_bytes()) != manifest.get("model_sha256"):
                raise HTTPException(422, "Model file checksum doesn't match its manifest")
            signed = (root / "signature.json").exists()
            if os.environ.get("AC_MODEL_PUBLIC_KEY") or (ws.policy or {}).get("require_signed"):
                if not os.environ.get("AC_MODEL_PUBLIC_KEY"):
                    raise HTTPException(500, "require_signed policy set but AC_MODEL_PUBLIC_KEY is not configured")
                from ..security import SignatureError, verify_model
                try:
                    verify_model(root, os.environ["AC_MODEL_PUBLIC_KEY"])
                except SignatureError as exc:
                    raise HTTPException(422, f"Signature check failed: {exc}") from None
        if run_id and session.get(Run, run_id) is None:
            raise HTTPException(422, "Unknown run_id")
        latest = session.scalar(select(func.max(ModelVersion.version)).where(
            ModelVersion.workspace_id == ws.id, ModelVersion.model_name == model_name)) or 0
        version = latest + 1
        uri = store.put(blob, ws.id, model_name, f"v{version}.tar.gz")
        task = manifest.get("task", {}).get("task") if isinstance(manifest.get("task"), dict) else manifest.get("kind")
        mv = ModelVersion(workspace_id=ws.id, model_name=model_name, version=version, stage="dev", task=task,
                          target=manifest.get("target"), metrics=_metrics_field(metrics),
                          description=description, run_id=run_id, artifact_uri=uri, artifact_sha256=sha256(blob),
                          model_sha256=manifest.get("model_sha256"), signed=signed, created_by=user.id,
                          artifact_bytes=len(blob))
        session.add(mv)
        session.flush()
        meter(session, ws.org_id, "model_versions")
        meter(session, ws.org_id, "storage_bytes", len(blob))
        audit(session, request.state.actor, "model.registered", workspace=ws.name, target=f"{model_name}:v{version}",
              details={"sha256": mv.artifact_sha256, "signed": signed, "run_id": run_id}, ip=ip(request))
        return _jsonable(mv)

    @app.get("/api/workspaces/{ws_name}/models")
    def list_models(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        out: dict = {}
        for mv in session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id)
                                  .order_by(ModelVersion.version)):
            m = out.setdefault(mv.model_name, {"name": mv.model_name, "versions": 0, "latest": None, "production": None,
                                               "staging": None, "task": mv.task})
            m["versions"] += 1
            m["latest"] = mv.version
            if mv.stage in ("production", "staging"):
                m[mv.stage] = mv.version
        return list(out.values())

    @app.get("/api/workspaces/{ws_name}/models/{model_name}/versions")
    def list_versions(ws_name: str, model_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        return _jsonable(list(session.scalars(select(ModelVersion).where(
            ModelVersion.workspace_id == ws.id, ModelVersion.model_name == model_name).order_by(ModelVersion.version))))

    @app.get("/api/workspaces/{ws_name}/models/{model_name}/resolve")
    def resolve(ws_name: str, model_name: str, stage: str = "production", user: User = Depends(current_user),
                session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id,
                                                       ModelVersion.model_name == model_name,
                                                       ModelVersion.stage == stage)
                            .order_by(ModelVersion.version.desc()).limit(1))
        if mv is None:
            raise AuthError(404, f"No {model_name} version in {stage}")
        return _jsonable(mv)

    @app.get("/api/workspaces/{ws_name}/models/{model_name}/versions/{version}/artifact")
    def download(ws_name: str, model_name: str, version: int, request: Request, user: User = Depends(current_user),
                 session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        mv = version_row(session, ws, model_name, version)
        blob = store.get(mv.artifact_uri)
        if sha256(blob) != mv.artifact_sha256:
            raise HTTPException(500, "Stored artifact failed its integrity check")
        audit(session, request.state.actor, "model.downloaded", workspace=ws.name, target=f"{model_name}:v{version}",
              ip=ip(request))
        return Response(blob, media_type="application/gzip",
                        headers={"Content-Disposition": f'attachment; filename="{model_name}-v{version}.tar.gz"',
                                 "X-Artifact-SHA256": mv.artifact_sha256})

    # ── promotion with approvals ────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/models/{model_name}/versions/{version}/transitions")
    def transition(ws_name: str, model_name: str, version: int, body: TransitionIn, request: Request,
                   user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        mv = version_row(session, ws, model_name, version)
        failures = check_gates(ws, mv, session=session, to_stage=body.stage, user=user) \
            if body.stage == "production" or opa is not None else []
        if failures:
            # the request's own transaction is rolled back by the error below, so record the blocked
            # attempt in a separate, committed transaction: refusals must stay in the audit trail
            session.rollback()                    # release this request's locks first (SQLite: one writer)
            with Session() as side:
                audit(side, request.state.actor, "model.promotion_blocked", workspace=ws.name,
                      target=f"{model_name}:v{version}", details={"failures": failures, "to": body.stage},
                      ip=ip(request))
                side.commit()
            raise HTTPException(422, {"message": "Blocked by workspace policy", "failures": failures})
        if body.stage == "production":
            if ws.require_approval:
                authorize(session, user, ws, "data_scientist")
                pending = session.scalar(select(PromotionRequest).where(PromotionRequest.model_version_id == mv.id,
                                                                         PromotionRequest.status == "pending"))
                if pending:
                    raise HTTPException(409, f"A promotion request is already pending ({pending.id})")
                req = PromotionRequest(model_version_id=mv.id, to_stage="production", reason=body.reason,
                                       evidence={**body.evidence, "metrics": mv.metrics}, requested_by=user.id)
                session.add(req)
                session.flush()
                audit(session, request.state.actor, "promotion.requested", workspace=ws.name,
                      target=f"{model_name}:v{version}", details={"request": req.id, "reason": body.reason},
                      ip=ip(request))
                return JSONResponse({"status": "pending_approval", "request": _jsonable(req)}, status_code=202)
            authorize(session, user, ws, "approver")
            web_sessions.require_mfa(user, "Promoting a model to production")
        else:
            authorize(session, user, ws, "data_scientist")
        apply_stage(session, mv, body.stage, request.state.actor, body.reason, request)
        return {"status": "applied", "version": _jsonable(mv)}

    @app.get("/api/workspaces/{ws_name}/promotions")
    def list_promotions(ws_name: str, status: str | None = "pending", user: User = Depends(current_user),
                        session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        q = select(PromotionRequest).join(ModelVersion).where(ModelVersion.workspace_id == ws.id)
        if status:
            q = q.where(PromotionRequest.status == status)
        return [{**_jsonable(r), "model": r.model_version.model_name, "version": r.model_version.version}
                for r in session.scalars(q.order_by(PromotionRequest.created_at.desc()))]

    def decide(request_id: str, approve: bool, body: DecisionIn, request: Request, user: User, session):
        req = session.get(PromotionRequest, request_id)
        if req is None:
            raise AuthError(404, "Request not found")
        mv = req.model_version
        ws = session.get(Workspace, mv.workspace_id)
        authorize(session, user, ws, "approver")
        if req.status != "pending":
            raise HTTPException(409, f"Request already {req.status}")
        if approve and req.requested_by == user.id:
            raise AuthError(403, "Four-eyes rule: someone other than the requester must approve")
        if approve:
            from .permissions import check as check_permission
            check_permission(session, user, ws, "models.approve")
            web_sessions.require_mfa(user, "Approving a production promotion")
        if approve:
            failures = check_gates(ws, mv, session=session, to_stage=req.to_stage, user=user)   # policy may have changed
            if failures:
                raise HTTPException(422, {"message": "Blocked by workspace policy", "failures": failures})
        req.status, req.decided_by, req.decided_at, req.decision_note = (
            "approved" if approve else "rejected", user.id, utcnow(), body.note)
        audit(session, request.state.actor, f"promotion.{req.status}", workspace=ws.name,
              target=f"{mv.model_name}:v{mv.version}", details={"request": req.id, "note": body.note}, ip=ip(request))
        if approve:
            apply_stage(session, mv, req.to_stage, request.state.actor, f"approved request {req.id}", request)
        return {"status": req.status, "version": _jsonable(mv)}

    @app.post("/api/promotions/{request_id}/approve")
    def approve(request_id: str, body: DecisionIn, request: Request, user: User = Depends(current_user),
                session=Depends(db, scope="function")):
        return decide(request_id, True, body, request, user, session)

    @app.post("/api/promotions/{request_id}/reject")
    def reject(request_id: str, body: DecisionIn, request: Request, user: User = Depends(current_user),
               session=Depends(db, scope="function")):
        return decide(request_id, False, body, request, user, session)

    # ── monitoring ──────────────────────────────────────────────────────────
    @app.post("/api/workspaces/{ws_name}/models/{model_name}/monitoring", status_code=201)
    def post_monitoring(ws_name: str, model_name: str, body: MonitorIn, request: Request,
                        user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        row = MonitorResult(workspace_id=ws.id, model_name=model_name, **body.model_dump())
        session.add(row)
        if body.retrain_recommended:
            audit(session, request.state.actor, "monitoring.retrain_recommended", workspace=ws.name,
                  target=model_name, details={"alerts": body.alerts[:20]}, ip=ip(request))
        session.flush()
        return _jsonable(row)

    @app.get("/api/workspaces/{ws_name}/models/{model_name}/monitoring")
    def get_monitoring(ws_name: str, model_name: str, limit: int = 200, user: User = Depends(current_user),
                       session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        return _jsonable(list(session.scalars(select(MonitorResult).where(
            MonitorResult.workspace_id == ws.id, MonitorResult.model_name == model_name)
            .order_by(MonitorResult.checked_at.desc()).limit(min(limit, 2000)))))

    # ── audit ───────────────────────────────────────────────────────────────
    def audit_query(session, user: User, ws_name: str | None):
        if ws_name:
            ws = workspace(session, ws_name)
            authorize(session, user, ws, "admin")
            return select(AuditEntry).where(AuditEntry.workspace == ws.name)
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can read the full audit log")
        return select(AuditEntry)

    @app.get("/api/audit")
    def get_audit(workspace_name: str | None = None, limit: int = 500, user: User = Depends(current_user),
                  session=Depends(db, scope="function")):
        q = audit_query(session, user, workspace_name)
        return _jsonable(list(session.scalars(q.order_by(AuditEntry.id.desc()).limit(min(limit, 5000)))))

    @app.get("/api/security/posture")
    def posture(user: User = Depends(current_user)):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can see the security posture")
        rows = security_posture()
        return {"controls": rows, "score": f"{sum(r['ok'] for r in rows)}/{len(rows)}"}

    @app.get("/api/audit/verify")
    def verify_audit(user: User = Depends(current_user), session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can verify the audit log")
        result = verify_audit_chain(session)
        if not result.get("valid"):
            audit(session, user.email or user.subject, "security.audit_chain_broken", details=result)
        return result

    @app.get("/api/audit/export", response_class=PlainTextResponse)
    def export_audit(workspace_name: str | None = None, user: User = Depends(current_user), session=Depends(db, scope="function")):
        q = audit_query(session, user, workspace_name)
        lines = [json.dumps(_jsonable(e), default=str) for e in session.scalars(q.order_by(AuditEntry.id))]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="application/x-ndjson")

    # ── Command Center: projects, datasets, studio, workflows, AutoPilot, deployments, governance ──
    from types import SimpleNamespace

    from .platform import add_platform_routes
    deps = SimpleNamespace(
        db=db, current_user=current_user, workspace=workspace, authorize=authorize, ip=ip, meter=meter, store=store,
        Session=Session, jsonable=_jsonable, check_gates=check_gates, version_row=version_row,
        check_quota=check_quota, max_bytes=max_bytes)
    add_platform_routes(app, deps)
    from .console_api import add_console_routes, add_console_ui
    add_console_routes(app, deps)
    from .enterprise_api import add_enterprise_routes
    add_enterprise_routes(app, deps)
    add_console_ui(app)                      # last: its client-side-routing fallback catches unmatched paths
    return app


def bootstrap_admin(database_url: str | None = None, name: str = "admin", email: str | None = None) -> str:
    """Create a platform admin (if missing) and return a new API token for it (printed once)."""
    Session = init_db(database_url or os.environ.get("AC_HUB_DATABASE_URL", "sqlite:///./hub.db"))
    with Session() as session:
        subject = f"local:{name}"
        user = session.scalar(select(User).where(User.subject == subject))
        if user is None:
            user = User(subject=subject, name=name, email=email, is_admin=True)
            session.add(user)
            session.flush()
        token = create_token(session, user, "bootstrap", 7)
        audit(session, "cli", "admin.bootstrap", target=subject)
        session.commit()
    return token


def __getattr__(name):            # ``uvicorn mlpilot.hub.app:app`` builds from the environment
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
