"""The Hub serves its own deployments: ``POST /v1/predict/{name}`` scores records with the model a live
deployment points at, so the endpoint the Console shows answers on the Hub itself.

* ``GET  /v1/predict/{name}``  what the endpoint serves (model, version, input columns, an example request)
* ``POST /v1/predict/{name}``  ``{"records": [{...}, ...]}`` (or ``{"instances": [...]}``, a bare list, one record)

Callers authenticate with a Hub token, as ``Authorization: Bearer <token>`` or ``X-API-Key: <token>``, and need
at least the viewer role in the deployment's workspace. Traffic follows the deployment's strategy: a canary
gets its ``traffic_pct`` share, a shadow scores a copy of every request without answering it, a paused
deployment answers 503. Every call is recorded as telemetry on the deployment (a request count, latency, and
the request in the request log), so the Deployments screen shows real traffic. A model is fetched, checked
against its checksum and loaded once, then kept in memory (the last few models used).
"""

from __future__ import annotations

import asyncio
import os
import random
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from urllib.parse import urlparse

from fastapi import Depends, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from ..db import Deployment, DeploymentKey, MetricPoint, ModelVersion, RequestLog, User, Workspace, utcnow
from ..security import (KEY_PREFIX, AuthError, audit, create_deployment_key, deployment_key, enforce_scope_for_predict,
                        user_from_api_token)

MAX_ROWS = 10_000


def _limit(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _no_constants(name: str):
    raise ValueError(f"{name} isn't a number JSON allows: NaN and Infinity aren't valid; send null for a missing value")


class KeyIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    days: int = Field(default=90, ge=1, le=365)
    allowed_ips: list[str] = Field(default_factory=list, max_length=50)   # CIDRs; empty = anywhere
    daily_quota: int | None = Field(default=None, ge=1, le=1_000_000_000)  # records per UTC day


class _KeyCaller:
    """A deployment key presented on a prediction request (checked against the deployment once it's known)."""

    def __init__(self, key: str, ip: str | None):
        self.key, self.ip, self.row = key, ip, None
CACHE_SIZE = 8
SERVED = ("active", "canary", "shadow", "paused")


class _Loaded:
    def __init__(self, model, meta, scorer, folder):
        self.model, self.meta, self.scorer, self.folder = model, meta, scorer, folder
        self.fast: dict = {}                       # ONNX artifact checksum -> faster scorer (see mlpilot.deploy.fastscore)


class _ModelCache:
    """artifact checksum -> loaded model; loads each artifact once, keeps the most recent few."""

    def __init__(self, store, size: int = CACHE_SIZE):
        self.store, self.size = store, size
        self.items: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.loading: dict = {}

    def get(self, mv: ModelVersion) -> _Loaded:
        key = mv.artifact_sha256 or f"{mv.workspace_id}:{mv.model_name}:{mv.version}"
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
            gate = self.loading.setdefault(key, threading.Lock())
        with gate:                                   # one load per artifact, however many requests arrive at once
            with self.lock:
                if key in self.items:
                    return self.items[key]
            loaded = self._load(mv)
            with self.lock:
                self.items[key] = loaded
                self.loading.pop(key, None)
                while len(self.items) > self.size:
                    _, old = self.items.popitem(last=False)
                    shutil.rmtree(old.folder, ignore_errors=True)
            return loaded

    def scorer_for(self, loaded: _Loaded, x: Deployment):
        """The deployment's scorer: the ONNX Runtime one when the Performance Doctor turned fast scoring on (it
        was checked to give the same answers), otherwise the model's own."""
        fs = (x.config or {}).get("fast_scoring") or {}
        if not fs.get("enabled") or not fs.get("uri") or fs.get("model_sha256") != loaded.meta.get("_artifact"):
            return loaded.scorer
        key = fs.get("sha256")
        if key not in loaded.fast:
            try:
                from ...deploy.fastscore import onnx_scorer
                from ..storage import sha256
                blob = self.store.get(fs["uri"])
                if key and sha256(blob) != key:
                    raise ValueError("the ONNX file doesn't match its checksum")
                loaded.fast[key] = onnx_scorer(loaded.model, blob)
            except Exception:  # noqa: BLE001 - fall back to the original scorer, never fail the request
                __import__("logging").getLogger("mlpilot.hub").warning("fast scoring unavailable for %s", x.id, exc_info=True)
                loaded.fast[key] = None
        return loaded.fast[key] or loaded.scorer

    def _load(self, mv: ModelVersion) -> _Loaded:
        from ...automl import load_model
        from ...deploy.server import _metadata, _scorer
        from ...deploy.scoring import resolve_model
        from ...quality.checks import jsonable
        from ..storage import sha256, untar_to
        blob = self.store.get(mv.artifact_uri)
        if mv.artifact_sha256 and sha256(blob) != mv.artifact_sha256:
            raise AuthError(503, f"The artifact of {mv.model_name} v{mv.version} doesn't match its checksum; it was not served")
        folder = tempfile.mkdtemp(prefix="mlpilot-serve-")
        try:
            model = resolve_model(load_model(untar_to(blob, folder)))
            meta = jsonable(_metadata(model, mv.model_name, str(mv.version)))
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        meta["_artifact"] = mv.artifact_sha256
        return _Loaded(model, meta, _scorer(model), folder)


def _records(body) -> list:
    records = body
    if isinstance(body, dict):
        if "records" in body:
            records = body["records"]
        elif "instances" in body:
            records = body["instances"]
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        raise AuthError(422, 'Send {"records": [{column: value, ...}, ...]} with at least one record')
    if len(records) > MAX_ROWS:
        raise AuthError(413, f"At most {MAX_ROWS} records per request")
    return records


def _example(model) -> dict:
    """One typical record: the medians and most common values the preprocessing learned in training."""
    from ...deploy.scoring import expected_columns
    prep = getattr(model, "preprocess_", None)
    schema = getattr(prep, "input_schema_", None) or {}
    typical: dict = {}
    for step in getattr(prep, "steps", None) or []:
        if getattr(step, "name", None) == "impute":
            typical.update({k: v for k, v in ((getattr(step, "state_", None) or {}).get("fill") or {}).items() if k not in typical})
    row = {}
    for c in expected_columns(model):
        t = str(schema.get(c, ""))
        default = 0 if t.startswith(("Int", "UInt", "Float", "Decimal")) else (False if t == "Boolean" else "")
        v = typical.get(c, default)
        row[c] = round(v, 4) if isinstance(v, float) else v
    return {"records": [row]}


def add_serving_routes(app, d):
    db, current_user, authorize, store = d.db, d.current_user, d.authorize, d.store
    cache = _ModelCache(store)

    def caller(request: Request, session=Depends(db, scope="function")):
        header = request.headers.get("authorization", "")
        bearer = header[7:].strip() if header.lower().startswith("bearer ") else ""
        key = bearer or request.headers.get("x-api-key", "").strip()
        if key.startswith(KEY_PREFIX):
            return _KeyCaller(key, request.client.host if request.client else None)
        if header or request.cookies.get("mlpilot_session"):
            return current_user(request, session)
        if key:
            user = user_from_api_token(session, key)
            enforce_scope_for_predict(request)
            return user
        raise AuthError(401, "This is a prediction endpoint. Call it with POST and a JSON body {\"records\": [{...}]}, "
                             "and send a Hub token as 'Authorization: Bearer <token>' or 'X-API-Key: <token>'. "
                             "With a token, GET shows the model it serves and an example request.")

    def endpoint_of(x: Deployment) -> str:
        ep = (x.endpoint or f"/v1/predict/{x.name or f'{x.model_name}-{x.environment}'}").strip()
        return (urlparse(ep).path if ep.startswith(("http://", "https://")) else ep).rstrip("/")

    def resolve(session, user, name: str, ws_name: str | None) -> tuple[Workspace, dict]:
        path = f"/v1/predict/{name}"
        if isinstance(user, _KeyCaller):
            if user.row is None:
                user.row = deployment_key(session, user.key, deployment=name, client_ip=user.ip)
        rows = [x for x in session.scalars(select(Deployment).where(Deployment.status.in_(SERVED))
                                           .order_by(Deployment.created_at)) if endpoint_of(x) == path]
        by_ws: dict = {}
        for x in rows:
            by_ws.setdefault(x.workspace_id, []).append(x)
        visible = []
        for ws_id, recs in by_ws.items():
            ws = session.get(Workspace, ws_id)
            if ws is None or (ws_name and ws.name != ws_name):
                continue
            if isinstance(user, _KeyCaller):
                if ws_id == user.row.workspace_id:
                    visible.append((ws, recs))
                continue
            try:
                authorize(session, user, ws, "viewer")
            except AuthError as exc:          # not this caller's workspace
                if exc.status in (401, 403, 404):
                    continue
                raise
            visible.append((ws, recs))
        if not visible:
            gone = [x for x in session.scalars(select(Deployment).where(Deployment.status.in_(("retired", "rolled_back")))
                                               .order_by(Deployment.updated_at.desc())) if endpoint_of(x) == path]
            for x in gone:
                ws = session.get(Workspace, x.workspace_id)
                if isinstance(user, _KeyCaller):
                    if x.workspace_id != user.row.workspace_id:
                        continue
                    when = (x.updated_at or x.created_at).strftime("%d %b %Y %H:%M UTC")
                    raise AuthError(404, f"The deployment {name} was stopped on {when}, so {path} no longer answers")
                try:
                    authorize(session, user, ws, "viewer")
                except AuthError:
                    continue
                when = (x.updated_at or x.created_at).strftime("%d %b %Y %H:%M UTC")
                raise AuthError(404, f"The deployment {name} ({x.model_name} v{x.version}) was stopped on {when}, so "
                                     f"{path} no longer answers. Deploy the model again from the Deployments page")
            raise AuthError(404, f"No live deployment serves {path}. Deploy a model under this name from the "
                                 "Deployments page")
        if len(visible) > 1:
            names = ", ".join(sorted(ws.name for ws, _ in visible))
            raise AuthError(409, f"{path} is deployed in several workspaces ({names}); add ?workspace=<name>")
        ws, recs = visible[0]
        roles: dict = {}
        for x in recs:                       # the latest record of each role wins
            roles[x.status] = x
        return ws, roles

    def model_version(session, x: Deployment) -> ModelVersion:
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == x.workspace_id,
                                                       ModelVersion.model_name == x.model_name, ModelVersion.version == x.version))
        if mv is None or not mv.artifact_uri:
            raise AuthError(503, f"{x.model_name} v{x.version} has no stored artifact to serve")
        return mv

    def record(session, x: Deployment, status: int, ms: float, payload: dict | None):
        pred = conf = None
        if payload:
            first = (payload.get("predictions") or payload.get("clusters") or [None])[0]
            pred = None if first is None else str(first)[:100]
            probs = payload.get("probabilities")
            if probs:
                conf = max(probs[0].values())
        now = utcnow()
        session.add(RequestLog(deployment_id=x.id, ts=now, status=status, latency_ms=ms, prediction=pred, confidence=conf))
        session.add(MetricPoint(workspace_id=x.workspace_id, entity=f"deployment:{x.id}", name="requests", value=1.0, ts=now))
        session.add(MetricPoint(workspace_id=x.workspace_id, entity=f"deployment:{x.id}", name="latency_p95_ms", value=ms, ts=now))

    # ── deployment keys: one endpoint, nothing else ─────────────────────────
    def key_target(session, user, ws_name: str, name: str, minimum: str | None = None):
        ws = d.workspace(session, ws_name)
        recs = list(session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id)))
        mine = [x for x in recs if (x.name or f"{x.model_name}-{x.environment}") == name]
        if not mine:
            authorize(session, user, ws, "viewer")
            raise AuthError(404, f"No deployment named {name}")
        prod = any(x.environment == "production" for x in mine)
        authorize(session, user, ws, minimum or ("approver" if prod else "data_scientist"))
        return ws

    def key_json(k: DeploymentKey) -> dict:
        return {"id": k.id, "name": k.name, "prefix": k.prefix, "deployment": k.deployment,
                "created_at": k.created_at.isoformat() if k.created_at else None,
                "expires_at": k.expires_at.isoformat() if k.expires_at else None, "revoked": k.revoked,
                "allowed_ips": k.allowed_ips or [], "daily_quota": k.daily_quota,
                "used_today": k.used_today if k.used_day == utcnow().strftime("%Y-%m-%d") else 0,
                "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None}

    @app.post("/api/workspaces/{ws_name}/console/deployments/{name}/keys", status_code=201)
    def create_key(ws_name: str, name: str, body: KeyIn, request: Request, user: User = Depends(current_user),
                   session=Depends(db, scope="function")):
        ws = key_target(session, user, ws_name, name)
        row, key = create_deployment_key(session, ws, name, body.name, days=body.days, allowed_ips=body.allowed_ips,
                                         daily_quota=body.daily_quota, created_by=user.id)
        audit(session, user.email or user.subject, "deployment_key.created", workspace=ws.name, target=name,
              details={"key": row.prefix, "name": body.name, "days": body.days, "allowed_ips": row.allowed_ips,
                       "daily_quota": body.daily_quota}, ip=request.client.host if request.client else None)
        return {**key_json(row), "key": key, "note": "Store it now: it is not shown again. It can only call "
                                                       f"POST /v1/predict/{name}."}

    @app.get("/api/workspaces/{ws_name}/console/deployments/{name}/keys")
    def list_keys(ws_name: str, name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = key_target(session, user, ws_name, name, "viewer")
        rows = session.scalars(select(DeploymentKey).where(DeploymentKey.workspace_id == ws.id, DeploymentKey.deployment == name)
                               .order_by(DeploymentKey.created_at.desc()))
        return [key_json(k) for k in rows]

    @app.delete("/api/workspaces/{ws_name}/console/deployments/{name}/keys/{key_id}")
    def revoke_key(ws_name: str, name: str, key_id: str, request: Request, user: User = Depends(current_user),
                   session=Depends(db, scope="function")):
        ws = key_target(session, user, ws_name, name)
        k = session.get(DeploymentKey, key_id)
        if k is None or k.workspace_id != ws.id or k.deployment != name:
            raise AuthError(404, "Key not found")
        k.revoked = True
        audit(session, user.email or user.subject, "deployment_key.revoked", workspace=ws.name, target=name,
              details={"key": k.prefix}, ip=request.client.host if request.client else None)
        return key_json(k)

    @app.get("/v1/predict/_page.js", include_in_schema=False)
    def endpoint_page_js():
        return Response(PAGE_JS, media_type="text/javascript")

    max_body = int(_limit("AC_HUB_MAX_PREDICT_MB", 10) * 1024 * 1024)
    timeout = _limit("AC_HUB_PREDICT_TIMEOUT_S", 30)
    slots = asyncio.Semaphore(max(1, int(_limit("AC_HUB_PREDICT_CONCURRENCY", 8))))

    @app.get("/v1/predict/{name}")
    def predict_info(name: str, request: Request, workspace: str | None = None, session=Depends(db, scope="function")):
        has_key = request.headers.get("authorization") or request.headers.get("x-api-key")
        if request.cookies.get("mlpilot_session") and "text/html" in request.headers.get("accept", ""):
            has_key = None                     # a signed-in browser still gets the page (it fetches with its cookie)
        if not has_key and "text/html" in request.headers.get("accept", ""):
            # opened in a browser: a page that signs in with the Console's token (kept in this browser), then shows
            # the model, an example request and a "send" button. Nothing about the deployment is in the page itself.
            return HTMLResponse(PAGE_HTML)
        user = caller(request, session)
        ws, roles = resolve(session, user, name, workspace)
        x = roles.get("active") or roles.get("canary") or roles.get("paused") or roles.get("shadow")
        loaded = cache.get(model_version(session, x))
        return {"endpoint": f"/v1/predict/{name}", "workspace": ws.name, "deployment": name,
                "status": "paused" if x.status == "paused" else "running", "environment": x.environment,
                **{k: loaded.meta.get(k) for k in ("task", "target", "classes", "algorithm", "input_columns", "ignored_columns")},
                "model": x.model_name, "version": x.version,
                "canary": {"version": roles["canary"].version, "traffic_pct": roles["canary"].traffic_pct} if "canary" in roles and "active" in roles else None,
                "example": _example(loaded.model),
                "usage": f"POST /v1/predict/{name} with a JSON body like 'example' and 'Authorization: Bearer <token>'"}

    @app.post("/v1/predict/{name}")
    async def predict(name: str, request: Request, workspace: str | None = None, user=Depends(caller),
                      session=Depends(db, scope="function")):
        import json as _json
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > max_body:
            raise AuthError(413, f"The request body is over {max_body // (1024 * 1024)} MB")
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > max_body:
                raise AuthError(413, f"The request body is over {max_body // (1024 * 1024)} MB")
        try:
            body = _json.loads(bytes(raw), parse_constant=_no_constants)
        except RecursionError:
            raise AuthError(422, "The body is nested too deeply") from None
        except Exception as exc:  # noqa: BLE001
            msg = str(exc) if "aren't valid" in str(exc) else ""
            raise AuthError(422, msg or 'The body must be JSON: {"records": [{column: value, ...}]}') from None
        if slots.locked():
            raise AuthError(503, "The Hub is busy scoring other requests; try again in a moment")
        async with slots:
            try:
                return await asyncio.wait_for(run_in_threadpool(score_request, name, body, workspace, user, session),
                                              timeout=timeout)
            except asyncio.TimeoutError:
                raise AuthError(504, f"Scoring took longer than {timeout:g} s; send fewer records per request") from None

    def score_request(name, body, workspace, user, session):
        records = _records(body)
        if isinstance(user, _KeyCaller):
            user.row = deployment_key(session, user.key, deployment=name, client_ip=user.ip, records=len(records))
        ws, roles = resolve(session, user, name, workspace)
        primary, canary = roles.get("active"), roles.get("canary")
        if primary is None and canary is None:
            if "paused" in roles:
                raise AuthError(503, f"The deployment {name} is paused; resume it from the Deployments page")
            raise AuthError(404, f"{name} only has a shadow deployment, which doesn't answer requests")
        x = primary or canary
        variant = "primary" if primary is not None else "canary"
        if primary is not None and canary is not None and random.random() * 100 < (canary.traffic_pct or 0):
            x, variant = canary, "canary"
        from ...deploy.scoring import expected_columns
        from ...deploy.server import validate_records
        t0 = time.perf_counter()
        try:
            loaded = cache.get(model_version(session, x))
        except AuthError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AuthError(503, f"Could not load {x.model_name} v{x.version}: {type(exc).__name__}: {exc}"[:300]) from None
        schema = getattr(getattr(loaded.model, "preprocess_", None), "input_schema_", None) or {}
        problems = validate_records(records, schema, expected_columns(loaded.model))
        try:
            scorer = cache.scorer_for(loaded, x)
            try:
                payload = scorer(records)
            except Exception:  # noqa: BLE001 - a fast scorer that fails falls back to the model itself
                if scorer is loaded.scorer:
                    raise
                payload = loaded.scorer(records)
        except Exception as exc:  # noqa: BLE001
            record(session, x, 422, (time.perf_counter() - t0) * 1000, None)
            session.commit()
            raise AuthError(422, f"Could not score the records: {exc}"[:500]) from None
        ms = (time.perf_counter() - t0) * 1000
        record(session, x, 200, ms, payload)
        shadow = roles.get("shadow")
        if shadow is not None:
            try:
                t1 = time.perf_counter()
                out = cache.get(model_version(session, shadow)).scorer(records)
                record(session, shadow, 200, (time.perf_counter() - t1) * 1000, out)
            except Exception:  # noqa: BLE001 - a failing shadow never affects the answer
                record(session, shadow, 500, 0.0, None)
        payload.update(deployment=name, workspace=ws.name, model=x.model_name, version=x.version, variant=variant,
                       n=len(records), latency_ms=round(ms, 1))
        if problems:
            payload["warnings"] = problems
        from ...deploy.scoring import input_ranges, unusual_inputs
        unusual = unusual_inputs(records, input_ranges(loaded.model))
        if unusual:
            payload["unusual_inputs"] = unusual
        return harden_output(payload, (x.config or {}).get("output") or ((x.config or {}).get("advanced") or {}).get("output") or {})


def harden_output(payload: dict, policy: dict) -> dict:
    """Give away no more than callers need, which makes the model harder to copy or probe.
    ``policy`` (a deployment's ``config.output``): ``probabilities`` = ``full`` | ``rounded`` (default) | ``none``,
    ``decimals`` (default ``AC_HUB_PREDICT_DECIMALS``, 3)."""
    mode = str(policy.get("probabilities") or os.environ.get("AC_HUB_PREDICT_PROBABILITIES", "rounded")).lower()
    try:
        decimals = int(policy.get("decimals", os.environ.get("AC_HUB_PREDICT_DECIMALS", 3)))
    except (TypeError, ValueError):
        decimals = 3
    probs = payload.get("probabilities")
    if probs is None or mode == "full":
        return payload
    if mode == "none":
        payload.pop("probabilities", None)
        return payload

    def rnd(v):
        return round(v, decimals) if isinstance(v, float) else v
    payload["probabilities"] = [{k: rnd(v) for k, v in p.items()} if isinstance(p, dict) else rnd(p) for p in probs]
    return payload


PAGE_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prediction endpoint · MLPilot</title>
<style>
 :root{--ink:#0f172a;--mute:#64748b;--line:#e2e8f0;--brand:#4f46e5;--bg:#f8fafc}
 *{box-sizing:border-box} body{margin:0;font:14px/1.5 Inter,system-ui,Segoe UI,Arial,sans-serif;color:var(--ink);background:var(--bg)}
 header{background:#0b1220;color:#fff;padding:18px 28px} header h1{margin:0;font-size:18px} header p{margin:2px 0 0;color:#94a3b8;font-size:13px}
 main{max-width:980px;margin:22px auto;padding:0 20px;display:grid;grid-template-columns:minmax(0,1fr);gap:16px}
 .card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px 20px}
 .card h2{margin:0 0 10px;font-size:15px} .mute{color:var(--mute)} .row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
 .kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
 .kv div{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:8px 12px} .kv b{display:block;font-size:12px;color:var(--mute);font-weight:500}
 code,pre,textarea{font:12.5px/1.5 ui-monospace,Consolas,monospace}
 pre{margin:0;background:#0b1220;color:#e2e8f0;padding:14px;border-radius:10px;overflow:auto;white-space:pre}
 textarea{width:100%;min-height:210px;border:1px solid var(--line);border-radius:10px;padding:12px;background:#fff;color:var(--ink)}
 input{flex:1;min-width:260px;border:1px solid var(--line);border-radius:8px;padding:8px 10px;font:inherit}
 button{border:0;border-radius:8px;padding:8px 14px;font:inherit;font-weight:600;cursor:pointer;background:var(--brand);color:#fff}
 button.ghost{background:#fff;color:var(--ink);border:1px solid var(--line)} .tabs button{background:#fff;color:var(--ink);border:1px solid var(--line);font-weight:500}
 .tabs button.on{border-color:var(--brand);color:var(--brand);background:#eef2ff}
 .pill{display:inline-block;border-radius:999px;padding:1px 9px;font-size:12px;font-weight:600;background:#dcfce7;color:#166534}
 .pill.warn{background:#fef3c7;color:#92400e} .err{color:#b91c1c} .hide{display:none}
 table{border-collapse:collapse;width:100%} td,th{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;font-size:13px}
</style></head>
<body>
<header><h1 id="title">Prediction endpoint</h1><p id="url"></p></header>
<main>
 <section class="card hide" id="signin">
  <h2>Sign in to see this endpoint</h2>
  <p class="mute">Paste your Hub API token (the one you sign in to the Console with). It stays in this browser tab only.</p>
  <div class="row"><input id="tok" type="password" autocomplete="off" placeholder="ach_..."><button id="go">Show the example</button></div>
  <p class="err" id="signin-err"></p>
 </section>
 <section class="card hide" id="info">
  <div class="row" style="justify-content:space-between"><h2 id="model" style="margin:0"></h2><span class="pill" id="status"></span></div>
  <div class="kv" id="facts" style="margin-top:12px"></div>
  <p class="mute" id="cols" style="margin:12px 0 0"></p>
 </section>
 <section class="card hide" id="try">
  <h2>Example request</h2>
  <p class="mute" style="margin-top:0">A typical record from the training data. Edit the values, add more records, then send it.</p>
  <textarea id="body" spellcheck="false"></textarea>
  <div class="row" style="margin-top:10px"><button id="send">Send request</button><button class="ghost" id="reset">Reset example</button><span class="mute" id="took"></span></div>
  <div id="result" style="margin-top:12px"></div>
 </section>
 <section class="card hide" id="code">
  <h2>Call it from your code</h2>
  <div class="row tabs" id="langs"></div>
  <pre id="snippet" style="margin-top:10px"></pre>
  <p class="mute" style="margin-bottom:0">Replace <code>&lt;token&gt;</code> with a Hub API token. Up to 10,000 records per request.</p>
 </section>
</main>
<script src="/v1/predict/_page.js"></script>
</body></html>
"""

PAGE_JS = r"""(function () {
  var here = location.pathname.replace(/\/+$/, ""), url = location.origin + here;
  var qs = location.search, info = null, $ = function (id) { return document.getElementById(id); };
  $("url").textContent = "POST " + url;
  // signed in with the Hub's HttpOnly session cookie: this page never holds a token
  function csrf() { var m = document.cookie.match(/(?:^|; )mlpilot_csrf=([^;]+)/); return m ? decodeURIComponent(m[1]) : ""; }
  function show(id, on) { $(id).classList.toggle("hide", !on); }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]; }); }
  function load() {
    if (!csrf()) { show("signin", true); return; }
    fetch(here + qs, {credentials: "same-origin", headers: {Accept: "application/json"}}).then(function (r) {
      return r.json().then(function (j) { return {ok: r.ok, status: r.status, j: j}; });
    }).then(function (r) {
      if (r.status === 401) { show("signin", true); $("signin-err").textContent = r.j.detail || "That token was not accepted."; return; }
      if (!r.ok) { show("signin", false); show("info", true); $("model").textContent = "Not available"; $("status").className = "pill warn"; $("status").textContent = "HTTP " + r.status; $("cols").textContent = r.j.detail || ""; return; }
      info = r.j; render();
    }).catch(function () { show("signin", true); $("signin-err").textContent = "Couldn't reach the Hub."; });
  }
  function render() {
    show("signin", false); show("info", true); show("try", true); show("code", true);
    document.title = info.deployment + " · Prediction endpoint · MLPilot";
    $("title").textContent = info.deployment;
    $("model").textContent = info.model + " v" + info.version;
    $("status").textContent = info.status; $("status").className = "pill" + (info.status === "running" ? "" : " warn");
    var facts = [["Workspace", info.workspace], ["Environment", info.environment], ["Task", info.task], ["Predicts", info.target],
                 ["Classes", (info.classes || []).join(", ")], ["Algorithm", info.algorithm]];
    if (info.canary) facts.push(["Canary", "v" + info.canary.version + " at " + info.canary.traffic_pct + "%"]);
    $("facts").innerHTML = facts.filter(function (f) { return f[1]; }).map(function (f) { return "<div><b>" + esc(f[0]) + "</b>" + esc(f[1]) + "</div>"; }).join("");
    var ign = Object.keys(info.ignored_columns || {});
    $("cols").innerHTML = "<b>Send:</b> " + (info.input_columns || []).map(function (c) { return "<code>" + esc(c) + "</code>"; }).join(", ") +
      (ign.length ? "<br><b>Not needed</b> (ignored if sent): " + ign.map(function (c) { return "<code>" + esc(c) + "</code> (" + esc(info.ignored_columns[c]) + ")"; }).join(", ") : "");
    reset(); lang("powershell");
  }
  function reset() { $("body").value = JSON.stringify(info.example, null, 2); $("result").innerHTML = ""; $("took").textContent = ""; }
  var LANGS = [["powershell", "PowerShell"], ["curl", "cURL"], ["python", "Python"], ["node", "Node.js"]];
  function snippet(k) {
    var one = JSON.stringify(info.example);
    if (k === "powershell") return "$body = '" + one.replace(/'/g, "''") + "'\nInvoke-RestMethod -Method Post -Uri " + url + " `\n  -Headers @{ Authorization = 'Bearer <token>' } -ContentType 'application/json' -Body $body";
    if (k === "curl") return "curl -X POST " + url + " \\\n  -H \"Authorization: Bearer <token>\" -H \"Content-Type: application/json\" \\\n  -d '" + one.replace(/'/g, "'\\''") + "'";
    if (k === "python") return "import requests\nr = requests.post(\"" + url + "\",\n                  headers={\"Authorization\": \"Bearer <token>\"},\n                  json=" + JSON.stringify(info.example).replace(/\btrue\b/g, "True").replace(/\bfalse\b/g, "False").replace(/\bnull\b/g, "None") + ")\nprint(r.json()[\"predictions\"])";
    return "const r = await fetch(\"" + url + "\", { method: \"POST\",\n  headers: { Authorization: \"Bearer <token>\", \"Content-Type\": \"application/json\" },\n  body: JSON.stringify(" + one + ") });\nconsole.log((await r.json()).predictions);";
  }
  function lang(k) {
    $("langs").innerHTML = LANGS.map(function (l) { return "<button data-l='" + l[0] + "' class='" + (l[0] === k ? "on" : "") + "'>" + l[1] + "</button>"; }).join("");
    $("snippet").textContent = snippet(k);
  }
  function send() {
    var body; try { body = JSON.parse($("body").value); } catch (e) { $("result").innerHTML = "<p class='err'>That isn't valid JSON: " + esc(e.message) + "</p>"; return; }
    $("send").disabled = true; $("took").textContent = "Scoring...";
    fetch(here + qs, {method: "POST", credentials: "same-origin", headers: {"X-CSRF-Token": csrf(), "Content-Type": "application/json"}, body: JSON.stringify(body)})
      .then(function (r) { return r.json().then(function (j) { return {ok: r.ok, status: r.status, j: j}; }); })
      .then(function (r) {
        $("send").disabled = false;
        if (!r.ok) { $("took").textContent = ""; $("result").innerHTML = "<p class='err'>HTTP " + r.status + ": " + esc(r.j.detail || JSON.stringify(r.j)) + "</p>"; return; }
        var j = r.j, preds = j.predictions || j.clusters || [], probs = j.probabilities || [];
        $("took").textContent = j.n + " record" + (j.n === 1 ? "" : "s") + " scored in " + j.latency_ms + " ms by v" + j.version + " (" + j.variant + ")";
        var classes = probs.length ? Object.keys(probs[0]) : [];
        var rows = preds.map(function (p, i) {
          return "<tr><td>" + (i + 1) + "</td><td><b>" + esc(p) + "</b></td>" + classes.map(function (c) { return "<td>" + (100 * probs[i][c]).toFixed(1) + "%</td>"; }).join("") + "</tr>";
        }).join("");
        $("result").innerHTML = "<table><tr><th>#</th><th>Prediction</th>" + classes.map(function (c) { return "<th>P(" + esc(c) + ")</th>"; }).join("") + "</tr>" + rows + "</table>" +
          (j.warnings ? "<p class='err'>" + j.warnings.map(esc).join("<br>") + "</p>" : "") +
          "<details style='margin-top:8px'><summary class='mute'>Raw response</summary><pre>" + esc(JSON.stringify(j, null, 2)) + "</pre></details>";
      }).catch(function () { $("send").disabled = false; $("took").textContent = ""; $("result").innerHTML = "<p class='err'>Couldn't reach the Hub.</p>"; });
  }
  $("go").addEventListener("click", function () {
    var t = $("tok").value.trim(); if (!t) return; $("signin-err").textContent = "";
    fetch("/api/session", {method: "POST", credentials: "same-origin", headers: {"Content-Type": "application/json"}, body: JSON.stringify({token: t})})
      .then(function (r) { return r.json().then(function (j) { return {ok: r.ok, j: j}; }); })
      .then(function (r) { $("tok").value = ""; if (!r.ok) { $("signin-err").textContent = r.j.detail || "That token was not accepted."; return; } load(); })
      .catch(function () { $("signin-err").textContent = "Couldn't reach the Hub."; });
  });
  $("tok").addEventListener("keydown", function (e) { if (e.key === "Enter") $("go").click(); });
  $("send").addEventListener("click", send);
  $("reset").addEventListener("click", reset);
  $("langs").addEventListener("click", function (e) { var k = e.target.getAttribute("data-l"); if (k) lang(k); });
  load();
})();
"""
