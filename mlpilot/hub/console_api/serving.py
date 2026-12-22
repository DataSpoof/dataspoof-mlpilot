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

import random
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from urllib.parse import urlparse

from fastapi import Depends, Request
from sqlalchemy import select

from ..db import Deployment, MetricPoint, ModelVersion, RequestLog, User, Workspace, utcnow
from ..security import AuthError, user_from_api_token

MAX_ROWS = 10_000
CACHE_SIZE = 8
SERVED = ("active", "canary", "shadow", "paused")


class _Loaded:
    def __init__(self, model, meta, scorer, folder):
        self.model, self.meta, self.scorer, self.folder = model, meta, scorer, folder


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
    from ...deploy.scoring import expected_columns
    schema = getattr(getattr(model, "preprocess_", None), "input_schema_", None) or {}
    row = {}
    for c in expected_columns(model):
        t = str(schema.get(c, ""))
        row[c] = 0 if t.startswith(("Int", "UInt", "Float", "Decimal")) else (False if t == "Boolean" else "")
    return {"records": [row]}


def add_serving_routes(app, d):
    db, current_user, authorize, store = d.db, d.current_user, d.authorize, d.store
    cache = _ModelCache(store)

    def caller(request: Request, session=Depends(db, scope="function")) -> User:
        if request.headers.get("authorization"):
            return current_user(request, session)
        key = request.headers.get("x-api-key", "").strip()
        if key:
            return user_from_api_token(session, key)
        raise AuthError(401, "This is a prediction endpoint. Call it with POST and a JSON body {\"records\": [{...}]}, "
                             "and send a Hub token as 'Authorization: Bearer <token>' or 'X-API-Key: <token>'. "
                             "With a token, GET shows the model it serves and an example request.")

    def endpoint_of(x: Deployment) -> str:
        ep = (x.endpoint or f"/v1/predict/{x.name or f'{x.model_name}-{x.environment}'}").strip()
        return (urlparse(ep).path if ep.startswith(("http://", "https://")) else ep).rstrip("/")

    def resolve(session, user: User, name: str, ws_name: str | None) -> tuple[Workspace, dict]:
        path = f"/v1/predict/{name}"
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

    @app.get("/v1/predict/{name}")
    def predict_info(name: str, workspace: str | None = None, user: User = Depends(caller), session=Depends(db, scope="function")):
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
    async def predict(name: str, request: Request, workspace: str | None = None, user: User = Depends(caller),
                      session=Depends(db, scope="function")):
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            raise AuthError(422, 'The body must be JSON: {"records": [{column: value, ...}]}') from None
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
        records = _records(body)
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
        return payload
