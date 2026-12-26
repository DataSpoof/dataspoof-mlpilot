"""AutoBI in the Hub: automatic dashboards, Ask MLPilot AI, saved dashboards, reports and schedules.

Everything is computed from a workspace's datasets by :mod:`mlpilot.autobi` (Polars). Questions — answered
by Claude when it's configured, by the built-in parser otherwise — become query specs that are validated
against the dataset's semantic model before they run; nothing a person or a model writes is executed as
SQL. Datasets are read only inside their own workspace, and a dataset's row filters (set by admins in its
semantic model) apply to every query, chart, answer and report on it.

Roles: viewers read dashboards and reports, ask questions and export; data scientists create dashboards
and reports; a dashboard's owner (or an approver/admin) edits, shares and deletes it.

* ``/api/workspaces/{ws}/autobi/datasets`` — what can be analysed; ``.../datasets/{id}/model`` the semantic layer
* ``/api/workspaces/{ws}/autobi/overview`` — the generated dashboard for a dataset and filters
* ``/api/workspaces/{ws}/autobi/query``, ``.../render``, ``.../ask`` — interactive analysis
* ``/api/workspaces/{ws}/autobi/dashboards`` and ``/api/autobi/dashboards/{id}[/view|/tiles|/star|/duplicate|/versions|/restore|/refresh]``
* ``/api/workspaces/{ws}/autobi/folders``, ``.../templates``
* ``/api/workspaces/{ws}/autobi/reports`` and ``/api/autobi/reports/{id}[/run|/export]``; ``.../reports/run-due``
* ``/api/workspaces/{ws}/autobi/models[/{name}]`` — model performance dashboards from the registry
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import threading
from collections import OrderedDict

from fastapi import Depends, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select

from ..db import (ROLES, Alert, BIDashboard, BIFolder, BIModel, BIReport, Dataset, DriftReportRow, ModelVersion, User, Workspace,
                  utcnow)
from ..security import AuthError, audit
from .common import aware, iso, person

_CACHE: OrderedDict = OrderedDict()          # (dataset id, version, settings) -> (frame, semantic model)
_LOCK = threading.Lock()
_MAX_HISTORY = 30
SCHEDULES = {"daily": "0 9 * * *", "weekly": "0 9 * * 1", "monthly": "0 9 1 * *"}


def schedule_label(cron: str | None) -> str | None:
    if not cron:
        return None
    for name, c in SCHEDULES.items():
        if c == cron:
            return {"daily": "Daily 09:00", "weekly": "Weekly, Monday 09:00", "monthly": "Monthly, 1st 09:00"}[name]
    return f"cron {cron}"


def _next_fire(cron: str, after: dt.datetime) -> dt.datetime | None:
    from .scheduling import fires
    f = fires(cron, aware(after), aware(after) + dt.timedelta(days=400), cap=1)
    return f[0] if f else None


class ModelSettingsIn(BaseModel):
    currency: str | None = Field(default=None, pattern=r"^(INR|USD|EUR|GBP|)$")
    target: str | None = Field(default=None, max_length=200)
    overrides: dict = Field(default_factory=dict)
    kpis: list | None = None
    row_filters: list | None = None


class OverviewIn(BaseModel):
    dataset_id: str
    filters: dict | None = None
    k: int = Field(default=8, ge=1, le=16)


class QueryIn(BaseModel):
    dataset_id: str
    spec: dict


class RenderIn(BaseModel):
    dataset_id: str
    dashboard: dict
    filters: dict | None = None
    insights: bool = True


class AskIn(BaseModel):
    dataset_id: str
    question: str = Field(min_length=1, max_length=500)
    filters: dict | None = None


class DashboardIn(BaseModel):
    dataset_id: str
    name: str = Field(min_length=1, max_length=150)
    description: str | None = Field(default=None, max_length=2000)
    folder: str | None = Field(default=None, max_length=100)
    tags: list[str] = Field(default_factory=list, max_length=20)
    spec: dict | None = None
    access: str = Field(default="workspace", pattern="^(workspace|private)$")


class RawCleanIn(BaseModel):
    dataset_id: str
    name: str | None = Field(default=None, max_length=120)
    folder: str | None = Field(default=None, max_length=100)
    access: str = Field(default="workspace", pattern="^(workspace|private)$")


def dashboard_cleaning_steps() -> list[dict]:
    """The default cleaning pipeline, kept readable for a dashboard: no "was missing" flag columns, and ID columns
    and near-duplicate measures stay (a model doesn't need them, but "Customers" and "Orders" are counts of IDs)."""
    from mlpilot.cleaners import DEFAULT_CLEANING_STEPS
    out = []
    for name, params in DEFAULT_CLEANING_STEPS:
        if name == "drop_collinear":
            continue
        params = {**params, **({"add_indicators": False} if name == "impute" else {}),
                  **({"drop_id_like": False} if name == "drop_columns" else {})}
        out.append({"step": name, "params": params})
    return out


def pretty_name(name: str) -> str:
    """"transactions_raw" -> "Transactions Raw" (words already capitalised, like "KPI", stay as they are)."""
    import re
    words = [w for w in re.split(r"[_\-\s]+", name) if w]
    return " ".join(w[:1].upper() + w[1:] for w in words) or name


def _cleaning_names() -> set[str]:
    from mlpilot.cleaners import DEFAULT_CLEANING_STEPS
    return {n for n, _ in DEFAULT_CLEANING_STEPS}


def data_stage(ds: Dataset) -> str:
    """raw: as uploaded. cleaned: derived by cleaning steps. transformed: derived by other steps."""
    steps = {s.get("step") for s in (ds.transform or []) if isinstance(s, dict)}
    if not ds.parent_id or not steps:
        return "raw"
    return "cleaned" if steps & _cleaning_names() else "transformed"


class DashboardPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=150)
    description: str | None = Field(default=None, max_length=2000)
    folder: str | None = Field(default=None, max_length=100)
    tags: list[str] | None = Field(default=None, max_length=20)
    access: str | None = Field(default=None, pattern="^(workspace|private)$")
    shared_with: list[str] | None = Field(default=None, max_length=200)   # emails or subjects
    auto_refresh_minutes: int | None = Field(default=None, ge=0, le=10080)
    spec: dict | None = None
    note: str | None = Field(default=None, max_length=300)


class TileIn(BaseModel):
    chart: dict
    index: int | None = None


class DuplicateIn(BaseModel):
    name: str | None = Field(default=None, max_length=150)
    folder: str | None = Field(default=None, max_length=100)


class RestoreIn(BaseModel):
    version: int


class FolderIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class ReportIn(BaseModel):
    dataset_id: str | None = None
    dashboard_id: str | None = None
    name: str | None = Field(default=None, max_length=200)
    template: str | None = Field(default=None, pattern=r"^[a-z_]{2,30}$")
    prompt: str | None = Field(default=None, max_length=2000)
    filters: dict | None = None
    cron: str | None = Field(default=None, max_length=100)
    recipients: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("recipients")
    @classmethod
    def _recipients(cls, v):
        return _check_recipients(v)


class ReportPatch(BaseModel):
    name: str | None = Field(default=None, max_length=200)
    cron: str | None = Field(default=None, max_length=100)
    enabled: bool | None = None
    recipients: list[str] | None = Field(default=None, max_length=50)

    @field_validator("recipients")
    @classmethod
    def _recipients(cls, v):
        return _check_recipients(v)


def _check_recipients(v):
    """Email addresses or WhatsApp numbers written whatsapp:+919876543210."""
    if v is None:
        return v
    from ..delivery import classify
    bad = [r for r in v if classify(r) is None]
    if bad:
        raise ValueError(f"not an email address or whatsapp:+<country code><number>: {', '.join(bad[:3])}")
    return [r.strip() for r in v]


def add_autobi_routes(app, d):
    db, current_user, workspace, authorize, store, Session = d.db, d.current_user, d.workspace, d.authorize, d.store, d.Session
    import mlpilot.autobi as bi
    from mlpilot.autobi.query import QueryError

    def who(user: User) -> str:
        return user.email or user.subject

    # ---- data and the semantic layer ---------------------------------------------------------------------
    def ds_row(session, ws: Workspace, dataset_id: str) -> Dataset:
        ds = session.get(Dataset, dataset_id)
        if ds is None or ds.workspace_id != ws.id:
            raise AuthError(404, "Dataset not found")
        return ds

    def settings_of(session, ws: Workspace, ds: Dataset) -> dict:
        row = session.scalar(select(BIModel).where(BIModel.workspace_id == ws.id, BIModel.dataset_name == ds.name))
        return dict(row.settings or {}) if row else {}

    def read_frame(ds: Dataset):
        import polars as pl
        if ds.external:
            path = ds.artifact_uri
            if path.startswith("file:"):
                from urllib.parse import urlparse
                from urllib.request import url2pathname
                path = url2pathname(urlparse(path).path)
            low = path.lower()
            if low.endswith(".csv"):
                return pl.read_csv(path, try_parse_dates=True)
            if low.endswith((".json", ".ndjson", ".jsonl")):
                return pl.read_ndjson(path)
            return pl.read_parquet(path)
        return d.load_frame(ds)

    def build_model(df, settings: dict):
        m = bi.infer(df, target=settings.get("target") or None, currency=settings.get("currency") or None,
                     overrides={k: v for k, v in (settings.get("overrides") or {}).items() if k in df.columns})
        if settings.get("kpis"):
            m.kpis = [bi.KPI(**k) for k in settings["kpis"]]
        if settings.get("row_filters"):
            m.row_filters = list(settings["row_filters"])
        return m

    def data(session, ws: Workspace, dataset_id: str):
        """The dataset's frame and semantic model (cached per version and settings)."""
        ds = ds_row(session, ws, dataset_id)
        settings = settings_of(session, ws, ds)
        key = (ds.id, ds.version, ds.fingerprint, json.dumps(settings, sort_keys=True, default=str))
        with _LOCK:
            hit = _CACHE.get(key)
            if hit is not None:
                _CACHE.move_to_end(key)
                return ds, hit[0], hit[1]
        df = read_frame(ds)
        model = build_model(df, settings)
        with _LOCK:
            _CACHE[key] = (df, model)
            while len(_CACHE) > 8:
                _CACHE.popitem(last=False)
        return ds, df, model

    def bad_request(exc: Exception):
        return AuthError(422, str(exc.args[0] if exc.args else exc))

    @app.get("/api/workspaces/{ws_name}/autobi/datasets")
    def bi_datasets(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        latest = (select(Dataset.name, func.max(Dataset.version).label("v")).where(Dataset.workspace_id == ws.id)
                  .group_by(Dataset.name).subquery())
        rows = session.scalars(select(Dataset).join(latest, (Dataset.name == latest.c.name) & (Dataset.version == latest.c.v))
                               .where(Dataset.workspace_id == ws.id).order_by(Dataset.created_at.desc())).all()
        return [{"id": r.id, "name": r.name, "version": r.version, "rows": r.rows, "columns": r.columns, "zone": r.zone,
                 "quality_score": r.quality_score, "created_at": iso(r.created_at)} for r in rows if r.status != "archived"]

    @app.get("/api/workspaces/{ws_name}/autobi/datasets/{dataset_id}/model")
    def bi_model(ws_name: str, dataset_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        ds, df, m = data(session, ws, dataset_id)
        return {"dataset": {"id": ds.id, "name": ds.name, "version": ds.version, "rows": ds.rows}, "columns": m.describe(),
                "kpis": [k.__dict__ for k in m.kpis], "currency": m.currency, "target": m.target, "row_filters": m.row_filters,
                "time": m.time.name if m.time else None, "settings": settings_of(session, ws, ds),
                "suggestions": bi.suggestions_for(m), "ai": bi.llm_enabled()}

    @app.put("/api/workspaces/{ws_name}/autobi/datasets/{dataset_id}/model")
    def bi_model_set(ws_name: str, dataset_id: str, body: ModelSettingsIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        role = authorize(session, user, ws, "data_scientist")
        ds = ds_row(session, ws, dataset_id)
        cur = settings_of(session, ws, ds)
        new = {"currency": body.currency or None, "target": body.target or None, "overrides": body.overrides,
               "kpis": body.kpis, "row_filters": cur.get("row_filters")}
        if body.row_filters is not None and body.row_filters != cur.get("row_filters"):
            if ROLES.get(role, 0) < ROLES["admin"]:
                raise AuthError(403, "Only workspace admins can change row filters")
            new["row_filters"] = body.row_filters
        # check it: the settings must make a valid model for this data
        df = read_frame(ds)
        try:
            m = build_model(df, new)
            for f in m.row_filters:
                bi.validate({"measures": [{"column": "*", "agg": "count"}], "filters": [f]}, m)
            for k in m.kpis:
                if k.target is not None and (isinstance(k.target, bool) or not isinstance(k.target, (int, float))):
                    raise ValueError(f"KPI {k.id!r}: target must be a number")
                if k.agg == "ratio":
                    m.kpi(k.numerator), m.kpi(k.denominator)
                elif k.column != "*":
                    bi.validate({"measures": [{"column": k.column, "agg": k.agg}]}, m)
        except (QueryError, KeyError, ValueError, TypeError, AttributeError) as exc:
            raise bad_request(exc) from None
        row = session.scalar(select(BIModel).where(BIModel.workspace_id == ws.id, BIModel.dataset_name == ds.name))
        if row is None:
            row = BIModel(workspace_id=ws.id, dataset_name=ds.name)
            session.add(row)
        row.settings, row.updated_by, row.updated_at = new, user.id, utcnow()
        audit(session, who(user), "autobi.model.updated", workspace=ws.name, target=ds.name,
              details={"currency": new["currency"], "target": new["target"], "overrides": sorted(new["overrides"]),
                       "custom_kpis": bool(new["kpis"]), "row_filters": len(new.get("row_filters") or [])})
        session.commit()
        return {"ok": True, "kpis": [k.__dict__ for k in m.kpis]}

    # ---- interactive analysis --------------------------------------------------------------------------------
    @app.post("/api/workspaces/{ws_name}/autobi/overview")
    def bi_overview(ws_name: str, body: OverviewIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        ds, df, m = data(session, ws, body.dataset_id)
        dash, _ = bi.auto_dashboard(df, model=m, k=body.k, name=f"{ds.name} overview")
        try:
            view = bi.render(dash, df, m, filters=body.filters)
        except (QueryError, KeyError, ValueError) as exc:
            raise bad_request(exc) from None
        return {"dashboard": dash.to_dict(), "view": view, "dataset": {"id": ds.id, "name": ds.name, "version": ds.version,
                                                                      "rows": ds.rows, "quality_score": ds.quality_score},
                "quality": bi.data_quality(df), "fields": m.describe(), "kpis": [k.__dict__ for k in m.kpis],
                "suggestions": bi.suggestions_for(m), "ai": bi.llm_enabled(), "currency": m.currency}

    @app.post("/api/workspaces/{ws_name}/autobi/query")
    def bi_query(ws_name: str, body: QueryIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        _, df, m = data(session, ws, body.dataset_id)
        try:
            return bi.run_query(df, m, body.spec).to_dict()
        except (QueryError, KeyError) as exc:
            raise bad_request(exc) from None

    @app.post("/api/workspaces/{ws_name}/autobi/render")
    def bi_render(ws_name: str, body: RenderIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        _, df, m = data(session, ws, body.dataset_id)
        try:
            dash = bi.Dashboard.from_dict(body.dashboard).validate(m)
            return bi.render(dash, df, m, filters=body.filters, with_insights=body.insights)
        except (QueryError, KeyError, ValueError) as exc:
            raise bad_request(exc) from None

    @app.post("/api/workspaces/{ws_name}/autobi/ask")
    def bi_ask(ws_name: str, body: AskIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        ds, df, m = data(session, ws, body.dataset_id)
        try:
            a = bi.ask(body.question, df, m, filters=body.filters)
        except (QueryError, KeyError, ValueError) as exc:
            raise bad_request(exc) from None
        audit(session, who(user), "autobi.asked", workspace=ws.name, target=ds.name,
              details={"question": body.question[:200], "source": a["source"], "chart": a["chart"].get("type")})
        session.commit()
        return dict(a)

    # ---- dashboards ---------------------------------------------------------------------------------------
    def role_in(session, user, ws) -> str:
        return authorize(session, user, ws, "viewer")

    def visible(dash: BIDashboard, user: User, role: str) -> bool:
        return (dash.access == "workspace" or dash.owner_id == user.id or user.id in (dash.shared_with or [])
                or ROLES.get(role, 0) >= ROLES["admin"])

    def can_edit(dash: BIDashboard, user: User, role: str) -> bool:
        return (dash.owner_id == user.id or ROLES.get(role, 0) >= ROLES["approver"]
                or (user.id in (dash.shared_with or []) and ROLES.get(role, 0) >= ROLES["data_scientist"]))

    def get_dash(session, dash_id: str, user: User, *, edit: bool = False) -> tuple:
        dash = session.get(BIDashboard, dash_id)
        if dash is None:
            raise AuthError(404, "Dashboard not found")
        ws = session.get(Workspace, dash.workspace_id)
        role = role_in(session, user, ws)
        if not visible(dash, user, role):
            raise AuthError(404, "Dashboard not found")
        if edit and not can_edit(dash, user, role):
            raise AuthError(403, "Only the dashboard's owner, people it's shared with (data scientists) or an approver can change it")
        return dash, ws, role

    def snapshot(view: dict) -> dict:
        tiles = []
        for t in view.get("tiles", [])[:4]:
            rows = (t.get("data") or {}).get("rows") or []
            cols = (t.get("data") or {}).get("columns") or []
            meas = next((c["name"] for c in cols if c.get("role") == "measure"), None)
            vals = [r.get(meas) for r in rows[:12]] if meas else []
            tiles.append({"type": t["type"], "title": t["title"], "values": [v for v in vals if isinstance(v, (int, float))]})
        return {"kpis": [{k: c.get(k) for k in ("label", "display", "change", "good", "spark")} for c in view.get("kpis", [])[:4]],
                "tiles": tiles, "period": (view.get("period") or {}).get("label"), "at": iso(utcnow())}

    def card(session, dash: BIDashboard, user: User, role: str) -> dict:
        ds = session.get(Dataset, dash.dataset_id)
        return {"id": dash.id, "name": dash.name, "description": dash.description, "folder": dash.folder, "tags": dash.tags or [],
                "owner": person(session, dash.owner_id), "mine": dash.owner_id == user.id, "access": dash.access,
                "shared_with": [person(session, u) for u in (dash.shared_with or [])], "starred": user.id in (dash.starred_by or []),
                "version": dash.version, "created_at": iso(dash.created_at), "updated_at": iso(dash.updated_at),
                "auto_refresh_minutes": dash.auto_refresh_minutes, "last_refreshed_at": iso(dash.last_refreshed_at),
                "dataset": {"id": ds.id, "name": ds.name, "version": ds.version} if ds else None,
                "preview": dash.snapshot or {}, "tiles": len((dash.spec or {}).get("tiles", [])),
                "stage": card_stage(dash, ds), "can_edit": can_edit(dash, user, role)}

    def card_stage(dash: BIDashboard, ds: Dataset | None) -> str | None:
        """The label on a dashboard card: cleaned/transformed data always; "raw" only for the raw half of a pair."""
        kind = data_stage(ds) if ds else None
        return kind if kind != "raw" else ("raw" if "raw data" in (dash.tags or []) else None)

    def facts(x: Dataset) -> dict:
        p = x.profile or {}
        return {"id": x.id, "name": x.name, "version": x.version, "rows": x.rows, "columns": x.columns,
                "quality": x.quality_score, "grade": (x.quality or {}).get("grade"),
                "missing_pct": p.get("missing_pct"), "duplicates": p.get("duplicate_rows")}

    def stage_info(session, dash: BIDashboard, user: User, role: str) -> dict | None:
        """Which data the dashboard shows (raw or cleaned), what cleaning changed, and the matching dashboard."""
        ds = session.get(Dataset, dash.dataset_id)
        if ds is None:
            return None
        kind = data_stage(ds)
        out: dict = {"kind": kind, "data": facts(ds)}
        if kind != "raw":
            par = session.get(Dataset, ds.parent_id)
            others, want = ([par.id] if par else []), "raw data"
            if par:
                out["before"] = facts(par)
                out["steps"] = [s.get("step") for s in ds.transform or [] if isinstance(s, dict)]
                out["removed_columns"] = [c for c in (par.schema or {}) if c not in (ds.schema or {})]
                out["added_columns"] = [c for c in (ds.schema or {}) if c not in (par.schema or {})]
        else:
            kids = [k for k in session.scalars(select(Dataset).where(Dataset.parent_id == ds.id)) if data_stage(k) == "cleaned"]
            others, want = [k.id for k in kids], "cleaned data"
            if kids:
                out["after"] = facts(max(kids, key=lambda k: k.version))
        if others:
            rows = [x for x in session.scalars(select(BIDashboard).where(BIDashboard.dataset_id.in_(others))) if visible(x, user, role)]
            rows.sort(key=lambda x: (want in (x.tags or []), aware(x.updated_at)), reverse=True)
            if rows:
                out["counterpart"] = {"id": rows[0].id, "name": rows[0].name, "stage": "raw" if kind != "raw" else "cleaned"}
        return out

    def validated_spec(spec: dict, m) -> dict:
        try:
            return bi.Dashboard.from_dict(spec).validate(m).to_dict()
        except (QueryError, KeyError, ValueError, TypeError) as exc:
            raise bad_request(exc) from None

    def history_of(dash: BIDashboard) -> list[dict]:
        """Every kept version, oldest first, each with who made it and why (the last one is the current spec)."""
        return list(dash.history or []) or [{"version": dash.version, "spec": dash.spec, "by": dash.owner_id,
                                             "at": iso(dash.created_at), "note": "created"}]

    def push_version(dash: BIDashboard, spec: dict, user: User, note: str | None):
        hist = history_of(dash)
        dash.spec, dash.version = spec, dash.version + 1
        hist.append({"version": dash.version, "spec": spec, "by": user.id, "at": iso(utcnow()), "note": note})
        dash.history = hist[-_MAX_HISTORY:]

    @app.get("/api/workspaces/{ws_name}/autobi/dashboards")
    def bi_dashboards(ws_name: str, folder: str | None = None, q: str | None = None, owner: str | None = None,
                      sort: str = Query(default="modified", pattern="^(modified|name|created)$"),
                      user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        role = role_in(session, user, ws)
        rows = [x for x in session.scalars(select(BIDashboard).where(BIDashboard.workspace_id == ws.id)) if visible(x, user, role)]
        if folder == "mine":
            rows = [x for x in rows if x.owner_id == user.id]
        elif folder == "shared":
            rows = [x for x in rows if user.id in (x.shared_with or []) and x.owner_id != user.id]
        elif folder == "team":
            rows = [x for x in rows if x.access == "workspace"]
        elif folder == "favorites":
            rows = [x for x in rows if user.id in (x.starred_by or [])]
        elif folder and folder != "all":
            rows = [x for x in rows if x.folder == folder]
        if owner:
            rows = [x for x in rows if x.owner_id == owner]
        if q:
            ql = q.lower()
            rows = [x for x in rows if ql in x.name.lower() or ql in (x.description or "").lower()
                    or any(ql in t.lower() for t in (x.tags or []))]
        key = {"modified": lambda x: aware(x.updated_at), "created": lambda x: aware(x.created_at), "name": lambda x: x.name.lower()}[sort]
        rows.sort(key=key, reverse=sort != "name")
        return [card(session, x, user, role) for x in rows]

    @app.get("/api/workspaces/{ws_name}/autobi/folders")
    def bi_folders(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        role = role_in(session, user, ws)
        rows = [x for x in session.scalars(select(BIDashboard).where(BIDashboard.workspace_id == ws.id)) if visible(x, user, role)]
        named = [f.name for f in session.scalars(select(BIFolder).where(BIFolder.workspace_id == ws.id).order_by(BIFolder.name))]
        named += sorted({x.folder for x in rows if x.folder and x.folder not in named})
        owners = {}
        for x in rows:
            owners.setdefault(x.owner_id, person(session, x.owner_id))
        return {"system": [{"id": "all", "name": "All Dashboards", "count": len(rows)},
                           {"id": "mine", "name": "My Dashboards", "count": sum(x.owner_id == user.id for x in rows)},
                           {"id": "shared", "name": "Shared with Me",
                            "count": sum(user.id in (x.shared_with or []) and x.owner_id != user.id for x in rows)},
                           {"id": "team", "name": "Team Dashboards", "count": sum(x.access == "workspace" for x in rows)},
                           {"id": "favorites", "name": "Favorites", "count": sum(user.id in (x.starred_by or []) for x in rows)}],
                "folders": [{"id": n, "name": n, "count": sum(x.folder == n for x in rows)} for n in named],
                "owners": [{"id": k, **(v or {})} for k, v in owners.items()]}

    @app.post("/api/workspaces/{ws_name}/autobi/folders", status_code=201)
    def bi_folder_new(ws_name: str, body: FolderIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        name = body.name.strip()
        if name.lower() in ("all", "mine", "shared", "team", "favorites"):
            raise AuthError(422, f"{name!r} is a built-in view")
        if session.scalar(select(BIFolder).where(BIFolder.workspace_id == ws.id, BIFolder.name == name)):
            raise AuthError(409, "A folder with that name exists")
        session.add(BIFolder(workspace_id=ws.id, name=name, created_by=user.id))
        audit(session, who(user), "autobi.folder.created", workspace=ws.name, target=name)
        session.commit()
        return {"name": name}

    @app.post("/api/workspaces/{ws_name}/autobi/dashboards", status_code=201)
    def bi_dashboard_new(ws_name: str, body: DashboardIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        ds, df, m = data(session, ws, body.dataset_id)
        if body.spec:
            spec = validated_spec({**body.spec, "name": body.name}, m)
        else:
            dash, _ = bi.auto_dashboard(df, model=m, name=body.name)
            spec = dash.to_dict()
        row = BIDashboard(workspace_id=ws.id, dataset_id=ds.id, name=body.name, description=body.description or spec.get("description"),
                          folder=body.folder or None, tags=[t[:40] for t in body.tags], spec=spec, owner_id=user.id, access=body.access)
        view = bi.render(bi.Dashboard.from_dict(spec), df, m, with_insights=False)
        row.snapshot, row.last_refreshed_at = snapshot(view), utcnow()
        session.add(row)
        session.flush()
        audit(session, who(user), "autobi.dashboard.created", workspace=ws.name, target=body.name,
              details={"id": row.id, "dataset": f"{ds.name}:v{ds.version}", "tiles": len(spec["tiles"]), "generated": not body.spec})
        session.commit()
        return card(session, row, user, "data_scientist")

    @app.post("/api/workspaces/{ws_name}/autobi/dashboards/raw-and-cleaned", status_code=201)
    def bi_raw_and_cleaned(ws_name: str, body: RawCleanIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Clean a dataset with the default pipeline and build two dashboards: one on the raw data, one on the cleaned data.

        Given a cleaned version, it uses that and its raw parent. A cleaning run already saved for the raw version is
        reused, and so are dashboards already built this way for the pair.
        """
        ws = workspace(session, ws_name)
        role = authorize(session, user, ws, "data_scientist") or role_in(session, user, ws)
        src = ds_row(session, ws, body.dataset_id)
        report, stale = None, None
        steps = dashboard_cleaning_steps()
        own = data_stage(src) == "cleaned" and src.parent_id and not (src.source or "").startswith("autoclean:")
        if own:                                     # a version the user cleaned themselves: use it as it is
            raw, clean = ds_row(session, ws, src.parent_id), src
        else:
            raw = ds_row(session, ws, src.parent_id) if data_stage(src) == "cleaned" and src.parent_id else src
            tag = f"autoclean:{raw.name}:v{raw.version}"
            clean = session.scalar(select(Dataset).where(Dataset.workspace_id == ws.id, Dataset.parent_id == raw.id,
                                                         Dataset.source == tag).order_by(Dataset.version.desc()))
            if clean is not None and [x.get("step") for x in (clean.transform or [])] != [x["step"] for x in steps]:
                stale, clean = clean, None          # cleaned with an older pipeline: clean again
            if clean is None:
                from mlpilot.core import Pipeline
                _, df_raw, _ = data(session, ws, raw.id)
                try:
                    pipe = Pipeline(steps, verbose=False)
                    out = pipe.fit_transform(df_raw)
                except Exception as exc:
                    raise AuthError(422, f"Cleaning failed: {type(exc).__name__}: {exc}"[:500]) from None
                report = [{k: r.get(k) for k in ("step", "rows_in", "rows_out", "nulls_in", "nulls_out", "added", "removed")}
                          for r in (pipe.report_.to_dict().get("steps", []) if pipe.report_ else [])]
                clean = d.save_dataset(session, ws, user, out, raw.name, source=tag, project_id=raw.project_id,
                                       parent=raw, transform=steps)
                audit(session, who(user), "dataset.cleaned", workspace=ws.name, target=f"{clean.name}:v{clean.version}",
                      details={"from": f"{raw.name}:v{raw.version}", "steps": [x["step"] for x in steps]})
        base = (body.name or "").strip() or pretty_name(raw.name)
        made, created, moved = {}, [], []

        def describe(kind: str, ds: Dataset) -> str:
            return (f"The data as uploaded ({ds.name} v{ds.version}): {ds.rows:,} rows, {ds.columns} columns, before any cleaning."
                    if kind == "raw" else
                    f"The data after automated cleaning ({ds.name} v{ds.version}, from v{raw.version}): {ds.rows:,} rows, "
                    f"{ds.columns} columns. Missing values filled, duplicates removed, misspelt categories corrected, text and numbers "
                    "repaired, extreme outliers capped.")

        def move(x: BIDashboard, kind: str, ds: Dataset, old: Dataset | None, df, m) -> None:
            """Point a dashboard at a newer version of its data. Its layout stays if it still fits the data (else it
            is laid out afresh); the previous layout is kept as a version to restore."""
            x.dataset_id, x.description = ds.id, describe(kind, ds)
            spec = {**(x.spec or {}), "description": x.description}
            try:
                view = bi.render(bi.Dashboard.from_dict(spec), df, m, with_insights=False)
            except (QueryError, KeyError, ValueError):
                fresh, _ = bi.auto_dashboard(df, model=m, name=x.name)
                spec = {**fresh.to_dict(), "name": x.name, "description": x.description}
                view = bi.render(bi.Dashboard.from_dict(spec), df, m, with_insights=False)
            frm = f"{old.name} v{old.version}" if old is not None else "an earlier version"
            push_version(x, spec, user, f"moved to {ds.name} v{ds.version} (from {frm})")
            x.snapshot = snapshot(view)
            x.updated_at = x.last_refreshed_at = utcnow()
            audit(session, who(user), "autobi.dashboard.updated", workspace=ws.name, target=x.name,
                  details={"id": x.id, "dataset": f"{ds.name}:v{ds.version}",
                           "from": f"{old.name}:v{old.version}" if old is not None else None})

        if stale is not None:                       # move the cleaned dashboards on the old version to the new one
            _, df_new, m_new = data(session, ws, clean.id)
            for x in session.scalars(select(BIDashboard).where(BIDashboard.dataset_id == stale.id)):
                if "cleaned data" in (x.tags or []):
                    move(x, "cleaned", clean, stale, df_new, m_new)
            session.flush()
        for kind, ds in (("raw", raw), ("cleaned", clean)):
            tagname = f"{kind} data"
            title = f"{base}: {'Raw' if kind == 'raw' else 'Cleaned'} data"
            have = [x for x in session.scalars(select(BIDashboard).where(BIDashboard.dataset_id == ds.id))
                    if tagname in (x.tags or []) and visible(x, user, role)]
            if have:
                made[kind] = max(have, key=lambda x: aware(x.updated_at))
                continue
            # A new upload of the same data (a new version of the dataset): carry the dashboards made for an earlier
            # version forward instead of adding another pair next to them. Only ones this user may edit, and only
            # when no other name was asked for.
            earlier = [(x, o) for x, o in session.execute(
                           select(BIDashboard, Dataset).join(Dataset, Dataset.id == BIDashboard.dataset_id)
                           .where(BIDashboard.workspace_id == ws.id, Dataset.workspace_id == ws.id,
                                  Dataset.name == ds.name, Dataset.version < ds.version)).all()
                       if tagname in (x.tags or []) and visible(x, user, role) and can_edit(x, user, role)
                       and (not (body.name or "").strip() or x.name == title[:150])]
            if earlier:
                x, old = max(earlier, key=lambda p: (p[1].version, aware(p[0].updated_at)))
                _, df, m = data(session, ws, ds.id)
                move(x, kind, ds, old, df, m)
                session.flush()
                made[kind] = x
                moved.append(kind)
                continue
            _, df, m = data(session, ws, ds.id)
            dash, _ = bi.auto_dashboard(df, model=m, name=title)
            spec = dash.to_dict()
            desc = describe(kind, ds)
            row = BIDashboard(workspace_id=ws.id, dataset_id=ds.id, name=title[:150], description=desc, folder=body.folder or None,
                              tags=[tagname], spec={**spec, "name": title[:150], "description": desc}, owner_id=user.id, access=body.access)
            view = bi.render(bi.Dashboard.from_dict(row.spec), df, m, with_insights=False)
            row.snapshot, row.last_refreshed_at = snapshot(view), utcnow()
            session.add(row)
            session.flush()
            audit(session, who(user), "autobi.dashboard.created", workspace=ws.name, target=row.name,
                  details={"id": row.id, "dataset": f"{ds.name}:v{ds.version}", "tiles": len(spec["tiles"]), "generated": True, "stage": kind})
            made[kind] = row
            created.append(kind)
        session.commit()
        return {"raw": card(session, made["raw"], user, role), "cleaned": card(session, made["cleaned"], user, role),
                "created": created, "moved": moved, "before": facts(raw), "after": facts(clean), "report": report}

    @app.get("/api/autobi/dashboards/{dash_id}")
    def bi_dashboard(dash_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, role = get_dash(session, dash_id, user)
        _, df, m = data(session, ws, dash.dataset_id)
        try:
            view = bi.render(bi.Dashboard.from_dict(dash.spec), df, m)
        except (QueryError, KeyError, ValueError) as exc:
            view = {"error": str(exc)}
        return {**card(session, dash, user, role), "spec": dash.spec, "view": view, "fields": m.describe(),
                "data_stage": stage_info(session, dash, user, role),
                "kpis": [k.__dict__ for k in m.kpis], "currency": m.currency, "suggestions": bi.suggestions_for(m)}

    @app.post("/api/autobi/dashboards/{dash_id}/view")
    def bi_dashboard_view(dash_id: str, body: dict, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, _ = get_dash(session, dash_id, user)
        _, df, m = data(session, ws, dash.dataset_id)
        try:
            return bi.render(bi.Dashboard.from_dict(dash.spec), df, m, filters=body.get("filters"))
        except (QueryError, KeyError, ValueError) as exc:
            raise bad_request(exc) from None

    @app.patch("/api/autobi/dashboards/{dash_id}")
    def bi_dashboard_patch(dash_id: str, body: DashboardPatch, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, role = get_dash(session, dash_id, user, edit=True)
        changed = []
        if body.spec is not None:
            _, df, m = data(session, ws, dash.dataset_id)
            spec = validated_spec({**body.spec, "name": body.name or dash.name}, m)
            if spec != dash.spec:
                push_version(dash, spec, user, body.note)
                dash.snapshot = snapshot(bi.render(bi.Dashboard.from_dict(spec), df, m, with_insights=False))
                changed.append("spec")
        for f in ("name", "description", "folder", "tags", "access", "auto_refresh_minutes"):
            v = getattr(body, f)
            if v is not None and v != getattr(dash, f):
                if f in ("access",) and dash.owner_id != user.id and ROLES.get(role, 0) < ROLES["admin"]:
                    raise AuthError(403, "Only the owner or an admin can change who can see a dashboard")
                setattr(dash, f, (v or None) if f in ("folder", "auto_refresh_minutes") else v)
                changed.append(f)
        if body.name and dash.spec.get("name") != body.name:
            dash.spec = {**dash.spec, "name": body.name}
        if body.shared_with is not None:
            if dash.owner_id != user.id and ROLES.get(role, 0) < ROLES["admin"]:
                raise AuthError(403, "Only the owner or an admin can share a dashboard")
            ids = []
            for ref in body.shared_with:
                u = session.scalar(select(User).where((User.email == ref) | (User.subject == ref) | (User.id == ref)))
                if u is None:
                    raise AuthError(404, f"No user {ref!r}")
                ids.append(u.id)
            dash.shared_with = sorted(set(ids))
            changed.append("shared_with")
            audit(session, who(user), "autobi.dashboard.shared", workspace=ws.name, target=dash.name,
                  details={"id": dash.id, "with": body.shared_with, "access": dash.access})
        if changed:
            dash.updated_at = utcnow()
            audit(session, who(user), "autobi.dashboard.updated", workspace=ws.name, target=dash.name,
                  details={"id": dash.id, "changed": changed, "version": dash.version, "note": body.note})
        session.commit()
        return card(session, dash, user, role)

    @app.post("/api/autobi/dashboards/{dash_id}/tiles", status_code=201)
    def bi_dashboard_tile(dash_id: str, body: TileIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, role = get_dash(session, dash_id, user, edit=True)
        _, df, m = data(session, ws, dash.dataset_id)
        d0 = bi.Dashboard.from_dict(dash.spec)
        try:
            tid = d0.add_tile(body.chart, m, body.index)
        except (QueryError, KeyError, ValueError) as exc:
            raise bad_request(exc) from None
        push_version(dash, d0.to_dict(), user, f"added {body.chart.get('title', 'a chart')}"[:300])
        dash.updated_at = utcnow()
        audit(session, who(user), "autobi.dashboard.tile_added", workspace=ws.name, target=dash.name,
              details={"id": dash.id, "tile": tid, "title": d0.tile(tid)["title"], "version": dash.version})
        session.commit()
        return {"tile_id": tid, "version": dash.version}

    @app.post("/api/autobi/dashboards/{dash_id}/star")
    def bi_dashboard_star(dash_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, _, _ = get_dash(session, dash_id, user)
        s = set(dash.starred_by or [])
        s.symmetric_difference_update({user.id})
        dash.starred_by = sorted(s)
        session.commit()
        return {"starred": user.id in s}

    @app.post("/api/autobi/dashboards/{dash_id}/duplicate", status_code=201)
    def bi_dashboard_dup(dash_id: str, body: DuplicateIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, _ = get_dash(session, dash_id, user)
        authorize(session, user, ws, "data_scientist")
        name = body.name or f"Copy of {dash.name}"[:150]
        row = BIDashboard(workspace_id=ws.id, dataset_id=dash.dataset_id, name=name, description=dash.description,
                          folder=body.folder if body.folder is not None else dash.folder, tags=list(dash.tags or []),
                          spec={**copy.deepcopy(dash.spec), "name": name}, owner_id=user.id, access="workspace",
                          snapshot=dash.snapshot, last_refreshed_at=dash.last_refreshed_at)
        session.add(row)
        session.flush()
        audit(session, who(user), "autobi.dashboard.duplicated", workspace=ws.name, target=name, details={"from": dash.id, "id": row.id})
        session.commit()
        return card(session, row, user, "data_scientist")

    @app.delete("/api/autobi/dashboards/{dash_id}")
    def bi_dashboard_delete(dash_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, role = get_dash(session, dash_id, user)
        if dash.owner_id != user.id and ROLES.get(role, 0) < ROLES["admin"]:
            raise AuthError(403, "Only the owner or an admin can delete a dashboard")
        audit(session, who(user), "autobi.dashboard.deleted", workspace=ws.name, target=dash.name, details={"id": dash.id})
        session.delete(dash)
        session.commit()
        return {"deleted": dash_id}

    @app.get("/api/autobi/dashboards/{dash_id}/versions")
    def bi_dashboard_versions(dash_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, _, _ = get_dash(session, dash_id, user)
        return [{"version": h["version"], "current": h["version"] == dash.version, "at": h.get("at"),
                 "tiles": len((h.get("spec") or {}).get("tiles", [])), "by": person(session, h.get("by")), "note": h.get("note")}
                for h in reversed(history_of(dash))]

    @app.post("/api/autobi/dashboards/{dash_id}/restore")
    def bi_dashboard_restore(dash_id: str, body: RestoreIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, role = get_dash(session, dash_id, user, edit=True)
        old = next((h for h in history_of(dash) if h["version"] == body.version), None)
        if old is None:
            raise AuthError(404, f"No saved version {body.version}")
        _, df, m = data(session, ws, dash.dataset_id)
        spec = validated_spec(old["spec"], m)
        push_version(dash, spec, user, f"restored version {body.version}")
        dash.updated_at = utcnow()
        audit(session, who(user), "autobi.dashboard.restored", workspace=ws.name, target=dash.name,
              details={"id": dash.id, "from_version": body.version, "version": dash.version})
        session.commit()
        return card(session, dash, user, role)

    @app.post("/api/autobi/dashboards/{dash_id}/rebuild")
    def bi_dashboard_rebuild(dash_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Lay the dashboard out again with the current automatic design: KPIs and charts picked afresh from the data.

        The name, description, default filters and alert rules stay; the old layout is kept as a version to restore.
        """
        dash, ws, role = get_dash(session, dash_id, user, edit=True)
        _, df, m = data(session, ws, dash.dataset_id)
        fresh, _ = bi.auto_dashboard(df, model=m, name=dash.name)
        old = dash.spec or {}
        kpi_ids = {k.id for k in m.kpis}
        spec = {**fresh.to_dict(), "name": dash.name, "description": old.get("description") or dash.description or "",
                "filters": old.get("filters") or fresh.filters, "alerts": [a for a in old.get("alerts") or [] if a.get("kpi") in kpi_ids]}
        try:
            spec = bi.Dashboard.from_dict(spec).validate(m).to_dict()
        except (QueryError, KeyError, ValueError, TypeError):     # old default filters no longer fit the data
            spec = validated_spec({**spec, "filters": fresh.filters}, m)
        push_version(dash, spec, user, "rebuilt with the automatic layout")
        dash.snapshot = snapshot(bi.render(bi.Dashboard.from_dict(spec), df, m, with_insights=False))
        dash.updated_at = dash.last_refreshed_at = utcnow()
        audit(session, who(user), "autobi.dashboard.rebuilt", workspace=ws.name, target=dash.name,
              details={"id": dash.id, "version": dash.version, "tiles": len(spec["tiles"]), "kpis": len(spec["kpis"])})
        session.commit()
        return card(session, dash, user, role)

    def refresh(session, dash: BIDashboard, ws: Workspace, actor: str) -> dict:
        _, df, m = data(session, ws, dash.dataset_id)
        d0 = bi.Dashboard.from_dict(dash.spec)
        view = bi.render(d0, df, m, with_insights=False)
        dash.snapshot, dash.last_refreshed_at = snapshot(view), utcnow()
        for a in view["alerts"]:                        # AutoMonitor: an alert per tripped rule (once per day)
            title = f"AutoBI: {a['message']}"[:300]
            since = utcnow() - dt.timedelta(days=1)
            dup = session.scalar(select(Alert).where(Alert.workspace_id == ws.id, Alert.title == title, Alert.created_at >= since))
            if dup is None:
                session.add(Alert(workspace_id=ws.id, severity=a["rule"].get("severity", "medium"), category="other", title=title,
                                  entity=dash.name[:150], details={"dashboard": dash.id, "kpi": a["kpi"], "value": a["value"], "rule": a["rule"]}))
        audit(session, actor, "autobi.dashboard.refreshed", workspace=ws.name, target=dash.name,
              details={"id": dash.id, "alerts": len(view["alerts"])})
        return view

    @app.post("/api/autobi/dashboards/{dash_id}/refresh")
    def bi_dashboard_refresh(dash_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        dash, ws, _ = get_dash(session, dash_id, user)
        view = refresh(session, dash, ws, who(user))
        session.commit()
        return {"refreshed_at": iso(dash.last_refreshed_at), "alerts": view["alerts"], "kpis": view["kpis"]}

    # ---- reports -------------------------------------------------------------------------------------------
    @app.get("/api/workspaces/{ws_name}/autobi/templates")
    def bi_templates(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        return [{"id": k, **v} for k, v in bi.TEMPLATES.items()] + [{"id": "model", "name": "Model performance",
                                                                     "description": "A registered model's metrics, confusion matrix, ROC and drift.",
                                                                     "questions": []}]

    def report_row(session, r: BIReport, user: User) -> dict:
        ds = session.get(Dataset, r.dataset_id)
        nxt = _next_fire(r.cron, aware(r.last_run_at or r.created_at)) if r.cron and r.enabled else None
        c = r.content or {}
        return {"id": r.id, "name": r.name, "kind": r.kind, "source": r.source, "template": r.template, "prompt": r.prompt,
                "dataset": {"id": ds.id, "name": ds.name, "version": ds.version} if ds else None, "dashboard_id": r.dashboard_id,
                "generated_by": "AI" if r.source == "ai" else ("You" if r.created_by == user.id else (person(session, r.created_by) or {}).get("name")),
                "created_by": person(session, r.created_by), "cron": r.cron, "schedule": schedule_label(r.cron) or "Manual",
                "enabled": r.enabled, "recipients": r.recipients or [], "deliveries": r.deliveries or [], "status": r.status, "error": r.error, "runs": r.runs,
                "last_run_at": iso(r.last_run_at), "next_run_at": iso(nxt), "created_at": iso(r.created_at),
                "sections": len(c.get("sections", [])), "insights": len(c.get("insights", [])),
                "summary_source": (c.get("summary") or {}).get("source")}

    def check_cron(cron: str | None) -> str | None:
        if not cron:
            return None
        cron = SCHEDULES.get(cron, cron)
        if _next_fire(cron, utcnow()) is None:
            raise AuthError(422, f"Can't read the schedule {cron!r}: use daily, weekly, monthly or a cron expression")
        return cron

    def run_report(session, r: BIReport, actor: str) -> None:
        ws = session.get(Workspace, r.workspace_id)
        r.status, r.error = "running", None
        try:
            if r.template == "model":
                raise ValueError("Model performance reports are generated from the model page")
            _, df, m = data(session, ws, r.dataset_id)
            dash = bi.Dashboard.from_dict(session.get(BIDashboard, r.dashboard_id).spec) if r.dashboard_id and session.get(
                BIDashboard, r.dashboard_id) else None
            content = bi.generate_report(df, m, dashboard=dash, template=r.template, prompt=r.prompt, title=r.name,
                                         filters=r.filters or None)
            r.content, r.status = content, "ready"
        except Exception as exc:  # noqa: BLE001 - a failed run is recorded on the report
            r.status, r.error = "failed", f"{type(exc).__name__}: {exc}"[:2000]
        r.runs, r.last_run_at = (r.runs or 0) + 1, utcnow()
        audit(session, actor, "autobi.report.generated", workspace=ws.name, target=r.name,
              details={"id": r.id, "status": r.status, "source": r.source, "template": r.template,
                       "summary": ((r.content or {}).get("summary") or {}).get("source")})
        if actor == "scheduler" and r.status == "ready" and r.recipients:
            deliver_report(session, r, ws, actor)

    def deliver_report(session, r: BIReport, ws, actor: str) -> list[dict]:
        from ..delivery import deliver
        results = deliver(r.content or {}, list(r.recipients or []), report_id=r.id)
        r.deliveries = results
        audit(session, actor, "autobi.report.delivered", workspace=ws.name, target=r.name,
              details={"id": r.id, "sent": sum(x["ok"] for x in results), "failed": [x["to"] for x in results if not x["ok"]]})
        return results

    @app.get("/api/workspaces/{ws_name}/autobi/reports")
    def bi_reports(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = session.scalars(select(BIReport).where(BIReport.workspace_id == ws.id).order_by(BIReport.created_at.desc())).all()
        out = [report_row(session, r, user) for r in rows]
        week = utcnow() - dt.timedelta(days=7)
        return {"reports": out, "stats": {"total": len(out), "ai": sum(r.source == "ai" for r in rows),
                                          "scheduled": sum(bool(r.cron) and r.enabled for r in rows),
                                          "this_week": sum(bool(r.last_run_at) and aware(r.last_run_at) >= week for r in rows),
                                          "failed": sum(r.status == "failed" for r in rows)}}

    @app.post("/api/workspaces/{ws_name}/autobi/reports", status_code=201)
    def bi_report_new(ws_name: str, body: ReportIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        from ..permissions import check as check_permission
        check_permission(session, user, ws, "reports.manage")
        dataset_id = body.dataset_id
        if body.dashboard_id:
            dash, _, _ = get_dash(session, body.dashboard_id, user)
            if dash.workspace_id != ws.id:
                raise AuthError(404, "Dashboard not found")
            dataset_id = dataset_id or dash.dataset_id
        if not dataset_id:
            raise AuthError(422, "Pick a dataset or a dashboard")
        ds = ds_row(session, ws, dataset_id)
        if body.template and body.template not in bi.TEMPLATES:
            raise AuthError(422, f"Unknown template {body.template!r}; use one of {sorted(bi.TEMPLATES)}")
        source = "ai" if body.prompt else ("dashboard" if body.dashboard_id and not body.template else "template")
        name = body.name or (bi.TEMPLATES[body.template]["name"] if body.template else (body.prompt or "")[:80] or "Report")
        r = BIReport(workspace_id=ws.id, dataset_id=ds.id, dashboard_id=body.dashboard_id, name=name[:200],
                     kind=body.template or ("custom" if body.prompt else "dashboard"), source=source, template=body.template,
                     prompt=body.prompt, filters=body.filters or {}, cron=check_cron(body.cron), recipients=body.recipients,
                     created_by=user.id)
        session.add(r)
        session.flush()
        run_report(session, r, who(user))
        session.commit()
        return report_row(session, r, user)

    def get_report(session, rid: str, user: User, minimum: str = "viewer") -> tuple:
        r = session.get(BIReport, rid)
        if r is None:
            raise AuthError(404, "Report not found")
        ws = session.get(Workspace, r.workspace_id)
        authorize(session, user, ws, minimum)
        return r, ws

    @app.get("/api/autobi/reports/{rid}")
    def bi_report(rid: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        r, _ = get_report(session, rid, user)
        return {**report_row(session, r, user), "content": r.content}

    @app.patch("/api/autobi/reports/{rid}")
    def bi_report_patch(rid: str, body: ReportPatch, user: User = Depends(current_user), session=Depends(db, scope="function")):
        r, ws = get_report(session, rid, user, "data_scientist")
        if body.name is not None:
            r.name = body.name
        if body.cron is not None:
            r.cron = check_cron(body.cron) if body.cron else None
        if body.enabled is not None:
            r.enabled = body.enabled
        if body.recipients is not None:
            r.recipients = body.recipients
        audit(session, who(user), "autobi.report.updated", workspace=ws.name, target=r.name,
              details={"id": r.id, "cron": r.cron, "enabled": r.enabled})
        session.commit()
        return report_row(session, r, user)

    @app.post("/api/autobi/reports/{rid}/run")
    def bi_report_run(rid: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        r, _ = get_report(session, rid, user, "data_scientist")
        run_report(session, r, who(user))
        session.commit()
        return report_row(session, r, user)

    @app.post("/api/autobi/reports/{rid}/deliver")
    def bi_report_deliver(rid: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Send the report to its recipients now (email with the PDF, WhatsApp summary)."""
        r, ws = get_report(session, rid, user, "data_scientist")
        from ..permissions import check as check_permission
        check_permission(session, user, ws, "reports.manage")
        if not r.recipients:
            raise AuthError(422, "Add recipients first (email addresses or whatsapp:+91...)")
        if not r.content:
            run_report(session, r, who(user))
            if r.status != "ready":
                raise AuthError(409, f"The report couldn't be generated: {r.error}")
        results = deliver_report(session, r, ws, who(user))
        session.commit()
        return {"deliveries": results}

    @app.delete("/api/autobi/reports/{rid}")
    def bi_report_delete(rid: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        r, ws = get_report(session, rid, user, "data_scientist")
        if r.created_by != user.id and ROLES.get(authorize(session, user, ws, "viewer"), 0) < ROLES["approver"]:
            raise AuthError(403, "Only the report's author or an approver can delete it")
        audit(session, who(user), "autobi.report.deleted", workspace=ws.name, target=r.name, details={"id": r.id})
        session.delete(r)
        session.commit()
        return {"deleted": rid}

    @app.get("/api/autobi/reports/{rid}/export")
    def bi_report_export(rid: str, format: str = Query(default="html", pattern="^(html|xlsx|pdf|json)$"),
                         user: User = Depends(current_user), session=Depends(db, scope="function")):
        r, ws = get_report(session, rid, user)
        from ..permissions import denied
        if denied(session, user, ws, "data.export"):        # summaries: everyone, unless a custom role takes it away
            raise AuthError(403, "Your role doesn't allow exporting (data.export)")
        if not r.content:
            raise AuthError(409, "This report hasn't been generated" + (f": {r.error}" if r.error else ""))
        try:
            body, media, ext = bi.export(r.content, format)
        except RuntimeError as exc:
            raise AuthError(501, str(exc)) from None
        audit(session, who(user), "autobi.report.exported", workspace=ws.name, target=r.name, details={"id": r.id, "format": format})
        session.commit()
        safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in r.name).strip().replace(" ", "_")[:80] or "report"
        return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{safe}.{ext}"',
                                                         "X-Content-Type-Options": "nosniff",
                                                         **({"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'"}
                                                            if ext == "html" else {})})

    def run_due_reports(ws_id: str | None = None) -> list[str]:
        """Run every scheduled report that is due; refresh dashboards whose auto-refresh interval has passed."""
        now = utcnow()
        done = []
        with Session() as s:
            q = select(BIReport).where(BIReport.enabled.is_(True), BIReport.cron.is_not(None))
            if ws_id:
                q = q.where(BIReport.workspace_id == ws_id)
            for r in s.scalars(q).all():
                nxt = _next_fire(r.cron, aware(r.last_run_at or r.created_at))
                if nxt is not None and nxt <= now:
                    run_report(s, r, "scheduler")
                    done.append(r.id)
            qd = select(BIDashboard).where(BIDashboard.auto_refresh_minutes.is_not(None), BIDashboard.auto_refresh_minutes > 0)
            if ws_id:
                qd = qd.where(BIDashboard.workspace_id == ws_id)
            for dash in s.scalars(qd).all():
                last = aware(dash.last_refreshed_at or dash.created_at)
                if last + dt.timedelta(minutes=dash.auto_refresh_minutes) <= now:
                    try:
                        refresh(s, dash, s.get(Workspace, dash.workspace_id), "scheduler")
                        done.append(dash.id)
                    except Exception:  # noqa: BLE001 - a dataset that's gone: skip, keep going
                        pass
            s.commit()
        return done

    d.run_due_reports = run_due_reports
    if not hasattr(d, "tick_hooks"):
        d.tick_hooks = []
    d.tick_hooks.append(run_due_reports)

    @app.post("/api/workspaces/{ws_name}/autobi/reports/run-due")
    def bi_reports_due(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "approver")
        ws_id = ws.id
        session.close()
        return {"ran": run_due_reports(ws_id)}

    # ---- model performance --------------------------------------------------------------------------------
    @app.get("/api/workspaces/{ws_name}/autobi/models")
    def bi_models(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id)
                               .order_by(ModelVersion.model_name, ModelVersion.version.desc())).all()
        seen, out = set(), []
        for mv in rows:
            if mv.model_name in seen:
                continue
            seen.add(mv.model_name)
            d = mv.details or {}
            out.append({"name": mv.model_name, "version": mv.version, "stage": mv.stage, "task": mv.task,
                        "has_details": any(d.get(k) for k in ("confusion_matrix", "roc_curve", "feature_importance"))})
        return out

    @app.get("/api/workspaces/{ws_name}/autobi/models/{model_name}")
    def bi_model_dashboard(ws_name: str, model_name: str, version: int | None = None, user: User = Depends(current_user),
                           session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        versions = session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name == model_name)
                                   .order_by(ModelVersion.version)).all()
        if not versions:
            raise AuthError(404, "Model not found")
        mv = next((v for v in versions if v.version == version), None) if version else versions[-1]
        if mv is None:
            raise AuthError(404, f"No version {version}")
        from .common import norm_metrics
        rep = session.scalar(select(DriftReportRow).where(DriftReportRow.workspace_id == ws.id, DriftReportRow.entity_name == model_name)
                             .order_by(DriftReportRow.created_at.desc()).limit(1))
        drift = None
        if rep is not None:
            drift = sorted([{"feature": f.get("feature") or f.get("name") or f.get("column"), "psi": float(f.get("psi") or 0)}
                            for f in (rep.features or []) if isinstance(f, dict)], key=lambda x: -x["psi"])
        out = bi.model_dashboard(model_name, mv.version, norm_metrics(mv.metrics), mv.details or {}, drift=drift,
                                 history=[{"version": v.version, "metrics": norm_metrics(v.metrics)} for v in versions])
        return {**out, "stage": mv.stage, "task": mv.task, "versions": [v.version for v in versions],
                "drift_report_at": iso(rep.created_at) if rep else None}
