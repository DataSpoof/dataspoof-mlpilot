"""Data lake (zones, connectors, ingestion, quality) and data monitoring.

Datasets are the Hub's dataset versions. Uploaded ones live in the artifact store; datasets that are
too big to upload are *registered in place* (``POST .../lake/datasets``): ``mlpilot.bigdata`` opens the
URI, counts rows from file footers, measures the bytes and profiles a uniform sample, so a terabyte
table is catalogued without being copied. Ingestion and lake activity series come from metric
points on the ``lake`` entity (``ingested_bytes``, ``ingestions``, ``transformations``, ``reads``,
``writes``) that pipelines push, plus every dataset version created.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter, defaultdict

from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import Alert, AuditEntry, ComputeJob, Connector, Dataset, DriftReportRow, MetricPoint, User, utcnow
from ..security import AuthError, audit
from .common import aware, bucket, change_pct, day_keys, hour_keys, iso, mean, points, window

ZONES = ("bronze", "silver", "gold")
SOURCE_GROUPS = {"database": ("postgresql", "mysql", "sqlserver", "oracle", "redshift", "snowflake", "bigquery", "databricks", "duckdb"),
                 "file_storage": ("s3", "gcs", "azure_blob", "adls", "local", "hdfs", "sftp"),
                 "api": ("rest", "graphql", "salesforce", "http"),
                 "streaming": ("kafka", "kinesis", "pubsub", "eventhub"),
                 "business_apps": ("tally", "zoho_books", "sap_b1", "busy", "google_sheets"),
                 "external": ()}
DIM_KEYS = ("completeness", "validity", "uniqueness", "consistency")


class LakeDatasetIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    uri: str = Field(min_length=1, max_length=500)
    zone: str = Field(default="bronze", pattern="^(bronze|silver|gold)$")
    environment: str | None = Field(default="production", pattern="^(production|staging|dev)$")
    sample_rows: int = Field(default=50_000, ge=100, le=1_000_000)
    project_id: str | None = None


class DatasetMetaIn(BaseModel):
    zone: str | None = Field(default=None, pattern="^(bronze|silver|gold)$")
    environment: str | None = Field(default=None, pattern="^(production|staging|dev)$")
    status: str | None = Field(default=None, pattern="^(active|deprecated|archived)$")


class PullIn(BaseModel):
    dataset: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,99}$")
    entity: str | None = Field(default=None, max_length=100)     # Tally: vouchers|ledgers; Zoho: module; SAP: entity
    from_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    to_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    filter: str | None = Field(default=None, max_length=500)
    project_id: str | None = None


def business_source(c: Connector):
    """The ingestion source for a business-app connector, from its settings (credentials stay references)."""
    from ...ingestion import business_apps as b
    cfg = c.config or {}
    if c.kind == "tally":
        return b.TallySource(cfg.get("url", "http://localhost:9000"), company=cfg.get("company"))
    if c.kind == "zoho_books":
        return b.ZohoBooksSource(cfg["organization_id"], client_id=cfg["client_id"], client_secret=cfg["client_secret"],
                                 refresh_token=cfg["refresh_token"], dc=cfg.get("dc", "in"))
    if c.kind == "sap_b1":
        return b.SAPB1Source(cfg["url"], cfg["company_db"], cfg["username"], password=cfg["password"],
                             verify=cfg.get("ca_bundle") or cfg.get("verify", True))
    if c.kind == "google_sheets":
        return b.GoogleSheetsSource(cfg["sheet"], worksheet=cfg.get("worksheet"), service_account=cfg.get("service_account"))
    if c.kind == "busy":
        return b.BusySource()
    raise AuthError(422, f"'{c.kind}' isn't a business-app connector")


def pull_business(c: Connector, body: PullIn):
    import polars as pl
    src = business_source(c)
    cfg = c.config or {}
    if c.kind == "tally":
        if (body.entity or "vouchers") == "ledgers":
            return src.ledgers()
        if not (body.from_date and body.to_date):
            raise AuthError(422, "Tally vouchers need from_date and to_date")
        return src.vouchers(body.from_date, body.to_date)
    if c.kind == "zoho_books":
        return src.read(body.entity or "invoices")
    if c.kind == "sap_b1":
        return src.read(body.entity or "Invoices", filter=body.filter)
    if c.kind == "google_sheets":
        return src.read()
    if c.kind == "busy":
        if cfg.get("url"):
            if not body.filter:
                raise AuthError(422, "Busy on SQL Server: pass the SELECT query as 'filter'")
            return src.from_sql(cfg["url"], body.filter)
        if cfg.get("export_path"):
            return src.from_export(cfg["export_path"])
        raise AuthError(422, "Busy needs 'url' (SQL Server edition) or 'export_path' (an exported report) in its settings")
    return pl.DataFrame()


class ConnectorIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.\- ]{0,99}$")
    kind: str = Field(min_length=2, max_length=30)
    config: dict = {}


def latest_datasets(session, ws_id: str) -> list[Dataset]:
    rows = list(session.scalars(select(Dataset).where(Dataset.workspace_id == ws_id).order_by(Dataset.name, Dataset.version)))
    last: dict = {}
    for r in rows:
        last[r.name] = r
    return list(last.values())


def _dims(ds: Dataset) -> dict:
    return ((ds.quality or {}).get("dimensions") or {})


def _secretless(config: dict) -> dict:
    """Refuse credentials in plain text: anything secret-looking must be a secret reference."""
    from ...secretstore import SCHEMES
    for k, v in config.items():
        if any(s in k.lower() for s in ("password", "secret", "token", "key")) and isinstance(v, str) and not v.startswith(SCHEMES):
            raise AuthError(422, f"'{k}' looks like a credential: store it in a secret manager and pass a reference "
                                 "(vault://, aws-sm://, env://, file://)")
    return config


def test_connector(c: Connector) -> tuple[str, str]:
    """Really try the connection where we can; ``unverified`` when there's no client for the kind."""
    from ...secretstore import resolve
    cfg = c.config or {}
    try:
        if c.kind in SOURCE_GROUPS["business_apps"]:
            src = business_source(c)
            if c.kind == "tally":
                return ("connected", "Tally answered") if src.ping() else ("error", "Tally didn't answer as a Tally server")
            if c.kind == "zoho_books":
                src.token()
                return "connected", "token refreshed"
            if c.kind == "google_sheets":
                return "connected", f"{src.read().height} rows readable"
            if c.kind == "sap_b1":
                src.read(cfg.get("test_entity", "Items"), filter=None, max_rows=1)
                return "connected", "Service Layer login and read succeeded"
            return "unverified", "Busy is read from exports or SQL Server when pulled"
        if c.kind in SOURCE_GROUPS["file_storage"] and cfg.get("uri"):
            from ...bigdata.storage import Storage
            opts = {k: resolve(v) if isinstance(v, str) else v for k, v in (cfg.get("storage_options") or {}).items()}
            st = Storage(cfg["uri"], **opts)
            st.fs.ls(st.root)
            return "connected", "listing succeeded"
        if cfg.get("url") and c.kind in SOURCE_GROUPS["database"]:
            from sqlalchemy import create_engine, text
            eng = create_engine(resolve(cfg["url"]))
            with eng.connect() as conn:
                conn.execute(text("SELECT 1"))
            return "connected", "SELECT 1 succeeded"
        if c.kind == "kafka" and cfg.get("bootstrap_servers"):
            from confluent_kafka.admin import AdminClient   # type: ignore[import-not-found]
            AdminClient({"bootstrap.servers": cfg["bootstrap_servers"]}).list_topics(timeout=5)
            return "connected", "broker reachable"
        if cfg.get("url", "").startswith(("http://", "https://")):
            import urllib.request
            with urllib.request.urlopen(cfg["url"], timeout=5):    # noqa: S310 - an operator-configured endpoint
                return "connected", "endpoint reachable"
    except ImportError as exc:
        return "unverified", f"client not installed: {exc.name}"
    except Exception as exc:  # noqa: BLE001
        return "error", f"{type(exc).__name__}: {exc}"[:300]
    return "unverified", "no connection settings to test"


def add_lake_routes(app, d):
    db, current_user, workspace, authorize, ip = d.db, d.current_user, d.workspace, d.authorize, d.ip

    @app.get("/api/workspaces/{ws_name}/console/lake")
    def lake_overview(ws_name: str, days: int = 7, zone: str | None = None, fmt: str | None = None, status: str | None = None,
                      user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        all_versions = list(session.scalars(select(Dataset).where(Dataset.workspace_id == ws.id)))
        latest = latest_datasets(session, ws.id)
        before = {}
        for v in sorted(all_versions, key=lambda v: v.version):
            if aware(v.created_at) < start:
                before[v.name] = v
        conns = list(session.scalars(select(Connector).where(Connector.workspace_id == ws.id).order_by(Connector.created_at)))
        etl = list(session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id, ComputeJob.kind.in_(("etl", "batch")),
                                                            ComputeJob.created_at >= start)))
        finished = [j for j in etl if j.status in ("completed", "failed")]
        volume = sum(x.size_bytes or 0 for x in latest)
        volume_before = sum(x.size_bytes or 0 for x in before.values())
        q_now = mean(x.quality_score for x in latest)
        q_before = mean(x.quality_score for x in before.values())
        governed = [x for x in latest if x.zone and x.quality_score is not None]
        governed_before = [x for x in before.values() if x.zone and x.quality_score is not None]

        zones = {z: {"bytes": 0, "datasets": 0} for z in (*ZONES, "other")}
        for x in latest:
            z = x.zone if x.zone in ZONES else "other"
            zones[z]["bytes"] += x.size_bytes or 0
            zones[z]["datasets"] += 1
        groups: Counter = Counter()
        for c in conns:
            g = next((k for k, kinds in SOURCE_GROUPS.items() if c.kind in kinds), "external")
            groups[g] += 1

        keys = day_keys(days, now)
        lake_pts = points(session, ws.id, "lake", ("ingested_bytes",), start)
        ingest = [v or 0.0 for v in bucket(lake_pts, keys, agg="sum")]
        for v in all_versions:
            if aware(v.created_at) >= start and not v.external:
                k = aware(v.created_at).strftime("%Y-%m-%d")
                if k in keys:
                    ingest[keys.index(k)] += v.size_bytes or 0
        hkeys = hour_keys(24, now)
        act_pts = points(session, ws.id, "lake", ("ingestions", "transformations", "reads", "writes"), now.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=47))
        h_now = [p for p in act_pts if aware(p.ts) >= now - dt.timedelta(hours=24)]
        h_prev = [p for p in act_pts if p not in h_now]
        activity: dict = {"hours": hkeys, "series": [round(sum(x or 0 for x in vals), 1) for vals in
                                               zip(*[bucket(h_now, hkeys, by="hour", agg="sum", name=n)
                                                     for n in ("ingestions", "transformations", "reads", "writes")])],
                    "totals": {}}
        for n in ("ingestions", "transformations", "reads", "writes"):
            cur = sum(p.value for p in h_now if p.name == n)
            old = sum(p.value for p in h_prev if p.name == n)
            activity["totals"][n] = {"value": cur, "change": change_pct(cur, old)}

        dims = {k: mean(_dims(x).get(k) for x in latest) for k in DIM_KEYS}
        fresh = [x for x in latest if (now - aware(x.created_at)).days < 7]
        dims["timeliness"] = round(len(fresh) / len(latest) * 100, 1) if latest else None

        rows = []
        for x in sorted(latest, key=lambda x: aware(x.created_at), reverse=True):
            if zone and (x.zone or "") != zone or fmt and (x.format or "parquet") != fmt or status and (x.status or "active") != status:
                continue
            rows.append({"id": x.id, "name": x.name, "version": x.version, "zone": x.zone, "format": x.format or "parquet",
                         "size_bytes": x.size_bytes, "rows": x.rows, "columns": x.columns, "quality": x.quality_score,
                         "updated_at": iso(x.created_at), "status": x.status or "active", "external": bool(x.external),
                         "environment": x.environment, "source": x.source})
        acts = list(session.scalars(select(AuditEntry).where(AuditEntry.workspace == ws.name,
                                                             AuditEntry.action.like("dataset%") | AuditEntry.action.like("lake%")
                                                             | AuditEntry.action.like("connector%") | AuditEntry.action.like("job%")
                                                             | AuditEntry.action.like("studio%"))
                                    .order_by(AuditEntry.id.desc()).limit(8)))
        alerts = list(session.scalars(select(Alert).where(Alert.workspace_id == ws.id, Alert.category.in_(("data_quality", "pipeline")))
                                      .order_by(Alert.created_at.desc()).limit(5)))
        recent = [{"kind": "alert", "severity": a.severity, "text": a.title, "at": iso(a.created_at)} for a in alerts]
        recent += [{"kind": "activity", "action": a.action, "text": _describe(a), "at": iso(a.ts)} for a in acts]
        recent.sort(key=lambda r: r["at"] or "", reverse=True)
        return {
            "period_days": days,
            "kpis": {"datasets": len(latest), "datasets_change": change_pct(len(latest), len(before)),
                     "volume_bytes": volume, "volume_change": change_pct(volume, volume_before),
                     "sources": len(conns), "sources_new": sum(1 for c in conns if aware(c.created_at) >= start),
                     "active_ingestions": sum(1 for j in etl if j.status == "running"),
                     "healthy_jobs_pct": round(sum(1 for j in finished if j.status == "completed") / len(finished) * 100, 1) if finished else None,
                     "quality": round(q_now, 1) if q_now is not None else None,
                     "quality_change_pp": round(q_now - q_before, 1) if q_now is not None and q_before is not None else None,
                     "governed": len(governed), "governed_change": change_pct(len(governed), len(governed_before))},
            "zones": zones,
            "sources": dict(groups),
            "ingestion": {"days": keys, "bytes": ingest, "total": sum(ingest)},
            "quality": {"overall": round(q_now, 1) if q_now is not None else None,
                        "change_pp": round(q_now - q_before, 1) if q_now is not None and q_before is not None else None,
                        "dimensions": {k: round(v, 1) if v is not None else None for k, v in dims.items()}},
            "datasets": rows,
            "connectors": [{"id": c.id, "name": c.name, "kind": c.kind, "status": c.status, "last_checked_at": iso(c.last_checked_at)}
                           for c in conns],
            "activity": activity,
            "recent": recent[:8],
        }

    @app.post("/api/workspaces/{ws_name}/lake/datasets", status_code=201)
    def register_lake_dataset(ws_name: str, body: LakeDatasetIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Catalogue a dataset where it lives (any size): rows from footers, bytes, sampled profile."""
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        from ...bigdata import open_dataset
        from ..platform import _summaries
        try:
            bds = open_dataset(body.uri)
        except Exception as exc:  # noqa: BLE001
            raise AuthError(422, f"Couldn't open {body.uri}: {exc}") from None
        if not bds.files:
            raise AuthError(422, f"No files found at {body.uri}")
        fp = bds.fingerprint()
        latest = session.scalar(select(Dataset).where(Dataset.workspace_id == ws.id, Dataset.name == body.name)
                                .order_by(Dataset.version.desc()).limit(1))
        if latest is not None and latest.fingerprint == fp:
            return {"id": latest.id, "name": latest.name, "version": latest.version, "unchanged": True}
        rows = bds.count_rows() if bds.tabular_files else len(bds.files)
        sample = bds.sample(body.sample_rows) if bds.tabular_files else None
        info = _summaries(sample) if sample is not None and sample.height else {
            "schema": {}, "profile": {}, "quality": {}, "quality_score": None, "domain": {}}
        fmts = bds.formats
        fmt = max(fmts, key=lambda k: fmts[k]) if fmts else None
        ds = Dataset(workspace_id=ws.id, project_id=body.project_id, name=body.name, version=(latest.version + 1) if latest else 1,
                     source=body.uri, rows=int(rows or 0), columns=len(info["schema"]), schema=info["schema"], profile=info["profile"],
                     quality=info["quality"], quality_score=info["quality_score"], domain=info["domain"], fingerprint=fp,
                     artifact_uri=body.uri, size_bytes=int(bds.total_bytes), zone=body.zone, format=fmt, external=True,
                     status="active", environment=body.environment, created_by=user.id,
                     personal_data=info.get("personal_data") or {})
        session.add(ds)
        session.flush()
        audit(session, user.email or user.subject, "lake.dataset_registered", workspace=ws.name, target=f"{ds.name}:v{ds.version}",
              details={"uri": body.uri, "rows": ds.rows, "bytes": ds.size_bytes, "zone": ds.zone})
        return {"id": ds.id, "name": ds.name, "version": ds.version, "rows": ds.rows, "size_bytes": ds.size_bytes,
                "quality": ds.quality_score}

    @app.patch("/api/datasets/{dataset_id}/meta")
    def set_dataset_meta(dataset_id: str, body: DatasetMetaIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ds = session.get(Dataset, dataset_id)
        if ds is None:
            raise AuthError(404, "Dataset not found")
        from ..db import Workspace
        ws = session.get(Workspace, ds.workspace_id)
        authorize(session, user, ws, "data_scientist")
        changes = {k: v for k, v in body.model_dump().items() if v is not None}
        for k, v in changes.items():
            setattr(ds, k, v)
        audit(session, user.email or user.subject, "dataset.meta_changed", workspace=ws.name, target=f"{ds.name}:v{ds.version}",
              details=changes)
        return {"id": ds.id, **changes}

    @app.get("/api/workspaces/{ws_name}/connectors")
    def list_connectors(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        return [{"id": c.id, "name": c.name, "kind": c.kind, "config": c.config, "status": c.status,
                 "last_checked_at": iso(c.last_checked_at), "created_at": iso(c.created_at)}
                for c in session.scalars(select(Connector).where(Connector.workspace_id == ws.id).order_by(Connector.name))]

    @app.post("/api/workspaces/{ws_name}/connectors", status_code=201)
    def add_connector(ws_name: str, body: ConnectorIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "admin")
        c = Connector(workspace_id=ws.id, name=body.name, kind=body.kind.lower(), config=_secretless(body.config),
                      created_by=user.id)
        c.status, note = test_connector(c)
        c.last_checked_at = utcnow()
        session.add(c)
        session.flush()
        audit(session, user.email or user.subject, "connector.added", workspace=ws.name, target=c.name,
              details={"kind": c.kind, "status": c.status, "note": note})
        return {"id": c.id, "status": c.status, "note": note}

    @app.post("/api/connectors/{connector_id}/test")
    def retest_connector(connector_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        c = session.get(Connector, connector_id)
        if c is None:
            raise AuthError(404, "Connector not found")
        from ..db import Workspace
        ws = session.get(Workspace, c.workspace_id)
        authorize(session, user, ws, "data_scientist")
        c.status, note = test_connector(c)
        c.last_checked_at = utcnow()
        audit(session, user.email or user.subject, "connector.tested", workspace=ws.name, target=c.name, details={"status": c.status})
        return {"id": c.id, "status": c.status, "note": note}

    @app.post("/api/connectors/{connector_id}/pull", status_code=201)
    def pull_connector(connector_id: str, body: PullIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Read from a business app (Tally, Zoho Books, SAP B1, Busy, Google Sheets) into a new dataset version."""
        c = session.get(Connector, connector_id)
        if c is None:
            raise AuthError(404, "Connector not found")
        from ..db import Workspace
        from ..permissions import check as check_permission
        ws = session.get(Workspace, c.workspace_id)
        authorize(session, user, ws, "data_scientist")
        check_permission(session, user, ws, "data.upload")
        if c.kind not in SOURCE_GROUPS["business_apps"]:
            raise AuthError(422, "Pull works for business-app connectors (tally, zoho_books, sap_b1, busy, google_sheets)")
        try:
            df = pull_business(c, body)
        except AuthError:
            raise
        except Exception as exc:  # noqa: BLE001 - the source's own message, without secrets
            from ...redact import redact
            c.status = "error"
            raise AuthError(502, redact(f"{c.kind} read failed: {type(exc).__name__}: {exc}")[:400]) from None
        if not df.height:
            raise AuthError(422, f"{c.name} returned no rows")
        ds = d.save_dataset(session, ws, user, df, body.dataset, source=f"{c.kind}:{c.name}:{body.entity or ''}".rstrip(":"),
                            project_id=body.project_id)
        c.status, c.last_checked_at = "connected", utcnow()
        audit(session, user.email or user.subject, "connector.pulled", workspace=ws.name, target=c.name,
              details={"dataset": f"{ds.name}:v{ds.version}", "rows": ds.rows, "entity": body.entity})
        return {"dataset_id": ds.id, "name": ds.name, "version": ds.version, "rows": ds.rows, "columns": ds.columns}

    @app.post("/api/workspaces/{ws_name}/lake/metrics", status_code=202)
    def push_lake_metrics(ws_name: str, body: dict, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Pipelines report lake activity: ``{"points": [{"entity": "lake" | "dataset:<name>", "name", "value", "ts"?}]}``."""
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        n = 0
        for p in (body.get("points") or [])[:10_000]:
            ent = str(p.get("entity") or "lake")
            if not (ent == "lake" or ent.startswith(("dataset:", "model:"))):
                continue
            session.add(MetricPoint(workspace_id=ws.id, entity=ent[:120], name=str(p["name"])[:60], value=float(p["value"]),
                                    ts=dt.datetime.fromisoformat(p["ts"]) if p.get("ts") else utcnow()))
            n += 1
        return {"accepted": n}

    # ── data monitoring ─────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/data-monitoring")
    def data_monitoring(ws_name: str, days: int = 7, feature: str | None = None, dataset: str | None = None,
                        user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        latest = [x for x in latest_datasets(session, ws.id) if x.quality_score is not None]
        reports = list(session.scalars(select(DriftReportRow).where(DriftReportRow.workspace_id == ws.id,
                                                                    DriftReportRow.entity_kind == "dataset")
                                       .order_by(DriftReportRow.created_at)))
        last_rep: dict = {}
        for r in reports:
            last_rep[r.entity_name] = r
        keys = day_keys(days, now)
        rec_pts = points(session, ws.id, "dataset:*", ("records", "freshness_s"), prev)
        by_ds: dict = defaultdict(list)
        for p in rec_pts:
            by_ds[p.entity.split(":", 1)[1]].append(p)
        monitored: list[dict] = []
        for x in latest:
            rp = by_ds.get(x.name, [])
            recs = sum(p.value for p in rp if p.name == "records" and aware(p.ts) >= start)
            fr = [p.value for p in rp if p.name == "freshness_s"]
            freshness = fr[-1] if fr else (now - aware(x.created_at)).total_seconds()
            rep = last_rep.get(x.name)
            psi = rep.psi if rep else None
            at_risk = (x.quality_score or 100) < 93.5 or (psi or 0) >= 0.25
            monitored.append({"id": x.id, "name": x.name, "environment": x.environment or "production",
                              "records": int(recs) if recs else x.rows, "quality": x.quality_score, "psi": psi,
                              "freshness_s": round(freshness), "status": "at_risk" if at_risk else "healthy",
                              "zone": x.zone})
        rec_cur = sum(p.value for p in rec_pts if p.name == "records" and aware(p.ts) >= start)
        rec_prev = sum(p.value for p in rec_pts if p.name == "records" and aware(p.ts) < start)
        today = now.strftime("%Y-%m-%d")
        rec_today = sum(p.value for p in rec_pts if p.name == "records" and aware(p.ts).strftime("%Y-%m-%d") == today)
        reported = [m for m in monitored if any(p.name == "freshness_s" for p in by_ds.get(m["name"], []))]
        fresh_cur = mean(m["freshness_s"] for m in (reported or monitored))      # like with like across periods
        fresh_prev_vals = [p.value for p in rec_pts if p.name == "freshness_s" and aware(p.ts) < start]
        if not reported:
            fresh_prev_vals = []
        dims = {k: mean(_dims(x).get(k) for x in latest) for k in DIM_KEYS}
        dims["timeliness"] = round(sum(1 for m in monitored if m["freshness_s"] <= 300) / len(monitored) * 100, 1) if monitored else None
        q_now = mean(x.quality_score for x in latest)
        prev_versions = [v for v in session.scalars(select(Dataset).where(Dataset.workspace_id == ws.id, Dataset.created_at < start))
                         if v.quality_score is not None]
        q_prev = mean(v.quality_score for v in prev_versions)
        # drift overview: number of features by level, per day (from the reports made that day)
        lv = {"none": [0] * days, "moderate": [0] * days, "high": [0] * days}
        for r in reports:
            k = aware(r.created_at).strftime("%Y-%m-%d")
            if k in keys:
                for f in r.features or []:
                    lvl = f.get("level", "none")
                    lv["high" if lvl == "high" else "moderate" if lvl == "moderate" else "none"][keys.index(k)] += 1
        feats = []
        for r in last_rep.values():
            prev_r = [o for o in reports if o.entity_name == r.entity_name and o.id != r.id]
            prev_map = {f["feature"]: f["psi"] for f in (prev_r[-1].features if prev_r else [])}
            for f in r.features or []:
                feats.append({**{k: f.get(k) for k in ("feature", "psi", "level", "hist")}, "dataset": r.entity_name,
                              "change": change_pct(f.get("psi"), prev_map.get(f["feature"]))})
        feats.sort(key=lambda f: -(f["psi"] or 0))
        dist = None
        target_rep = last_rep.get(dataset) if dataset else (max(last_rep.values(), key=lambda r: r.psi) if last_rep else None)
        if target_rep is not None:
            fsel = next((f for f in target_rep.features if f["feature"] == feature), None) if feature else None
            fsel = fsel or (max(target_rep.features, key=lambda f: f.get("psi") or 0) if target_rep.features else None)
            if fsel:
                dist = {"dataset": target_rep.entity_name, "feature": fsel["feature"], "labels": fsel.get("labels"), "hist": fsel.get("hist"),
                        "reference": fsel.get("reference"), "current": fsel.get("current"), "psi": fsel.get("psi"),
                        "level": fsel.get("level"), "features": [f["feature"] for f in target_rep.features]}
        issues: dict = defaultdict(lambda: {"count": 0, "affected": 0})
        total_rows = sum(x.rows or 0 for x in latest) or 1
        for x in latest:
            for i in (x.quality or {}).get("issues") or []:
                key = i.get("check") or "other"
                issues[key]["count"] += 1
                issues[key]["affected"] += int(i.get("affected") or 0)
        issue_rows = sorted(({"check": k, "count": v["count"], "affected": v["affected"],
                              "pct": round(v["affected"] / total_rows * 100, 2)} for k, v in issues.items()),
                            key=lambda r: -r["affected"])[:6]
        alerts = list(session.scalars(select(Alert).where(Alert.workspace_id == ws.id,
                                                          Alert.category.in_(("data_quality", "data_drift", "pipeline")))
                                      .order_by(Alert.created_at.desc()).limit(6)))
        anomalies = sum(1 for a in alerts if not a.acknowledged and a.severity in ("critical", "high"))
        drifted_now = sum(1 for r in last_rep.values() if r.level != "none")
        drifted_prev = len({r.entity_name for r in reports if aware(r.created_at) < start and r.level != "none"})
        return {
            "period_days": days,
            "kpis": {"monitored": len(monitored),
                     "monitored_change": change_pct(len(monitored), len({v.name for v in prev_versions})),
                     "healthy": sum(1 for m in monitored if m["status"] == "healthy"),
                     "at_risk": sum(1 for m in monitored if m["status"] == "at_risk"), "anomalies": anomalies,
                     "drift_detected": drifted_now, "drift_change": change_pct(drifted_now, drifted_prev),
                     "freshness_s": round(fresh_cur) if fresh_cur is not None else None,
                     "freshness_change": change_pct(fresh_cur, mean(fresh_prev_vals)),
                     "records": int(rec_cur), "records_change": change_pct(rec_cur, rec_prev)},
            "quality": {"overall": round(q_now, 1) if q_now is not None else None,
                        "change_pp": round(q_now - q_prev, 1) if q_now is not None and q_prev is not None else None,
                        "dimensions": {k: round(v, 1) if v is not None else None for k, v in dims.items()}},
            "drift_overview": {"days": keys, **lv},
            "freshness_volume": {"freshness_s": round(fresh_cur) if fresh_cur is not None else None,
                                 "today_records": int(rec_today), "volume_records": int(rec_cur),
                                 "volume_change": change_pct(rec_cur, rec_prev),
                                 "days": keys, "series": [v or 0 for v in bucket([p for p in rec_pts if p.name == "records"], keys, agg="sum")]},
            "distribution": dist,
            "top_features": feats[:6],
            "issues": issue_rows,
            "datasets": monitored,
            "alerts": [{"id": a.id, "severity": a.severity, "title": a.title, "at": iso(a.created_at)} for a in alerts],
        }


def _describe(a: AuditEntry) -> str:
    target = a.target or ""
    verbs = {"lake.dataset_registered": "Dataset registered", "dataset.created": "Dataset version created",
             "dataset.uploaded": "Dataset uploaded", "studio.saved": "Transformation completed",
             "connector.added": "Connector added", "connector.tested": "Connector tested", "dataset.meta_changed": "Dataset updated",
             "job.batch_submitted": "Batch job submitted", "job.completed": "Job completed", "job.failed": "Job failed"}
    return f"{verbs.get(a.action, a.action.replace('_', ' ').replace('.', ': '))}: {target}".strip(": ")
