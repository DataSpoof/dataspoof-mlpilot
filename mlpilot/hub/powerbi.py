"""Power BI, Excel and other BI tools reading Hub datasets live.

* **OData v4 feed** ``https://<hub>/odata/<workspace>/``: every dataset in the workspace (its latest version) as
  an entity set, with ``$metadata``, ``$top``, ``$skip``, ``$select`` and server-side paging. In Power BI
  Desktop: Get data → OData feed → the URL → Basic, with any user name and a **read-only Hub API token** as the
  password (Settings → API tokens, scope "read"). Excel: Data → Get Data → From OData Feed, the same way.
* ``GET /api/workspaces/<ws>/powerbi.pbids``: a Power BI data-source file that opens Power BI on the feed.
* ``GET /api/datasets/<id>/export?format=xlsx|csv``: one dataset as an Excel workbook or CSV.

Everything here needs the ``data.export`` permission, and personal-data columns stay masked for people who
may not see them (``data.view_personal``).
"""

from __future__ import annotations

import base64
import io
import json
from xml.sax.saxutils import escape

import polars as pl
from fastapi import Depends, Query, Request
from fastapi.responses import JSONResponse, Response
from sqlalchemy import func, select

from .db import Dataset, User, Workspace

PAGE = 5000
EDM = {pl.Int8: "Edm.Int64", pl.Int16: "Edm.Int64", pl.Int32: "Edm.Int64", pl.Int64: "Edm.Int64", pl.UInt8: "Edm.Int64",
       pl.UInt16: "Edm.Int64", pl.UInt32: "Edm.Int64", pl.UInt64: "Edm.Int64", pl.Float32: "Edm.Double", pl.Float64: "Edm.Double",
       pl.Boolean: "Edm.Boolean", pl.Date: "Edm.Date"}


def _edm(dtype) -> str:
    if isinstance(dtype, pl.Datetime):
        return "Edm.DateTimeOffset"
    return EDM.get(dtype, EDM.get(type(dtype), "Edm.String"))


def _ident(name: str) -> str:
    """An OData-safe identifier for a dataset or column name."""
    import re
    out = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return out if out and not out[0].isdigit() else f"_{out}"


def add_powerbi_routes(app, d) -> None:
    db, current_user, workspace, authorize, Session = d.db, d.current_user, d.workspace, d.authorize, d.Session
    from .permissions import check as check_permission
    from .permissions import has
    from .privacy import mask_frame
    from .security import AuthError, enforce_token_limits, token_limits, user_from_api_token

    def bi_user(request: Request, session=Depends(db, scope="function")) -> User:
        """Bearer (any Hub credential) or Basic with an API token as the password (what Power BI and Excel send)."""
        header = request.headers.get("authorization", "")
        if header.lower().startswith("basic "):
            try:
                _, _, token = base64.b64decode(header[6:].strip()).decode("utf-8").partition(":")
            except Exception:  # noqa: BLE001
                token = ""
            if not token.startswith("ach_"):
                raise AuthError(401, "Use a Hub API token as the password")
            user = user_from_api_token(session, token)
            if user.active is False:
                raise AuthError(401, "This account has been deactivated")
            enforce_token_limits(request, token_limits())
            request.state.actor = user.email or user.subject
            return user
        if not header and not request.cookies.get("mlpilot_session"):
            raise AuthError(401, "Sign in with Basic authentication: any user name, a Hub API token as the password")
        return current_user(request, session)

    def latest(session, ws: Workspace) -> dict[str, Dataset]:
        sub = select(Dataset.name, func.max(Dataset.version).label("v")).where(Dataset.workspace_id == ws.id).group_by(Dataset.name).subquery()
        rows = session.scalars(select(Dataset).join(sub, (Dataset.name == sub.c.name) & (Dataset.version == sub.c.v))
                               .where(Dataset.workspace_id == ws.id)).all()
        return {_ident(r.name): r for r in rows}

    def visible(session, user: User, ws: Workspace, ds: Dataset, df: pl.DataFrame) -> pl.DataFrame:
        if ds.personal_data and not has(session, user, ws, "data.view_personal"):
            return mask_frame(df, ds.personal_data, ws.id)
        return df

    def guard(session, user: User, ws_name: str) -> Workspace:
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        check_permission(session, user, ws, "data.export")
        return ws

    def odata(body: dict) -> JSONResponse:
        return JSONResponse(body, headers={"OData-Version": "4.0"}, media_type="application/json;odata.metadata=minimal")

    @app.get("/odata/{ws_name}", include_in_schema=False)
    @app.get("/odata/{ws_name}/")
    def service_document(ws_name: str, request: Request, user: User = Depends(bi_user), session=Depends(db, scope="function")):
        ws = guard(session, user, ws_name)
        base = str(request.base_url).rstrip("/") + f"/odata/{ws.name}"
        return odata({"@odata.context": f"{base}/$metadata",
                      "value": [{"name": k, "kind": "EntitySet", "url": k, "title": ds.name} for k, ds in sorted(latest(session, ws).items())]})

    @app.get("/odata/{ws_name}/$metadata")
    def metadata(ws_name: str, user: User = Depends(bi_user), session=Depends(db, scope="function")):
        ws = guard(session, user, ws_name)
        types, sets = [], []
        for k, ds in sorted(latest(session, ws).items()):
            schema = d.load_frame(ds).head(0).schema
            props = "".join(f'<Property Name="{escape(_ident(c))}" Type="{_edm(t)}"/>' for c, t in schema.items())
            types.append(f'<EntityType Name="{k}"><Key><PropertyRef Name="_row"/></Key>'
                         f'<Property Name="_row" Type="Edm.Int64" Nullable="false"/>{props}</EntityType>')
            sets.append(f'<EntitySet Name="{k}" EntityType="MLPilot.{k}"/>')
        xml = ('<?xml version="1.0" encoding="utf-8"?><edmx:Edmx Version="4.0" xmlns:edmx="http://docs.oasis-open.org/odata/ns/edmx">'
               '<edmx:DataServices><Schema Namespace="MLPilot" xmlns="http://docs.oasis-open.org/odata/ns/edm">'
               + "".join(types) + '<EntityContainer Name="Container">' + "".join(sets) + "</EntityContainer></Schema>"
               "</edmx:DataServices></edmx:Edmx>")
        return Response(xml, media_type="application/xml", headers={"OData-Version": "4.0"})

    @app.get("/odata/{ws_name}/{entity}")
    def entity_set(ws_name: str, entity: str, request: Request, top: int | None = Query(default=None, alias="$top", ge=0),
                   skip: int = Query(default=0, alias="$skip", ge=0), select_: str | None = Query(default=None, alias="$select"),
                   user: User = Depends(bi_user), session=Depends(db, scope="function")):
        ws = guard(session, user, ws_name)
        ds = latest(session, ws).get(entity)
        if ds is None:
            raise AuthError(404, f"No dataset '{entity}' in workspace '{ws.name}'")
        df = visible(session, user, ws, ds, d.load_frame(ds))
        df = df.rename({c: _ident(c) for c in df.columns}).with_row_index("_row")
        if select_:
            cols = [c.strip() for c in select_.split(",") if c.strip()]
            unknown = [c for c in cols if c not in df.columns]
            if unknown:
                raise AuthError(400, f"Unknown column(s) in $select: {', '.join(unknown)}")
            df = df.select(["_row", *[c for c in cols if c != "_row"]])
        limit = min(top, PAGE) if top is not None else PAGE
        chunk = df.slice(skip, limit)
        body = {"@odata.context": str(request.base_url).rstrip("/") + f"/odata/{ws.name}/$metadata#{entity}",
                "value": json.loads(chunk.write_json())}
        remaining = (top - limit) if top is not None else None
        if skip + limit < df.height and (remaining is None or remaining > 0):
            q = f"$skip={skip + limit}" + (f"&$top={remaining}" if remaining is not None else "") + (f"&$select={select_}" if select_ else "")
            body["@odata.nextLink"] = str(request.base_url).rstrip("/") + f"/odata/{ws.name}/{entity}?{q}"
        from .security import audit
        if skip == 0:
            audit(session, user.email or user.subject, "dataset.read_by_bi_tool", workspace=ws.name, target=f"{ds.name}:v{ds.version}",
                  details={"rows": df.height})
            session.commit()
        return odata(body)

    @app.get("/api/workspaces/{ws_name}/powerbi.pbids")
    def pbids(ws_name: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = guard(session, user, ws_name)
        url = str(request.base_url).rstrip("/") + f"/odata/{ws.name}/"
        body = {"version": "0.1", "connections": [{"details": {"protocol": "odata", "address": {"url": url}}, "mode": "Import"}]}
        return Response(json.dumps(body, indent=2), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="mlpilot-{ws.name}.pbids"'})

    @app.get("/api/datasets/{dataset_id}/export")
    def export_dataset(dataset_id: str, format: str = Query(default="xlsx", pattern="^(xlsx|csv)$"),
                       user: User = Depends(current_user), session=Depends(db, scope="function")):
        ds = session.get(Dataset, dataset_id)
        if ds is None:
            raise AuthError(404, "Dataset not found")
        ws = session.get(Workspace, ds.workspace_id)
        guard(session, user, ws.name)
        df = visible(session, user, ws, ds, d.load_frame(ds))
        from .security import audit
        audit(session, user.email or user.subject, "dataset.exported", workspace=ws.name, target=f"{ds.name}:v{ds.version}",
              details={"format": format, "rows": df.height})
        session.commit()
        name = f"{ds.name}-v{ds.version}"
        if format == "csv":
            return Response(df.write_csv(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})
        return Response(to_xlsx(df, ds.name), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="{name}.xlsx"'})


def to_xlsx(df: pl.DataFrame, title: str) -> bytes:
    """A workbook with the data as a formatted Excel table (filters, frozen header, number formats)."""
    from openpyxl import Workbook
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo
    wb = Workbook()
    ws = wb.active
    ws.title = (title or "data")[:31]
    ws.append(df.columns)
    for row in df.iter_rows():
        ws.append([str(v) if isinstance(v, (list, dict)) else v for v in row])
    if df.height:
        ref = f"A1:{get_column_letter(max(1, df.width))}{df.height + 1}"
        t = Table(displayName="_".join(_ident(title).split()) or "Data", ref=ref)
        t.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(t)
    for j, (c, dtype) in enumerate(df.schema.items(), start=1):
        letter = get_column_letter(j)
        ws.column_dimensions[letter].width = min(40, max(10, len(str(c)) + 2))
        if dtype.is_numeric():
            fmt = "#,##0" if dtype.is_integer() else "#,##0.00"
            for cell in ws[letter][1:]:
                cell.number_format = fmt
    ws.freeze_panes = "A2"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


__all__ = ["add_powerbi_routes", "to_xlsx"]
