"""Data Science Workspace: notebooks on real Jupyter kernels, a Python console, a SQL editor over the
workspace's datasets (DuckDB) and interactive EDA.

* Notebooks are stored as nbformat 4 JSON, import and export as ``.ipynb``. Kernels run only when the
  Hub has ``AC_HUB_NOTEBOOKS=1`` (see :mod:`mlpilot.hub.kernels`); notebooks can be edited either way.
* Inside a kernel, ``HubClient()`` is signed in as the user (a short-lived token, revoked when the
  kernel stops), so runs logged there land in the workspace's experiments, tagged with the notebook.
* SQL runs in an in-memory DuckDB with only the datasets the query names loaded, then external file
  and network access switched off, so a query can't read the Hub's disk.
"""

from __future__ import annotations

import io
import os
import re
import threading
import time
from pathlib import Path

import polars as pl
from fastapi import Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import ApiToken, Dataset, Notebook, Project, Run, User, Workspace, utcnow
from ..security import AuthError, audit, create_token, hash_token
from .common import iso, person

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")
SQL_LIMIT = 10_000
STARTUP = """\
import os as _os
try:
    from mlpilot.hub.client import HubClient as _HC
    hub = _HC()
    ws = _os.environ.get("AC_HUB_WORKSPACE")
except Exception:
    pass
try:
    get_ipython().run_line_magic("matplotlib", "inline")
except Exception:
    pass
"""


class NotebookIn(BaseModel):
    name: str = Field(min_length=1, max_length=150)
    project_id: str | None = None
    experiment: str | None = Field(default=None, max_length=100)
    dataset_id: str | None = None                  # starter cells that load this dataset
    content: dict | None = None                    # an .ipynb to import


class NotebookSave(BaseModel):
    content: dict
    name: str | None = Field(default=None, min_length=1, max_length=150)
    experiment: str | None = Field(default=None, max_length=100)


class ExecIn(BaseModel):
    code: str = Field(max_length=1_000_000)


class CompleteIn(BaseModel):
    code: str = Field(max_length=200_000)
    cursor: int = Field(ge=0)


class KernelIn(BaseModel):
    key: str = Field(min_length=1, max_length=64)        # a notebook id, or "console"


class SqlIn(BaseModel):
    query: str = Field(min_length=1, max_length=100_000)
    limit: int = Field(default=1000, ge=1, le=SQL_LIMIT)


def _cell(kind: str, source: str) -> dict:
    c: dict = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def blank_notebook(name: str, dataset: Dataset | None, experiment: str | None) -> dict:
    cells = [_cell("markdown", f"# {name}\n\nRuns logged here go to the experiment **{experiment or name}** in this workspace."),
             _cell("code", "import os\nimport polars as pl\nimport mlpilot\nfrom mlpilot.hub.client import HubClient\n\n"
                           "hub = HubClient()                      # signed in as you\nws = os.environ[\"AC_HUB_WORKSPACE\"]")]
    if dataset is not None:
        cells += [_cell("code", f"df = hub.dataset(ws, {dataset.name!r})  # v{dataset.version}, {dataset.rows:,} rows\ndf.head()"),
                  _cell("code", "mlpilot.profile(df)")]
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "MLPilot (Python)", "language": "python"},
                         "language_info": {"name": "python"}, "mlpilot": {"experiment": experiment or name}}}


def _check_nb(content: dict) -> dict:
    if not isinstance(content, dict) or not isinstance(content.get("cells"), list):
        raise AuthError(422, "Not a notebook: it needs a 'cells' list (nbformat 4)")
    cells = []
    for c in content["cells"][:2000]:
        if not isinstance(c, dict) or c.get("cell_type") not in ("code", "markdown", "raw"):
            continue
        src = c.get("source", "")
        cell = {"cell_type": c["cell_type"], "metadata": c.get("metadata") or {}, "source": "".join(src) if isinstance(src, list) else str(src)}
        if c.get("id"):
            cell["id"] = str(c["id"])[:64]
        if c["cell_type"] == "code":
            cell["execution_count"] = c.get("execution_count")
            cell["outputs"] = c.get("outputs") or []
        cells.append(cell)
    return {"nbformat": 4, "nbformat_minor": content.get("nbformat_minor", 5), "cells": cells, "metadata": content.get("metadata") or {}}


def add_studio_routes(app, d):
    db, current_user, workspace, authorize, store, Session = d.db, d.current_user, d.workspace, d.authorize, d.store, d.Session
    from ..kernels import KernelPool, enabled
    pool = KernelPool()
    d.kernel_pool = pool
    root = Path(os.environ.get("AC_HUB_NOTEBOOK_DIR", "./hub-notebooks")).resolve()

    def nb_row(session, user, nb_id: str, minimum: str) -> tuple[Notebook, Workspace]:
        nb = session.get(Notebook, nb_id)
        if nb is None:
            raise AuthError(404, "Notebook not found")
        ws = session.get(Workspace, nb.workspace_id)
        authorize(session, user, ws, minimum)
        return nb, ws

    def nb_json(session, nb: Notebook, content: bool = False) -> dict:
        out = {"id": nb.id, "name": nb.name, "project_id": nb.project_id, "experiment": nb.experiment or nb.name,
               "cells": len((nb.content or {}).get("cells", [])), "created_by": person(session, nb.created_by),
               "updated_by": person(session, nb.updated_by), "created_at": iso(nb.created_at), "updated_at": iso(nb.updated_at)}
        if content:
            out["content"] = nb.content
        return out

    def frame(ds: Dataset, limit: int | None = None) -> pl.DataFrame:
        if ds.external:
            from ...bigdata import open_dataset
            return open_dataset(ds.artifact_uri).sample(limit or 200_000)
        df = pl.read_parquet(io.BytesIO(store.get(ds.artifact_uri)))
        return df.head(limit) if limit else df

    def latest_by_name(session, ws_id: str) -> dict:
        best: dict = {}
        for ds in session.scalars(select(Dataset).where(Dataset.workspace_id == ws_id)):
            if ds.name not in best or ds.version > best[ds.name].version:
                best[ds.name] = ds
        return best

    # ── notebooks ───────────────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/notebooks")
    def list_notebooks(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        rows = session.scalars(select(Notebook).where(Notebook.workspace_id == ws.id).order_by(Notebook.updated_at.desc()))
        live = {k.key: k for k in pool.list(user.id) if k.workspace == ws.name}
        return [{**nb_json(session, nb), "kernel": live[nb.id].to_dict() if nb.id in live else None} for nb in rows]

    @app.post("/api/workspaces/{ws_name}/notebooks", status_code=201)
    def create_notebook(ws_name: str, body: NotebookIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        if session.scalar(select(Notebook).where(Notebook.workspace_id == ws.id, Notebook.name == body.name)):
            raise AuthError(409, f"A notebook named {body.name!r} already exists")
        if body.project_id and session.get(Project, body.project_id) is None:
            raise AuthError(404, "Project not found")
        ds = session.get(Dataset, body.dataset_id) if body.dataset_id else None
        if body.dataset_id and (ds is None or ds.workspace_id != ws.id):
            raise AuthError(404, "Dataset not found")
        content = _check_nb(body.content) if body.content else blank_notebook(body.name, ds, body.experiment)
        nb = Notebook(workspace_id=ws.id, project_id=body.project_id, name=body.name, experiment=body.experiment,
                      content=content, created_by=user.id, updated_by=user.id)
        session.add(nb)
        session.flush()
        audit(session, user.email or user.subject, "notebook.created", workspace=ws.name, target=nb.name,
              details={"imported": bool(body.content), "cells": len(content["cells"])})
        return nb_json(session, nb, content=True)

    @app.get("/api/notebooks/{nb_id}")
    def get_notebook(nb_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        nb, ws = nb_row(session, user, nb_id, "viewer")
        k = pool.find(user.id, ws.name, nb.id)
        runs = [r for r in session.scalars(select(Run).where(Run.workspace_id == ws.id).order_by(Run.started_at.desc()).limit(500))
                if (r.tags or {}).get("notebook_id") == nb.id][:20]
        return {**nb_json(session, nb, content=True), "kernel": k.to_dict() if k else None, "kernels_enabled": enabled(),
                "runs": [{"id": r.id, "name": r.name, "experiment": r.experiment, "status": r.status, "metrics": r.metrics,
                          "started_at": iso(r.started_at)} for r in runs]}

    @app.put("/api/notebooks/{nb_id}")
    def save_notebook(nb_id: str, body: NotebookSave, user: User = Depends(current_user), session=Depends(db, scope="function")):
        nb, ws = nb_row(session, user, nb_id, "data_scientist")
        if body.name and body.name != nb.name:
            if session.scalar(select(Notebook).where(Notebook.workspace_id == ws.id, Notebook.name == body.name)):
                raise AuthError(409, f"A notebook named {body.name!r} already exists")
            nb.name = body.name
        if body.experiment is not None:
            nb.experiment = body.experiment or None
        nb.content = _check_nb(body.content)
        nb.updated_by, nb.updated_at = user.id, utcnow()
        return {"id": nb.id, "updated_at": iso(nb.updated_at)}

    @app.delete("/api/notebooks/{nb_id}", status_code=204)
    def delete_notebook(nb_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        nb, ws = nb_row(session, user, nb_id, "data_scientist")
        for k in pool.list():
            if k.key == nb.id:
                stop_kernel(session, k)
        audit(session, user.email or user.subject, "notebook.deleted", workspace=ws.name, target=nb.name)
        session.delete(nb)
        return Response(status_code=204)

    @app.get("/api/notebooks/{nb_id}/ipynb")
    def export_notebook(nb_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        nb, _ = nb_row(session, user, nb_id, "viewer")
        import json
        safe = re.sub(r"[^A-Za-z0-9_.\-]+", "_", nb.name)
        return Response(json.dumps(nb.content, indent=1), media_type="application/x-ipynb+json",
                        headers={"Content-Disposition": f'attachment; filename="{safe}.ipynb"'})

    # ── kernels ─────────────────────────────────────────────────────────────
    def stop_kernel(session, k):
        """Stop a kernel from inside a request: revoke its token in this request's transaction (a second
        connection would wait on this one's lock under SQLite), then shut the process down."""
        th = getattr(k, "token_hash", None)
        if th:
            t = session.scalar(select(ApiToken).where(ApiToken.token_hash == th))
            if t is not None:
                t.revoked = True
        k.on_close = None
        pool.stop(k.id)

    def require_enabled():
        if not enabled():
            raise AuthError(403, "Notebook kernels are off on this Hub. An operator turns them on with AC_HUB_NOTEBOOKS=1 "
                                 "(code then runs on the Hub machine, as the signed-in user's role allows).")

    def own_kernel(user, sid: str):
        k = pool.get(sid)
        if k is None or k.owner_id != user.id:
            raise AuthError(404, "Kernel not found (it may have stopped after being idle)")
        k.last_used = time.time()
        return k

    @app.post("/api/workspaces/{ws_name}/kernels", status_code=201)
    def start_kernel(ws_name: str, body: KernelIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        require_enabled()
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        from ..permissions import check as check_permission
        check_permission(session, user, ws, "notebooks.run")
        nb = None
        if body.key != "console":
            nb, _ = nb_row(session, user, body.key, "data_scientist")
        found = pool.find(user.id, ws.name, body.key)
        if found:
            return found.to_dict()
        token = create_token(session, user, f"kernel:{(nb.name if nb else 'console')[:80]}", days=1,
                             workspace=ws.name)       # the kernel's token reaches only this workspace
        session.commit()
        th = hash_token(token)
        base = os.environ.get("AC_HUB_INTERNAL_URL") or str(request.base_url).rstrip("/")
        env = {"AC_HUB_URL": base, "AC_HUB_TOKEN": token, "AC_HUB_WORKSPACE": ws.name, "MLPILOT_NOTEBOOK_ID": nb.id if nb else "",
               "MLPILOT_NOTEBOOK": nb.name if nb else "console", "MLPILOT_EXPERIMENT": (nb.experiment or nb.name) if nb else "console"}

        def revoke(_k):
            with Session() as s:
                t = s.scalar(select(ApiToken).where(ApiToken.token_hash == th))
                if t is not None:
                    t.revoked = True
                    s.commit()
        try:
            k = pool.start(user.id, ws.name, body.key, env, root / ws.name / (user.id[:12]), on_close=revoke, startup=STARTUP)
        except RuntimeError as exc:
            t = session.scalar(select(ApiToken).where(ApiToken.token_hash == th))
            if t is not None:
                t.revoked = True
            session.commit()
            raise AuthError(429, str(exc)) from None
        k.token_hash = th
        audit(session, user.email or user.subject, "kernel.started", workspace=ws.name, target=nb.name if nb else "console")
        return k.to_dict()

    @app.get("/api/kernels")
    def my_kernels(user: User = Depends(current_user)):
        return [k.to_dict() for k in pool.list(user.id)]

    @app.post("/api/kernels/{sid}/execute", status_code=202)
    def execute(sid: str, body: ExecIn, user: User = Depends(current_user)):
        k = own_kernel(user, sid)
        return k.submit(body.code).to_dict()

    @app.get("/api/kernels/{sid}/executions/{eid}")
    def execution(sid: str, eid: str, user: User = Depends(current_user)):
        k = own_kernel(user, sid)
        ex = k.executions.get(eid)
        if ex is None:
            raise AuthError(404, "Execution not found")
        return {**ex.to_dict(), "kernel_state": k.state}

    @app.post("/api/kernels/{sid}/complete")
    def complete(sid: str, body: CompleteIn, user: User = Depends(current_user)):
        return own_kernel(user, sid).complete(body.code, body.cursor)

    @app.post("/api/kernels/{sid}/{action}")
    def kernel_action(sid: str, action: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        k = own_kernel(user, sid)
        if action == "interrupt":
            k.interrupt()
        elif action == "restart":
            k.restart()
        elif action == "shutdown":
            stop_kernel(session, k)
            return {"id": sid, "state": "dead"}
        else:
            raise AuthError(404, "Unknown kernel action")
        return k.to_dict()

    # ── datasets for notebooks and SQL ──────────────────────────────────────
    @app.get("/api/datasets/{dataset_id}/download")
    def download_dataset(dataset_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ds = session.get(Dataset, dataset_id)
        if ds is None:
            raise AuthError(404, "Dataset not found")
        ws_ = session.get(Workspace, ds.workspace_id)
        authorize(session, user, ws_, "viewer")
        from ..permissions import check as check_permission
        from ..permissions import has
        check_permission(session, user, ws_, "data.export")
        if ds.external:
            buf = io.BytesIO()
            frame(ds).write_parquet(buf)
            blob = buf.getvalue()
        else:
            blob = store.get(ds.artifact_uri)
        if ds.personal_data and not has(session, user, ws_, "data.view_personal"):
            from ..privacy import mask_frame                       # personal data leaves masked
            buf = io.BytesIO()
            mask_frame(pl.read_parquet(io.BytesIO(blob)), ds.personal_data, ds.workspace_id).write_parquet(buf)
            blob = buf.getvalue()
        audit(session, user.email or user.subject, "dataset.downloaded", workspace=session.get(Workspace, ds.workspace_id).name,
              target=f"{ds.name}:v{ds.version}")
        return Response(blob, media_type="application/vnd.apache.parquet",
                        headers={"Content-Disposition": f'attachment; filename="{ds.name}-v{ds.version}.parquet"'})

    @app.get("/api/workspaces/{ws_name}/sql/tables")
    def sql_tables(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        return [{"name": n, "dataset_id": ds.id, "version": ds.version, "rows": ds.rows, "external": bool(ds.external),
                 "columns": [{"name": c, "type": t} for c, t in (ds.schema or {}).items()]}
                for n, ds in sorted(latest_by_name(session, ws.id).items())]

    @app.post("/api/workspaces/{ws_name}/sql")
    def run_sql(ws_name: str, body: SqlIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        import duckdb
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        tables = latest_by_name(session, ws.id)
        q = body.query.strip().rstrip(";")
        named = {m.group(0).lower() for m in _IDENT.finditer(q)}
        used = {n: ds for n, ds in tables.items() if n.lower() in named or f'"{n.lower()}"' in q.lower()}
        con = duckdb.connect(":memory:")
        try:
            for n, ds in used.items():
                con.register(n, frame(ds).to_arrow())
            con.execute("SET enable_external_access = false")
            con.execute("SET lock_configuration = true")
            t0 = time.time()
            timer = threading.Timer(float(os.environ.get("AC_HUB_SQL_TIMEOUT", "60")), con.interrupt)
            timer.start()
            try:
                rel = con.sql(q)
                if rel is None:
                    return {"columns": [], "rows": [], "row_count": 0, "seconds": round(time.time() - t0, 3), "truncated": False}
                out = rel.limit(body.limit + 1).pl()
            except Exception as exc:  # noqa: BLE001 - a SQL error is the user's to fix
                raise AuthError(422, str(exc).split("\n")[0][:500]) from None
            finally:
                timer.cancel()
        finally:
            con.close()
        truncated = out.height > body.limit
        out = out.head(body.limit)
        audit(session, user.email or user.subject, "sql.query", workspace=ws.name, target=",".join(sorted(used)) or None,
              details={"rows": out.height, "chars": len(q)})
        return {"columns": [{"name": c, "type": str(t)} for c, t in out.schema.items()],
                "rows": [[_jsonable(v) for v in r] for r in out.rows()], "row_count": out.height, "truncated": truncated,
                "seconds": round(time.time() - t0, 3), "tables": sorted(used)}

    # ── EDA ─────────────────────────────────────────────────────────────────
    def ds_frame(session, user, dataset_id: str, limit: int = 200_000) -> tuple[Dataset, pl.DataFrame]:
        ds = session.get(Dataset, dataset_id)
        if ds is None:
            raise AuthError(404, "Dataset not found")
        authorize(session, user, session.get(Workspace, ds.workspace_id), "viewer")
        df = frame(ds, limit)
        return ds, df

    @app.get("/api/datasets/{dataset_id}/eda")
    def eda(dataset_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ds, df = ds_frame(session, user, dataset_id)
        cols = []
        for c in df.columns[:300]:
            s = df[c]
            info = {"name": c, "dtype": str(s.dtype), "nulls": int(s.null_count()), "null_pct": round(s.null_count() / max(1, len(s)) * 100, 2),
                    "unique": int(s.n_unique())}
            if s.dtype.is_numeric() and s.dtype != pl.Boolean:
                x = s.drop_nulls().cast(pl.Float64)
                if len(x):
                    info.update({"kind": "numeric", "mean": _f(x.mean()), "std": _f(x.std()), "min": _f(x.min()), "max": _f(x.max()),
                                 "median": _f(x.median()), "hist": _hist(x)})
                else:
                    info["kind"] = "numeric"
            elif s.dtype in (pl.Date, pl.Datetime):
                info["kind"] = "temporal"
                info.update({"min": str(s.min()), "max": str(s.max())})
            else:
                vc = s.cast(pl.Utf8).value_counts(sort=True).head(15)
                info.update({"kind": "categorical", "top": [{"value": str(r[0]), "count": int(r[1])} for r in vc.rows()]})
            cols.append(info)
        nums: list[str] = [str(c["name"]) for c in cols if c.get("kind") == "numeric" and c.get("hist")][:20]
        corr = []
        if len(nums) >= 2:
            m = df.select([pl.col(c).cast(pl.Float64) for c in nums]).drop_nulls()
            if m.height > 2:
                import numpy as np
                a = m.to_numpy()
                with np.errstate(invalid="ignore", divide="ignore"):
                    cm = np.corrcoef(a, rowvar=False)
                corr = [[None if not np.isfinite(v) else round(float(v), 3) for v in row] for row in cm]
        return {"id": ds.id, "name": ds.name, "version": ds.version, "rows": ds.rows, "sampled": df.height < (ds.rows or 0),
                "columns": cols, "numeric": nums, "correlation": corr}

    @app.get("/api/datasets/{dataset_id}/eda/scatter")
    def eda_scatter(dataset_id: str, x: str, y: str, color: str | None = None, n: int = 2000, user: User = Depends(current_user),
                    session=Depends(db, scope="function")):
        _, df = ds_frame(session, user, dataset_id)
        for c in (x, y, color):
            if c and c not in df.columns:
                raise AuthError(422, f"No column {c!r}")
        # aliased, so the same column can sit on both axes (or colour them)
        cols = [pl.col(x).alias("x"), pl.col(y).alias("y")] + ([pl.col(color).alias("color")] if color else [])
        sub = df.select(cols).drop_nulls()
        if sub.height > n:
            sub = sub.sample(min(max(n, 10), 20_000), seed=0)
        return {"x": x, "y": y, "color": color, "points": [[_jsonable(v) for v in r] for r in sub.rows()]}

    @app.get("/api/datasets/{dataset_id}/eda/groupby")
    def eda_groupby(dataset_id: str, by: str, value: str | None = None, agg: str = "count", user: User = Depends(current_user),
                    session=Depends(db, scope="function")):
        _, df = ds_frame(session, user, dataset_id)
        if by not in df.columns or (value and value not in df.columns):
            raise AuthError(422, "Unknown column")
        if agg not in ("count", "mean", "sum", "median", "min", "max"):
            raise AuthError(422, "agg must be count, mean, sum, median, min or max")
        if agg == "count" or not value:
            g = df.group_by(by).agg(pl.len().alias("value"))
        else:
            g = df.group_by(by).agg(getattr(pl.col(value).cast(pl.Float64), agg)().alias("value"))
        g = g.sort("value", descending=True).head(30)
        return {"by": by, "value": value, "agg": agg, "groups": [{"key": str(r[0]), "value": _jsonable(r[1])} for r in g.rows()]}


def _f(v):
    try:
        return None if v is None else round(float(v), 6)
    except (TypeError, ValueError):
        return None


def _hist(x: pl.Series, bins: int = 20) -> list:
    import numpy as np
    a = x.to_numpy()
    a = a[np.isfinite(a)]
    if not len(a):
        return []
    counts, edges = np.histogram(a, bins=bins)
    return [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]


def _jsonable(v):
    import datetime as _dt
    import decimal
    if isinstance(v, float):
        return None if v != v or v in (float("inf"), float("-inf")) else v
    if isinstance(v, (_dt.date, _dt.datetime, _dt.time, _dt.timedelta, decimal.Decimal)):
        return str(v)
    if isinstance(v, (bytes, bytearray)):
        return v[:64].hex()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v
