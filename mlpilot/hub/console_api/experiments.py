"""Experiments studio: metric history, artifacts and checkpoints per run, comparison across runs
(parameters, metrics, curves, cost) and a reproducibility manifest for any run.

A run's lineage comes from its tags: the notebook it came from, the git commit of its code (both
recorded by :class:`mlpilot.hub.client.HubClient`), the compute job that produced it (``job_id``,
whose recorded cost is the run's cost) and the dataset versions it used (``datasets``).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from fastapi import Depends, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import (
    ComputeJob,
    Dataset,
    ModelVersion,
    Run,
    RunArtifact,
    RunMetric,
    User,
    Workspace,
)
from ..security import AuthError, audit
from ..storage import sha256
from .common import duration_s, iso, person

_LOWER = ("loss", "rmse", "mae", "mape", "error", "logloss", "perplexity", "seconds", "latency", "_time", "duration", "cost", "brier")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-/ ]{0,299}$")
MAX_ARTIFACT = 512 * 1024 * 1024


def lower_is_better(key: str) -> bool:
    k = key.lower()
    return any(x in k for x in _LOWER)


class MetricsIn(BaseModel):
    step: int = Field(ge=0)
    metrics: dict


def add_experiment_routes(app, d):
    db, current_user, workspace, authorize, store = d.db, d.current_user, d.workspace, d.authorize, d.store

    def run_row(session, user, run_id: str, minimum: str) -> tuple[Run, Workspace]:
        run = session.get(Run, run_id)
        if run is None:
            raise AuthError(404, "Run not found")
        ws = session.get(Workspace, run.workspace_id)
        authorize(session, user, ws, minimum)
        return run, ws

    def cost_of(session, run: Run) -> float | None:
        jid = (run.tags or {}).get("job_id")
        if jid:
            j = session.get(ComputeJob, jid)
            if j is not None:
                return round(j.cost_usd or 0.0, 2)
        v = (run.metrics or {}).get("cost_usd")
        return float(v) if isinstance(v, (int, float)) else None

    def run_json(session, r: Run) -> dict:
        t = r.tags or {}
        return {"id": r.id, "name": r.name, "experiment": r.experiment, "status": r.status, "params": r.params or {},
                "metrics": {k: v for k, v in (r.metrics or {}).items() if isinstance(v, (int, float))}, "tags": t,
                "datasets": r.datasets or [], "started_at": iso(r.started_at), "ended_at": iso(r.ended_at),
                "duration_s": duration_s(r.started_at, r.ended_at) if r.ended_at or r.status == "running" else None,
                "user": person(session, r.created_by), "git_commit": t.get("git_commit"), "notebook": t.get("notebook"),
                "notebook_id": t.get("notebook_id"), "job_id": t.get("job_id"), "cost_usd": cost_of(session, r)}

    # ── metric history ──────────────────────────────────────────────────────
    @app.post("/api/runs/{run_id}/metrics", status_code=201)
    def log_metrics(run_id: str, body: MetricsIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        run, _ = run_row(session, user, run_id, "data_scientist")
        n = 0
        for k, v in body.metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v):
                session.add(RunMetric(run_id=run.id, key=str(k)[:100], step=body.step, value=float(v)))
                n += 1
        return {"accepted": n}

    @app.get("/api/runs/{run_id}/metrics")
    def metric_history(run_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        run, _ = run_row(session, user, run_id, "viewer")
        out: dict = defaultdict(list)
        for m in session.scalars(select(RunMetric).where(RunMetric.run_id == run.id).order_by(RunMetric.step, RunMetric.id)):
            out[m.key].append({"step": m.step, "value": m.value, "ts": iso(m.ts)})
        return out

    # ── artifacts ───────────────────────────────────────────────────────────
    @app.post("/api/runs/{run_id}/artifacts", status_code=201)
    async def upload_artifact(run_id: str, name: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        # Read the body here, then do every database step in a worker thread: a blocking SQLite write on the
        # event loop can wait 30 s for a lock whose holder needs the event loop to commit (a deadlock under load).
        blob = await request.body()

        def save():
            run, ws = run_row(session, user, run_id, "data_scientist")
            if not _NAME.match(name) or ".." in name:
                raise AuthError(422, "Artifact names use letters, digits, '_', '-', '.', '/' and spaces")
            if len(blob) > MAX_ARTIFACT:
                raise AuthError(413, "Artifacts are limited to 512 MB; store larger files in the lake and log their URI")
            digest = sha256(blob)
            a = session.scalar(select(RunArtifact).where(RunArtifact.run_id == run.id, RunArtifact.name == name))
            if a is not None and a.sha256 == digest:
                return {"id": a.id, "name": a.name, "size_bytes": a.size_bytes, "sha256": a.sha256}
            # the store is immutable: a new version of a name gets its own (content-addressed) key
            uri = store.put(blob, ws.id, "runs", run.id, f"{name.replace('/', '__')}.{digest[:12]}")
            if a is None:
                a = RunArtifact(run_id=run.id, name=name, uri=uri, size_bytes=len(blob), sha256=digest)
                session.add(a)
            else:
                old = a.uri
                a.uri, a.size_bytes, a.sha256 = uri, len(blob), digest
                if name.startswith("checkpoints/") and hasattr(store, "delete"):   # superseded checkpoints aren't kept
                    try:
                        store.delete(old)
                    except (OSError, ValueError):
                        pass
            session.flush()
            return {"id": a.id, "name": a.name, "size_bytes": a.size_bytes, "sha256": a.sha256}

        return await run_in_threadpool(save)

    @app.get("/api/runs/{run_id}/artifacts")
    def list_artifacts(run_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        run, _ = run_row(session, user, run_id, "viewer")
        return [{"id": a.id, "name": a.name, "size_bytes": a.size_bytes, "sha256": a.sha256, "created_at": iso(a.created_at)}
                for a in session.scalars(select(RunArtifact).where(RunArtifact.run_id == run.id).order_by(RunArtifact.name))]

    @app.get("/api/runs/{run_id}/artifacts/{artifact_id}")
    def get_artifact(run_id: str, artifact_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        run, _ = run_row(session, user, run_id, "viewer")
        a = session.get(RunArtifact, artifact_id)
        if a is None or a.run_id != run.id:
            raise AuthError(404, "Artifact not found")
        blob = store.get(a.uri)
        safe = re.sub(r"[^A-Za-z0-9_.\-]+", "_", a.name.split("/")[-1])
        return Response(blob, media_type="application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{safe}"'})

    # ── reproducibility ─────────────────────────────────────────────────────
    @app.get("/api/runs/{run_id}/manifest")
    def manifest(run_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Everything needed to reproduce a run: code version, parameters, data versions and fingerprints,
        the compute it ran on, its artifacts' checksums, and the models registered from it."""
        run, ws = run_row(session, user, run_id, "viewer")
        t = run.tags or {}
        data = []
        for ref in run.datasets or []:
            rid = ref.get("id") if isinstance(ref, dict) else ref if isinstance(ref, str) else None
            if rid:
                ds = session.get(Dataset, rid)
                data.append({"name": ds.name, "version": ds.version, "fingerprint": ds.fingerprint, "rows": ds.rows} if ds else ref)
            else:
                data.append(ref)
        job = session.get(ComputeJob, t["job_id"]) if t.get("job_id") else None
        arts = session.scalars(select(RunArtifact).where(RunArtifact.run_id == run.id))
        models = session.scalars(select(ModelVersion).where(ModelVersion.run_id == run.id))
        audit(session, user.email or user.subject, "run.manifest", workspace=ws.name, target=run.id)
        return {"mlpilot_manifest": 1, "run": {"id": run.id, "experiment": run.experiment, "name": run.name, "status": run.status,
                                                "started_at": iso(run.started_at), "ended_at": iso(run.ended_at)},
                "code": {k: t.get(k) for k in ("git_commit", "git_dirty", "git_remote", "notebook", "notebook_id") if t.get(k)},
                "params": run.params or {}, "metrics": run.metrics or {}, "data": data,
                "environment": {**{k: t.get(k) for k in ("python", "mlpilot", "torch", "device", "image", "environment") if t.get(k)},
                                **{k[4:]: v for k, v in t.items() if k.startswith("env.")}},
                "compute": {"job_id": job.id, "kind": job.kind, "cluster_id": job.cluster_id, "cost_usd": job.cost_usd,
                            "config": job.config} if job else None,
                "artifacts": [{"name": a.name, "sha256": a.sha256, "size_bytes": a.size_bytes} for a in arts],
                "models": [{"name": m.model_name, "version": m.version, "artifact_sha256": m.artifact_sha256} for m in models],
                "reproduce": _recipe(run, job)}

    # ── Experiments screen ──────────────────────────────────────────────────
    @app.get("/api/workspaces/{ws_name}/console/experiments")
    def experiments_view(ws_name: str, experiment: str | None = None, q: str | None = None, user: User = Depends(current_user),
                         session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        runs = list(session.scalars(select(Run).where(Run.workspace_id == ws.id).order_by(Run.started_at.desc()).limit(5000)))
        exps: dict = {}
        for r in runs:
            e = exps.setdefault(r.experiment, {"name": r.experiment, "runs": 0, "running": 0, "failed": 0, "last_run": None,
                                               "users": set(), "metrics": set()})
            e["runs"] += 1
            e["running"] += r.status == "running"
            e["failed"] += r.status == "failed"
            e["last_run"] = e["last_run"] or iso(r.started_at)
            e["users"].add(r.created_by)
            e["metrics"] |= {k for k, v in (r.metrics or {}).items() if isinstance(v, (int, float))}
        sel = experiment if experiment in exps else (next(iter(exps)) if exps else None)
        rows = [r for r in runs if r.experiment == sel] if sel else []
        if q:
            ql = q.lower()
            rows = [r for r in rows if ql in r.name.lower() or ql in str(r.params).lower() or ql in str(r.tags).lower()]
        keys = sorted({k for r in rows for k, v in (r.metrics or {}).items() if isinstance(v, (int, float))})
        primary = next((k for k in ("auc", "roc_auc", "test_roc_auc", "accuracy", "val_accuracy", "f1", "r2", "val_loss", "rmse") if k in keys),
                       keys[0] if keys else None)
        best = None
        if primary:
            scored = [r for r in rows if isinstance((r.metrics or {}).get(primary), (int, float))]
            if scored:
                pick = (min if lower_is_better(primary) else max)(scored, key=lambda r: r.metrics[primary])
                best = {"run_id": pick.id, "name": pick.name, "metric": primary, "value": pick.metrics[primary]}
        costs = [c for c in (cost_of(session, r) for r in rows) if c is not None]
        insights = run_insights(session, rows, primary)
        return {
            "experiments": [{**{k: v for k, v in e.items() if k not in ("users", "metrics")}, "users": len(e["users"]),
                             "metrics": sorted(e["metrics"])[:12]} for e in exps.values()],
            "selected": sel, "metric_keys": keys, "param_keys": sorted({k for r in rows for k in (r.params or {})}),
            "primary_metric": primary, "lower_is_better": lower_is_better(primary) if primary else False, "best": best,
            "runs": [run_json(session, r) for r in rows[:500]],
            "summary": {"runs": len(rows), "running": sum(r.status == "running" for r in rows), "failed": sum(r.status == "failed" for r in rows),
                        "cost_usd": round(sum(costs), 2) if costs else None,
                        "with_code_version": sum(1 for r in rows if (r.tags or {}).get("git_commit")),
                        "from_notebooks": sum(1 for r in rows if (r.tags or {}).get("notebook_id"))},
            "insights": insights,
        }

    def run_insights(session, rows: list, primary: str | None) -> dict:
        """Runs that repeated an earlier one exactly (same parameters, data and code: the result was already
        known), compute spent on failed runs, and which parameters actually moved the primary metric."""
        groups: dict = defaultdict(list)
        for r in rows:
            if r.status not in ("completed", "finished", "running") or not r.params:
                continue
            data = tuple(sorted(str(x.get("fingerprint") or x.get("version")) for x in (r.datasets or []) if isinstance(x, dict)))
            key = (repr(sorted((r.params or {}).items())), data, (r.tags or {}).get("git_commit"))
            groups[key].append(r)
        dups: list[dict] = []
        for rs in groups.values():
            if len(rs) > 1:
                rs = sorted(rs, key=lambda r: r.started_at)
                waste = [cost_of(session, r) or 0.0 for r in rs[1:]]
                dups.append({"first": {"id": rs[0].id, "name": rs[0].name}, "repeats": [{"id": r.id, "name": r.name} for r in rs[1:]],
                             "wasted_usd": round(sum(waste), 2)})
        failed_cost = sum(cost_of(session, r) or 0.0 for r in rows if r.status == "failed")
        return {"duplicates": dups[:20], "duplicate_runs": sum(len(x["repeats"]) for x in dups),
                "duplicate_cost_usd": round(sum(x["wasted_usd"] for x in dups), 2), "failed_cost_usd": round(failed_cost, 2),
                "parameter_importance": param_importance(rows, primary)}

    def param_importance(rows: list, primary: str | None) -> dict | None:
        """A random forest from the runs' parameters to the primary metric: how much of the metric's
        variation each parameter explains (permutation importance, needs 8+ runs with varying parameters)."""
        if not primary:
            return None
        scored = [r for r in rows if isinstance((r.metrics or {}).get(primary), (int, float)) and r.params]
        keys = sorted({k for r in scored for k in r.params if len({repr(x.params.get(k)) for x in scored}) > 1})
        if len(scored) < 8 or not keys:
            return {"metric": primary, "runs": len(scored), "items": [], "note": "needs 8+ runs whose parameters differ"}
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.inspection import permutation_importance
        cols = []
        for k in keys:
            vals = [r.params.get(k) for r in scored]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals if v is not None):
                num = [float(v) if v is not None else np.nan for v in vals]
                med = float(np.nanmedian(num)) if not all(math.isnan(v) for v in num) else 0.0
                cols.append([med if math.isnan(v) else v for v in num])
            else:
                codes = {c: i for i, c in enumerate(sorted({repr(v) for v in vals}))}
                cols.append([float(codes[repr(v)]) for v in vals])
        X = np.array(cols, dtype=float).T
        y = np.array([float(r.metrics[primary]) for r in scored])
        if float(np.std(y)) == 0.0:
            return {"metric": primary, "runs": len(scored), "items": [], "note": "the metric didn't vary"}
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=0).fit(X, y)
        imp = permutation_importance(rf, X, y, n_repeats=10, random_state=0).importances_mean
        imp = np.clip(imp, 0, None)
        total = float(imp.sum()) or 1.0
        items = sorted(({"param": k, "importance": round(float(v) / total, 3)} for k, v in zip(keys, imp)), key=lambda x: -x["importance"])
        return {"metric": primary, "runs": len(scored), "items": items[:15],
                "note": "share of the metric's explained variation per parameter (random forest, permutation importance)"}

    @app.get("/api/workspaces/{ws_name}/console/experiments/compare")
    def compare(ws_name: str, ids: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        want = [i for i in ids.split(",") if i][:10]
        runs = [r for r in (session.get(Run, i) for i in want) if r is not None and r.workspace_id == ws.id]
        if len(runs) < 1:
            raise AuthError(404, "No runs to compare")
        pkeys = sorted({k for r in runs for k in (r.params or {})})
        mkeys = sorted({k for r in runs for k, v in (r.metrics or {}).items() if isinstance(v, (int, float))})
        hist: dict = {}
        for r in runs:
            h: dict = defaultdict(list)
            for m in session.scalars(select(RunMetric).where(RunMetric.run_id == r.id).order_by(RunMetric.step, RunMetric.id)):
                h[m.key].append([m.step, m.value])
            hist[r.id] = h
        best = {}
        for k in mkeys:
            vals = [(r.id, r.metrics[k]) for r in runs if isinstance((r.metrics or {}).get(k), (int, float))]
            if vals:
                best[k] = (min if lower_is_better(k) else max)(vals, key=lambda x: x[1])[0]
        arts = {r.id: [a.name for a in session.scalars(select(RunArtifact).where(RunArtifact.run_id == r.id))] for r in runs}
        return {"runs": [run_json(session, r) for r in runs],
                "params": [{"key": k, "values": [(r.params or {}).get(k) for r in runs],
                            "differs": len({repr((r.params or {}).get(k)) for r in runs}) > 1} for k in pkeys],
                "metrics": [{"key": k, "values": [(r.metrics or {}).get(k) for r in runs], "best": best.get(k),
                             "lower_is_better": lower_is_better(k)} for k in mkeys],
                "history": hist, "history_keys": sorted({k for h in hist.values() for k in h}), "artifacts": arts,
                "environment": [{"key": k, "values": [(r.tags or {}).get(k) for r in runs],
                                 "differs": len({(r.tags or {}).get(k) for r in runs}) > 1}
                                for k in sorted({k for r in runs for k in (r.tags or {}) if k.startswith("env.") or k == "git_commit"})]}


def _recipe(run: Run, job) -> list[str]:
    t = run.tags or {}
    steps = []
    if t.get("git_commit"):
        steps.append(f"git checkout {t['git_commit']}" + ("   # the run had uncommitted changes" if t.get("git_dirty") == "true" else ""))
    if t.get("notebook_id"):
        steps.append(f"Open the notebook '{t.get('notebook', '')}' in the workspace and run all cells")
    if job is not None and job.kind == "training" and (job.config or {}).get("spec"):
        steps.append(f"POST /api/compute/jobs/{job.id}/retrain   # the same spec, data and cluster, as a new run")
    if run.params:
        steps.append("Use the parameters above (seed included when it was logged)")
    if run.datasets:
        steps.append("Load the dataset versions above; the fingerprints confirm the data is unchanged")
    return steps
