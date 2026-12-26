"""Hub routes for performance and reliability: the Performance Doctor (diagnose, apply a fix after approval,
measure again), SLOs and error budgets, capacity and cost, GPUs and GPU quotas, fast scoring, and the private
LLM's status and benchmark."""

from __future__ import annotations

import datetime as dt
import shutil
import tempfile
import threading
from collections import OrderedDict

from fastapi import Depends, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from .db import Dataset, Deployment, MetricPoint, ModelVersion, Run, User, Workspace, utcnow
from .security import AuthError, audit

SAMPLE_ROWS = 2000


class SloIn(BaseModel):
    latency_ms: float = Field(gt=0, le=600_000)
    latency_target: float = Field(gt=0.5, lt=1)
    availability_target: float = Field(gt=0.5, lt=1)
    window_days: int = Field(default=30, ge=1, le=90)


class ApplyIn(BaseModel):
    target: str = Field(pattern="^(deployment|dataset)$")
    id: str = Field(min_length=1, max_length=64)
    action: str = Field(pattern="^(fast_scoring|optimize_dtypes)$")


class QuotaIn(BaseModel):
    gpus: int | None = Field(default=None, ge=0, le=10_000)


class LlmTestIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)


class BenchIn(BaseModel):
    requests: int = Field(default=6, ge=1, le=50)
    concurrency: int = Field(default=2, ge=1, le=16)


def add_performance_routes(app, d) -> None:
    db, current_user, workspace, authorize, Session, store = d.db, d.current_user, d.workspace, d.authorize, d.Session, d.store
    from . import gpus as G
    from . import slo as S
    from .permissions import check as check_permission

    # ── loading a registered model (own small cache; the serving cache stays untouched) ──────────────
    models: OrderedDict = OrderedDict()
    lock = threading.Lock()

    def load_model_version(mv: ModelVersion):
        key = mv.artifact_sha256 or f"{mv.workspace_id}:{mv.model_name}:{mv.version}"
        with lock:
            if key in models:
                models.move_to_end(key)
                return models[key]
        from ..automl import load_model
        from ..deploy.scoring import resolve_model
        from .storage import sha256, untar_to
        if not mv.artifact_uri:
            raise AuthError(409, f"{mv.model_name} v{mv.version} has no stored artifact")
        blob = store.get(mv.artifact_uri)
        if mv.artifact_sha256 and sha256(blob) != mv.artifact_sha256:
            raise AuthError(409, f"The artifact of {mv.model_name} v{mv.version} doesn't match its checksum")
        folder = tempfile.mkdtemp(prefix="mlpilot-doctor-")
        try:
            model = resolve_model(load_model(untar_to(blob, folder)))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        with lock:
            models[key] = model
            while len(models) > 4:
                models.popitem(last=False)
        return model

    def training_frame(session, mv: ModelVersion):
        run = session.get(Run, mv.run_id) if mv.run_id else None
        ref = (run.datasets or [None])[0] if run and run.datasets else None
        ds_id = ref.get("id") if isinstance(ref, dict) else ref
        ds = session.get(Dataset, ds_id) if ds_id else None
        return d.load_frame(ds) if ds is not None else None

    def sample_for(session, mv: ModelVersion, model):
        import polars as pl

        from ..deploy.scoring import expected_columns
        df = None
        try:
            df = training_frame(session, mv)
        except Exception:  # noqa: BLE001 - fall back to a typical record
            df = None
        cols = expected_columns(model)
        if df is not None and df.height:
            keep = [c for c in cols if c in df.columns]
            if keep:
                return df.select(keep).head(SAMPLE_ROWS)
        from .console_api.serving import _example
        return pl.DataFrame(_example(model)["records"])

    def deployment_row(session, user, dep_id: str, minimum: str) -> tuple[Deployment, Workspace]:
        x = session.get(Deployment, dep_id)
        if x is None:
            raise AuthError(404, "Deployment not found")
        ws = session.get(Workspace, x.workspace_id)
        authorize(session, user, ws, minimum)
        return x, ws

    def model_version_of(session, x: Deployment) -> ModelVersion:
        mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == x.workspace_id,
                                                       ModelVersion.model_name == x.model_name, ModelVersion.version == x.version))
        if mv is None:
            raise AuthError(404, f"{x.model_name} v{x.version} isn't in the registry")
        return mv

    def dataset_row(session, user, ds_id: str, minimum: str) -> tuple[Dataset, Workspace]:
        ds = session.get(Dataset, ds_id)
        if ds is None:
            raise AuthError(404, "Dataset not found")
        ws = session.get(Workspace, ds.workspace_id)
        authorize(session, user, ws, minimum)
        return ds, ws

    def bench_regression(session, ws_id: str, mv: ModelVersion, diag: dict) -> dict | None:
        """Record this version's latency and compare it with the previous version's (a new model that is much
        slower is a regression worth knowing about before it reaches production)."""
        now = utcnow()
        lat = diag["latency_p50_ms"]
        big_key = next((k for k in lat if k != "1"), "1")
        for name, v in (("p50_1_ms", lat["1"]), ("p50_batch_ms", lat[big_key])):
            session.add(MetricPoint(workspace_id=ws_id, entity=f"bench:{mv.model_name}:{mv.version}", name=name, value=float(v), ts=now))
        prev = session.scalar(select(ModelVersion.version).where(ModelVersion.workspace_id == ws_id,
                                                                 ModelVersion.model_name == mv.model_name,
                                                                 ModelVersion.version < mv.version)
                              .order_by(ModelVersion.version.desc()).limit(1))
        if prev is None:
            return None
        old = session.scalar(select(MetricPoint).where(MetricPoint.entity == f"bench:{mv.model_name}:{prev}",
                                                       MetricPoint.name == "p50_1_ms").order_by(MetricPoint.ts.desc()).limit(1))
        if old is None or not old.value:
            return {"previous_version": prev, "measured": False}
        from ..mci.bench import compare
        rep = compare([{"name": "one record", "p50_ms": old.value}], [{"name": "one record", "p50_ms": lat["1"]}],
                      tolerance=0.2, noise_floor_ms=1.0)
        change = (lat["1"] - old.value) / old.value
        return {"previous_version": prev, "measured": True, "previous_ms": round(old.value, 3), "current_ms": lat["1"],
                "change": round(change, 4), "regression": not rep["ok"]}

    # ── Performance Doctor ─────────────────────────────────────────────────────────────────────────────
    @app.post("/api/deployments/{dep_id}/doctor")
    def doctor_deployment(dep_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ..mci.doctor import diagnose_model, explain
        x, ws = deployment_row(session, user, dep_id, "data_scientist")
        mv = model_version_of(session, x)
        model = load_model_version(mv)
        sample = sample_for(session, mv, model)
        diag = diagnose_model(model, sample)
        fs = (x.config or {}).get("fast_scoring") or {}
        if fs.get("enabled"):
            diag["recommendations"] = [r for r in diag["recommendations"] if r["id"] != "fast_scoring"]
        diag["fast_scoring"] = {k: fs.get(k) for k in ("enabled", "backend", "at")} if fs else None
        diag["regression"] = bench_regression(session, ws.id, mv, diag)
        if diag["regression"] and diag["regression"].get("regression"):
            r = diag["regression"]
            diag["recommendations"].insert(0, {
                "id": "regression", "title": f"v{mv.version} is slower than v{r['previous_version']}",
                "why": f"One record takes {r['current_ms']:.1f} ms against {r['previous_ms']:.1f} ms for the previous "
                       f"version ({r['change']:+.0%}). Check it meets the latency target before promoting it.",
                "expected_gain": "keep the endpoint as fast as before", "severity": "high", "action": None, "evidence": r})
        diag["explanation"] = explain(diag, subject=f"{x.name or x.model_name} (v{x.version})")
        diag["subject"] = {"type": "deployment", "id": x.id, "name": x.name or f"{x.model_name}-{x.environment}",
                           "model": x.model_name, "version": x.version, "sample_rows": sample.height}
        cfg = dict(x.config or {})
        cfg["doctor"] = {"at": utcnow().isoformat(timespec="seconds"), "bottleneck": diag["bottleneck"],
                         "summary": diag["explanation"]["summary"][:1000]}
        x.config = cfg
        audit(session, request.state.actor, "doctor.diagnosed", workspace=ws.name, target=f"deployment:{x.id}",
              details={"bottleneck": diag["bottleneck"], "recommendations": [r["id"] for r in diag["recommendations"]]},
              ip=d.ip(request))
        return diag

    @app.post("/api/datasets/{ds_id}/doctor")
    def doctor_dataset(ds_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from ..mci.doctor import diagnose_dataset, explain
        ds, ws = dataset_row(session, user, ds_id, "data_scientist")
        diag = diagnose_dataset(d.load_frame(ds))
        diag["explanation"] = explain(diag, subject=f"{ds.name} v{ds.version}")
        diag["subject"] = {"type": "dataset", "id": ds.id, "name": ds.name, "version": ds.version}
        audit(session, request.state.actor, "doctor.diagnosed", workspace=ws.name, target=f"dataset:{ds.id}",
              details={"recommendations": [r["id"] for r in diag["recommendations"]]}, ip=d.ip(request))
        return diag

    @app.post("/api/doctor/apply")
    def doctor_apply(body: ApplyIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        """Apply one recommendation. The person clicking is the approval; it is audited, and the response has the
        measurement before and after."""
        if body.action == "fast_scoring":
            if body.target != "deployment":
                raise AuthError(422, "Fast scoring applies to a deployment")
            from ..deploy.fastscore import accelerate
            from .storage import sha256
            x, ws = deployment_row(session, user, body.id, "data_scientist")
            check_permission(session, user, ws, "models.deploy_production" if x.environment == "production" else "models.deploy")
            mv = model_version_of(session, x)
            model = load_model_version(mv)
            report, onnx = accelerate(model, sample_for(session, mv, model))
            applied = onnx is not None
            cfg = dict(x.config or {})
            if applied:
                uri = store.put(onnx, ws.id, "fastscore", f"{x.id}-v{x.version}.onnx")
                cfg["fast_scoring"] = {"enabled": True, "backend": "onnx", "uri": uri, "sha256": sha256(onnx),
                                       "model_sha256": mv.artifact_sha256, "at": utcnow().isoformat(timespec="seconds"),
                                       "by": user.email or user.subject,
                                       "report": {k: report[k] for k in ("speedup", "latency_ms", "agreement", "max_proba_diff",
                                                                         "rows_checked", "preprocessing_share") if k in report}}
                x.config = cfg
            audit(session, request.state.actor, "doctor.applied" if applied else "doctor.not_applied", workspace=ws.name,
                  target=f"deployment:{x.id}", details={"action": "fast_scoring", "reason": report.get("reason"),
                                                        "speedup": report.get("speedup")}, ip=d.ip(request))
            return {"applied": applied, "action": "fast_scoring", "reason": report.get("reason"),
                    "before": {"latency_ms": report["latency_ms"].get("original")},
                    "after": {"latency_ms": report["latency_ms"].get("onnx")} if applied else None, "report": report}
        # optimize_dtypes: a new dataset version with smaller column types
        if body.target != "dataset":
            raise AuthError(422, "Smaller column types apply to a dataset")
        from ..compression import optimize_dtypes
        ds, ws = dataset_row(session, user, body.id, "data_scientist")
        check_permission(session, user, ws, "data.upload")
        df = d.load_frame(ds)
        out = optimize_dtypes(df, floats="safe")
        new_df = out[0] if isinstance(out, tuple) else out
        before, after = int(df.estimated_size()), int(new_df.estimated_size())
        if after >= before:
            return {"applied": False, "action": "optimize_dtypes", "reason": "No column can be stored smaller.",
                    "before": {"memory_bytes": before}, "after": None}
        changed = {c: str(new_df.schema[c]) for c in df.columns if df.schema[c] != new_df.schema[c]}
        new = d.save_dataset(session, ws, user, new_df, ds.name, source=ds.source, project_id=ds.project_id, parent=ds,
                             transform=[{"op": "optimize_dtypes", "floats": "safe", "columns": changed}])
        audit(session, request.state.actor, "doctor.applied", workspace=ws.name, target=f"dataset:{ds.id}",
              details={"action": "optimize_dtypes", "new_version": new.version, "columns": list(changed)}, ip=d.ip(request))
        return {"applied": True, "action": "optimize_dtypes", "dataset": {"id": new.id, "name": new.name, "version": new.version},
                "reason": f"Saved as {new.name} v{new.version}: {len(changed)} columns in smaller types, values unchanged "
                          "for whole numbers and text; decimals keep every digit they had.",
                "before": {"memory_bytes": before}, "after": {"memory_bytes": after}, "columns": changed}

    @app.delete("/api/deployments/{dep_id}/fast-scoring")
    def fast_scoring_off(dep_id: str, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        x, ws = deployment_row(session, user, dep_id, "data_scientist")
        cfg = dict(x.config or {})
        if (cfg.get("fast_scoring") or {}).get("enabled"):
            cfg["fast_scoring"] = {**cfg["fast_scoring"], "enabled": False}
            x.config = cfg
            audit(session, request.state.actor, "doctor.fast_scoring_off", workspace=ws.name, target=f"deployment:{x.id}",
                  ip=d.ip(request))
        return {"enabled": False}

    # ── reliability: SLOs, budgets, capacity, cost ────────────────────────────────────────────────────
    def reliability_of(session, x: Deployment, *, detail: bool) -> dict:
        out = S.evaluate(session, x)
        out["capacity"] = S.capacity(session, x)
        out["cost"] = S.cost(session, x)
        if detail:
            out["anomalies"] = S.latency_anomalies(session, x)
        return out

    @app.get("/api/workspaces/{ws_name}/reliability")
    def reliability(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        deps = list(session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id, Deployment.status.in_(S.LIVE))
                                    .order_by(Deployment.created_at)))
        rows = [reliability_of(session, x, detail=False) for x in deps]
        states = [r["status"] for r in rows]
        return {"deployments": rows,
                "summary": {"total": len(rows), "ok": states.count("ok"), "at_risk": states.count("at risk"),
                            "breached": states.count("breached"), "no_traffic": states.count("no traffic"),
                            "needs_capacity": sum(1 for r in rows if r["capacity"].get("status") == "add capacity")},
                "defaults": S.DEFAULT}

    @app.get("/api/deployments/{dep_id}/reliability")
    def reliability_one(dep_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        x, _ = deployment_row(session, user, dep_id, "viewer")
        return reliability_of(session, x, detail=True)

    @app.put("/api/deployments/{dep_id}/slo")
    def set_slo(dep_id: str, body: SloIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        x, ws = deployment_row(session, user, dep_id, "data_scientist")
        cfg = dict(x.config or {})
        cfg["slo"] = body.model_dump()
        x.config = cfg
        audit(session, request.state.actor, "deployment.slo_set", workspace=ws.name, target=f"deployment:{x.id}",
              details=cfg["slo"], ip=d.ip(request))
        return S.evaluate(session, x)

    # ── GPUs ──────────────────────────────────────────────────────────────────────────────────────────
    def sample_gpus(session, ws_id: str | None, found: list[dict]) -> None:
        """One utilisation sample per GPU, at most once a minute (history for the idle/saturated findings)."""
        if not found:
            return
        last = session.scalar(select(MetricPoint).where(MetricPoint.entity.like("gpu:hub:%"), MetricPoint.name == "util_pct")
                              .order_by(MetricPoint.ts.desc()).limit(1))
        now = utcnow()
        if last is not None and (now - (last.ts if last.ts.tzinfo else last.ts.replace(tzinfo=dt.timezone.utc))).total_seconds() < 55:
            return
        for g in found:
            if g.get("utilization_pct") is not None:
                session.add(MetricPoint(workspace_id=ws_id or "", entity=f"gpu:hub:{g['index']}", name="util_pct",
                                        value=float(g["utilization_pct"]), ts=now))
            if g.get("memory_pct") is not None:
                session.add(MetricPoint(workspace_id=ws_id or "", entity=f"gpu:hub:{g['index']}", name="mem_pct",
                                        value=float(g["memory_pct"]), ts=now))

    @app.get("/api/workspaces/{ws_name}/gpus")
    def gpus(ws_name: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        from .db import ComputeCluster
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        found = G.detect()
        sample_gpus(session, ws.id, found)
        session.flush()
        since = utcnow() - dt.timedelta(hours=6)
        history: dict = {}
        for p in session.scalars(select(MetricPoint).where(MetricPoint.entity.like("gpu:hub:%"), MetricPoint.name == "util_pct",
                                                           MetricPoint.ts >= since).order_by(MetricPoint.ts)):
            history.setdefault(f"Hub GPU {p.entity.rsplit(':', 1)[1]}", []).append(p.value)
        workers = []
        clusters = list(session.scalars(select(ComputeCluster).where(ComputeCluster.workspace_id == ws.id)))
        for cl in clusters:
            for w in (d.workers_online(cl) if hasattr(d, "workers_online") else []):
                devs = [x for x in (w.get("devices") or [])
                        if isinstance(x, dict) and str(x.get("kind", "")).lower() in ("cuda", "gpu", "rocm")]
                workers.append({"cluster": cl.name, "worker": w["name"], "online": w["online"], "gpus": devs,
                                "gpu_count": len(devs) or None})
        hourly = sum((c.hourly_cost or 0) / max(1, c.gpus) for c in clusters if c.gpus and c.backend == "local") or None
        quota = (ws.policy or {}).get("gpu_quota")
        return {"hub": found, "summary": G.summary(found), "workers": workers,
                "gpu_clusters": [{"name": c.name, "gpus": c.gpus, "status": c.status, "backend": c.backend} for c in clusters if c.gpus],
                "history": history, "findings": G.idle_findings(history, hourly_cost=hourly),
                "quota": {"gpus": quota, "in_use": G.workspace_gpu_use(session, ws.id)},
                "note": None if found else "No NVIDIA GPU on the Hub's machine (nvidia-smi not found). GPU workers "
                                           "report theirs through their heartbeat."}

    @app.put("/api/workspaces/{ws_name}/gpu-quota")
    def gpu_quota(ws_name: str, body: QuotaIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "admin")
        pol = dict(ws.policy or {})
        if body.gpus is None:
            pol.pop("gpu_quota", None)
        else:
            pol["gpu_quota"] = body.gpus
        ws.policy = pol
        audit(session, request.state.actor, "workspace.gpu_quota", workspace=ws.name, details={"gpus": body.gpus}, ip=d.ip(request))
        return {"gpus": body.gpus, "in_use": G.workspace_gpu_use(session, ws.id)}

    d.check_gpu_quota = G.check_gpu_quota

    # ── private LLM ───────────────────────────────────────────────────────────────────────────────────
    from .. import llm

    @app.get("/api/llm/status")
    def llm_status(user: User = Depends(current_user)):
        st = llm.status()
        if not user.is_admin:                     # people see whether it's there, admins see where
            st = {k: st[k] for k in ("configured", "reachable", "model", "private")}
        return st

    @app.post("/api/llm/benchmark")
    def llm_benchmark(body: BenchIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can benchmark the LLM server")
        try:
            res = llm.benchmark(requests=body.requests, concurrency=body.concurrency)
        except llm.LLMError as exc:
            raise AuthError(502, str(exc)) from None
        audit(session, request.state.actor, "llm.benchmarked", details={k: res[k] for k in ("model", "ttft_ms", "itl_ms",
                                                                                            "tokens_per_s_total")},
              ip=d.ip(request))
        return res

    @app.post("/api/llm/test")
    def llm_test(body: LlmTestIn, request: Request, user: User = Depends(current_user), session=Depends(db, scope="function")):
        if not user.is_admin:
            raise AuthError(403, "Only platform admins can send test prompts")
        try:
            res = llm.chat([{"role": "user", "content": body.prompt}], max_tokens=300, stream=True)
        except llm.LLMError as exc:
            raise AuthError(502, str(exc)) from None
        audit(session, request.state.actor, "llm.tested", details={"chars": len(body.prompt)}, ip=d.ip(request))
        return res

    # ── scheduler: SLO alerts and GPU samples ─────────────────────────────────────────────────────────
    def tick():
        S.check_alerts(Session)
        found = G.detect()
        if found:
            with Session() as s:
                sample_gpus(s, None, found)
                s.commit()
    if not hasattr(d, "tick_hooks"):
        d.tick_hooks = []
    d.tick_hooks.append(tick)
