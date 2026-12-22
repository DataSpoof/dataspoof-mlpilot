"""A/B tests between model versions in production, with a real statistical evaluation.

The serving layer (or any router) reports, per variant and reporting window, the requests it served
and the metrics measured on them (``POST /api/ab-tests/{id}/observations``). The evaluation is a
Welch t-test of the primary metric across windows (B vs A): p-value, relative improvement and a
confidence level; the recommendation also checks that latency didn't get worse. Rolling out the
winner replaces the live deployment with the winning version, under the workspace's production policy.
"""

from __future__ import annotations

import datetime as dt
from collections import defaultdict

from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import AbObservation, AbTest, Deployment, ModelVersion, User, Workspace, utcnow
from ..security import AuthError, audit
from .common import aware, day_keys, iso, mean, person

LOWER_IS_BETTER = {"latency_p95_ms", "latency_ms", "error_rate", "rmse", "mae", "log_loss"}


class AbTestIn(BaseModel):
    name: str = Field(min_length=3, max_length=150)
    model_name: str
    use_case: str | None = Field(default=None, max_length=150)
    objective: str | None = Field(default=None, max_length=300)
    primary_metric: str = Field(default="auc", max_length=40)
    secondary_metrics: list = Field(default_factory=lambda: ["accuracy", "f1", "latency_p95_ms"])
    hypothesis: str | None = Field(default=None, max_length=300)
    audience: str = Field(default="All users", max_length=100)
    control_version: int = Field(ge=1)
    treatment_version: int = Field(ge=1)
    treatment_pct: int = Field(default=50, ge=1, le=99)
    duration_days: int = Field(default=7, ge=1, le=90)


class ObservationsIn(BaseModel):
    observations: list = Field(max_length=10_000)    # [{"variant": "A", "requests": 1200, "metrics": {...}, "segment"?, "ts"?}]


class AbAction(BaseModel):
    action: str = Field(pattern="^(pause|resume|stop|rollout)$")


def evaluate(test: AbTest, obs: list[AbObservation]) -> dict:
    """Welch t-test of the primary metric across reporting windows, B (treatment) vs A (control)."""
    m = test.primary_metric
    a = [o.metrics.get(m) for o in obs if o.variant == "A" and o.segment is None and o.metrics.get(m) is not None]
    b = [o.metrics.get(m) for o in obs if o.variant == "B" and o.segment is None and o.metrics.get(m) is not None]
    out = {"metric": m, "n_a": len(a), "n_b": len(b), "p_value": None, "significant": False, "improvement_pct": None,
           "confidence": None, "mean_a": mean(a), "mean_b": mean(b)}
    if len(a) >= 2 and len(b) >= 2:
        from scipy.stats import ttest_ind
        p = float(ttest_ind(b, a, equal_var=False).pvalue)
        if p != p:                                             # NaN: identical constant samples
            p = 1.0
        ma, mb = mean(a), mean(b)
        better = (mb < ma) if m in LOWER_IS_BETTER else (mb > ma)
        out.update({"p_value": round(p, 6), "significant": p < 0.05 and better,
                    "improvement_pct": round((mb - ma) / abs(ma) * 100, 3) if ma else None,
                    "confidence": round((1 - p) * 100, 2), "better": better})
    return out


def add_abtest_routes(app, d):
    db, current_user, workspace, authorize, check_gates = d.db, d.current_user, d.workspace, d.authorize, d.check_gates

    def test_row(session, user, test_id: str, minimum: str) -> tuple[AbTest, Workspace]:
        t = session.get(AbTest, test_id)
        if t is None:
            raise AuthError(404, "A/B test not found")
        ws = session.get(Workspace, t.workspace_id)
        authorize(session, user, ws, minimum)
        return t, ws

    @app.post("/api/workspaces/{ws_name}/ab-tests", status_code=201)
    def create_ab_test(ws_name: str, body: AbTestIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "approver")
        for v in (body.control_version, body.treatment_version):
            if session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name == body.model_name,
                                                         ModelVersion.version == v)) is None:
                raise AuthError(404, f"{body.model_name} v{v} not found")
        t = AbTest(workspace_id=ws.id, name=body.name, use_case=body.use_case, model_name=body.model_name, objective=body.objective,
                   primary_metric=body.primary_metric, secondary_metrics=body.secondary_metrics, hypothesis=body.hypothesis,
                   audience=body.audience, duration_days=body.duration_days, created_by=user.id,
                   variants=[{"key": "A", "role": "control", "version": body.control_version, "traffic_pct": 100 - body.treatment_pct},
                             {"key": "B", "role": "treatment", "version": body.treatment_version, "traffic_pct": body.treatment_pct}])
        session.add(t)
        session.flush()
        audit(session, user.email or user.subject, "abtest.created", workspace=ws.name, target=t.name,
              details={"model": body.model_name, "A": body.control_version, "B": body.treatment_version})
        return {"id": t.id}

    @app.post("/api/ab-tests/{test_id}/observations", status_code=202)
    def add_observations(test_id: str, body: ObservationsIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        t, _ = test_row(session, user, test_id, "data_scientist")
        n = 0
        for o in body.observations:
            if not isinstance(o, dict) or o.get("variant") not in ("A", "B"):
                continue
            session.add(AbObservation(test_id=t.id, variant=o["variant"], requests=int(o.get("requests", 0)),
                                      segment=o.get("segment"), metrics={k: float(v) for k, v in (o.get("metrics") or {}).items()},
                                      ts=dt.datetime.fromisoformat(o["ts"]) if o.get("ts") else utcnow()))
            n += 1
        return {"accepted": n}

    @app.post("/api/ab-tests/{test_id}/action")
    def ab_action(test_id: str, body: AbAction, user: User = Depends(current_user), session=Depends(db, scope="function")):
        t, ws = test_row(session, user, test_id, "approver")
        a = body.action
        if a == "pause" and t.status == "running":
            t.status = "paused"
        elif a == "resume" and t.status == "paused":
            t.status = "running"
        elif a == "stop" and t.status in ("running", "paused"):
            t.status, t.ended_at = "stopped", utcnow()
        elif a == "rollout":
            obs = list(session.scalars(select(AbObservation).where(AbObservation.test_id == t.id)))
            ev = evaluate(t, obs)
            if not ev["significant"]:
                raise AuthError(409, "No statistically significant winner yet: keep the test running")
            winner = next(v for v in t.variants if v["key"] == "B")
            mv = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.model_name == t.model_name,
                                                           ModelVersion.version == winner["version"]))
            fails = check_gates(ws, mv, session=session, to_stage="production") + d.policy_failures(ws, mv)
            if mv.stage != "production":
                fails.append(f"v{mv.version} is in stage '{mv.stage}': promote it to production first")
            if fails:
                raise AuthError(422, "Blocked by workspace policy: " + "; ".join(map(str, fails)))
            live = session.scalar(select(Deployment).where(Deployment.workspace_id == ws.id, Deployment.model_name == t.model_name,
                                                           Deployment.environment == "production",
                                                           Deployment.status.in_(("active", "canary", "shadow"))))
            new = Deployment(workspace_id=ws.id, model_name=t.model_name, version=mv.version, environment="production", strategy="direct",
                             traffic_pct=100, status="active", name=live.name if live else None,
                             config=dict(live.config or {}) if live else {}, endpoint=live.endpoint if live else None,
                             replaces_id=live.id if live else None, notes=f"A/B test winner: {t.name}", created_by=user.id)
            if live:
                live.status, live.updated_at = "retired", utcnow()
            session.add(new)
            t.status, t.winner, t.ended_at = "completed", "B", utcnow()
        else:
            raise AuthError(409, f"Can't {a} a {t.status} test")
        audit(session, user.email or user.subject, f"abtest.{a}", workspace=ws.name, target=t.name)
        return {"id": t.id, "status": t.status, "winner": t.winner}

    @app.get("/api/workspaces/{ws_name}/console/ab-tests")
    def ab_overview(ws_name: str, selected: str | None = None, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        now = utcnow()
        tests = list(session.scalars(select(AbTest).where(AbTest.workspace_id == ws.id).order_by(AbTest.started_at.desc())))
        ids = [t.id for t in tests]
        obs = list(session.scalars(select(AbObservation).where(AbObservation.test_id.in_(ids)))) if ids else []
        by: dict = defaultdict(list)
        for o in obs:
            by[o.test_id].append(o)
        evals = {t.id: evaluate(t, by[t.id]) for t in tests}
        done = [t for t in tests if t.status == "completed"]
        day_ago = now - dt.timedelta(hours=24)
        traffic = sum(o.requests for o in obs if o.segment is None and aware(o.ts) >= day_ago)
        run_conf = [evals[t.id]["confidence"] for t in tests if t.status == "running" and evals[t.id]["confidence"] is not None]
        durations = [((aware(t.ended_at) or now) - aware(t.started_at)).total_seconds() for t in done]
        sel = next((t for t in tests if t.id == selected), None) or next((t for t in tests if t.status == "running"), tests[0] if tests else None)
        return {
            "kpis": {"active": sum(1 for t in tests if t.status in ("running", "paused")),
                     "running": sum(1 for t in tests if t.status == "running"), "completed": len(done),
                     "win_rate": round(sum(1 for t in done if t.winner == "B") / len(done) * 100, 1) if done else None,
                     "avg_duration_s": round(mean(durations) or 0) if durations else None, "traffic_24h": traffic,
                     "confidence": round(mean(run_conf) or 0, 1) if run_conf else None},
            "tests": [{"id": t.id, "name": t.name, "use_case": t.use_case, "status": t.status, "modality": None} for t in tests],
            "selected": detail(session, t=sel, obs=by[sel.id], ev=evals[sel.id], now=now) if sel else None,
        }

    def detail(session, *, t: AbTest, obs, ev, now) -> dict:
        day_ago = now - dt.timedelta(hours=24)
        recent = [o for o in obs if o.segment is None and aware(o.ts) >= day_ago]
        metrics = [t.primary_metric, *[m for m in t.secondary_metrics if m != t.primary_metric]]

        def wmean(rows, m):
            vals = [(o.metrics.get(m), o.requests or 1) for o in rows if o.metrics.get(m) is not None]
            tot = sum(w for _, w in vals)
            return round(sum(v * w for v, w in vals) / tot, 4) if tot else None
        live = []
        for v in t.variants:
            rows = [o for o in recent if o.variant == v["key"]]
            live.append({"key": v["key"], "role": v["role"], "version": v["version"], "traffic_pct": v["traffic_pct"],
                         "requests": sum(o.requests for o in rows), "metrics": {m: wmean(rows, m) for m in metrics}})
        started = aware(t.started_at)
        end = started + dt.timedelta(days=t.duration_days)
        first = min((aware(o.ts) for o in obs), default=None)
        steps = [{"label": "Setup experiment", "state": "done", "at": iso(started)},
                 {"label": "Traffic rolling out (100%)", "state": "done" if first else "pending", "at": iso(first)},
                 {"label": "Collecting results", "state": "done" if t.status in ("completed", "stopped") or now >= end
                  else "active" if first else "pending", "at": None},
                 {"label": "Statistical evaluation", "state": "done" if t.status == "completed" else "pending",
                  "eta": iso(end - dt.timedelta(days=1))},
                 {"label": "Declare winner", "state": "done" if t.winner else "pending", "eta": iso(end)}]
        keys = day_keys(max(1, min(30, (now - started).days + 1)), now)
        trend: dict = {}
        for v in ("A", "B"):
            per = defaultdict(list)
            for o in obs:
                if o.variant == v and o.segment is None and o.metrics.get(t.primary_metric) is not None:
                    per[aware(o.ts).strftime("%Y-%m-%d")].append(o.metrics[t.primary_metric])
            trend[v] = [round(mean(per[k]) or 0, 4) if per.get(k) else None for k in keys]
        segs: dict = defaultdict(dict)
        for o in obs:
            if o.segment and o.metrics.get(t.primary_metric) is not None:
                segs[o.segment].setdefault(o.variant, []).append(o.metrics[t.primary_metric])
        segments = [{"segment": s, "A": round(mean(v.get("A", [])) or 0, 4) if v.get("A") else None,
                     "B": round(mean(v.get("B", [])) or 0, 4) if v.get("B") else None} for s, v in segs.items()]
        for s in segments:
            s["delta"] = round(s["B"] - s["A"], 4) if s["A"] is not None and s["B"] is not None else None
        a_lat = next((x["metrics"].get("latency_p95_ms") for x in live if x["key"] == "A"), None)
        b_lat = next((x["metrics"].get("latency_p95_ms") for x in live if x["key"] == "B"), None)
        lat_change = round((b_lat - a_lat) / a_lat * 100, 1) if a_lat and b_lat else None
        b = next(v for v in t.variants if v["key"] == "B")
        if t.winner:
            rec = {"action": "done", "title": f"v{b['version']} rolled out", "text": "The winner is serving production traffic."}
        elif ev["significant"] and (lat_change is None or lat_change <= 10):
            rec = {"action": "rollout", "title": f"Deploy v{b['version']} to Production",
                   "text": f"v{b['version']} shows a statistically significant improvement ({ev['improvement_pct']:+.2f}% "
                           f"{t.primary_metric.upper()}) with {ev['confidence']:.2f}% confidence"
                           + (f" and {'lower' if lat_change < 0 else 'similar'} latency ({lat_change:+.1f}%)." if lat_change is not None else ".")}
        elif ev["p_value"] is None:
            rec = {"action": "keep_running", "title": "Keep collecting data", "text": "Not enough reporting windows yet for a test."}
        else:
            rec = {"action": "keep_running", "title": "No significant winner yet",
                   "text": f"p-value {ev['p_value']:.4f}: keep the test running or stop it and keep the control."}
        return {"id": t.id, "name": t.name, "use_case": t.use_case, "status": t.status, "model_name": t.model_name,
                "started_at": iso(t.started_at), "expires_at": iso(end), "ended_at": iso(t.ended_at),
                "objective": t.objective, "primary_metric": t.primary_metric, "secondary_metrics": t.secondary_metrics,
                "hypothesis": t.hypothesis, "audience": t.audience, "duration_days": t.duration_days,
                "days_left": max(0, (end - now).days) if t.status == "running" else 0,
                "owner": person(session, t.created_by), "variants": live,
                "traffic_24h": sum(x["requests"] for x in live), "steps": steps, "stats": ev,
                "trend": {"days": keys, **trend}, "segments": segments, "latency_change_pct": lat_change, "recommendation": rec}
