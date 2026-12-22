"""Drift detection: reports computed by MLPilot's drift engine, and the drift overview.

``POST .../drift/reports`` compares two dataset versions (reference vs current) with
:mod:`mlpilot.monitoring.drift` - PSI, JS distance, chi-square, unseen categories and missing-rate
jumps per feature - stores per-feature histograms for the distribution charts, optionally the
drift of each segment of a column, and raises an alert when drift is high.
"""

from __future__ import annotations

import io
from collections import Counter

import numpy as np
import polars as pl
from fastapi import Depends
from pydantic import BaseModel, Field
from sqlalchemy import select

from ..db import Alert, Dataset, DriftReportRow, User, Workspace
from ..security import AuthError, audit
from .common import aware, change_pct, day_keys, iso, mean, psi_level, window


class DriftIn(BaseModel):
    reference_dataset_id: str
    current_dataset_id: str
    entity_name: str | None = Field(default=None, max_length=100)    # default: the current dataset's name
    entity_kind: str = Field(default="dataset", pattern="^(dataset|model)$")
    drift_type: str = Field(default="data", pattern="^(data|feature|prediction)$")
    columns: list | None = None
    segment_column: str | None = None
    bins: int = Field(default=20, ge=5, le=50)
    sample_rows: int = Field(default=200_000, ge=100, le=5_000_000)


def compute_drift(ref: pl.DataFrame, cur: pl.DataFrame, *, columns=None, bins: int = 20, segment_column: str | None = None) -> dict:
    """Per-feature drift with histograms, plus per-segment drift (the largest feature PSI in each segment)."""
    from ...monitoring.drift import Baseline, compare_column
    cols = [c for c in (columns or ref.columns) if c in cur.columns and c != segment_column]
    base = Baseline.fit(ref, cols, bins)
    feats = []
    for name, cb in base.columns.items():
        row = compare_column(cb, cur[name])
        counts = np.asarray(cb.counts(cur[name]), float)
        cur_p = (counts / counts.sum()).tolist() if counts.sum() else [0.0] * len(counts)
        labels = [str(x) for x in cb.labels]
        # numeric bins: a readable centre per bin for the density charts
        centres = None
        if cb.kind == "numeric" and cb.edges:
            e = list(cb.edges)
            lo = float(ref[name].cast(pl.Float64, strict=False).min() or e[0])
            hi = float(ref[name].cast(pl.Float64, strict=False).max() or e[-1])
            full = [lo, *e, hi]
            centres = [round((full[i] + full[i + 1]) / 2, 6) for i in range(len(full) - 1)]
        hist = None
        if cb.kind == "numeric":                       # equal-width densities over a shared range, for the charts
            a = ref[name].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
            b = cur[name].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
            if a.size and b.size:
                lo, hi = np.percentile(np.concatenate([a, b]), [0.5, 99.5])
                if hi > lo:
                    edges = np.linspace(lo, hi, 41)
                    ha, _ = np.histogram(a, edges, density=True)
                    hb, _ = np.histogram(b, edges, density=True)
                    hist = {"x": [round(float((edges[i] + edges[i + 1]) / 2), 6) for i in range(40)],
                            "reference": [round(float(v), 8) for v in ha], "current": [round(float(v), 8) for v in hb]}
        level = psi_level(row["psi"])
        if row["severity"] == "major":
            level = "high"
        elif row["severity"] == "moderate" and level in ("none", "low"):
            level = "moderate"
        feats.append({"feature": name, "kind": cb.kind, "psi": row["psi"], "js_distance": row["js_distance"],
                      "p_value": row["p_value"], "level": level, "mean_reference": row["mean_ref"], "mean_current": row["mean_cur"],
                      "missing_reference": row["missing_ref"], "missing_current": row["missing_cur"],
                      "unseen_share": row["unseen_share"], "labels": labels, "centres": centres, "hist": hist,
                      "reference": [round(float(x), 6) for x in cb.proportions], "current": [round(float(x), 6) for x in cur_p]})
    feats.sort(key=lambda f: -(f["psi"] or 0))
    segments = []
    if segment_column and segment_column in ref.columns and segment_column in cur.columns:
        for value, _ in Counter(cur[segment_column].cast(pl.String).to_list()).most_common(8):
            r = ref.filter(pl.col(segment_column).cast(pl.String) == value)
            c = cur.filter(pl.col(segment_column).cast(pl.String) == value)
            if r.height < 30 or c.height < 30:
                continue
            sub = compute_drift(r, c, columns=cols, bins=min(bins, 10))
            top = sub["features"][0] if sub["features"] else None
            segments.append({"segment": value, "psi": top["psi"] if top else 0.0, "feature": top["feature"] if top else None,
                             "level": top["level"] if top else "none", "rows": c.height})
        segments.sort(key=lambda s: -s["psi"])
    return {"features": feats, "segments": segments}


def add_drift_routes(app, d):
    db, current_user, workspace, authorize, store = d.db, d.current_user, d.workspace, d.authorize, d.store

    def load(ds: Dataset, n: int) -> pl.DataFrame:
        if ds.external:
            from ...bigdata import open_dataset
            return open_dataset(ds.artifact_uri).sample(n)
        df = pl.read_parquet(io.BytesIO(store.get(ds.artifact_uri)))
        return df.sample(n, seed=0) if df.height > n else df

    @app.post("/api/workspaces/{ws_name}/drift/reports", status_code=201)
    def create_drift_report(ws_name: str, body: DriftIn, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "data_scientist")
        ref_ds, cur_ds = session.get(Dataset, body.reference_dataset_id), session.get(Dataset, body.current_dataset_id)
        if ref_ds is None or cur_ds is None or ref_ds.workspace_id != ws.id or cur_ds.workspace_id != ws.id:
            raise AuthError(404, "Dataset not found")
        ref, cur = load(ref_ds, body.sample_rows), load(cur_ds, body.sample_rows)
        out = compute_drift(ref, cur, columns=body.columns, bins=body.bins, segment_column=body.segment_column)
        top = out["features"][0] if out["features"] else None
        psi = top["psi"] if top else 0.0
        levels = {f["level"] for f in out["features"]}
        level = "high" if "high" in levels else "moderate" if "moderate" in levels else "none"
        name = body.entity_name or cur_ds.name
        rep = DriftReportRow(workspace_id=ws.id, entity_kind=body.entity_kind, entity_name=name, drift_type=body.drift_type,
                             reference_id=ref_ds.id, current_id=cur_ds.id, psi=psi, level=level, features=out["features"],
                             segments=out["segments"], rows_reference=ref.height, rows_current=cur.height)
        session.add(rep)
        session.flush()
        if level == "high" and top:
            session.add(Alert(workspace_id=ws.id, severity="high", category="data_drift", entity=name,
                              title=f"High data drift detected for {top['feature']} (PSI: {psi:.2f})",
                              details={"report_id": rep.id, "feature": top["feature"], "psi": psi}))
        audit(session, user.email or user.subject, "drift.report_created", workspace=ws.name, target=name,
              details={"report_id": rep.id, "psi": psi, "level": level, "reference": ref_ds.id, "current": cur_ds.id})
        return {"id": rep.id, "entity": name, "psi": psi, "level": level,
                "drifted_features": [f["feature"] for f in out["features"] if f["level"] in ("moderate", "high")]}

    @app.get("/api/drift/reports/{report_id}")
    def get_drift_report(report_id: str, user: User = Depends(current_user), session=Depends(db, scope="function")):
        r = session.get(DriftReportRow, report_id)
        if r is None:
            raise AuthError(404, "Report not found")
        authorize(session, user, session.get(Workspace, r.workspace_id), "viewer")
        return {"id": r.id, "entity_kind": r.entity_kind, "entity_name": r.entity_name, "drift_type": r.drift_type, "psi": r.psi,
                "level": r.level, "features": r.features, "segments": r.segments, "rows_reference": r.rows_reference,
                "rows_current": r.rows_current, "created_at": iso(r.created_at)}

    @app.get("/api/workspaces/{ws_name}/console/drift")
    def drift_overview(ws_name: str, days: int = 7, dataset: str | None = None, feature: str | None = None,
                       user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        reports = list(session.scalars(select(DriftReportRow).where(DriftReportRow.workspace_id == ws.id)
                                       .order_by(DriftReportRow.created_at)))
        latest: dict = {}
        history: dict = {}
        for r in reports:
            history.setdefault(r.entity_name, []).append(r)
            latest[r.entity_name] = r
        cur = list(latest.values())
        before = {}
        for r in reports:
            if aware(r.created_at) < start:
                before[r.entity_name] = r
        lv = Counter(r.level for r in cur)
        avg_psi = mean(mean(f["psi"] for f in r.features) for r in cur)
        avg_psi_prev = mean(mean(f["psi"] for f in r.features) for r in before.values())
        drifted = [r for r in cur if r.level != "none"]
        drifted_prev = [r for r in before.values() if r.level != "none"]
        keys = day_keys(days, now)
        trend = {"none": [0] * days, "moderate": [0] * days, "high": [0] * days}
        for i, k in enumerate(keys):
            state: dict = {}
            for r in reports:
                if aware(r.created_at).strftime("%Y-%m-%d") <= k:
                    state[r.entity_name] = r.level
            for lvl in state.values():
                trend[lvl if lvl in trend else "none"][i] += 1

        def prev_psi(r: DriftReportRow, feat: str | None = None):
            h = [o for o in history[r.entity_name] if o.id != r.id and aware(o.created_at) <= aware(r.created_at)]
            if not h:
                return None
            if feat is None:
                return h[-1].psi
            return next((f["psi"] for f in h[-1].features if f["feature"] == feat), None)

        top_entities = [{"name": r.entity_name, "kind": r.entity_kind, "drift_type": r.drift_type, "psi": r.psi, "level": r.level,
                         "change": change_pct(r.psi, prev_psi(r)), "report_id": r.id, "created_at": iso(r.created_at)}
                        for r in sorted(cur, key=lambda r: -r.psi)]
        sel = latest.get(dataset) if dataset else (max(cur, key=lambda r: r.psi) if cur else None)
        sel_feats, dist, segments = [], None, []
        if sel is not None:
            sel_feats = [{"feature": f["feature"], "psi": f["psi"], "level": f["level"], "reference": f["reference"],
                          "current": f["current"], "hist": f.get("hist"), "change": change_pct(f["psi"], prev_psi(sel, f["feature"]))}
                         for f in sel.features]
            fs = next((f for f in sel.features if f["feature"] == feature), None) or (sel.features[0] if sel.features else None)
            if fs:
                dist = {k: fs.get(k) for k in ("feature", "kind", "labels", "centres", "reference", "current", "psi", "level",
                                               "mean_reference", "mean_current", "hist")}
                dist["features"] = [f["feature"] for f in sel.features]
            prev_seg = {}
            h = [o for o in history[sel.entity_name] if o.id != sel.id]
            if h:
                prev_seg = {s["segment"]: s["psi"] for s in h[-1].segments or []}
            segments = [{**s, "change": change_pct(s["psi"], prev_seg.get(s["segment"]))} for s in sel.segments or []]
        high = [r for r in cur if r.level == "high"]
        alert = None
        if high:
            r = max(high, key=lambda r: r.psi)
            f0 = r.features[0] if r.features else {}
            alert = {"dataset": r.entity_name, "feature": f0.get("feature"), "psi": r.psi, "level": "high",
                     "change": change_pct(r.psi, prev_psi(r))}
        trend_change = change_pct(len(drifted), len(drifted_prev))
        insights = []
        if high:
            insights.append(f"{len(high)} entit{'y has' if len(high) == 1 else 'ies have'} high drift and need immediate attention.")
        if alert and alert["feature"]:
            insights.append(f"{alert['feature']} has the highest drift (PSI: {alert['psi']:.2f}).")
        if trend_change is not None:
            insights.append(f"Drifted entities {'increased' if trend_change > 0 else 'decreased'} {abs(trend_change):.0f}% "
                            f"over the last {days} days.")
        if not insights:
            insights.append("No significant drift in the monitored entities.")
        actions = []
        if alert:
            actions += [f"Investigate the data source for {alert['feature']}.", "Validate the data pipeline and upstream changes."]
            from ..db import ModelVersion
            prod = session.scalar(select(ModelVersion).where(ModelVersion.workspace_id == ws.id, ModelVersion.stage == "production")
                                  .order_by(ModelVersion.created_at.desc()).limit(1))
            if prod:
                actions.append(f"Consider retraining the model ({prod.model_name} v{prod.version}).")
        return {
            "period_days": days,
            "kpis": {"monitored": len(cur), "monitored_change": change_pct(len(cur), len(before)),
                     "no_drift": lv.get("none", 0), "moderate": lv.get("moderate", 0), "high": lv.get("high", 0),
                     "drifted_datasets": sum(1 for r in drifted if r.entity_kind == "dataset"),
                     "drifted_datasets_change": change_pct(sum(1 for r in drifted if r.entity_kind == "dataset"),
                                                           sum(1 for r in drifted_prev if r.entity_kind == "dataset")),
                     "drifted_models": sum(1 for r in drifted if r.entity_kind == "model"),
                     "drifted_models_change": change_pct(sum(1 for r in drifted if r.entity_kind == "model"),
                                                         sum(1 for r in drifted_prev if r.entity_kind == "model")),
                     "avg_psi": round(avg_psi, 3) if avg_psi is not None else None, "avg_psi_change": change_pct(avg_psi, avg_psi_prev)},
            "summary": {"none": lv.get("none", 0), "moderate": lv.get("moderate", 0), "high": lv.get("high", 0)},
            "trend": {"days": keys, **trend},
            "by_type": dict(Counter(r.drift_type for r in drifted)),
            "alert": alert,
            "entities": top_entities,
            "selected": sel.entity_name if sel else None,
            "features": sel_feats,
            "distribution": dist,
            "segments": segments,
            "insights": insights,
            "actions": actions,
        }
