"""Tabular engine overview: datasets, storage, quality, usage, lineage and profiling at a glance.

Everything comes from the dataset versions the Hub stores (their profile and quality summaries are
computed by :mod:`mlpilot.quality` on upload). "Usage" counts how often other records reference a
dataset: batch jobs that scored it, models trained on it, drift reports and derived versions.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter

from fastapi import Depends
from sqlalchemy import select

from ..db import ComputeJob, Dataset, DriftReportRow, ModelVersion, User
from .common import aware, change_pct, day_keys, iso, mean, window
from .governance import latest_datasets

SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def _issues(ds: Dataset) -> list[dict]:
    return [i for i in (ds.quality or {}).get("issues", []) if (i.get("severity") or "").lower() in ("critical", "high", "medium", "low")]


def _profile_metrics(ds: Dataset) -> dict:
    prof = ds.profile or {}
    cols = prof.get("columns") or []
    nums = [c.get("stats") or {} for c in cols if isinstance(c.get("stats"), dict) and "mean" in (c.get("stats") or {})]
    skews = [abs(s["skew"]) for s in nums if isinstance(s.get("skew"), (int, float))]
    outl = sum(int(s.get("outliers") or 0) for s in nums)
    rows = ds.rows or prof.get("rows") or 0
    missing = prof.get("missing_pct")
    return {"completeness": round(100 - missing, 2) if isinstance(missing, (int, float)) else None,
            "skewness": round(sum(skews) / len(skews), 3) if skews else None,
            "distinct": round(sum(int(c.get("unique") or 0) for c in cols) / len(cols), 1) if cols else None,
            "outlier_rate": round(outl / (rows * len(nums)) * 100, 3) if rows and nums else None}


def add_tabular_routes(app, d):
    db, current_user, workspace, authorize = d.db, d.current_user, d.workspace, d.authorize

    @app.get("/api/workspaces/{ws_name}/console/tabular")
    def tabular_view(ws_name: str, days: int = 7, user: User = Depends(current_user), session=Depends(db, scope="function")):
        ws = workspace(session, ws_name)
        authorize(session, user, ws, "viewer")
        days = max(1, min(days, 90))
        now, start, prev = window(days)
        every = list(session.scalars(select(Dataset).where(Dataset.workspace_id == ws.id).order_by(Dataset.created_at)))
        latest = [ds for ds in latest_datasets(session, ws.id) if (ds.status or "active") != "deleted"]
        then = latest_datasets(session, ws.id, until=start)
        by_id = {ds.id: ds for ds in every}

        def healthy_pct(rows):
            scored = [ds for ds in rows if ds.quality_score is not None]
            return round(sum(1 for ds in scored if ds.quality_score >= 80) / len(scored) * 100, 1) if scored else None

        def issue_count(rows):
            return sum(1 for ds in rows for i in _issues(ds) if (i.get("severity") or "").lower() in ("critical", "high", "medium"))
        size, size_b = sum(ds.size_bytes or 0 for ds in every), sum(ds.size_bytes or 0 for ds in every if aware(ds.created_at) < start)
        h, h_b = healthy_pct(latest), healthy_pct(then)
        iss, iss_b = issue_count(latest), issue_count(then)

        dist = Counter("archived" if (ds.status or "") == "archived" else (ds.environment or "unassigned") for ds in latest)

        # storage over time: everything stored, and just the newest version of each dataset ("active")
        keys = day_keys(days, now)
        total_s, active_s = [], []
        for k in keys:
            end = dt.datetime.fromisoformat(k).replace(tzinfo=dt.timezone.utc) + dt.timedelta(days=1)
            upto = [ds for ds in every if aware(ds.created_at) < end]
            total_s.append(sum(ds.size_bytes or 0 for ds in upto))
            newest: dict = {}
            for ds in upto:
                if ds.name not in newest or ds.version > newest[ds.name].version:
                    newest[ds.name] = ds
            active_s.append(sum(ds.size_bytes or 0 for ds in newest.values()))

        # usage: references from jobs, models, drift reports and derived versions
        refs: Counter = Counter()
        for j in session.scalars(select(ComputeJob).where(ComputeJob.workspace_id == ws.id)):
            did = (j.config or {}).get("dataset_id")
            if did in by_id:
                refs[by_id[did].name] += 1
        for mv in session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id)):
            n = (mv.details or {}).get("training_dataset")
            if n:
                refs[n] += 1
        for r in session.scalars(select(DriftReportRow).where(DriftReportRow.workspace_id == ws.id)):
            for did in (r.reference_id, r.current_id):
                if did in by_id:
                    refs[by_id[did].name] += 1
        for ds in every:
            if ds.parent_id in by_id:
                refs[by_id[ds.parent_id].name] += 1
        total_refs = sum(refs.values()) or 1

        issues = sorted(({"severity": (i.get("severity") or "").lower(), "title": i.get("title") or i.get("message"),
                          "message": i.get("message"), "column": i.get("column"), "affected": i.get("affected"),
                          "dataset": ds.name, "dataset_id": ds.id, "at": iso(ds.created_at)} for ds in latest for i in _issues(ds)),
                        key=lambda x: (SEV_ORDER.get(str(x["severity"]), 9), -(aware(by_id[str(x["dataset_id"])].created_at).timestamp())))

        # lineage by lake zone, with the parent links between versions and the models trained on them
        zones: dict = {"bronze": [], "silver": [], "gold": [], "unassigned": []}
        for ds in sorted(latest, key=lambda x: -(x.size_bytes or 0)):
            zones[ds.zone if ds.zone in zones else "unassigned"].append(ds.name)
        edges = sorted({(by_id[ds.parent_id].name, ds.name) for ds in every if ds.parent_id in by_id and by_id[ds.parent_id].name != ds.name})
        trained: dict = {}
        for mv in session.scalars(select(ModelVersion).where(ModelVersion.workspace_id == ws.id)):
            n = (mv.details or {}).get("training_dataset")
            if n:
                trained.setdefault(n, set()).add(mv.model_name)

        # profiling insights: across the newest versions, with a daily series over the period's uploads
        pm = [_profile_metrics(ds) for ds in latest]
        series: dict = {k: [] for k in ("completeness", "skewness", "distinct", "outlier_rate")}
        for k in keys:
            day = [_profile_metrics(ds) for ds in every if aware(ds.created_at).strftime("%Y-%m-%d") == k]
            for m in series:
                series[m].append(mean(x[m] for x in day))
        last = max((aware(ds.created_at) for ds in every), default=None)
        return {
            "period_days": days,
            "kpis": {"datasets": len(latest), "datasets_change": change_pct(len(latest), len(then)),
                     "storage_bytes": size, "storage_change": change_pct(size, size_b),
                     "healthy_pct": h, "healthy_change_pp": round(h - h_b, 1) if h is not None and h_b is not None else None,
                     "issues": iss, "issues_change": change_pct(iss, iss_b), "last_ingestion": iso(last),
                     "versions": len(every)},
            "distribution": [{"key": k, "count": n} for k, n in dist.most_common()],
            "storage": {"days": keys, "total": total_s, "active": active_s},
            "quality_score": round(mean(ds.quality_score for ds in latest) or 0, 1) if any(ds.quality_score is not None for ds in latest) else None,
            "top_usage": [{"name": n, "refs": c, "pct": round(c / total_refs * 100, 1)} for n, c in refs.most_common(5)],
            "recent": [{"id": ds.id, "name": ds.name, "version": ds.version, "format": ds.format or "parquet", "zone": ds.zone,
                        "size_bytes": ds.size_bytes, "rows": ds.rows, "columns": ds.columns, "created_at": iso(ds.created_at),
                        "quality_score": ds.quality_score, "environment": ds.environment}
                       for ds in sorted(latest, key=lambda x: aware(x.created_at), reverse=True)],
            "issues": issues[:50], "issues_total": len(issues),
            "lineage": {"zones": zones, "edges": [{"from": a, "to": b} for a, b in edges],
                        "models": [{"dataset": k, "models": sorted(v)} for k, v in trained.items()]},
            "profiling": {"completeness": mean(x["completeness"] for x in pm), "skewness": mean(x["skewness"] for x in pm),
                          "distinct": mean(x["distinct"] for x in pm), "outlier_rate": mean(x["outlier_rate"] for x in pm),
                          "series": {"days": keys, **series}},
        }
