"""The model-risk dossier: one document a credit committee, a model-risk team or an auditor can read about a
model version, put together from what the Hub already recorded.

Sections: purpose and use, data, methodology, performance, fairness (outcome rates by group in the training
data), explainability, approvals and history, monitoring, limitations, and the sign-off block. Facts the Hub
doesn't have are listed as gaps to fill in, never made up.

It follows the structure model-risk teams commonly ask for (model inventory, development evidence,
independent validation, approval, ongoing monitoring) and is meant to support your own model-risk policy
and your regulator's expectations. It is not a certification of compliance with any regulation.

``GET /api/workspaces/{ws}/models/{name}/versions/{v}/risk-dossier?format=html|pdf|json&sensitive=Gender,State``
"""

from __future__ import annotations

import datetime as dt
import html
import io

import polars as pl
from sqlalchemy import or_, select

from .db import (Alert, AuditEntry, Dataset, Deployment, DriftReportRow, ModelVersion, MonitorResult, PromotionRequest, Run,
                 User, Workspace)

SENSITIVE_HINTS = ("gender", "sex", "age", "religion", "caste", "category", "state", "city", "region", "marital", "disab",
                   "language", "pin", "pincode")
PRIMARY = ("test_roc_auc", "test_auc", "test_f1", "test_accuracy", "test_r2", "test_rmse", "test_mae", "test_mape")


def _iso(t):
    return t.isoformat(timespec="seconds") if t else None


def _who(session, uid):
    u = session.get(User, uid) if uid else None
    return (u.email or u.name or u.subject) if u else None


def _positive(values: list) -> object:
    for p in ("Yes", "yes", "Y", "1", 1, True, "True", "Default", "Defaulted", "Fraud", "Churned"):
        if p in values:
            return p
    return sorted(values, key=str)[-1] if values else None


def fairness_by_group(df: pl.DataFrame, target: str, columns: list[str], *, min_group: int = 30) -> list[dict]:
    """Outcome rates by group in the training data, with each group's ratio to the most favoured group
    (the "four-fifths" screen: a ratio under 0.8 deserves a look). These are rates in the data, not the
    model's decisions."""
    if target not in df.columns:
        return []
    y = df[target]
    out = []
    numeric_target = y.dtype.is_numeric() and y.n_unique() > 2
    pos = None if numeric_target else _positive(y.drop_nulls().unique().to_list())
    for col in columns:
        if col not in df.columns or col == target:
            continue
        s = df[col]
        if s.dtype.is_numeric() and s.n_unique() > 12:
            try:
                s = s.qcut(4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"], allow_duplicates=True).cast(pl.String)
            except Exception:  # noqa: BLE001
                continue
        frame = pl.DataFrame({"g": s.cast(pl.String), "y": (y == pos).cast(pl.Float64) if pos is not None else y.cast(pl.Float64)})
        grp = (frame.drop_nulls().group_by("g").agg(pl.len().alias("n"), pl.col("y").mean().alias("rate"))
               .filter(pl.col("n") >= min_group).sort("n", descending=True).head(15))
        if grp.height < 2:
            continue
        rates = grp["rate"].to_list()
        # the favourable outcome is the absence of the positive label (no default, no fraud ...) for classification
        fav = [1 - r for r in rates] if pos is not None else rates
        best = max(fav) or 1e-9
        groups = [{"group": g, "rows": int(n), "outcome_rate": round(float(r), 4), "ratio_to_best": round(float(f / best), 3)}
                  for g, n, r, f in zip(grp["g"], grp["n"], rates, fav)]
        worst = min(x["ratio_to_best"] for x in groups)
        out.append({"column": col, "positive_outcome": pos, "groups": groups, "lowest_ratio": worst,
                    "flag": worst < 0.8})
    return out


def build(session, ws: Workspace, mv: ModelVersion, *, frame_loader=None, sensitive: list[str] | None = None) -> dict:
    det = mv.details or {}
    run = session.get(Run, mv.run_id) if mv.run_id else None
    ref = (run.datasets or [None])[0] if run and run.datasets else None
    ds = None
    if isinstance(ref, dict) and ref.get("id"):
        ds = session.get(Dataset, ref["id"])
    elif isinstance(ref, str):
        ds = session.get(Dataset, ref)
    gaps: list[str] = []

    metrics = {k: v for k, v in (mv.metrics or {}).items() if isinstance(v, (int, float))}
    headline = next(((k, metrics[k]) for k in PRIMARY if k in metrics), None)
    train_metrics = {k: v for k, v in metrics.items() if k.startswith(("train_", "cv_"))}
    test_metrics = {k: v for k, v in metrics.items() if k.startswith("test_")}
    gap = None
    for k, v in test_metrics.items():
        tk = "train_" + k[5:]
        if tk in train_metrics and isinstance(train_metrics[tk], (int, float)) and k[5:] in ("roc_auc", "auc", "accuracy", "f1", "r2"):
            gap = {"metric": k[5:], "train": train_metrics[tk], "test": v, "difference": round(train_metrics[tk] - v, 4)}
            break

    data = None
    fairness: list[dict] = []
    if ds is not None:
        cols = list((ds.schema or {}).keys())
        data = {"name": ds.name, "version": ds.version, "rows": ds.rows, "columns": ds.columns, "source": ds.source,
                "fingerprint": ds.fingerprint, "quality_score": ds.quality_score, "created_at": _iso(ds.created_at),
                "personal_data_columns": sorted((ds.personal_data or {}).keys()), "purpose": ds.purpose,
                "lawful_basis": ds.lawful_basis, "schema": ds.schema}
        if not ds.purpose:
            gaps.append("The training dataset has no recorded purpose (Data Lake → dataset → privacy: purpose and lawful basis)")
        wanted = sensitive or [c for c in cols if any(h in c.lower() for h in SENSITIVE_HINTS)]
        if frame_loader and mv.target and wanted:
            try:
                fairness = fairness_by_group(frame_loader(ds), mv.target, wanted)
            except Exception:  # noqa: BLE001
                gaps.append("The training data couldn't be read for the fairness section")
        if not wanted:
            gaps.append("No protected or proxy attributes were found or named: pass ?sensitive=<columns> to check outcome rates by group")
    else:
        gaps.append("The run that trained this version doesn't reference a Hub dataset, so data lineage and fairness are missing")

    promos = session.scalars(select(PromotionRequest).where(PromotionRequest.model_version_id == mv.id)
                             .order_by(PromotionRequest.created_at)).all()
    approvals = [{"to_stage": p.to_stage, "status": p.status, "requested_by": _who(session, p.requested_by),
                  "requested_at": _iso(p.created_at), "reason": p.reason, "decided_by": _who(session, p.decided_by),
                  "decided_at": _iso(p.decided_at), "note": p.decision_note} for p in promos]
    independent = [a for a in approvals if a["status"] == "approved" and a["decided_by"] and a["decided_by"] != a["requested_by"]]
    if not independent:
        gaps.append("No independent approval is recorded (an approver other than the requester): request a promotion to staging or production")

    tag = f"{mv.model_name}:v{mv.version}"
    history = [{"ts": _iso(a.ts), "actor": a.actor, "action": a.action, "target": a.target} for a in session.scalars(
        select(AuditEntry).where(AuditEntry.workspace == ws.name,
                                 or_(AuditEntry.target == tag, AuditEntry.target == mv.model_name,
                                     AuditEntry.target.like(f"{mv.model_name}-%"), AuditEntry.target.like(f"{tag}%")))
        .order_by(AuditEntry.ts).limit(200))]

    deps = session.scalars(select(Deployment).where(Deployment.workspace_id == ws.id, Deployment.model_name == mv.model_name,
                                                    Deployment.version == mv.version)).all()
    mon = session.scalars(select(MonitorResult).where(MonitorResult.workspace_id == ws.id, MonitorResult.model_name == mv.model_name)
                          .order_by(MonitorResult.checked_at.desc()).limit(12)).all()
    drift = session.scalars(select(DriftReportRow).where(DriftReportRow.workspace_id == ws.id, DriftReportRow.entity_name == mv.model_name)
                            .order_by(DriftReportRow.created_at.desc()).limit(12)).all()
    alerts = session.scalars(select(Alert).where(Alert.workspace_id == ws.id, Alert.entity.like(f"%{mv.model_name}%"))
                             .order_by(Alert.created_at.desc()).limit(20)).all()
    monitoring = {"deployments": [{"name": d.name, "environment": d.environment, "status": d.status, "created_at": _iso(d.created_at)} for d in deps],
                  "checks": [{"checked_at": _iso(m.checked_at), "rows": m.rows, "drift_share": m.drift_share, "metric": m.metric,
                              "value": m.metric_value} for m in mon],
                  "drift": [{"type": r.drift_type, "psi": r.psi, "level": r.level} for r in drift],
                  "alerts": [{"severity": a.severity, "title": a.title, "at": _iso(a.created_at), "acknowledged": a.acknowledged} for a in alerts]}
    if deps and not mon:
        gaps.append("The model is deployed but no monitoring checks are recorded: schedule drift and performance monitoring")

    importance = det.get("feature_importance") or []
    if not importance:
        gaps.append("No feature importance is stored for this version (published by AutoPilot runs and `publish_details`)")
    limitations = [
        "Performance was measured on a held-out sample of the training data; it can fall when the population or the economy changes.",
        "Outcome rates by group describe the training data, not the model's decisions; check approval rates by group once it is live.",
    ]
    if gap and gap["difference"] > 0.05:
        limitations.append(f"Training and test {gap['metric']} differ by {gap['difference']:.3f}: the model may be overfitting.")
    if any(f["flag"] for f in fairness):
        limitations.append("At least one group's favourable-outcome rate is under 80% of the best group's: review before use in decisions.")
    if mv.task in ("binary", "classification", "multiclass") and "test_roc_auc" in metrics and metrics["test_roc_auc"] < 0.7:
        limitations.append("ROC AUC is under 0.70: the model separates outcomes only weakly.")

    return {
        "title": f"Model-risk dossier: {mv.model_name} v{mv.version}",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "workspace": ws.name,
        "model": {"name": mv.model_name, "version": mv.version, "stage": mv.stage, "risk_tier": mv.risk, "task": mv.task,
                  "target": mv.target, "description": mv.description, "algorithm": det.get("algorithm"),
                  "input_features": det.get("input_features"), "created_by": _who(session, mv.created_by),
                  "created_at": _iso(mv.created_at), "artifact_sha256": mv.artifact_sha256, "model_sha256": mv.model_sha256,
                  "signed": mv.signed},
        "methodology": {"run": run.name if run else None, "parameters": run.params if run else {},
                        "validation": "Held-out test split" + (" and cross-validation" if any(k.startswith("cv_") for k in metrics) else ""),
                        "train_seconds": det.get("train_seconds")},
        "data": data,
        "performance": {"headline": {"metric": headline[0], "value": headline[1]} if headline else None, "test": test_metrics,
                        "train": train_metrics, "train_test_gap": gap, "confusion_matrix": det.get("confusion_matrix"),
                        "roc_curve": det.get("roc_curve")},
        "fairness": fairness,
        "explainability": {"feature_importance": importance[:20], "method": "Permutation importance on held-out data" if importance else None},
        "approvals": approvals,
        "history": history,
        "monitoring": monitoring,
        "limitations": limitations,
        "gaps": gaps,
        "disclaimer": "Prepared from the MLPilot Hub's records to support your model-risk policy. It is not a certification "
                      "of compliance with any regulation; your model-risk and compliance teams decide what is sufficient.",
    }


# ── rendering ───────────────────────────────────────────────────────────────
def _e(x) -> str:
    return html.escape("" if x is None else str(x))


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 10 else f"{v:,.2f}"
    return _e(v)


def _kv(rows) -> str:
    return "<table>" + "".join(f"<tr><th>{_e(k)}</th><td>{_fmt(v) if not isinstance(v, str) else _e(v)}</td></tr>"
                               for k, v in rows if v not in (None, "", [], {})) + "</table>"


def to_html(d: dict) -> str:
    m, p, data = d["model"], d["performance"], d["data"]
    css = ("body{font:14px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;color:#0f172a;max-width:960px;margin:32px auto;padding:0 24px}"
           "h1{font-size:24px;margin:0}h2{font-size:17px;margin:28px 0 8px;padding-top:12px;border-top:1px solid #e2e8f0}"
           "table{border-collapse:collapse;width:100%;margin:6px 0}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid #f1f5f9;"
           "vertical-align:top}th{color:#475569;font-weight:600;width:34%}.muted{color:#64748b}.flag{color:#b91c1c;font-weight:600}"
           ".gap{background:#fffbeb;border:1px solid #fde68a;border-radius:8px;padding:10px 14px}.sign td{height:44px}"
           "@media print{body{margin:0}}")
    parts = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_e(d['title'])}</title><style>{css}</style></head><body>",
             f"<h1>{_e(d['title'])}</h1><p class='muted'>Workspace {_e(d['workspace'])} · generated {_e(d['generated_at'][:16].replace('T', ' '))} UTC by MLPilot</p>"]
    parts.append("<h2>1. Model and intended use</h2>" + _kv([
        ("Model", f"{m['name']} v{m['version']}"), ("Stage", m["stage"]), ("Risk tier", m["risk_tier"] or "not set"),
        ("Task", m["task"]), ("Predicts", m["target"]), ("Description / intended use", m["description"] or "— to be written by the model owner"),
        ("Algorithm", m["algorithm"]), ("Input features", m["input_features"]), ("Developed by", m["created_by"]),
        ("Registered", m["created_at"]), ("Artifact SHA-256", m["artifact_sha256"]), ("Signed", "yes" if m["signed"] else "no")]))
    if data:
        parts.append("<h2>2. Data</h2>" + _kv([
            ("Training dataset", f"{data['name']} v{data['version']}"), ("Rows × columns", f"{data['rows']:,} × {data['columns']}"),
            ("Source", data["source"]), ("Fingerprint", data["fingerprint"]), ("Quality score", data["quality_score"]),
            ("Personal-data columns", ", ".join(data["personal_data_columns"]) or "none detected"),
            ("Purpose", data["purpose"] or "— not recorded"), ("Lawful basis", data["lawful_basis"] or "— not recorded")]))
    else:
        parts.append("<h2>2. Data</h2><p class='muted'>No Hub dataset is linked to the training run.</p>")
    meth = d["methodology"]
    parts.append("<h2>3. Methodology</h2>" + _kv([("Training run", meth["run"]), ("Validation", meth["validation"]),
                                                  ("Training time (s)", meth["train_seconds"])] +
                                                 [(f"Parameter: {k}", v if not isinstance(v, (list, dict)) else str(v)) for k, v in (meth["parameters"] or {}).items()]))
    rows = [(k[5:].replace("_", " "), v) for k, v in sorted(p["test"].items())]
    perf = _kv(rows) if rows else "<p class='muted'>No test metrics recorded.</p>"
    if p["train_test_gap"]:
        g = p["train_test_gap"]
        perf += f"<p>Train vs test {_e(g['metric'])}: {g['train']:.4f} vs {g['test']:.4f} (difference {g['difference']:.4f}).</p>"
    if p["confusion_matrix"]:
        cm = p["confusion_matrix"]
        perf += ("<table><tr><th></th><th>Predicted negative</th><th>Predicted positive</th></tr>"
                 + "".join(f"<tr><th>Actual {'negative' if i == 0 else 'positive'}</th>" + "".join(f"<td>{c:,}</td>" for c in r) + "</tr>"
                           for i, r in enumerate(cm)) + "</table>")
    parts.append("<h2>4. Performance (held-out data)</h2>" + perf)
    fair = ""
    for f in d["fairness"]:
        fair += (f"<h3 style='font-size:14px;margin:14px 0 4px'>{_e(f['column'])}"
                 + (" <span class='flag'>· review: a ratio is under 0.80</span>" if f["flag"] else "") + "</h3><table><tr><th>Group</th><th>Rows</th>"
                 f"<th>Rate of {_e(f['positive_outcome'] if f['positive_outcome'] is not None else 'outcome')}</th><th>Favourable-outcome ratio to best</th></tr>"
                 + "".join(f"<tr><td>{_e(g['group'])}</td><td>{g['rows']:,}</td><td>{g['outcome_rate']:.1%}</td>"
                           f"<td class='{'flag' if g['ratio_to_best'] < 0.8 else ''}'>{g['ratio_to_best']:.2f}</td></tr>" for g in f["groups"]) + "</table>")
    parts.append("<h2>5. Fairness</h2><p class='muted'>Outcome rates by group in the training data, with the four-fifths screen "
                 "(a group's favourable-outcome rate under 80% of the best group's deserves a review). These describe the data, not the "
                 "model's decisions.</p>" + (fair or "<p class='muted'>No groups were checked.</p>"))
    imp = d["explainability"]["feature_importance"]
    parts.append("<h2>6. Explainability</h2>" + ((f"<p class='muted'>{_e(d['explainability']['method'])}: the drop in performance when each "
                                                  "input is shuffled.</p><table><tr><th>Input</th><th>Importance</th></tr>"
                                                  + "".join(f"<tr><td>{_e(i['feature'])}</td><td>{i['importance']:.4f}</td></tr>" for i in imp) + "</table>")
                                                 if imp else "<p class='muted'>Not recorded.</p>"))
    ap = d["approvals"]
    parts.append("<h2>7. Approvals and history</h2>" + (("<table><tr><th>Request</th><th>By / when</th><th>Decision</th></tr>" + "".join(
        f"<tr><td>to {_e(a['to_stage'])}: {_e(a['reason'] or '')}</td><td>{_e(a['requested_by'])}<br><span class='muted'>{_e(a['requested_at'])}</span></td>"
        f"<td>{_e(a['status'])} {('by ' + _e(a['decided_by'])) if a['decided_by'] else ''}<br><span class='muted'>{_e(a['note'] or '')}</span></td></tr>"
        for a in ap) + "</table>") if ap else "<p class='muted'>No promotion requests.</p>")
        + (f"<p class='muted'>{len(d['history'])} audit-log entries for this model (tamper-evident hash chain).</p>" if d["history"] else ""))
    mon = d["monitoring"]
    parts.append("<h2>8. Ongoing monitoring</h2>" + _kv([
        ("Deployments of this version", ", ".join(f"{x['name']} ({x['environment']}, {x['status']})" for x in mon["deployments"]) or "none"),
        ("Monitoring checks", len(mon["checks"])), ("Drift reports", len(mon["drift"])),
        ("Open alerts", sum(1 for a in mon["alerts"] if not a["acknowledged"]))]))
    parts.append("<h2>9. Limitations</h2><ul>" + "".join(f"<li>{_e(x)}</li>" for x in d["limitations"]) + "</ul>")
    if d["gaps"]:
        parts.append("<h2>10. Gaps to close before approval</h2><div class='gap'><ul>" + "".join(f"<li>{_e(x)}</li>" for x in d["gaps"]) + "</ul></div>")
    parts.append("<h2>Sign-off</h2><table class='sign'><tr><th>Role</th><th>Name</th><th>Decision</th><th>Date</th></tr>"
                 + "".join(f"<tr><td>{r}</td><td></td><td></td><td></td></tr>" for r in ("Model owner", "Independent validator", "Model-risk / credit committee", "Compliance"))
                 + "</table>")
    parts.append(f"<p class='muted' style='margin-top:24px'>{_e(d['disclaimer'])}</p></body></html>")
    return "".join(parts)


def to_pdf(d: dict) -> bytes:
    """A plain-text PDF of the dossier (matplotlib, no extra dependency)."""
    import textwrap

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    lines: list[tuple[str, str]] = [("h1", d["title"]), ("muted", f"Workspace {d['workspace']} · generated {d['generated_at'][:16]} UTC")]
    m, p = d["model"], d["performance"]

    def sec(t):
        lines.append(("h2", t))

    def kv(k, v):
        if v not in (None, "", [], {}):
            lines.append(("p", f"{k}: {v}"))
    sec("1. Model and intended use")
    for k, v in [("Model", f"{m['name']} v{m['version']}"), ("Stage", m["stage"]), ("Risk tier", m["risk_tier"] or "not set"),
                 ("Task", m["task"]), ("Predicts", m["target"]), ("Intended use", m["description"] or "to be written by the model owner"),
                 ("Algorithm", m["algorithm"]), ("Developed by", m["created_by"]), ("Artifact SHA-256", m["artifact_sha256"])]:
        kv(k, v)
    sec("2. Data")
    if d["data"]:
        x = d["data"]
        for k, v in [("Dataset", f"{x['name']} v{x['version']}"), ("Rows x columns", f"{x['rows']:,} x {x['columns']}"),
                     ("Source", x["source"]), ("Personal-data columns", ", ".join(x["personal_data_columns"]) or "none detected"),
                     ("Purpose", x["purpose"] or "not recorded"), ("Lawful basis", x["lawful_basis"] or "not recorded")]:
            kv(k, v)
    else:
        lines.append(("p", "No Hub dataset is linked to the training run."))
    sec("3. Methodology")
    kv("Validation", d["methodology"]["validation"])
    for k, v in (d["methodology"]["parameters"] or {}).items():
        kv(k, v)
    sec("4. Performance (held-out data)")
    for k, v in sorted(p["test"].items()):
        kv(k[5:].replace("_", " "), round(v, 4) if isinstance(v, float) else v)
    sec("5. Fairness (outcome rates in the training data)")
    for f in d["fairness"]:
        lines.append(("b", f"{f['column']}" + ("  - review: a ratio is under 0.80" if f["flag"] else "")))
        for g in f["groups"]:
            lines.append(("p", f"   {g['group']}: {g['rows']:,} rows, rate {g['outcome_rate']:.1%}, ratio to best {g['ratio_to_best']:.2f}"))
    if not d["fairness"]:
        lines.append(("p", "No groups were checked."))
    sec("6. Explainability")
    for i in d["explainability"]["feature_importance"][:12]:
        lines.append(("p", f"   {i['feature']}: {i['importance']:.4f}"))
    sec("7. Approvals")
    for a in d["approvals"]:
        lines.append(("p", f"to {a['to_stage']}: {a['status']}, requested by {a['requested_by']}, decided by {a['decided_by'] or '-'}"))
    if not d["approvals"]:
        lines.append(("p", "No promotion requests."))
    sec("8. Ongoing monitoring")
    kv("Deployments", ", ".join(f"{x['name']} ({x['environment']})" for x in d["monitoring"]["deployments"]) or "none")
    kv("Monitoring checks", len(d["monitoring"]["checks"]))
    sec("9. Limitations")
    for x in d["limitations"]:
        lines.append(("p", "- " + x))
    if d["gaps"]:
        sec("10. Gaps to close before approval")
        for x in d["gaps"]:
            lines.append(("p", "- " + x))
    sec("Sign-off")
    for r in ("Model owner", "Independent validator", "Model-risk / credit committee", "Compliance"):
        lines.append(("p", f"{r}:  name ____________________  decision __________  date __________"))
    lines.append(("muted", d["disclaimer"]))

    style = {"h1": (15, "bold", "#0f172a", 0.34), "h2": (11.5, "bold", "#1e293b", 0.3), "b": (9.5, "bold", "#0f172a", 0.2),
             "p": (9, "normal", "#1e293b", 0.19), "muted": (8.5, "normal", "#64748b", 0.18)}
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig, y = None, 0.0
        for kind, text in lines:
            size, weight, color, step = style[kind]
            for i, chunk in enumerate(textwrap.wrap(str(text), 105 if size < 10 else 80) or [""]):
                if fig is None or y < 0.7:
                    if fig is not None:
                        pdf.savefig(fig)
                    fig, y = Figure(figsize=(8.27, 11.69)), 11.0
                if kind == "h2" and i == 0:
                    y -= 0.12
                fig.text(0.07, y / 11.69, chunk, fontsize=size, weight=weight, color=color, family="DejaVu Sans")
                y -= step
        if fig is not None:
            pdf.savefig(fig)
    return buf.getvalue()


__all__ = ["build", "to_html", "to_pdf", "fairness_by_group"]
