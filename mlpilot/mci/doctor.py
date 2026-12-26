"""The Performance Doctor: find what makes a model endpoint or a dataset slow, say why in plain words, and
recommend fixes that the Hub can apply after a person approves them, then measure again to prove the gain.

>>> d = diagnose_model(model, sample_df)
>>> d["bottleneck"], d["recommendations"][0]["title"]
('per-request overhead', 'Send records in batches')

``diagnose_model`` times a prediction at several batch sizes and splits each into three parts: turning JSON
records into a table, the preprocessing (cleaning, encoding) and the estimator. A straight-line fit of
latency against batch size separates the fixed cost of each request from the cost of each row, and the
throughput curve shows where batching stops paying (the "knee", a roofline for the endpoint). The part that
dominates is the bottleneck.

``diagnose_dataset`` looks at memory: column types that are wider than the values need, constant and empty
columns. ``anomalies`` flags unusual points in a latency series (median and MAD, robust to the spikes it is
looking for). ``explain`` writes a short plain-language summary, using the private LLM when one is set up.
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl

BATCHES = (1, 10, 100, 1000)


def _split_estimator(est):
    """``(transform, final)`` of a scikit-learn Pipeline (encoders, then the model), else ``(None, est)``."""
    steps = getattr(est, "steps", None)
    if steps and len(steps) > 1 and hasattr(est, "__getitem__"):
        try:
            return est[:-1], steps[-1][1]
        except Exception:  # noqa: BLE001 - unusual pipelines: time them as one block
            pass
    return None, est


def _stage_times(model, records, classify: bool, has_parts: bool, repeats: int) -> dict:
    """Median milliseconds of each stage, timed one after another inside the same calls, so the stages add up to
    the total. Stages: JSON to table, preprocessing (feature preparation plus the pipeline's encoders), model."""
    from ..deploy.scoring import model_inputs
    transform, final = _split_estimator(getattr(model, "model_", None)) if has_parts else (None, None)

    def once() -> tuple[float, float, float]:
        t0 = time.perf_counter()
        frame = model_inputs(model, pl.DataFrame(records, infer_schema_length=None))
        t1 = time.perf_counter()
        if has_parts:
            X = model._features(frame)
            if transform is not None:
                X = transform.transform(X)
            t2 = time.perf_counter()
            (final.predict_proba(X) if classify and hasattr(final, "predict_proba") else final.predict(X))
        else:
            t2 = t1
            model.predict_with_proba(frame) if hasattr(model, "predict_with_proba") else model.predict(frame)
        t3 = time.perf_counter()
        return t1 - t0, t2 - t1, t3 - t2

    once()                                                 # warm-up
    runs = [once() for _ in range(repeats)]
    totals = [sum(r) for r in runs]
    mid = runs[sorted(range(len(runs)), key=lambda i: totals[i])[len(runs) // 2]]   # the median run, whole
    parse, prep, est = (v * 1000 for v in mid)
    return {"parse": parse, "prep": prep if has_parts else None, "est": est, "total": parse + prep + est}


def _rows(df: pl.DataFrame, n: int) -> pl.DataFrame:
    return df.head(n) if df.height >= n else pl.concat([df] * (n // max(1, df.height) + 1)).head(n)


def _fit_line(xs: list, ys: list) -> tuple[float, float]:
    """least squares ``y = a + b x``"""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    b, a = np.polyfit(x, y, 1) if len(x) > 1 else (0.0, float(y[0]))
    return max(0.0, float(a)), max(0.0, float(b))


def _rec(rid: str, title: str, why: str, gain: str, severity: str, action: str | None = None, **evidence) -> dict:
    return {"id": rid, "title": title, "why": why, "expected_gain": gain, "severity": severity, "action": action,
            "evidence": evidence}


def diagnose_model(model, sample, *, batches=BATCHES, repeats: int = 7) -> dict:
    """Where a prediction's time goes, at each batch size, and what to do about it."""
    from ..deploy.scoring import to_records
    df = sample if isinstance(sample, pl.DataFrame) else pl.DataFrame(sample)
    if df.height == 0:
        raise ValueError("diagnose_model needs sample rows")
    classify = getattr(model, "classes_", None) is not None
    has_parts = hasattr(model, "_features") and hasattr(model, "model_")
    rows = []
    for b in batches:
        records = to_records(_rows(df, b))
        t = _stage_times(model, records, classify, has_parts, repeats)
        total, parse, prep, est = t["total"], t["parse"], t["prep"], t["est"]
        rows.append({"batch": b, "total_ms": round(total, 3), "parse_ms": round(parse, 3),
                     "preprocess_ms": round(prep, 3) if prep is not None else None, "estimator_ms": round(est, 3),
                     "rows_per_s": round(b / (total / 1000), 1) if total > 0 else None})
    fixed_ms, per_row_ms = _fit_line([r["batch"] for r in rows], [r["total_ms"] for r in rows])
    fixed_ms = min(fixed_ms, rows[0]["total_ms"])            # a fitted line can overshoot; never more than one request
    best = max(rows, key=lambda r: r["rows_per_s"] or 0)
    knee = next((r["batch"] for r in rows if (r["rows_per_s"] or 0) >= 0.9 * (best["rows_per_s"] or 0)), best["batch"])

    def shares(r):
        t = r["total_ms"] or 1e-9
        pre = r["preprocess_ms"] or 0.0
        return {"parse": min(1, r["parse_ms"] / t), "preprocess": min(1, pre / t), "estimator": min(1, r["estimator_ms"] / t)}

    one, big = rows[0], rows[-1]
    s1, sb = shares(one), shares(big)
    overhead_share = min(1.0, fixed_ms / max(one["total_ms"], 1e-9))
    if overhead_share > 0.6 and (best["rows_per_s"] or 0) > 5 * (one["rows_per_s"] or 1e9):
        bottleneck = "per-request overhead"
    else:
        bottleneck = max((("preprocessing", sb["preprocess"]), ("estimator", sb["estimator"]),
                          ("JSON to table conversion", sb["parse"])), key=lambda kv: kv[1])[0]
    recs = []
    if (best["rows_per_s"] or 0) > 5 * (one["rows_per_s"] or 1e9):
        gain = (best["rows_per_s"] or 0) / max(one["rows_per_s"] or 1e-9, 1e-9)
        recs.append(_rec("batch_requests", "Send records in batches",
                         f"Each request costs about {fixed_ms:.1f} ms however many records it carries, and each record "
                         f"adds only {per_row_ms:.3f} ms. One record at a time gives {one['rows_per_s']:,.0f} records/s; "
                         f"batches of {knee} give {best['rows_per_s']:,.0f}.",
                         f"about {gain:.0f}x more records per second", "high" if gain > 20 else "medium",
                         None, knee_batch=knee))
    if has_parts and (sb["estimator"] > 0.35 or s1["estimator"] > 0.5):
        where = (f"The model itself takes {s1['estimator']:.0%} of a one-record request ({one['estimator_ms']:.1f} ms)"
                 if s1["estimator"] >= sb["estimator"] else
                 f"The model itself takes {sb['estimator']:.0%} of the time at batch {big['batch']}")
        recs.append(_rec("fast_scoring", "Score with ONNX Runtime",
                         f"{where}. ONNX Runtime runs the same model in optimised C++; the Hub switches only if the "
                         "answers match the original model and it is faster.",
                         "often 2-5x faster estimator time for tree models", "medium", "fast_scoring"))
    if has_parts and sb["preprocess"] > 0.5:
        n_feat = len(getattr(model, "feature_kinds_", {}) or {})
        recs.append(_rec("preprocessing", "Preprocessing dominates",
                         f"Cleaning and encoding take {sb['preprocess']:.0%} of the time ({n_feat} model features). "
                         "Drop columns the model barely uses (see feature importance) and avoid very high-cardinality "
                         "text columns, which expand into many features.",
                         "time roughly in proportion to the features removed", "medium", None, features=n_feat))
    if s1["parse"] > 0.4:
        recs.append(_rec("payload", "Requests spend their time being parsed",
                         f"Turning the JSON records into a table takes {s1['parse']:.0%} of a one-record request. Send "
                         "only the columns the model needs (GET the endpoint for the list).",
                         "smaller requests, lower latency", "low", None))
    est = _split_estimator(getattr(model, "model_", None))[1]
    trees = getattr(est, "n_estimators", None)
    if isinstance(trees, int) and trees >= 800 and has_parts and sb["estimator"] > 0.3:
        recs.append(_rec("model_size", "A very large ensemble",
                         f"The model has {trees} trees. A retrain with fewer, deeper trees (or early stopping) is "
                         "usually much faster for a small loss of accuracy; check it on the leaderboard first.",
                         "estimator time roughly in proportion to trees", "low", None, trees=trees))
    return {"kind": "model", "batches": rows, "fixed_ms": round(fixed_ms, 3), "per_row_ms": round(per_row_ms, 5),
            "knee_batch": knee, "max_rows_per_s": best["rows_per_s"], "bottleneck": bottleneck,
            "shares_batch_1": {k: round(v, 3) for k, v in s1.items()},
            "shares_large_batch": {k: round(v, 3) for k, v in sb.items()},
            "latency_p50_ms": {"1": one["total_ms"], str(big["batch"]): big["total_ms"]},
            "recommendations": recs}


def diagnose_dataset(df: pl.DataFrame) -> dict:
    """Memory and shape problems in a table, and what fixing them saves."""
    from ..compression import plan_dtypes
    before = int(df.estimated_size())
    plan = plan_dtypes(df, floats="safe")
    after_df = df.with_columns([pl.col(c).cast(t) for c, (t, _) in plan.items()]) if plan else df
    after = int(after_df.estimated_size())
    constant = [c for c in df.columns if df.height and df[c].n_unique() <= 1]
    empty = [c for c in df.columns if df.height and df[c].null_count() == df.height]
    recs = []
    if plan and before and (before - after) / before >= 0.15:
        recs.append(_rec("optimize_dtypes", "Store columns in smaller types",
                         f"{len(plan)} columns use wider types than their values need (e.g. 64-bit numbers that fit in "
                         f"8 or 16 bits, repeated text). The same values fit in {after / 1e6:.1f} MB instead of "
                         f"{before / 1e6:.1f} MB; whole numbers and text don't change at all.",
                         f"{before / max(after, 1):.1f}x less memory for every job that reads it", "medium",
                         "optimize_dtypes", columns=sorted(plan)[:30]))
    if empty or constant:
        cols = sorted(set(empty) | set(constant))
        recs.append(_rec("useless_columns", "Columns that carry no information",
                         f"{len(cols)} columns are empty or hold a single value ({', '.join(cols[:8])}"
                         f"{' ...' if len(cols) > 8 else ''}). They cost memory and time and can't help a model.",
                         "less memory and faster training", "low", None, columns=cols[:50]))
    if df.height > 2_000_000:
        recs.append(_rec("large", "Large table: use streaming",
                         f"{df.height:,} rows. Training and profiling on a sample first (and ZeroGPU for the full run) "
                         "avoids running out of memory.", "jobs that fit in memory", "low", None))
    return {"kind": "dataset", "rows": df.height, "columns": df.width, "memory_bytes": before,
            "memory_after_bytes": after, "dtype_plan": {c: str(t) for c, (t, _) in plan.items()},
            "max_value_change": max((float(err or 0) for _, err in plan.values()), default=0.0),
            "constant_columns": constant, "empty_columns": empty, "recommendations": recs}


def diagnose_profile(report) -> dict:
    """Recommendations from a ``mlpilot.mci.Profiler`` report."""
    d = report.to_dict()
    tot = sum(s["wall_s"] for s in d["stages"]) or 1e-9
    recs = []
    from .profiler import ADVICE
    for s in sorted(d["stages"], key=lambda s: -s["wall_s"]):
        share = s["wall_s"] / tot
        if share < 0.2 or s["kind"] == "short":
            continue
        recs.append(_rec(f"stage:{s['name']}", f'"{s["name"]}" is {s["kind"]}',
                         f'It takes {share:.0%} of the time: {ADVICE[s["kind"]]}.', f"up to {share:.0%} of the run",
                         "high" if share > 0.5 else "medium", None, stage=s["name"]))
    return {"kind": "profile", "bottleneck": d["bottleneck"], "stages": d["stages"], "recommendations": recs}


def anomalies(values: list, *, threshold: float = 3.5, min_points: int = 8) -> list[int]:
    """Indexes of points far from the median (modified z-score with the MAD; robust to the outliers it finds)."""
    vals = np.asarray([v for v in values if v is not None], dtype=float)
    if len(vals) < min_points:
        return []
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    if mad == 0:
        mad = float(np.mean(np.abs(vals - med))) or 1e-9
    out = []
    for i, v in enumerate(values):
        if v is not None and 0.6745 * abs(v - med) / mad > threshold:
            out.append(i)
    return out


def explain(diagnosis: dict, *, subject: str = "") -> dict:
    """``{"summary", "source"}``: a few plain sentences for a business user. The private LLM writes it when
    ``AC_LLM_URL`` is set (falling back to the rule-based text if it fails); nothing is sent to a cloud API."""
    recs = diagnosis.get("recommendations") or []
    if diagnosis.get("kind") == "model":
        lead = (f"{subject or 'This endpoint'} answers one record in {diagnosis['latency_p50_ms']['1']:.1f} ms and can "
                f"score up to {diagnosis['max_rows_per_s']:,.0f} records a second in batches of "
                f"{diagnosis['knee_batch']}. Most of the time goes to {diagnosis['bottleneck']}.")
    elif diagnosis.get("kind") == "dataset":
        lead = (f"{subject or 'This dataset'} has {diagnosis['rows']:,} rows and {diagnosis['columns']} columns in "
                f"{diagnosis['memory_bytes'] / 1e6:.1f} MB of memory.")
    else:
        lead = f"The slowest part is {diagnosis.get('bottleneck') or 'unclear'}."
    rule = lead + (" " + " ".join(f"{i + 1}. {r['title']}: {r['expected_gain']}." for i, r in enumerate(recs[:3]))
                   if recs else " Nothing needs fixing.")
    from .. import llm
    if not llm.configured():
        return {"summary": rule, "source": "rules"}
    try:
        facts = {k: v for k, v in diagnosis.items() if k not in ("batches", "stages", "dtype_plan")}
        text = llm.chat([{"role": "system", "content": "You explain software performance to business managers in India. "
                          "Use at most 4 short sentences, plain words, no jargon, and only the facts given."},
                         {"role": "user", "content": f"Subject: {subject}\nFacts: {facts}"}], max_tokens=220)
        return {"summary": text or rule, "source": "private-llm" if text else "rules"}
    except Exception:  # noqa: BLE001 - the explanation is optional
        return {"summary": rule, "source": "rules"}
